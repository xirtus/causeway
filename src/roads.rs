// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Civil-engineering road synthesis: Galin et al. (2010) anisotropic A* routing,
//! $C^2$ cubic spline planform + superelevation banking, lazy upstream vertical
//! refitting, asymmetric angle-of-repose cut-and-fill grading with drainage
//! ditches, and `ROADSIDE_GRADE_WGSL` compute shader.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use bevy_math::Vec2;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::field::{HeightField, MaskField, RoadsideCell, RoadsideField};
use crate::noise::{NoiseBasis, NoiseConfig, NoiseMode, domain_warp_2d};

pub mod authored;
pub mod showcase;
pub mod support;
pub mod surface_state;

/// Non-destructive cut/fill road grading & Roadside Field node configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoadNetworkConfig {
    pub waypoints: Vec<Vec2>,
    pub road_half_width_m: f32,
    pub shoulder_width_m: f32,
    pub ditch_width_m: f32,
    pub ditch_depth_m: f32,
    pub cut_angle_deg: f32,
    pub fill_angle_deg: f32,
    pub noise_fray: f32,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corridor_style: Option<crate::roads::corridor::RoadCorridorStyle>,
}

impl Default for RoadNetworkConfig {
    fn default() -> Self {
        Self {
            waypoints: vec![Vec2::new(64.0, 256.0), Vec2::new(448.0, 256.0)],
            road_half_width_m: 4.5,
            shoulder_width_m: 2.0,
            ditch_width_m: 2.0,
            ditch_depth_m: 0.4,
            cut_angle_deg: 55.0,
            fill_angle_deg: 32.0,
            noise_fray: 1.25,
            seed: 707,
            corridor_style: None,
        }
    }
}
pub mod corridor;
pub mod crossing;
pub mod paved;

/// Structural civil-engineering classification along a routed or graded road.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoadStructureTag {
    /// Standard cut/fill/at-grade earthwork roadbed.
    #[default]
    Normal,
    /// Elevated bridge span across water or deep valley where fill exceeds `bridge_fill_threshold`.
    BridgeSpan,
    /// Subsurface tunnel portal/bore where cut exceeds `tunnel_cut_threshold`.
    TunnelPortal,
}

/// Parameters controlling Galin et al. (2010) anisotropic A* road routing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoadRouteConfig {
    /// Target longitudinal grade (rise/run) incurred without slope penalty (e.g. `0.04` = 4%).
    pub ideal_slope: f32,
    /// Maximum desirable grade before steep excess penalties trigger contour switchbacks.
    pub max_slope: f32,
    /// Multiplier for quadratic slope excess penalty above `ideal_slope`.
    pub slope_weight: f32,
    /// Traversal cost multiplier over water cells (`water_mask` in `[0, 1]`).
    pub water_weight: f32,
    /// Traversal cost multiplier over forested cells (`forest_mask` in `[0, 1]`).
    pub forest_weight: f32,
    /// Traversal cost multiplier over hard bedrock cells (`rock_hardness` in `[0, 1]`).
    pub rock_weight: f32,
    /// Fill height (meters) above which a station is tagged [`RoadStructureTag::BridgeSpan`].
    pub bridge_fill_threshold: f32,
    /// Cut depth (meters) above which a station is tagged [`RoadStructureTag::TunnelPortal`].
    pub tunnel_cut_threshold: f32,
}

impl Default for RoadRouteConfig {
    fn default() -> Self {
        Self {
            ideal_slope: 0.04,
            max_slope: 0.12,
            slope_weight: 24.0,
            water_weight: 14.0,
            forest_weight: 2.5,
            rock_weight: 4.0,
            bridge_fill_threshold: 6.0,
            tunnel_cut_threshold: 14.0,
        }
    }
}

/// Full output of anisotropic road routing including refitted elevations and structure tags.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoutedRoadPath {
    /// 2D world-space XZ centerline waypoints from `start` to `goal`.
    pub waypoints: Vec<Vec2>,
    /// Ground/structural elevation at each waypoint (meters).
    pub elevations: Vec<f32>,
    /// Structure classification (`Normal`, `BridgeSpan`, `TunnelPortal`) per waypoint.
    pub structure_tags: Vec<RoadStructureTag>,
}

/// Cross-section width, camber, repose angles, and noise fray profile of a road.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoadWidthProfile {
    /// Half-width of the travelled roadway (`|d| <= w_r`), in meters.
    pub roadway_half_width: f32,
    /// Additional width of the verge/shoulder outside `roadway_half_width` (meters).
    pub shoulder_width: f32,
    /// Additional width of the drainage ditch outside the shoulder (meters).
    pub ditch_width: f32,
    /// Parabolic crown height at centerline (`d = 0`) relative to road edge (meters).
    pub crown_height: f32,
    /// Cut-slope angle of repose on uphill rock/soil faces (`45..68` degrees).
    pub cut_angle_deg: f32,
    /// Fill-slope angle of repose on downhill embankments (`28..35` degrees).
    pub fill_angle_deg: f32,
    /// Amplitude of domain-warped fBm edge fraying (meters).
    pub noise_fray: f32,
}

impl Default for RoadWidthProfile {
    fn default() -> Self {
        Self {
            roadway_half_width: 4.5,
            shoulder_width: 2.0,
            ditch_width: 2.0,
            crown_height: 0.08,
            cut_angle_deg: 55.0,
            fill_angle_deg: 32.0,
            noise_fray: 1.25,
        }
    }
}

impl From<&RoadNetworkConfig> for RoadWidthProfile {
    fn from(cfg: &RoadNetworkConfig) -> Self {
        Self {
            roadway_half_width: cfg.road_half_width_m,
            shoulder_width: cfg.shoulder_width_m,
            ditch_width: cfg.ditch_width_m,
            crown_height: 0.08,
            cut_angle_deg: cfg.cut_angle_deg,
            fill_angle_deg: cfg.fill_angle_deg,
            noise_fray: cfg.noise_fray,
        }
    }
}

impl RoadWidthProfile {
    /// Clamped roadway half-width `w_r` (meters).
    #[inline]
    #[must_use]
    pub fn roadway_edge(self) -> f32 {
        self.roadway_half_width.max(0.5)
    }

    /// Outer distance of the shoulder `w_s = w_r + shoulder_width` (meters).
    #[inline]
    #[must_use]
    pub fn shoulder_outer(self) -> f32 {
        self.roadway_edge() + self.shoulder_width.max(0.0)
    }

    /// Outer distance of the drainage ditch `w_d = w_s + ditch_width` (meters).
    #[inline]
    #[must_use]
    pub fn ditch_outer(self) -> f32 {
        self.shoulder_outer() + self.ditch_width.max(0.0)
    }

    /// Effective drainage ditch depth derived proportionally from `ditch_width` (meters).
    #[inline]
    #[must_use]
    pub fn ditch_depth(self) -> f32 {
        let dw = self.ditch_width.max(0.0);
        if dw <= 1e-3 {
            0.0
        } else {
            (dw * 0.22).clamp(0.25, 0.60)
        }
    }
}

/// 2D planform spline whose control points drive $C^2$ cubic interpolation and lazy refitting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoadSpline {
    pub control_points: Vec<Vec2>,
    pub profile: RoadWidthProfile,
}

impl Default for RoadSpline {
    fn default() -> Self {
        Self {
            control_points: vec![Vec2::new(64.0, 256.0), Vec2::new(448.0, 256.0)],
            profile: RoadWidthProfile::default(),
        }
    }
}

/// Analytical sample along a $C^2$ natural cubic planform spline.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct C2SplineSample {
    /// World XZ position.
    pub position: Vec2,
    /// Unit forward tangent in XZ.
    pub tangent: Vec2,
    /// Second derivative `d^2P/dt^2` with respect to chord parameter `t`.
    pub second_deriv: Vec2,
    /// Signed horizontal curvature `kappa(s)` in `1/meters` (`> 0` turns toward `+right`).
    pub curvature: f32,
    /// Cumulative arc length `s` from start of spline (meters).
    pub arc_length: f32,
}

impl RoadSpline {
    /// Construct a new [`RoadSpline`] from planform control points and width profile.
    #[must_use]
    pub fn new(control_points: Vec<Vec2>, profile: RoadWidthProfile) -> Self {
        Self {
            control_points,
            profile,
        }
    }

    /// Sample the $C^2$ interpolating cubic spline uniformly along parameter `t` at `step_m`.
    #[must_use]
    pub fn sample_c2(&self, step_m: f32) -> Vec<C2SplineSample> {
        let pts = deduplicate_points(&self.control_points, 1e-3);
        if pts.is_empty() {
            return Vec::new();
        }
        if pts.len() == 1 {
            return vec![C2SplineSample {
                position: pts[0],
                tangent: Vec2::X,
                second_deriv: Vec2::ZERO,
                curvature: 0.0,
                arc_length: 0.0,
            }];
        }

        let solver = NaturalC2Spline2D::fit(&pts);
        let step = step_m.clamp(0.25, 25.0);
        let mut samples = Vec::new();
        let mut arc_s = 0.0_f32;
        let mut prev_pos = pts[0];

        let seg_count = pts.len() - 1;
        for seg in 0..seg_count {
            let h = solver.h[seg];
            let sub = ((h / step).ceil() as usize).clamp(1, 64);
            let start_k = usize::from(seg > 0);
            for k in start_k..=sub {
                let frac = k as f32 / sub as f32;
                let (pos, vel, acc) = solver.eval_segment(seg, frac * h);
                if !samples.is_empty() {
                    arc_s += (pos - prev_pos).length();
                }
                prev_pos = pos;
                let speed_sq = vel.length_squared();
                let tangent = if speed_sq > 1e-10 {
                    vel / libm::sqrtf(speed_sq)
                } else {
                    Vec2::X
                };
                let speed_cubed = speed_sq * libm::sqrtf(speed_sq.max(1e-10));
                let cross = vel.x * acc.y - vel.y * acc.x;
                let curvature = if speed_cubed > 1e-8 {
                    cross / speed_cubed
                } else {
                    0.0
                };
                samples.push(C2SplineSample {
                    position: pos,
                    tangent,
                    second_deriv: acc,
                    curvature,
                    arc_length: arc_s,
                });
            }
        }
        samples
    }

    /// Evaluate the $C^2$ spline at normalized chord parameter `u` in `[0, 1]`.
    #[must_use]
    pub fn eval_normalized(&self, u: f32) -> Option<C2SplineSample> {
        let pts = deduplicate_points(&self.control_points, 1e-3);
        if pts.is_empty() {
            return None;
        }
        if pts.len() == 1 {
            return Some(C2SplineSample {
                position: pts[0],
                tangent: Vec2::X,
                second_deriv: Vec2::ZERO,
                curvature: 0.0,
                arc_length: 0.0,
            });
        }
        let solver = NaturalC2Spline2D::fit(&pts);
        let total = *solver.knots.last().unwrap_or(&0.0);
        let target_t = u.clamp(0.0, 1.0) * total;
        let seg = solver
            .knots
            .windows(2)
            .position(|w| target_t <= w[1])
            .unwrap_or(pts.len() - 2);
        let tau = (target_t - solver.knots[seg]).clamp(0.0, solver.h[seg]);
        let (pos, vel, acc) = solver.eval_segment(seg, tau);
        let speed_sq = vel.length_squared();
        let tangent = if speed_sq > 1e-10 {
            vel / libm::sqrtf(speed_sq)
        } else {
            Vec2::X
        };
        let speed_cubed = speed_sq * libm::sqrtf(speed_sq.max(1e-10));
        let curvature = if speed_cubed > 1e-8 {
            (vel.x * acc.y - vel.y * acc.x) / speed_cubed
        } else {
            0.0
        };
        Some(C2SplineSample {
            position: pos,
            tangent,
            second_deriv: acc,
            curvature,
            arc_length: target_t,
        })
    }
}

/// One station along a refitted, grade- and curvature-constrained road polyline.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoadStation {
    pub position: Vec2,
    pub tangent: Vec2,
    pub arc_length: f32,
    /// Refitted roadbed centerline elevation (meters).
    pub elevation: f32,
    /// Original upstream terrain elevation sampled at `position` (meters).
    pub ground_elevation: f32,
    /// Longitudinal grade `dy/ds` (signed).
    pub grade: f32,
    /// Signed horizontal curvature `kappa(s)` (`1/meters`).
    pub curvature: f32,
    /// Superelevation / banking angle `theta(s)` (radians; positive lifts the outer curve `-d`).
    pub superelevation_rad: f32,
    /// Civil-engineering structure classification at this station.
    pub structure: RoadStructureTag,
}

/// Closest-point projection query onto a [`GradedRoadPolyline`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosestRoadSample {
    /// Signed lateral distance `d` from centerline (`+` = `(-tangent.y, tangent.x)` side).
    pub signed_dist: f32,
    pub arc_length: f32,
    pub road_elevation: f32,
    pub ground_elevation: f32,
    pub tangent: Vec2,
    pub grade: f32,
    pub curvature: f32,
    pub superelevation_rad: f32,
    pub structure: RoadStructureTag,
}

/// Upstream-refitted $C^2$-derived road centerline ready for terrain grading & ecology.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GradedRoadPolyline {
    pub stations: Vec<RoadStation>,
    pub profile: RoadWidthProfile,
    pub total_length: f32,
    pub max_grade: f32,
    pub max_v_curvature: f32,
}

impl GradedRoadPolyline {
    /// Return centerline XZ positions.
    #[must_use]
    pub fn positions(&self) -> Vec<Vec2> {
        self.stations.iter().map(|s| s.position).collect()
    }

    /// Return refitted centerline elevations.
    #[must_use]
    pub fn elevations(&self) -> Vec<f32> {
        self.stations.iter().map(|s| s.elevation).collect()
    }

    /// Return horizontal curvatures `kappa(s)`.
    #[must_use]
    pub fn curvatures(&self) -> Vec<f32> {
        self.stations.iter().map(|s| s.curvature).collect()
    }

    /// Return superelevation banking angles `theta(s)` in radians.
    #[must_use]
    pub fn superelevations(&self) -> Vec<f32> {
        self.stations.iter().map(|s| s.superelevation_rad).collect()
    }

    /// Return structure tags per station.
    #[must_use]
    pub fn structure_tags(&self) -> Vec<RoadStructureTag> {
        self.stations.iter().map(|s| s.structure).collect()
    }

    /// Project world XZ point `p` onto the nearest segment of this polyline.
    #[must_use]
    pub fn closest_sample(&self, p: Vec2) -> Option<ClosestRoadSample> {
        if self.stations.is_empty() {
            return None;
        }
        if self.stations.len() == 1 {
            let st = self.stations[0];
            let diff = p - st.position;
            let sign = if st.tangent.x * diff.y - st.tangent.y * diff.x < 0.0 {
                -1.0
            } else {
                1.0
            };
            return Some(ClosestRoadSample {
                signed_dist: sign * diff.length(),
                arc_length: st.arc_length,
                road_elevation: st.elevation,
                ground_elevation: st.ground_elevation,
                tangent: st.tangent,
                grade: st.grade,
                curvature: st.curvature,
                superelevation_rad: st.superelevation_rad,
                structure: st.structure,
            });
        }

        let mut best_dist_sq = f32::INFINITY;
        let mut best = ClosestRoadSample {
            signed_dist: 0.0,
            arc_length: 0.0,
            road_elevation: 0.0,
            ground_elevation: 0.0,
            tangent: Vec2::X,
            grade: 0.0,
            curvature: 0.0,
            superelevation_rad: 0.0,
            structure: RoadStructureTag::Normal,
        };

        for win in self.stations.windows(2) {
            let s0 = win[0];
            let s1 = win[1];
            let ab = s1.position - s0.position;
            let len_sq = ab.length_squared();
            let t = if len_sq > 1e-8 {
                ((p - s0.position).dot(ab) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let proj = s0.position + ab * t;
            let diff = p - proj;
            let d_sq = diff.length_squared();
            if d_sq < best_dist_sq {
                best_dist_sq = d_sq;
                let dir = if len_sq > 1e-8 {
                    ab / libm::sqrtf(len_sq)
                } else {
                    s0.tangent
                };
                let cross = dir.x * diff.y - dir.y * diff.x;
                let sign = if cross < 0.0 { -1.0 } else { 1.0 };
                let structure = if t < 0.5 { s0.structure } else { s1.structure };
                best = ClosestRoadSample {
                    signed_dist: sign * libm::sqrtf(d_sq),
                    arc_length: s0.arc_length + (s1.arc_length - s0.arc_length) * t,
                    road_elevation: s0.elevation + (s1.elevation - s0.elevation) * t,
                    ground_elevation: s0.ground_elevation
                        + (s1.ground_elevation - s0.ground_elevation) * t,
                    tangent: s0.tangent.lerp(s1.tangent, t).normalize_or(dir),
                    grade: s0.grade + (s1.grade - s0.grade) * t,
                    curvature: s0.curvature + (s1.curvature - s0.curvature) * t,
                    superelevation_rad: s0.superelevation_rad
                        + (s1.superelevation_rad - s0.superelevation_rad) * t,
                    structure,
                };
            }
        }
        Some(best)
    }
}

/// Galin et al. (2010) anisotropic A* road router returning 2D world XZ waypoints.
///
/// Naturally produces contour-hugging hairpin switchbacks when direct ascent
/// exceeds `config.max_slope`, while penalizing water, forest, and hard rock.
#[must_use]
pub fn route_road_anisotropic(
    height: &HeightField,
    water_mask: Option<&MaskField>,
    rock_hardness: Option<&HeightField>,
    start: Vec2,
    goal: Vec2,
    config: &RoadRouteConfig,
) -> Vec<Vec2> {
    route_road_anisotropic_with_tags(height, water_mask, None, rock_hardness, start, goal, config)
        .waypoints
}

/// Full Galin et al. (2010) anisotropic A* road router emitting waypoints, elevations,
/// and [`RoadStructureTag`] (`Normal`, `BridgeSpan`, `TunnelPortal`).
#[must_use]
pub fn route_road_anisotropic_with_tags(
    height: &HeightField,
    water_mask: Option<&MaskField>,
    forest_mask: Option<&MaskField>,
    rock_hardness: Option<&HeightField>,
    start: Vec2,
    goal: Vec2,
    config: &RoadRouteConfig,
) -> RoutedRoadPath {
    let min_b = height.bounds_min;
    let max_b = height.bounds_max();
    let clamped_start = start.clamp(min_b, max_b);
    let clamped_goal = goal.clamp(min_b, max_b);

    if (clamped_goal - clamped_start).length() <= height.cell_size.max(0.5) {
        let h0 = height.sample_bilinear(clamped_start);
        let h1 = height.sample_bilinear(clamped_goal);
        return if (clamped_goal - clamped_start).length() <= 1e-4 {
            RoutedRoadPath {
                waypoints: vec![clamped_start],
                elevations: vec![h0],
                structure_tags: vec![RoadStructureTag::Normal],
            }
        } else {
            RoutedRoadPath {
                waypoints: vec![clamped_start, clamped_goal],
                elevations: vec![h0, h1],
                structure_tags: vec![RoadStructureTag::Normal, RoadStructureTag::Normal],
            }
        };
    }

    // Build a bounded planning grid (up to 72x72 cells) so anisotropic heading-state A* runs fast.
    let pw = height.width.clamp(2, 72) as usize;
    let ph = height.height.clamp(2, 72) as usize;
    let extent = height.world_extent().max(Vec2::splat(height.cell_size));
    let dx_m = extent.x / (pw - 1) as f32;
    let dz_m = extent.y / (ph - 1) as f32;
    let step_m = 0.5 * (dx_m + dz_m);

    let cell_to_world = |cx: usize, cz: usize| -> Vec2 {
        Vec2::new(
            min_b.x + (cx as f32 / (pw - 1) as f32) * extent.x,
            min_b.y + (cz as f32 / (ph - 1) as f32) * extent.y,
        )
    };
    let world_to_cell = |p: Vec2| -> (usize, usize) {
        let ux = ((p.x - min_b.x) / extent.x).clamp(0.0, 1.0);
        let uz = ((p.y - min_b.y) / extent.y).clamp(0.0, 1.0);
        let cx = (ux * (pw - 1) as f32).round() as usize;
        let cz = (uz * (ph - 1) as f32).round() as usize;
        (cx.min(pw - 1), cz.min(ph - 1))
    };

    let (sx, sz) = world_to_cell(clamped_start);
    let (gx, gz) = world_to_cell(clamped_goal);
    if sx == gx && sz == gz {
        let h0 = height.sample_bilinear(clamped_start);
        let h1 = height.sample_bilinear(clamped_goal);
        return RoutedRoadPath {
            waypoints: vec![clamped_start, clamped_goal],
            elevations: vec![h0, h1],
            structure_tags: vec![RoadStructureTag::Normal, RoadStructureTag::Normal],
        };
    }

    // Precompute cell attributes on the planning grid.
    let grid_n = pw * ph;
    let mut g_elev = vec![0.0_f32; grid_n];
    let mut g_water = vec![0.0_f32; grid_n];
    let mut g_forest = vec![0.0_f32; grid_n];
    let mut g_rock = vec![0.0_f32; grid_n];
    for cz in 0..ph {
        let v = cz as f32 / (ph - 1) as f32;
        for cx in 0..pw {
            let u = cx as f32 / (pw - 1) as f32;
            let wp = cell_to_world(cx, cz);
            let idx = cz * pw + cx;
            g_elev[idx] = height.sample_bilinear(wp);
            if let Some(wm) = water_mask {
                g_water[idx] = wm.sample_bilinear_uv(u, v).clamp(0.0, 1.0);
            }
            if let Some(fm) = forest_mask {
                g_forest[idx] = fm.sample_bilinear_uv(u, v).clamp(0.0, 1.0);
            }
            if let Some(rh) = rock_hardness {
                g_rock[idx] = rh.sample_bilinear(wp).clamp(0.0, 1.0);
            }
        }
    }

    let dirs = build_anisotropic_directions();
    const HEADING_BINS: usize = 16;
    let num_states = grid_n * HEADING_BINS;
    let mut g_cost = vec![f32::INFINITY; num_states];
    let mut parent = vec![u32::MAX; num_states];
    let mut closed = vec![false; num_states];

    let ideal_s = config.ideal_slope.max(0.0);
    let max_s = config.max_slope.max(ideal_s + 0.01);
    let denom_s = (max_s - ideal_s).max(0.005);
    let w_s = config.slope_weight.max(0.0);
    let w_w = config.water_weight.max(0.0);
    let w_f = config.forest_weight.max(0.0);
    let w_r = config.rock_weight.max(0.0);
    // Turning penalty balanced to encourage 30-100m switchback sweeps instead of micro-zigzags.
    let turn_penalty_base = step_m * (10.0 + 0.5 * w_s);

    let goal_world = cell_to_world(gx, gz);
    let mut heap = BinaryHeap::new();

    // Seed start cell transitions across all feasible initial headings.
    let s_cell = sz * pw + sx;
    for dir_info in &dirs {
        let nx = sx as i32 + dir_info.dx;
        let nz = sz as i32 + dir_info.dz;
        if nx < 0 || nz < 0 || nx >= pw as i32 || nz >= ph as i32 {
            continue;
        }
        let n_cell = nz as usize * pw + nx as usize;
        let step_cost = edge_traversal_cost(
            sx,
            sz,
            nx as usize,
            nz as usize,
            pw,
            dx_m,
            dz_m,
            &g_elev,
            &g_water,
            &g_forest,
            &g_rock,
            ideal_s,
            max_s,
            denom_s,
            w_s,
            w_w,
            w_f,
            w_r,
        );
        let state = n_cell * HEADING_BINS + dir_info.bin;
        if step_cost < g_cost[state] {
            g_cost[state] = step_cost;
            // Sentinel encoding: origin state in `parent` is `u32::MAX - 1` so we know it came from start.
            parent[state] = u32::MAX - 1;
            let h_est = (cell_to_world(nx as usize, nz as usize) - goal_world).length();
            heap.push(AStarNode {
                f_cost: step_cost + h_est,
                g_cost: step_cost,
                state: state as u32,
            });
        }
    }

    let mut best_goal_state: Option<usize> = None;
    let max_expansions = (num_states * 2).min(450_000);
    let mut expansions = 0_usize;

    while let Some(cur) = heap.pop() {
        let state = cur.state as usize;
        if closed[state] {
            continue;
        }
        closed[state] = true;
        expansions += 1;

        let cell = state / HEADING_BINS;
        let bin = state % HEADING_BINS;
        let cx = cell % pw;
        let cz = cell / pw;

        if cx == gx && cz == gz {
            best_goal_state = Some(state);
            break;
        }
        if expansions >= max_expansions {
            break;
        }

        let cur_angle = bin_center_angle(bin);
        let cur_dir = Vec2::new(libm::cosf(cur_angle), libm::sinf(cur_angle));

        for dir_info in &dirs {
            // Forbid instantaneous sharp reversals (> 108 deg) on a single edge so hairpins round cleanly.
            let cos_turn = cur_dir.dot(dir_info.unit);
            if cos_turn < -0.31 {
                continue;
            }
            let nx = cx as i32 + dir_info.dx;
            let nz = cz as i32 + dir_info.dz;
            if nx < 0 || nz < 0 || nx >= pw as i32 || nz >= ph as i32 {
                continue;
            }
            let n_cell = nz as usize * pw + nx as usize;
            let n_state = n_cell * HEADING_BINS + dir_info.bin;
            if closed[n_state] {
                continue;
            }

            let seg_cost = edge_traversal_cost(
                cx,
                cz,
                nx as usize,
                nz as usize,
                pw,
                dx_m,
                dz_m,
                &g_elev,
                &g_water,
                &g_forest,
                &g_rock,
                ideal_s,
                max_s,
                denom_s,
                w_s,
                w_w,
                w_f,
                w_r,
            );
            let turn_frac = (1.0 - cos_turn).clamp(0.0, 2.0);
            let turn_cost = turn_penalty_base * turn_frac * turn_frac;
            let next_g = cur.g_cost + seg_cost + turn_cost;
            if next_g < g_cost[n_state] {
                g_cost[n_state] = next_g;
                parent[n_state] = state as u32;
                let h_est = (cell_to_world(nx as usize, nz as usize) - goal_world).length();
                heap.push(AStarNode {
                    f_cost: next_g + h_est,
                    g_cost: next_g,
                    state: n_state as u32,
                });
            }
        }
    }

    // Reconstruct planning path (or straight fallback if budget exhausted without reaching goal).
    let mut raw_cells = Vec::new();
    if let Some(mut cur_state) = best_goal_state {
        loop {
            let cell = cur_state / HEADING_BINS;
            raw_cells.push(cell);
            let p = parent[cur_state];
            if p >= u32::MAX - 1 {
                break;
            }
            cur_state = p as usize;
        }
        raw_cells.push(s_cell);
        raw_cells.reverse();
    } else {
        raw_cells.push(s_cell);
        raw_cells.push(gz * pw + gx);
    }

    let mut waypoints: Vec<Vec2> = raw_cells
        .iter()
        .map(|&c| cell_to_world(c % pw, c / pw))
        .collect();
    if let Some(first) = waypoints.first_mut() {
        *first = clamped_start;
    }
    if let Some(last) = waypoints.last_mut() {
        *last = clamped_goal;
    }

    // Lightly simplify strictly collinear points in 3D while preserving turns, ridges, and valleys.
    let waypoints = simplify_collinear_waypoints(height, &waypoints, step_m * 0.05, 0.75);

    // Refit elevation over the routed planform to detect bridge/tunnel structural spans cleanly.
    let spline = RoadSpline::new(waypoints.clone(), RoadWidthProfile::default());
    let max_v_curv = (max_s / step_m.max(2.0)).clamp(0.002, 0.05);
    let graded = refit_road_elevation_with_thresholds(
        &spline,
        height,
        max_s,
        max_v_curv,
        config.bridge_fill_threshold,
        config.tunnel_cut_threshold,
    );

    let mut elevations = Vec::with_capacity(waypoints.len());
    let mut structure_tags = Vec::with_capacity(waypoints.len());
    for (idx, &wp) in waypoints.iter().enumerate() {
        let mut tag = RoadStructureTag::Normal;
        let mut elev = height.sample_bilinear(wp);
        if let Some(sample) = graded.closest_sample(wp) {
            elev = sample.road_elevation;
            tag = sample.structure;
        }
        // Also propagate structural tag if an adjacent graded station along this waypoint span triggers bridge/tunnel.
        let prev_s = idx
            .checked_sub(1)
            .and_then(|pi| graded.closest_sample(waypoints[pi]))
            .map_or(0.0, |s| s.arc_length);
        let next_s = waypoints
            .get(idx + 1)
            .and_then(|&np| graded.closest_sample(np))
            .map_or(graded.total_length, |s| s.arc_length);
        let cur_s = graded.closest_sample(wp).map_or(0.0, |s| s.arc_length);
        let lo_s = 0.5 * (prev_s + cur_s);
        let hi_s = if idx + 1 == waypoints.len() {
            graded.total_length
        } else {
            0.5 * (cur_s + next_s)
        };
        if tag == RoadStructureTag::Normal {
            for st in &graded.stations {
                if st.arc_length >= lo_s
                    && st.arc_length <= hi_s
                    && st.structure != RoadStructureTag::Normal
                {
                    tag = st.structure;
                    break;
                }
            }
        }
        if let Some(wm) = water_mask {
            let ux = ((wp.x - min_b.x) / extent.x).clamp(0.0, 1.0);
            let uz = ((wp.y - min_b.y) / extent.y).clamp(0.0, 1.0);
            if wm.sample_bilinear_uv(ux, uz) > 0.5 {
                tag = RoadStructureTag::BridgeSpan;
            }
        }
        elevations.push(elev);
        structure_tags.push(tag);
    }

    RoutedRoadPath {
        waypoints,
        elevations,
        structure_tags,
    }
}

/// Lazily refit a 2D [`RoadSpline`] onto an upstream [`HeightField`], enforcing
/// `|grade| <= max_grade` and vertical curvature `|y''| <= max_v_curvature`, while
/// computing horizontal curvature `kappa(s)` and superelevation `theta(s)`.
#[must_use]
pub fn refit_road_elevation(
    spline: &RoadSpline,
    upstream: &HeightField,
    max_grade: f32,
    max_v_curvature: f32,
) -> GradedRoadPolyline {
    let defaults = RoadRouteConfig::default();
    refit_road_elevation_with_thresholds(
        spline,
        upstream,
        max_grade,
        max_v_curvature,
        defaults.bridge_fill_threshold,
        defaults.tunnel_cut_threshold,
    )
}

/// Upstream road elevation refitting with explicit bridge/tunnel structure thresholds.
#[must_use]
pub fn refit_road_elevation_with_thresholds(
    spline: &RoadSpline,
    upstream: &HeightField,
    max_grade: f32,
    max_v_curvature: f32,
    bridge_fill_threshold: f32,
    tunnel_cut_threshold: f32,
) -> GradedRoadPolyline {
    let g_max = max_grade.max(1e-4);
    let kv_max = max_v_curvature.max(1e-5);
    let sample_step = (upstream.cell_size * 0.75).clamp(0.5, 2.5);
    let mut c2_samples = spline.sample_c2(sample_step);
    if c2_samples.is_empty() {
        return GradedRoadPolyline {
            stations: Vec::new(),
            profile: spline.profile,
            total_length: 0.0,
            max_grade: g_max,
            max_v_curvature: kv_max,
        };
    }

    // Cap station count for ultra-long corridors while keeping arc length exact.
    if c2_samples.len() > 4096 {
        let total_l = c2_samples.last().map_or(1.0, |s| s.arc_length);
        c2_samples = spline.sample_c2((total_l / 4095.0).max(sample_step));
    }

    let n = c2_samples.len();
    let ground_elevs: Vec<f32> = c2_samples
        .iter()
        .map(|s| upstream.sample_bilinear(s.position))
        .collect();
    let mut road_elevs = ground_elevs.clone();

    if n >= 2 {
        // Phase 1: Soft terrain-hugging relaxation alternating with curvature & grade projection.
        let total_iters = (n * 2).clamp(48, 256);
        let soft_iters = total_iters / 2;
        for it in 0..total_iters {
            if it < soft_iters {
                let pull = 0.20 * (1.0 - it as f32 / soft_iters as f32);
                for i in 0..n {
                    road_elevs[i] += (ground_elevs[i] - road_elevs[i]) * pull;
                }
            }

            // Enforce grade limits first so curvature clamping onto secant preserves grade.
            enforce_grade_bounds(&c2_samples, &mut road_elevs, g_max);

            if n >= 3 {
                let max_viol = enforce_vertical_curvature(&c2_samples, &mut road_elevs, kv_max);
                if it >= soft_iters && max_viol <= 1e-6 {
                    break;
                }
            }
        }
        // Final strict projection pass: guarantee both invariants simultaneously.
        if n >= 3 {
            for _ in 0..256 {
                enforce_grade_bounds(&c2_samples, &mut road_elevs, g_max);
                let max_viol = enforce_vertical_curvature(&c2_samples, &mut road_elevs, kv_max);
                if max_viol <= 1e-6 {
                    break;
                }
            }
        }
        enforce_grade_bounds(&c2_samples, &mut road_elevs, g_max);
    }

    const BANK_GAIN_M: f32 = 3.0;
    let max_bank_rad = 8.0_f32.to_radians();
    let bridge_thresh = bridge_fill_threshold.max(0.5);
    let tunnel_thresh = tunnel_cut_threshold.max(0.5);

    let mut stations = Vec::with_capacity(n);
    for i in 0..n {
        let s = c2_samples[i];
        let grade = if n < 2 {
            0.0
        } else if i == 0 {
            let ds = (s_arc_diff(&c2_samples, 0, 1)).max(1e-4);
            (road_elevs[1] - road_elevs[0]) / ds
        } else if i + 1 == n {
            let ds = (s_arc_diff(&c2_samples, n - 2, n - 1)).max(1e-4);
            (road_elevs[n - 1] - road_elevs[n - 2]) / ds
        } else {
            let ds = (s_arc_diff(&c2_samples, i - 1, i + 1)).max(1e-4);
            (road_elevs[i + 1] - road_elevs[i - 1]) / ds
        };
        let banking = (BANK_GAIN_M * s.curvature).clamp(-max_bank_rad, max_bank_rad);
        let fill_depth = road_elevs[i] - ground_elevs[i];
        let cut_depth = ground_elevs[i] - road_elevs[i];
        let structure = if fill_depth > bridge_thresh {
            RoadStructureTag::BridgeSpan
        } else if cut_depth > tunnel_thresh {
            RoadStructureTag::TunnelPortal
        } else {
            RoadStructureTag::Normal
        };
        stations.push(RoadStation {
            position: s.position,
            tangent: s.tangent,
            arc_length: s.arc_length,
            elevation: road_elevs[i],
            ground_elevation: ground_elevs[i],
            grade,
            curvature: s.curvature,
            superelevation_rad: banking,
            structure,
        });
    }

    let total_length = stations.last().map_or(0.0, |s| s.arc_length);
    GradedRoadPolyline {
        stations,
        profile: spline.profile,
        total_length,
        max_grade: g_max,
        max_v_curvature: kv_max,
    }
}

/// Non-destructively grade an upstream [`HeightField`] with one or more [`GradedRoadPolyline`]s,
/// producing the graded heightfield and `RGBA16F`-compatible [`RoadsideField`].
#[must_use]
pub fn grade_terrain_with_roads(
    upstream: &HeightField,
    roads: &[GradedRoadPolyline],
    rock_hardness: Option<&HeightField>,
) -> (HeightField, RoadsideField) {
    grade_terrain_with_roads_and_structures(upstream, roads, rock_hardness, false)
}

/// Grade an upstream [`HeightField`] with roads, optionally leaving `BridgeSpan` valleys
/// and `TunnelPortal` roofs ungraded so bridges span rivers and tunnels bore underground.
#[must_use]
pub fn grade_terrain_with_roads_and_structures(
    upstream: &HeightField,
    roads: &[GradedRoadPolyline],
    rock_hardness: Option<&HeightField>,
    preserve_bridge_and_tunnel_terrain: bool,
) -> (HeightField, RoadsideField) {
    grade_terrain(
        upstream,
        roads,
        rock_hardness,
        preserve_bridge_and_tunnel_terrain,
        None,
    )
}

/// Grade a placed spline using the same material and cross-section presets as Oxide.
/// The returned polyline supplies metre-space coordinates to the material and
/// scatter passes via `closest_sample`; the height field is the collision surface.
#[must_use]
pub fn cook_road_corridor(
    upstream: &HeightField,
    spline: &RoadSpline,
    style: corridor::RoadCorridorStyle,
    limits: RoadRouteConfig,
) -> (GradedRoadPolyline, HeightField, RoadsideField) {
    let mut road = refit_road_elevation_with_thresholds(
        spline,
        upstream,
        limits.max_slope,
        0.018,
        limits.bridge_fill_threshold,
        limits.tunnel_cut_threshold,
    );
    road.profile.shoulder_width = style.shoulder_m;
    road.profile.ditch_width = 2.3;
    let (height, roadside) = grade_terrain(
        upstream,
        std::slice::from_ref(&road),
        None,
        true,
        Some(style),
    );
    (road, height, roadside)
}

fn grade_terrain(
    upstream: &HeightField,
    roads: &[GradedRoadPolyline],
    rock_hardness: Option<&HeightField>,
    preserve_bridge_and_tunnel_terrain: bool,
    style: Option<corridor::RoadCorridorStyle>,
) -> (HeightField, RoadsideField) {
    let w = upstream.width as usize;
    let h = upstream.height as usize;
    let mut out_height = upstream.clone();
    let mut out_roadside =
        RoadsideField::new(upstream.width, upstream.height).unwrap_or(RoadsideField {
            width: upstream.width,
            height: upstream.height,
            cells: vec![RoadsideCell::default(); w * h],
        });

    if roads.is_empty() || w == 0 || h == 0 {
        return (out_height, out_roadside);
    }

    let fray_cfg = NoiseConfig {
        seed: 0x524F_4144_4652_4159,
        basis: NoiseBasis::Gradient,
        mode: NoiseMode::DomainWarp,
        frequency: 0.08,
        octaves: 3,
        lacunarity: 2.0,
        gain: 0.5,
        amplitude: 1.0,
        warp_strength: 6.5,
        warp_frequency: 0.035,
        offset: Vec2::ZERO,
    };
    const ECOTONE_WIDTH_M: f32 = 15.0;

    let mut row_results: Vec<(f32, RoadsideCell)> = vec![(0.0, RoadsideCell::default()); w * h];
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, h);

    let process_rows = |row_start: usize, dst: &mut [(f32, RoadsideCell)]| {
        for (local_z, row) in dst.chunks_exact_mut(w).enumerate() {
            let gz = row_start + local_z;
            let wz = upstream.bounds_min.y + gz as f32 * upstream.cell_size;
            for (gx, slot) in row.iter_mut().enumerate() {
                let wx = upstream.bounds_min.x + gx as f32 * upstream.cell_size;
                let p = Vec2::new(wx, wz);
                let h0 = upstream.data[gz * w + gx];

                // Find closest road by normalized corridor distance.
                let mut best: Option<(usize, ClosestRoadSample, f32)> = None;
                for (r_idx, road) in roads.iter().enumerate() {
                    if let Some(sample) = road.closest_sample(p) {
                        let norm = sample.signed_dist.abs() / road.profile.ditch_outer();
                        if best.as_ref().is_none_or(|b| norm < b.2) {
                            best = Some((r_idx, sample, norm));
                        }
                    }
                }

                let Some((r_idx, sample, _)) = best else {
                    *slot = (h0, RoadsideCell::default());
                    continue;
                };

                let profile = roads[r_idx].profile;
                let signed_d = sample.signed_dist;
                let abs_d = signed_d.abs();
                let road_y = sample.road_elevation;
                let bank_tan = libm::tanf(sample.superelevation_rad);

                let w_r = profile.roadway_edge();
                let w_s = profile.shoulder_outer();
                let w_d = profile.ditch_outer();
                let crown_h = profile.crown_height.max(0.0);
                let ditch_depth = profile.ditch_depth();

                if let Some(style) = style {
                    if sample.structure != RoadStructureTag::Normal {
                        *slot = (h0, RoadsideCell::default());
                        continue;
                    }
                    let section = style.cross_section(sample.arc_length, signed_d, w_r);
                    let crown_u = (abs_d / w_r).min(1.0);
                    let roadbed = road_y + crown_h * (1.0 - crown_u * crown_u)
                        - signed_d.clamp(-w_r, w_r) * bank_tan
                        - 0.05 * (abs_d - w_r).max(0.0).min(profile.shoulder_width);
                    let final_h = h0 + (roadbed + section.relief_m - h0) * section.cut_fill_weight;
                    let zone_blend = if abs_d <= w_r {
                        0.10 * crown_u
                    } else if abs_d <= w_s {
                        0.23
                    } else if section.drainage > 0.06 {
                        0.42 + 0.14 * section.drainage
                    } else {
                        0.65 + 0.35 * (1.0 - section.cut_fill_weight)
                    };
                    *slot = (
                        final_h,
                        RoadsideCell {
                            signed_dist: signed_d,
                            cut_fill_delta: h0 - final_h,
                            moisture: (0.16 + 0.6 * section.drainage) * section.cut_fill_weight,
                            zone_blend,
                        },
                    );
                    continue;
                }

                let bank_at_r = -signed_d.signum() * w_r * bank_tan;
                let shoulder_drop_max = -0.05 * (w_s - w_r);
                let y_shoulder_outer = road_y + bank_at_r + shoulder_drop_max;
                let dh_at_shoulder = h0 - y_shoulder_outer;

                // Ditch carved on cut/flat sides (`dh >= -0.15`), smoothly omitted on steep fill (`dh <= -0.80`).
                let ditch_enable = if ditch_depth <= 1e-4 {
                    0.0
                } else {
                    let fill_t = ((-dh_at_shoulder - 0.15) / 0.65).clamp(0.0, 1.0);
                    1.0 - smoothstep_cubic(fill_t)
                };

                // Rock hardness modulates cut (45..68 deg) vs fill (28..35 deg) repose angles.
                let (cut_deg, fill_deg) = if let Some(rh) = rock_hardness {
                    let hard = rh.sample_bilinear(p).clamp(0.0, 1.0);
                    (
                        (45.0 + 23.0 * hard).clamp(45.0, 68.0),
                        (28.0 + 7.0 * hard).clamp(28.0, 35.0),
                    )
                } else {
                    (
                        profile.cut_angle_deg.clamp(45.0, 68.0),
                        profile.fill_angle_deg.clamp(28.0, 35.0),
                    )
                };
                let cut_tan = libm::tanf(cut_deg.to_radians()).max(0.1);
                let fill_tan = libm::tanf(fill_deg.to_radians()).max(0.1);

                // Hinge elevation at `|d| = w_d` (continuous between ditch and fill-without-ditch).
                let fill_shoulder_cont = -0.04 * (w_d - w_s) * (1.0 - ditch_enable);
                let y_ditch_outer = y_shoulder_outer + fill_shoulder_cont;
                let dh_edge = h0 - y_ditch_outer;
                let slope_w = if dh_edge >= 0.0 {
                    (dh_edge / cut_tan).max(2.0)
                } else {
                    ((-dh_edge) / fill_tan).max(2.0)
                };

                let skip_terrain_edit = preserve_bridge_and_tunnel_terrain
                    && sample.structure != RoadStructureTag::Normal;

                let (graded_h, zone_blend, moisture) = if abs_d <= w_r {
                    let u = abs_d / w_r;
                    let crown = crown_h * (1.0 - u * u);
                    let banking = -signed_d * bank_tan;
                    let zb = 0.10 * u;
                    let moist = 0.04 + 0.08 * u * u;
                    (road_y + crown + banking, zb, moist)
                } else if abs_d <= w_s {
                    let span = (w_s - w_r).max(1e-4);
                    let t = ((abs_d - w_r) / span).clamp(0.0, 1.0);
                    let drop = -0.05 * (abs_d - w_r);
                    let zb = 0.18 + 0.14 * t;
                    let moist = 0.14 + 0.10 * t;
                    (road_y + bank_at_r + drop, zb, moist)
                } else if abs_d <= w_d {
                    let span = (w_d - w_s).max(1e-4);
                    let t = ((abs_d - w_s) / span).clamp(0.0, 1.0);
                    let sin_t = libm::sinf(t * std::f32::consts::PI);
                    let ditch_trough = -ditch_depth * sin_t * ditch_enable;
                    let fill_cont = -0.04 * (abs_d - w_s) * (1.0 - ditch_enable);
                    let gh = y_shoulder_outer + ditch_trough + fill_cont;
                    // On steep fill where ditch is omitted, classify smoothly toward CutOrFillSlope.
                    let zb = if ditch_enable >= 0.25 {
                        0.42 + 0.14 * sin_t
                    } else {
                        0.62 + 0.04 * t
                    };
                    let moist = (0.35 + 0.55 * sin_t) * ditch_enable + 0.12 * (1.0 - ditch_enable);
                    (gh, zb, moist)
                } else {
                    let d_edge = (abs_d - w_d).max(0.0);
                    if d_edge < slope_w {
                        let raw_u = (d_edge / slope_w).clamp(0.0, 1.0);
                        let fray = domain_warp_2d(p, &fray_cfg) * profile.noise_fray;
                        let warped_d = (d_edge + fray * raw_u).max(0.0);
                        let u = (warped_d / slope_w).clamp(0.0, 1.0);
                        let blend = quintic_smoothstep(u);
                        let gh = y_ditch_outer + (h0 - y_ditch_outer) * blend;
                        let zb = 0.62 + 0.22 * blend;
                        let moist = (1.0 - blend) * 0.22 * ditch_enable.max(0.3);
                        (gh, zb, moist)
                    } else if d_edge < slope_w + ECOTONE_WIDTH_M {
                        let eco_t = ((d_edge - slope_w) / ECOTONE_WIDTH_M).clamp(0.0, 1.0);
                        let zb = 0.85 + 0.13 * eco_t;
                        (h0, zb, 0.05 * (1.0 - eco_t))
                    } else {
                        (h0, 1.0, 0.0)
                    }
                };

                let final_h = if skip_terrain_edit { h0 } else { graded_h };
                let cell = RoadsideCell {
                    signed_dist: signed_d,
                    cut_fill_delta: h0 - final_h,
                    moisture,
                    zone_blend,
                };
                *slot = (final_h, cell);
            }
        }
    };

    if workers <= 1 || w * h < 256 {
        process_rows(0, &mut row_results);
    } else {
        let rows_per_worker = h.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut rem = row_results.as_mut_slice();
            let mut row_cursor = 0_usize;
            while !rem.is_empty() {
                let take = rows_per_worker.min(h - row_cursor);
                let (chunk, rest) = rem.split_at_mut(take * w);
                let start = row_cursor;
                scope.spawn(move || process_rows(start, chunk));
                rem = rest;
                row_cursor += take;
            }
        });
    }

    for (i, (gh, rc)) in row_results.into_iter().enumerate() {
        out_height.data[i] = gh;
        out_roadside.cells[i] = rc;
    }

    (out_height, out_roadside)
}

/// GPU uniform block matching [`ROADSIDE_GRADE_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuRoadGradeUniforms {
    /// `[width, height, segment_count, folded_seed]`
    pub dims: [u32; 4],
    /// `[bounds_min.x, bounds_min.y, cell_size, ecotone_width_m]`
    pub world_bounds: [f32; 4],
    /// `[roadway_half_width, shoulder_width, ditch_width, crown_height]`
    pub profile0: [f32; 4],
    /// `[cut_angle_tan, fill_angle_tan, ditch_depth, noise_fray]`
    pub profile1: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuRoadGradeUniforms>() == 64);

/// GPU road segment matching [`ROADSIDE_GRADE_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuRoadSegment {
    /// `[x0, z0, y0, bank_tan0]`
    pub p0_elev_bank: [f32; 4],
    /// `[x1, z1, y1, bank_tan1]`
    pub p1_elev_bank: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuRoadSegment>() == 32);

/// Build GPU segment buffers from a [`GradedRoadPolyline`] for [`ROADSIDE_GRADE_WGSL`].
#[must_use]
pub fn road_to_gpu_segments(road: &GradedRoadPolyline) -> Vec<GpuRoadSegment> {
    road.stations
        .windows(2)
        .map(|w| GpuRoadSegment {
            p0_elev_bank: [
                w[0].position.x,
                w[0].position.y,
                w[0].elevation,
                libm::tanf(w[0].superelevation_rad),
            ],
            p1_elev_bank: [
                w[1].position.x,
                w[1].position.y,
                w[1].elevation,
                libm::tanf(w[1].superelevation_rad),
            ],
        })
        .collect()
}

/// WGSL compute shader (`cs_roadside_grade`) evaluating signed distance, asymmetric
/// cut/fill grading, ditch omission on steep fill, domain-warped fBm edge fraying,
/// and packed `RGBA` [`RoadsideField`] output.
pub const ROADSIDE_GRADE_WGSL: &str = r#"// MPL-2.0 Foreplay Terrain Roadside Cut/Fill & Zone Compute Shader
struct RoadGradeUniforms {
    dims: vec4<u32>,
    world_bounds: vec4<f32>,
    profile0: vec4<f32>,
    profile1: vec4<f32>,
};

struct RoadSegment {
    p0_elev_bank: vec4<f32>,
    p1_elev_bank: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_road: RoadGradeUniforms;
@group(0) @binding(1) var<storage, read> src_heights: array<f32>;
@group(0) @binding(2) var<storage, read> src_rock_hardness: array<f32>;
@group(0) @binding(3) var<storage, read> segments: array<RoadSegment>;
@group(0) @binding(4) var<storage, read_write> out_heights: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_roadside: array<vec4<f32>>;

fn hash2_u32(ix: i32, iy: i32, seed: u32) -> u32 {
    var h: u32 = seed ^ (bitcast<u32>(ix) * 374761393u) ^ (bitcast<u32>(iy) * 668265263u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

fn quintic(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn cubic_smooth(t: f32) -> f32 {
    let c = clamp(t, 0.0, 1.0);
    return c * c * (3.0 - 2.0 * c);
}

fn grad2(h: u32) -> vec2<f32> {
    switch (h & 7u) {
        case 0u: { return vec2<f32>(1.0, 0.0); }
        case 1u: { return vec2<f32>(-1.0, 0.0); }
        case 2u: { return vec2<f32>(0.0, 1.0); }
        case 3u: { return vec2<f32>(0.0, -1.0); }
        case 4u: { return vec2<f32>(0.70710677, 0.70710677); }
        case 5u: { return vec2<f32>(-0.70710677, 0.70710677); }
        case 6u: { return vec2<f32>(0.70710677, -0.70710677); }
        default: { return vec2<f32>(-0.70710677, -0.70710677); }
    }
}

fn gradient_2d(x: f32, y: f32, seed: u32) -> f32 {
    let fx = floor(x);
    let fy = floor(y);
    let ix = i32(fx);
    let iy = i32(fy);
    let tx = x - fx;
    let ty = y - fy;
    let ux = quintic(tx);
    let uy = quintic(ty);

    let g00 = grad2(hash2_u32(ix, iy, seed));
    let g10 = grad2(hash2_u32(ix + 1, iy, seed));
    let g01 = grad2(hash2_u32(ix, iy + 1, seed));
    let g11 = grad2(hash2_u32(ix + 1, iy + 1, seed));

    let n00 = g00.x * tx + g00.y * ty;
    let n10 = g10.x * (tx - 1.0) + g10.y * ty;
    let n01 = g01.x * tx + g01.y * (ty - 1.0);
    let n11 = g11.x * (tx - 1.0) + g11.y * (ty - 1.0);

    let a = n00 + (n10 - n00) * ux;
    let b = n01 + (n11 - n01) * ux;
    return clamp((a + (b - a) * uy) * 1.4142135, -1.0, 1.0);
}

fn eval_fray_fbm(pos: vec2<f32>, seed: u32) -> f32 {
    let wx = gradient_2d(pos.x * 0.035 + 5.2, pos.y * 0.035 + 1.3, seed ^ 1367130517u);
    let wy = gradient_2d(pos.x * 0.035 - 3.7, pos.y * 0.035 + 9.1, seed ^ 1367130517u);
    let warped = pos + vec2<f32>(wx, wy) * 6.5;
    var freq = 0.08;
    var amp = 1.0;
    var sum = 0.0;
    var norm = 0.0;
    for (var oct: u32 = 0u; oct < 3u; oct = oct + 1u) {
        let oct_seed = seed + oct * 1013904223u;
        sum = sum + amp * gradient_2d(warped.x * freq, warped.y * freq, oct_seed);
        norm = norm + amp;
        freq = freq * 2.0;
        amp = amp * 0.5;
    }
    return sum / max(norm, 1e-6);
}

@compute @workgroup_size(8, 8, 1)
fn cs_roadside_grade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_road.dims.x;
    let h = u_road.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let h0 = src_heights[idx];
    let seg_count = u_road.dims.z;
    if (seg_count == 0u) {
        out_heights[idx] = h0;
        out_roadside[idx] = vec4<f32>(1000.0, 0.0, 0.0, 1.0);
        return;
    }

    let cell_size = max(u_road.world_bounds.z, 1e-4);
    let ecotone_w = max(u_road.world_bounds.w, 1.0);
    let p = u_road.world_bounds.xy + vec2<f32>(f32(gid.x), f32(gid.y)) * cell_size;

    var best_d_sq = 1e20;
    var best_signed = 1000.0;
    var best_y = h0;
    var best_bank_tan = 0.0;

    for (var i: u32 = 0u; i < seg_count; i = i + 1u) {
        let seg = segments[i];
        let a = seg.p0_elev_bank.xy;
        let b = seg.p1_elev_bank.xy;
        let ab = b - a;
        let len_sq = dot(ab, ab);
        var t = 0.0;
        if (len_sq > 1e-8) {
            t = clamp(dot(p - a, ab) / len_sq, 0.0, 1.0);
        }
        let proj = a + ab * t;
        let diff = p - proj;
        let d_sq = dot(diff, diff);
        if (d_sq < best_d_sq) {
            best_d_sq = d_sq;
            let cross_z = ab.x * diff.y - ab.y * diff.x;
            let sign_d = select(1.0, -1.0, cross_z < 0.0);
            best_signed = sign_d * sqrt(d_sq);
            best_y = mix(seg.p0_elev_bank.z, seg.p1_elev_bank.z, t);
            best_bank_tan = mix(seg.p0_elev_bank.w, seg.p1_elev_bank.w, t);
        }
    }

    let abs_d = abs(best_signed);
    let w_r = max(u_road.profile0.x, 0.5);
    let w_s = w_r + max(u_road.profile0.y, 0.0);
    let w_d = w_s + max(u_road.profile0.z, 0.0);
    let crown_h = max(u_road.profile0.w, 0.0);

    let raw_hard = src_rock_hardness[idx];
    let hard = clamp(raw_hard, 0.0, 1.0);
    let cut_deg = clamp(45.0 + 23.0 * hard, 45.0, 68.0);
    let fill_deg = clamp(28.0 + 7.0 * hard, 28.0, 35.0);
    let cut_tan = max(select(tan(radians(cut_deg)), u_road.profile1.x, raw_hard < -0.5), 0.1);
    let fill_tan = max(select(tan(radians(fill_deg)), u_road.profile1.y, raw_hard < -0.5), 0.1);
    let ditch_depth = max(u_road.profile1.z, 0.0);
    let noise_fray = u_road.profile1.w;

    let sign_d = select(1.0, -1.0, best_signed < 0.0);
    let bank_at_r = -sign_d * w_r * best_bank_tan;
    let y_shoulder_outer = best_y + bank_at_r - 0.05 * (w_s - w_r);
    let dh_shoulder = h0 - y_shoulder_outer;
    let fill_t = clamp((-dh_shoulder - 0.15) / 0.65, 0.0, 1.0);
    let ditch_enable = select(0.0, 1.0 - cubic_smooth(fill_t), ditch_depth > 1e-4);

    let y_ditch_outer = y_shoulder_outer - 0.04 * (w_d - w_s) * (1.0 - ditch_enable);
    let dh_edge = h0 - y_ditch_outer;
    let slope_w = select(max((-dh_edge) / fill_tan, 2.0), max(dh_edge / cut_tan, 2.0), dh_edge >= 0.0);

    var graded_h = h0;
    var zone_blend = 1.0;
    var moisture = 0.0;

    if (abs_d <= w_r) {
        let u = abs_d / w_r;
        graded_h = best_y + crown_h * (1.0 - u * u) - best_signed * best_bank_tan;
        zone_blend = 0.10 * u;
        moisture = 0.04 + 0.08 * u * u;
    } else if (abs_d <= w_s) {
        let t = clamp((abs_d - w_r) / max(w_s - w_r, 1e-4), 0.0, 1.0);
        graded_h = best_y + bank_at_r - 0.05 * (abs_d - w_r);
        zone_blend = 0.18 + 0.14 * t;
        moisture = 0.14 + 0.10 * t;
    } else if (abs_d <= w_d) {
        let t = clamp((abs_d - w_s) / max(w_d - w_s, 1e-4), 0.0, 1.0);
        let sin_t = sin(t * 3.14159265);
        graded_h = y_shoulder_outer - ditch_depth * sin_t * ditch_enable - 0.04 * (abs_d - w_s) * (1.0 - ditch_enable);
        zone_blend = select(0.62 + 0.04 * t, 0.42 + 0.14 * sin_t, ditch_enable >= 0.25);
        moisture = (0.35 + 0.55 * sin_t) * ditch_enable + 0.12 * (1.0 - ditch_enable);
    } else {
        let d_edge = max(abs_d - w_d, 0.0);
        if (d_edge < slope_w) {
            let raw_u = clamp(d_edge / slope_w, 0.0, 1.0);
            let fray = eval_fray_fbm(p, u_road.dims.w) * noise_fray;
            let warped_d = max(d_edge + fray * raw_u, 0.0);
            let u = clamp(warped_d / slope_w, 0.0, 1.0);
            let blend = quintic(u);
            graded_h = y_ditch_outer + (h0 - y_ditch_outer) * blend;
            zone_blend = 0.62 + 0.22 * blend;
            moisture = (1.0 - blend) * 0.22 * max(ditch_enable, 0.3);
        } else if (d_edge < slope_w + ecotone_w) {
            let eco_t = clamp((d_edge - slope_w) / ecotone_w, 0.0, 1.0);
            zone_blend = 0.85 + 0.13 * eco_t;
            moisture = 0.05 * (1.0 - eco_t);
        }
    }

    out_heights[idx] = graded_h;
    out_roadside[idx] = vec4<f32>(best_signed, h0 - graded_h, moisture, zone_blend);
}
"#;

// ---------------------------------------------------------------------------
// Internal Math & A* Helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct AStarNode {
    f_cost: f32,
    g_cost: f32,
    state: u32,
}

impl PartialEq for AStarNode {
    fn eq(&self, other: &Self) -> bool {
        self.f_cost.to_bits() == other.f_cost.to_bits() && self.state == other.state
    }
}

impl Eq for AStarNode {}

impl PartialOrd for AStarNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for AStarNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_cost
            .total_cmp(&self.f_cost)
            .then_with(|| other.state.cmp(&self.state))
    }
}

#[derive(Clone, Copy, Debug)]
struct DirOffset {
    dx: i32,
    dz: i32,
    bin: usize,
    unit: Vec2,
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn angle_to_bin(dx: f32, dz: f32) -> usize {
    let mut a = libm::atan2f(dz, dx);
    if a < 0.0 {
        a += std::f32::consts::TAU;
    }
    let idx = ((a / std::f32::consts::TAU) * 16.0).round() as usize;
    idx % 16
}

fn bin_center_angle(bin: usize) -> f32 {
    (bin as f32 / 16.0) * std::f32::consts::TAU
}

fn build_anisotropic_directions() -> Vec<DirOffset> {
    let mut out = Vec::new();
    for dz in -6_i32..=6 {
        for dx in -6_i32..=6 {
            if dx == 0 && dz == 0 {
                continue;
            }
            let ax = dx.unsigned_abs();
            let az = dz.unsigned_abs();
            // Keep dense coprime neighborhood up to radius 5 plus shallow 6:1 contour moves.
            let allowed = (ax <= 5 && az <= 5 && gcd_u32(ax, az) == 1)
                || ((ax == 6 && az == 1) || (ax == 1 && az == 6));
            if !allowed {
                continue;
            }
            let v = Vec2::new(dx as f32, dz as f32);
            let unit = v.normalize();
            out.push(DirOffset {
                dx,
                dz,
                bin: angle_to_bin(unit.x, unit.y),
                unit,
            });
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn edge_traversal_cost(
    ax: usize,
    az: usize,
    bx: usize,
    bz: usize,
    pw: usize,
    dx_m: f32,
    dz_m: f32,
    g_elev: &[f32],
    g_water: &[f32],
    g_forest: &[f32],
    g_rock: &[f32],
    ideal_s: f32,
    max_s: f32,
    denom_s: f32,
    w_s: f32,
    w_w: f32,
    w_f: f32,
    w_r: f32,
) -> f32 {
    let wx = (bx as f32 - ax as f32) * dx_m;
    let wz = (bz as f32 - az as f32) * dz_m;
    let dist = libm::hypotf(wx, wz).max(1e-4);

    let ia = az * pw + ax;
    let ib = bz * pw + bx;
    let dh = g_elev[ib] - g_elev[ia];
    let slope_end = (dh / dist).abs();

    // Sample midpoint for multi-cell jumps to catch local ridges/creeks along the edge.
    let mx = (ax + bx) / 2;
    let mz = (az + bz) / 2;
    let im = mz * pw + mx;
    let slope_half1 = ((g_elev[im] - g_elev[ia]) / (0.5 * dist)).abs();
    let slope_half2 = ((g_elev[ib] - g_elev[im]) / (0.5 * dist)).abs();
    let abs_slope = slope_end.max(0.5 * (slope_half1 + slope_half2));

    let ideal_excess = ((abs_slope - ideal_s) / denom_s).max(0.0);
    let mut slope_pen = w_s * ideal_excess * ideal_excess;
    if abs_slope > max_s {
        let over = (abs_slope - max_s) / max_s.max(0.01);
        slope_pen += w_s * (18.0 * over + 160.0 * over * over);
    }

    let water = g_water[ib].max(g_water[im]);
    let forest = 0.5 * (g_forest[ib] + g_forest[im]);
    let rock = 0.5 * (g_rock[ib] + g_rock[im]);
    let mult = 1.0 + slope_pen + w_w * water + w_f * forest + w_r * rock;
    dist * mult
}

fn simplify_collinear_waypoints(
    height: &HeightField,
    pts: &[Vec2],
    tol_m: f32,
    elev_tol_m: f32,
) -> Vec<Vec2> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len());
    out.push(pts[0]);
    for i in 1..pts.len() - 1 {
        let a = *out.last().unwrap();
        let b = pts[i];
        let c = pts[i + 1];
        let ac = c - a;
        let ac_len = ac.length();
        let (perp, t_ab) = if ac_len > 1e-5 {
            let ab = b - a;
            let perp = (ab.x * ac.y - ab.y * ac.x).abs() / ac_len;
            let t = (ab.dot(ac) / (ac_len * ac_len)).clamp(0.0, 1.0);
            (perp, t)
        } else {
            (0.0, 0.5)
        };
        let ha = height.sample_bilinear(a);
        let hb = height.sample_bilinear(b);
        let hc = height.sample_bilinear(c);
        let elev_dev = (hb - (ha + (hc - ha) * t_ab)).abs();
        if perp > tol_m || elev_dev > elev_tol_m || (b - a).length() > 16.0 {
            out.push(b);
        }
    }
    out.push(*pts.last().unwrap());
    out
}

fn deduplicate_points(pts: &[Vec2], min_dist: f32) -> Vec<Vec2> {
    let mut out: Vec<Vec2> = Vec::with_capacity(pts.len());
    for &p in pts {
        if !p.x.is_finite() || !p.y.is_finite() {
            continue;
        }
        if let Some(&prev) = out.last()
            && (p - prev).length() <= min_dist
        {
            continue;
        }
        out.push(p);
    }
    out
}

struct NaturalC2Spline2D {
    pts: Vec<Vec2>,
    knots: Vec<f32>,
    h: Vec<f32>,
    m: Vec<Vec2>,
}

impl NaturalC2Spline2D {
    fn fit(pts: &[Vec2]) -> Self {
        let n = pts.len();
        let mut knots = Vec::with_capacity(n);
        let mut h = Vec::with_capacity(n.saturating_sub(1));
        knots.push(0.0);
        for i in 0..n.saturating_sub(1) {
            let d = (pts[i + 1] - pts[i]).length().max(1e-3);
            h.push(d);
            knots.push(knots[i] + d);
        }

        let mut m = vec![Vec2::ZERO; n];
        if n >= 3 {
            let interior = n - 2;
            let mut diag = vec![0.0_f32; interior];
            let mut rhs = vec![Vec2::ZERO; interior];
            for k in 0..interior {
                let i = k + 1;
                diag[k] = 2.0 * (h[i - 1] + h[i]);
                let s_right = (pts[i + 1] - pts[i]) / h[i];
                let s_left = (pts[i] - pts[i - 1]) / h[i - 1];
                rhs[k] = 6.0 * (s_right - s_left);
            }
            // Thomas tridiagonal elimination (strictly diagonally dominant -> zero pivot risk).
            for k in 1..interior {
                let w = h[k] / diag[k - 1];
                diag[k] -= w * h[k];
                rhs[k] = rhs[k] - rhs[k - 1] * w;
            }
            m[n - 2] = rhs[interior - 1] / diag[interior - 1];
            for k in (0..interior - 1).rev() {
                m[k + 1] = (rhs[k] - m[k + 2] * h[k + 1]) / diag[k];
            }
        }

        Self {
            pts: pts.to_vec(),
            knots,
            h,
            m,
        }
    }

    fn eval_segment(&self, i: usize, tau: f32) -> (Vec2, Vec2, Vec2) {
        let delta = self.h[i];
        let t = tau.clamp(0.0, delta);
        let dt = delta - t;
        let p0 = self.pts[i];
        let p1 = self.pts[i + 1];
        let m0 = self.m[i];
        let m1 = self.m[i + 1];

        let inv_6d = 1.0 / (6.0 * delta);
        let inv_2d = 1.0 / (2.0 * delta);
        let inv_d = 1.0 / delta;

        let pos = (m0 * (dt * dt * dt) + m1 * (t * t * t)) * inv_6d
            + (p0 * inv_d - m0 * (delta / 6.0)) * dt
            + (p1 * inv_d - m1 * (delta / 6.0)) * t;
        let vel = (m1 * (t * t) - m0 * (dt * dt)) * inv_2d + (p1 - p0) * inv_d
            - (m1 - m0) * (delta / 6.0);
        let acc = (m0 * dt + m1 * t) * inv_d;
        (pos, vel, acc)
    }
}

#[inline]
fn s_arc_diff(samples: &[C2SplineSample], a: usize, b: usize) -> f32 {
    (samples[b].arc_length - samples[a].arc_length).max(1e-4)
}

fn enforce_grade_bounds(samples: &[C2SplineSample], elevs: &mut [f32], max_grade: f32) {
    let n = samples.len();
    for i in 1..n {
        let ds = s_arc_diff(samples, i - 1, i);
        let max_d = max_grade * ds;
        elevs[i] = elevs[i].clamp(elevs[i - 1] - max_d, elevs[i - 1] + max_d);
    }
    for i in (0..n - 1).rev() {
        let ds = s_arc_diff(samples, i, i + 1);
        let max_d = max_grade * ds;
        elevs[i] = elevs[i].clamp(elevs[i + 1] - max_d, elevs[i + 1] + max_d);
    }
}

fn enforce_vertical_curvature(
    samples: &[C2SplineSample],
    elevs: &mut [f32],
    max_v_curv: f32,
) -> f32 {
    let n = samples.len();
    let mut max_viol = 0.0_f32;
    for i in 1..n - 1 {
        let ds_l = s_arc_diff(samples, i - 1, i);
        let ds_r = s_arc_diff(samples, i, i + 1);
        let chord = (ds_r * elevs[i - 1] + ds_l * elevs[i + 1]) / (ds_l + ds_r);
        let half_band = 0.5 * max_v_curv * ds_l * ds_r;
        let clamped = elevs[i].clamp(chord - half_band, chord + half_band);
        let curv_viol = ((elevs[i] - clamped).abs() * 2.0 / (ds_l * ds_r)).max(0.0);
        if curv_viol > max_viol {
            max_viol = curv_viol;
        }
        elevs[i] = clamped;
    }
    max_viol
}

#[inline]
fn smoothstep_cubic(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

#[inline]
fn quintic_smoothstep(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * c * (c * (c * 6.0 - 15.0) + 10.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anisotropic_router_generates_switchbacks_on_steep_hill() {
        // 64x64 hill rising sharply in +Z: h(x, z) = 0.40 * z (40% grade >> 12% max_slope).
        let w = 64_u32;
        let h = 64_u32;
        let cell = 4.0_f32;
        let mut hf = HeightField::new(w, h, Vec2::ZERO, cell).unwrap();
        for gz in 0..h {
            for gx in 0..w {
                let p = hf.cell_world_pos(gx, gz);
                hf.set(gx, gz, 0.40 * p.y);
            }
        }

        let start = Vec2::new(128.0, 20.0);
        let goal = Vec2::new(128.0, 228.0);
        let direct_dist = (goal - start).length();
        let cfg = RoadRouteConfig::default();
        let path = route_road_anisotropic(&hf, None, None, start, goal, &cfg);
        assert!(path.len() >= 4, "expected multi-segment switchback path");
        assert!((path[0] - start).length() < 1e-3);
        assert!((path[path.len() - 1] - goal).length() < 1e-3);

        let mut arc_len = 0.0_f32;
        let mut max_lateral_excursion = 0.0_f32;
        for win in path.windows(2) {
            arc_len += (win[1] - win[0]).length();
        }
        for &p in &path {
            max_lateral_excursion = max_lateral_excursion.max((p.x - 128.0).abs());
        }

        // To climb 0.40 * 208 = 83.2m at <= 12%, path length must greatly exceed straight distance.
        assert!(
            arc_len > direct_dist * 2.2,
            "expected switchback elongation > 2.2x ({arc_len} vs {direct_dist})"
        );
        assert!(
            max_lateral_excursion > 24.0,
            "expected lateral contour sweeps, got max excursion {max_lateral_excursion}"
        );

        // Flat terrain should take the direct path.
        let flat = HeightField::new(w, h, Vec2::ZERO, cell).unwrap();
        let flat_path = route_road_anisotropic(&flat, None, None, start, goal, &cfg);
        let flat_len: f32 = flat_path.windows(2).map(|w| (w[1] - w[0]).length()).sum();
        assert!(
            (flat_len - direct_dist).abs() < 4.0,
            "flat terrain should route straight ({flat_len} vs {direct_dist})"
        );
    }

    #[test]
    fn route_emits_bridge_and_tunnel_structure_tags() {
        let mut hf = HeightField::new(64, 64, Vec2::ZERO, 4.0).unwrap();
        let mut water = MaskField::new_f32("water", 64, 64, 0.0).unwrap();
        for gz in 0..64 {
            for gx in 0..64 {
                let p = hf.cell_world_pos(gx, gz);
                // Deep ravine at Z=90..110 and tall narrow ridge at Z=170..186.
                let elev = if (90.0..=110.0).contains(&p.y) {
                    -14.0
                } else if (170.0..=186.0).contains(&p.y) {
                    26.0
                } else {
                    0.0
                };
                hf.set(gx, gz, elev);
                if (96.0..=104.0).contains(&p.y) {
                    water.set_f32(gx, gz, 1.0);
                }
            }
        }
        let cfg = RoadRouteConfig {
            bridge_fill_threshold: 5.0,
            tunnel_cut_threshold: 10.0,
            ..Default::default()
        };
        let routed = route_road_anisotropic_with_tags(
            &hf,
            Some(&water),
            None,
            None,
            Vec2::new(128.0, 20.0),
            Vec2::new(128.0, 232.0),
            &cfg,
        );
        assert!(
            routed
                .structure_tags
                .contains(&RoadStructureTag::BridgeSpan),
            "expected BridgeSpan over water/ravine, got {:?}",
            routed.structure_tags
        );
        assert!(
            routed
                .structure_tags
                .contains(&RoadStructureTag::TunnelPortal),
            "expected TunnelPortal through tall ridge, got {:?}",
            routed.structure_tags
        );
    }

    #[test]
    fn c2_spline_continuity_superelevation_and_upstream_refit_invariance() {
        let pts = vec![
            Vec2::new(32.0, 128.0),
            Vec2::new(96.0, 80.0),
            Vec2::new(160.0, 176.0),
            Vec2::new(224.0, 128.0),
        ];
        let spline = RoadSpline::new(pts.clone(), RoadWidthProfile::default());
        let samples = spline.sample_c2(2.0);
        assert!(samples.len() > 40);

        // Verify C2 smoothness: curvature changes continuously without sharp spikes across knots.
        for win in samples.windows(2) {
            let dk = (win[1].curvature - win[0].curvature).abs();
            assert!(
                dk < 0.015,
                "curvature jump {dk} exceeded C2 smoothness bound"
            );
        }

        // Verify upstream refit invariance under distant edits & constraint enforcement under spike.
        let mut hf_a = HeightField::new(128, 128, Vec2::ZERO, 2.0).unwrap();
        for gz in 0..128 {
            for gx in 0..128 {
                let p = hf_a.cell_world_pos(gx, gz);
                let spike =
                    24.0 * libm::expf(-((p - Vec2::new(128.0, 128.0)).length_squared()) / 200.0);
                hf_a.set(gx, gz, 0.06 * p.x + spike);
            }
        }
        let mut hf_distant = hf_a.clone();
        // Modify terrain far outside the road (> 40m away from every spline control/sample point).
        for gz in 0..12 {
            for gx in 0..12 {
                hf_distant.set(gx, gz, 99.0);
            }
        }

        let max_g = 0.08_f32;
        let max_kv = 0.01_f32;
        let graded_a = refit_road_elevation(&spline, &hf_a, max_g, max_kv);
        let graded_b = refit_road_elevation(&spline, &hf_distant, max_g, max_kv);
        assert_eq!(
            graded_a, graded_b,
            "distant upstream edit must leave refit bit-exact"
        );

        // Verify grade & vertical curvature constraints hold everywhere.
        for win in graded_a.stations.windows(2) {
            let ds = (win[1].arc_length - win[0].arc_length).max(1e-4);
            let seg_grade = (win[1].elevation - win[0].elevation).abs() / ds;
            assert!(
                seg_grade <= max_g + 1e-3,
                "grade {seg_grade} exceeded limit {max_g}"
            );
        }
        for win in graded_a.stations.windows(3) {
            let ds_l = (win[1].arc_length - win[0].arc_length).max(1e-4);
            let ds_r = (win[2].arc_length - win[1].arc_length).max(1e-4);
            let s_l = (win[1].elevation - win[0].elevation) / ds_l;
            let s_r = (win[2].elevation - win[1].elevation) / ds_r;
            let v_curv = ((s_r - s_l) / (0.5 * (ds_l + ds_r))).abs();
            assert!(
                v_curv <= max_kv + 2e-3,
                "vertical curvature {v_curv} exceeded limit {max_kv}"
            );
        }

        // Verify non-zero superelevation on curved segments.
        let max_bank = graded_a
            .stations
            .iter()
            .map(|s| s.superelevation_rad.abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_bank > 0.005,
            "expected non-zero superelevation on curved S-bend"
        );

        // Local upstream edit directly under road MUST update road elevation.
        let mut hf_local = hf_a;
        for gz in 48..80 {
            for gx in 48..80 {
                let cur = hf_local.get(gx, gz).unwrap();
                hf_local.set(gx, gz, cur + 15.0);
            }
        }
        let graded_local = refit_road_elevation(&spline, &hf_local, max_g, max_kv);
        assert_ne!(graded_a.elevations(), graded_local.elevations());
    }

    #[test]
    fn cut_vs_fill_asymmetry_and_ditch_omission_on_steep_fill() {
        // Road runs along X at Z=64 at elevation 10.0m.
        // North side (Z > 64) is a high hillside (elevation 20.0m -> +10m CUT).
        // South side (Z < 64) is a deep valley (elevation 0.0m -> -10m FILL).
        let w = 128_u32;
        let h = 128_u32;
        let mut hf = HeightField::new(w, h, Vec2::ZERO, 1.0).unwrap();
        for gz in 0..h {
            let elev = if gz >= 64 { 20.0 } else { 0.0 };
            for gx in 0..w {
                hf.set(gx, gz, elev);
            }
        }
        let profile = RoadWidthProfile {
            roadway_half_width: 4.0,
            shoulder_width: 2.0,
            ditch_width: 2.0,
            crown_height: 0.08,
            cut_angle_deg: 60.0,
            fill_angle_deg: 30.0,
            noise_fray: 0.0, // zero fray to verify exact geometric repose widths
        };
        let road = GradedRoadPolyline {
            stations: vec![
                RoadStation {
                    position: Vec2::new(8.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 0.0,
                    elevation: 10.0,
                    ground_elevation: 10.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::Normal,
                },
                RoadStation {
                    position: Vec2::new(120.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 112.0,
                    elevation: 10.0,
                    ground_elevation: 10.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::Normal,
                },
            ],
            profile,
            total_length: 112.0,
            max_grade: 0.12,
            max_v_curvature: 0.01,
        };

        let (graded, rf) = grade_terrain_with_roads(&hf, &[road], None);

        // 1. Parabolic crown: center higher than roadway edge.
        let h_center = graded.get(64, 64).unwrap();
        let h_edge = graded.get(64, 68).unwrap();
        assert!(
            h_center > h_edge,
            "crown center {h_center} should exceed edge {h_edge}"
        );

        // 2. Cut-side ditch (`z = 64 + 7 = 71` in `w_s..w_d` = 6..8): recessed below shoulder outer!
        let h_cut_shoulder = graded.get(64, 70).unwrap();
        let h_cut_ditch = graded.get(64, 71).unwrap();
        assert!(
            h_cut_ditch < h_cut_shoulder - 0.15,
            "cut side should carve ditch trough ({h_cut_ditch} vs {h_cut_shoulder})"
        );

        // 3. Fill-side steep embankment (`z = 64 - 7 = 57` in `w_s..w_d`): ditch MUST be omitted!
        let h_fill_shoulder = graded.get(64, 58).unwrap();
        let h_fill_ditch_band = graded.get(64, 57).unwrap();
        let h_fill_outer = graded.get(64, 56).unwrap();
        assert!(
            h_fill_ditch_band >= h_fill_outer - 0.05 && h_fill_ditch_band <= h_fill_shoulder + 0.01,
            "steep fill should omit U-trough ditch (shoulder={h_fill_shoulder}, mid={h_fill_ditch_band}, outer={h_fill_outer})"
        );

        // 4. Cut vs Fill horizontal footprint asymmetry: fill bank (30 deg) much wider than cut face (60 deg).
        let cut_extent = (72_u32..120)
            .filter(|&z| rf.cells[z as usize * w as usize + 64].cut_fill_delta.abs() > 0.05)
            .count();
        let fill_extent = (16_u32..56)
            .filter(|&z| rf.cells[z as usize * w as usize + 64].cut_fill_delta.abs() > 0.05)
            .count();
        assert!(
            fill_extent > cut_extent + 6,
            "fill embankment width ({fill_extent}m) must exceed cut face width ({cut_extent}m)"
        );

        // 5. Cut side has positive cut_fill_delta; fill side has negative cut_fill_delta.
        assert!(rf.cells[74 * w as usize + 64].cut_fill_delta > 1.0);
        assert!(rf.cells[50 * w as usize + 64].cut_fill_delta < -1.0);

        // 6. Rock hardness steepens cut slope (narrower cut footprint when hardness=1 vs hardness=0).
        let soft_rock =
            HeightField::from_data(w, h, Vec2::ZERO, 1.0, vec![0.0; w as usize * h as usize])
                .unwrap();
        let hard_rock =
            HeightField::from_data(w, h, Vec2::ZERO, 1.0, vec![1.0; w as usize * h as usize])
                .unwrap();
        let road_copy = GradedRoadPolyline {
            stations: vec![
                RoadStation {
                    position: Vec2::new(8.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 0.0,
                    elevation: 10.0,
                    ground_elevation: 10.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::Normal,
                },
                RoadStation {
                    position: Vec2::new(120.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 112.0,
                    elevation: 10.0,
                    ground_elevation: 10.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::Normal,
                },
            ],
            profile,
            total_length: 112.0,
            max_grade: 0.12,
            max_v_curvature: 0.01,
        };
        let (_, rf_soft) =
            grade_terrain_with_roads(&hf, std::slice::from_ref(&road_copy), Some(&soft_rock));
        let (_, rf_hard) = grade_terrain_with_roads(&hf, &[road_copy], Some(&hard_rock));
        let soft_cut_w = (72_u32..120)
            .filter(|&z| rf_soft.cells[z as usize * w as usize + 64].cut_fill_delta > 0.05)
            .count();
        let hard_cut_w = (72_u32..120)
            .filter(|&z| rf_hard.cells[z as usize * w as usize + 64].cut_fill_delta > 0.05)
            .count();
        assert!(
            hard_cut_w < soft_cut_w,
            "hard rock ({hard_cut_w}m) should permit steeper/narrower cut than soft soil ({soft_cut_w}m)"
        );
    }

    #[test]
    fn roadside_grade_wgsl_passes_naga_validation() {
        let module = naga::front::wgsl::parse_str(ROADSIDE_GRADE_WGSL).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        assert_eq!(module.entry_points.len(), 1);
        assert_eq!(module.entry_points[0].name, "cs_roadside_grade");
    }

    #[test]
    fn water_and_rock_obstacles_route_around_barrier_and_fraying_is_deterministic() {
        // Flat terrain with a central water + hard-rock lake blocking direct path (x=80..176, z=108..148).
        let w = 64_u32;
        let h = 64_u32;
        let hf = HeightField::new(w, h, Vec2::ZERO, 4.0).unwrap();
        let mut water = MaskField::new_f32("water", w, h, 0.0).unwrap();
        let mut rock = HeightField::new(w, h, Vec2::ZERO, 4.0).unwrap();
        for gz in 27..=37 {
            for gx in 20..=44 {
                water.set_f32(gx, gz, 1.0);
                rock.set(gx, gz, 1.0);
            }
        }
        let cfg = RoadRouteConfig {
            water_weight: 40.0,
            rock_weight: 20.0,
            ..Default::default()
        };
        let path = route_road_anisotropic(
            &hf,
            Some(&water),
            Some(&rock),
            Vec2::new(128.0, 32.0),
            Vec2::new(128.0, 224.0),
            &cfg,
        );
        assert!(path.len() >= 3);
        let max_x_detour = path
            .iter()
            .map(|p| (p.x - 128.0).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_x_detour > 32.0,
            "expected router to detour around central water/rock lake, max_x_detour={max_x_detour}"
        );

        // Domain-warped fBm edge fraying determinism + banking outside > inside.
        let spline = RoadSpline::new(
            vec![
                Vec2::new(24.0, 64.0),
                Vec2::new(128.0, 144.0),
                Vec2::new(232.0, 64.0),
            ],
            RoadWidthProfile::default(),
        );
        let graded_road = refit_road_elevation(&spline, &hf, 0.12, 0.01);
        let (h1, rf1) = grade_terrain_with_roads(&hf, std::slice::from_ref(&graded_road), None);
        let (h2, rf2) = grade_terrain_with_roads(&hf, std::slice::from_ref(&graded_road), None);
        assert_eq!(h1.data, h2.data);
        assert_eq!(rf1, rf2);

        // At apex of bend (`s ~ 0.5`), curvature is negative (turns toward -Z), so outer side is +Z (`d > 0`).
        let apex = graded_road
            .stations
            .iter()
            .max_by(|a, b| a.curvature.abs().total_cmp(&b.curvature.abs()))
            .unwrap();
        assert!(apex.superelevation_rad.abs() > 0.005);
        let n_side = Vec2::new(-apex.tangent.y, apex.tangent.x);
        let outer_sign = -apex.curvature.signum();
        let p_outer = apex.position + n_side * (outer_sign * 3.5);
        let p_inner = apex.position - n_side * (outer_sign * 3.5);
        assert!(
            h1.sample_bilinear(p_outer) > h1.sample_bilinear(p_inner),
            "outer bank {} must exceed inner bank {}",
            h1.sample_bilinear(p_outer),
            h1.sample_bilinear(p_inner)
        );
    }

    #[test]
    fn degenerate_splines_and_structure_preservation_are_safe() {
        let hf = HeightField::new(32, 32, Vec2::ZERO, 2.0).unwrap();
        let empty = RoadSpline::new(Vec::new(), RoadWidthProfile::default());
        assert!(empty.sample_c2(1.0).is_empty());
        assert!(empty.eval_normalized(0.5).is_none());
        let empty_graded = refit_road_elevation(&empty, &hf, 0.1, 0.01);
        assert!(empty_graded.stations.is_empty());

        let one = RoadSpline::new(vec![Vec2::splat(32.0)], RoadWidthProfile::default());
        assert_eq!(one.sample_c2(1.0).len(), 1);
        assert!(one.eval_normalized(0.5).is_some());
        let one_graded = refit_road_elevation(&one, &hf, 0.1, 0.01);
        assert_eq!(one_graded.stations.len(), 1);

        // Verify preserve_bridge_and_tunnel_terrain leaves BridgeSpan valley floor intact.
        let mut valley = HeightField::new(64, 64, Vec2::ZERO, 2.0).unwrap();
        for gz in 0..64 {
            for gx in 0..64 {
                valley.set(gx, gz, if (24..=40).contains(&gx) { -12.0 } else { 0.0 });
            }
        }
        let bridge_road = GradedRoadPolyline {
            stations: vec![
                RoadStation {
                    position: Vec2::new(10.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 0.0,
                    elevation: 0.0,
                    ground_elevation: 0.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::Normal,
                },
                RoadStation {
                    position: Vec2::new(64.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 54.0,
                    elevation: 0.0,
                    ground_elevation: -12.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::BridgeSpan,
                },
                RoadStation {
                    position: Vec2::new(118.0, 64.0),
                    tangent: Vec2::X,
                    arc_length: 108.0,
                    elevation: 0.0,
                    ground_elevation: 0.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::Normal,
                },
            ],
            profile: RoadWidthProfile::default(),
            total_length: 108.0,
            max_grade: 0.12,
            max_v_curvature: 0.01,
        };
        let (preserved, _) =
            grade_terrain_with_roads_and_structures(&valley, &[bridge_road], None, true);
        assert!(
            (preserved.get(32, 32).unwrap() - (-12.0)).abs() < 1e-4,
            "bridge span must preserve valley floor underneath"
        );
        let gpu_segs = road_to_gpu_segments(&empty_graded);
        assert!(gpu_segs.is_empty());
    }
}
