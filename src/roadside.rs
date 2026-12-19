// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! 6-zone roadside ecology (`TravelledWay`, `VergeShoulder`, `DrainageDitch`,
//! `CutOrFillSlope`, `ForestEcotone`, `Wilderness`), deterministic botanical/rock
//! scatter, civil infrastructure grammar (guardrails, retaining walls, culverts,
//! utility/mileposts), procedural decal anchors, PCG graph conversion, and
//! RainGame crown-to-gutter [`WaterSample`] runoff queries.

use crate::PcgPoint;
use crate::WaterSample;
use crate::schema::RoadMaterial;
use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::field::{HeightField, RoadsideCell, RoadsideField, ScatterPoint};
use crate::noise::{fold_seed_u64, hash2_u32};
use crate::roads::authored::AuthoredRoad;
use crate::roads::{ClosestRoadSample, GradedRoadPolyline, RoadStructureTag, RoadWidthProfile};

/// Scatter `kind_id` for Zone 1 pioneer crack weeds / dry verge grass tufts.
pub const KIND_CRACK_WEED: u32 = 10;
/// Scatter `kind_id` for Zone 2 wetland ditch reeds / ferns / tall grass.
pub const KIND_DITCH_REED_FERN: u32 = 20;
/// Scatter `kind_id` for Zone 3 cut-side talus / scree boulders.
pub const KIND_CUT_TALUS_BOULDER: u32 = 30;
/// Scatter `kind_id` for Zone 3 fill-side riprap boulders / stabilizing shrubs.
pub const KIND_FILL_RIPRAP_SHRUB: u32 = 31;
/// Scatter `kind_id` for Zone 4 forest-edge understory ecotone shrubs / saplings.
pub const KIND_ECOTONE_UNDERSTORY: u32 = 40;
/// Scatter `kind_id` for Zone 5 mature wilderness trees (strictly excluded from Zones 0–4).
pub const KIND_WILDERNESS_TREE: u32 = 50;

/// Six lateral ecological & civil-engineering zones on both sides of a road corridor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RoadsideZone {
    /// Zone 0 (`|d| <= w_r`): paved/packed roadway with strict tree & vegetation exclusion.
    TravelledWay,
    /// Zone 1 (`w_r < |d| <= w_s`): compacted gravel verge with pioneer crack weeds.
    VergeShoulder,
    /// Zone 2 (`w_s < |d| <= w_d`): recessed drainage swale with reeds, ferns, and silt.
    DrainageDitch,
    /// Zone 3 (`w_d < |d| <= w_d + W`): asymmetric cut rock face or fill embankment.
    CutOrFillSlope,
    /// Zone 4 (`W .. W + 15m`): high-light forest edge ecotone with dense understory shrubs.
    ForestEcotone,
    /// Zone 5 (`> W + 15m`): undisturbed surrounding wilderness biome.
    Wilderness,
}

/// Typed ecological scatter classification corresponding to `ScatterPoint::kind_id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoadsideScatterKind {
    CrackWeed,
    DitchReedFern,
    CutTalusBoulder,
    FillRiprapShrub,
    EcotoneUnderstory,
    WildernessTree,
}

impl RoadsideScatterKind {
    /// Numeric `kind_id` stored on [`ScatterPoint`].
    #[must_use]
    pub const fn kind_id(self) -> u32 {
        match self {
            Self::CrackWeed => KIND_CRACK_WEED,
            Self::DitchReedFern => KIND_DITCH_REED_FERN,
            Self::CutTalusBoulder => KIND_CUT_TALUS_BOULDER,
            Self::FillRiprapShrub => KIND_FILL_RIPRAP_SHRUB,
            Self::EcotoneUnderstory => KIND_ECOTONE_UNDERSTORY,
            Self::WildernessTree => KIND_WILDERNESS_TREE,
        }
    }

    /// Biome tag string emitted during [`to_pcg_points`].
    #[must_use]
    pub const fn biome_tag(self) -> &'static str {
        match self {
            Self::CrackWeed => "roadside_crack_weed",
            Self::DitchReedFern => "roadside_ditch_reed",
            Self::CutTalusBoulder => "roadside_cut_talus",
            Self::FillRiprapShrub => "roadside_fill_riprap",
            Self::EcotoneUnderstory => "roadside_ecotone_shrub",
            Self::WildernessTree => "wilderness_tree",
        }
    }

    /// Horizontal footprint at unit scale, shared by placement and PCG bounds.
    #[must_use]
    pub const fn footprint_radius_m(self) -> f32 {
        match self {
            Self::CrackWeed => 0.25,
            Self::DitchReedFern => 0.45,
            Self::CutTalusBoulder => 0.85,
            Self::FillRiprapShrub => 0.75,
            Self::EcotoneUnderstory => 1.15,
            Self::WildernessTree => 2.40,
        }
    }

    /// Decode a numeric [`ScatterPoint::kind_id`] into [`RoadsideScatterKind`], if recognized.
    #[must_use]
    pub const fn from_kind_id(kind_id: u32) -> Option<Self> {
        match kind_id {
            KIND_CRACK_WEED => Some(Self::CrackWeed),
            KIND_DITCH_REED_FERN => Some(Self::DitchReedFern),
            KIND_CUT_TALUS_BOULDER => Some(Self::CutTalusBoulder),
            KIND_FILL_RIPRAP_SHRUB => Some(Self::FillRiprapShrub),
            KIND_ECOTONE_UNDERSTORY => Some(Self::EcotoneUnderstory),
            KIND_WILDERNESS_TREE => Some(Self::WildernessTree),
            _ => None,
        }
    }
}

/// Civil infrastructure prop grammar placed from spline curvature, cut/fill, and hydrology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoadsideFurnitureKind {
    /// Safety guardrail along high-curvature outer fill embankments.
    Guardrail,
    /// Stone/concrete retaining wall stabilizing steep road-cut faces.
    RetainingWall,
    /// Drainage culvert pipe carrying cross-road watershed runoff beneath the roadbed.
    CulvertPipe,
    /// Utility pole placed at fixed arc-length spacing along one consistent shoulder side.
    UtilityPost,
    /// Roadside milepost/marker placed at coarser arc-length intervals.
    Milepost,
}

/// Deterministic infrastructure placement anchor along a graded road.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoadsideFurniture {
    pub kind: RoadsideFurnitureKind,
    pub position: Vec3,
    pub forward: Vec3,
    pub normal: Vec3,
    pub length_m: f32,
    pub height_m: f32,
    pub road_index: usize,
    pub station_arc_length: f32,
}

/// Procedural surface decal type along the roadbed and verge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoadsideDecalKind {
    /// Twin wheel-rut wear marks along Zone 0 `TravelledWay`.
    TireWear,
    /// Loose gravel & aggregate fray straddling the Zone 0/1 road edge.
    GravelFray,
    /// Transverse asphalt crack or tar expansion seam across the roadway.
    CrackTarSeam,
}

/// World-space decal anchor compatible with `foreplay_render::clustered_decals`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoadsideDecal {
    pub kind: RoadsideDecalKind,
    pub position: Vec3,
    pub normal: Vec3,
    pub tangent: Vec3,
    pub size: Vec2,
    pub intensity: f32,
}

/// Complete ecological scatter, civil infrastructure, and decal output for a graded road corridor.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RoadsideEcologyOutput {
    pub scatter_points: Vec<ScatterPoint>,
    pub furniture: Vec<RoadsideFurniture>,
    pub decal_anchors: Vec<RoadsideDecal>,
}

/// Classify a [`RoadsideCell`] into one of the six [`RoadsideZone`] bands given `profile`.
#[must_use]
pub fn classify_roadside_zone(cell: RoadsideCell, profile: &RoadWidthProfile) -> RoadsideZone {
    let abs_d = cell.signed_dist.abs();
    let w_r = profile.roadway_edge();
    let w_s = profile.shoulder_outer();
    let w_d = profile.ditch_outer();

    if abs_d <= w_r {
        return RoadsideZone::TravelledWay;
    }
    if abs_d <= w_s {
        return RoadsideZone::VergeShoulder;
    }
    if abs_d <= w_d {
        // Steep fill embankments omit the ditch (`zone_blend >= 0.60`, negative fill delta, low moisture).
        if cell.zone_blend < 0.60 && (cell.cut_fill_delta >= -0.5 || cell.moisture >= 0.25) {
            return RoadsideZone::DrainageDitch;
        }
        return RoadsideZone::CutOrFillSlope;
    }

    if cell.zone_blend < 0.85 || cell.cut_fill_delta.abs() > 0.02 {
        RoadsideZone::CutOrFillSlope
    } else if cell.zone_blend < 0.99 {
        RoadsideZone::ForestEcotone
    } else {
        RoadsideZone::Wilderness
    }
}

/// Generate deterministic 6-zone roadside flora/rock scatter, civil-engineering furniture,
/// and surface decals from a graded [`HeightField`], [`RoadsideField`], and road polylines.
#[must_use]
pub fn generate_roadside_scatter(
    height: &HeightField,
    roadside: &RoadsideField,
    roads: &[GradedRoadPolyline],
    seed: u64,
) -> RoadsideEcologyOutput {
    generate_ecology(height, roadside, roads, seed, true, None)
}

/// Generate only road-associated flora, rocks, furniture, and decals.
///
/// Use this for road authoring when the surrounding biome already owns its
/// wilderness vegetation. Scatter is seeded in world-grid coordinates so
/// aligned terrain windows at the same resolution can be cooked independently.
#[must_use]
pub fn generate_corridor_scatter(
    height: &HeightField,
    roadside: &RoadsideField,
    roads: &[GradedRoadPolyline],
    seed: u64,
) -> RoadsideEcologyOutput {
    generate_ecology(height, roadside, roads, seed, false, None)
}

/// Generate authored corridor candidates seated on the rendered support triangles.
///
/// Scatter kinds and PCG IDs use the same mapping as [to_pcg_points]. The
/// returned furniture and decals are world-space placement candidates.
#[must_use]
pub fn generate_authored_roadside(road: &AuthoredRoad, seed: u64) -> RoadsideEcologyOutput {
    let mut output = generate_ecology(
        &road.surface,
        &road.roadside,
        std::slice::from_ref(&road.centerline),
        seed,
        false,
        Some(road),
    );
    output.scatter_points.retain_mut(|point| {
        let Some(normal) = seat_on_authored_road(road, &mut point.position) else {
            return false;
        };
        point.normal = normal;
        true
    });
    output.furniture.retain_mut(|prop| {
        let original_height = prop.position.y;
        let point = Vec2::new(prop.position.x, prop.position.z);
        let Some(height) = road.sample_height(point) else {
            return false;
        };
        prop.position.y = height;
        if prop.kind == RoadsideFurnitureKind::CulvertPipe {
            prop.position.y += original_height - road.surface.sample_bilinear(point);
        }
        true
    });
    output.decal_anchors.retain_mut(|decal| {
        let Some(normal) = seat_on_authored_road(road, &mut decal.position) else {
            return false;
        };
        decal.normal = normal;
        decal.tangent =
            (decal.tangent - normal * decal.tangent.dot(normal)).normalize_or(decal.tangent);
        true
    });
    output
}

fn seat_on_authored_road(road: &AuthoredRoad, position: &mut Vec3) -> Option<Vec3> {
    let point = Vec2::new(position.x, position.z);
    let height = road.sample_height(point)?;
    let step = road.surface.cell_size.min(0.05);
    let gradient = |dir: Vec2| {
        let lo = (point - dir * step).max(road.surface.bounds_min);
        let hi = (point + dir * step).min(road.surface.bounds_max());
        let run = (hi - lo).dot(dir);
        if run <= 0.0 {
            return 0.0;
        }
        let h_lo = road.sample_height(lo).unwrap_or(height);
        let h_hi = road.sample_height(hi).unwrap_or(height);
        (h_hi - h_lo) / run
    };
    position.y = height;
    Some(Vec3::new(-gradient(Vec2::X), 1.0, -gradient(Vec2::Y)).normalize_or(Vec3::Y))
}

fn generate_ecology(
    height: &HeightField,
    roadside: &RoadsideField,
    roads: &[GradedRoadPolyline],
    seed: u64,
    include_wilderness: bool,
    authored_road: Option<&AuthoredRoad>,
) -> RoadsideEcologyOutput {
    if roads.is_empty()
        || height.width != roadside.width
        || height.height != roadside.height
        || height.width == 0
        || height.height == 0
    {
        return RoadsideEcologyOutput::default();
    }

    let seed32 = fold_seed_u64(seed);
    let w = height.width;
    let h = height.height;
    let cell_area = (height.cell_size * height.cell_size).max(0.25);

    let mut scatter_points = Vec::new();
    let wilderness_stride = ((8.0 / height.cell_size.max(0.25)).round() as i32).max(2);
    let world_grid = height.bounds_min / height.cell_size;
    let grid_x = (world_grid.x + 1e-5).floor() as i32;
    let grid_z = (world_grid.y + 1e-5).floor() as i32;
    let extent = height.world_extent();
    let uv_extent = extent.max(Vec2::splat(height.cell_size));

    for gz in 0..h {
        for gx in 0..w {
            let idx = gz as usize * w as usize + gx as usize;
            let anchor = roadside.cells[idx];
            if !include_wilderness
                && anchor.zone_blend >= 0.99
                && anchor.cut_fill_delta.abs() <= 0.02
            {
                continue;
            }

            let wx = grid_x.wrapping_add(gx as i32);
            let wz = grid_z.wrapping_add(gz as i32);
            let cell_pos = height.cell_world_pos(gx, gz);
            let h_jit = hash2_u32(wx, wz, seed32 ^ 0x9E37_79B9);
            let jx = ((((h_jit & 0xFF) as f32) / 255.0) - 0.5) * height.cell_size * 0.75;
            let jz = (((((h_jit >> 8) & 0xFF) as f32) / 255.0) - 0.5) * height.cell_size * 0.75;
            let wp = cell_pos + Vec2::new(jx, jz);
            let local = wp - height.bounds_min;
            if local.cmplt(Vec2::ZERO).any() || local.cmpgt(extent).any() {
                continue;
            }

            // Classify the actual placement, while keeping clearance from every
            // overlapping lane, not only the corridor chosen for its ecology.
            let Some((profile, signed_dist, travel_clearance, ditch_clearance)) =
                scatter_road_context(wp, roads)
            else {
                continue;
            };
            let uv = local / uv_extent;
            let cell = RoadsideCell {
                signed_dist,
                ..roadside.sample_bilinear_uv(uv.x, uv.y)
            };
            let zone = classify_roadside_zone(cell, &profile);

            // Strict Zone 0 exclusion: zero vegetation or boulders on TravelledWay.
            if zone == RoadsideZone::TravelledWay {
                continue;
            }

            if zone == RoadsideZone::Wilderness
                && (!include_wilderness
                    || wx.rem_euclid(wilderness_stride) != 0
                    || wz.rem_euclid(wilderness_stride) != 0)
            {
                continue;
            }

            let h_val = hash2_u32(wx, wz, seed32);
            let roll = ((h_val & 0xFFFF) as f32) / 65_536.0;
            let slope_deg = height.slope_degrees_at_cell(gx, gz);

            let maybe_spawn: Option<(RoadsideScatterKind, f32, f32, f32)> = match zone {
                RoadsideZone::TravelledWay => None,
                RoadsideZone::VergeShoulder => {
                    let prob = (0.20 * cell_area).clamp(0.06, 0.45);
                    (roll < prob).then_some((RoadsideScatterKind::CrackWeed, 0.35, 0.65, 0.7))
                }
                RoadsideZone::DrainageDitch => {
                    let moist_boost = 0.22 + 0.38 * cell.moisture.clamp(0.0, 1.0);
                    let prob = (moist_boost * cell_area).clamp(0.08, 0.65);
                    (roll < prob).then_some((
                        RoadsideScatterKind::DitchReedFern,
                        0.60,
                        1.15,
                        0.65 + 0.35 * cell.moisture.clamp(0.0, 1.0),
                    ))
                }
                RoadsideZone::CutOrFillSlope => {
                    if cell.cut_fill_delta > 0.15 {
                        let prob = (0.20 * cell_area).clamp(0.06, 0.45);
                        (roll < prob).then_some((
                            RoadsideScatterKind::CutTalusBoulder,
                            0.55,
                            1.35,
                            0.80,
                        ))
                    } else {
                        let prob = (0.18 * cell_area).clamp(0.06, 0.42);
                        (roll < prob).then_some((
                            RoadsideScatterKind::FillRiprapShrub,
                            0.60,
                            1.25,
                            0.75,
                        ))
                    }
                }
                RoadsideZone::ForestEcotone => {
                    if slope_deg > 46.0 {
                        None
                    } else {
                        let prob = (0.28 * cell_area).clamp(0.10, 0.70);
                        (roll < prob).then_some((
                            RoadsideScatterKind::EcotoneUnderstory,
                            0.75,
                            1.45,
                            0.90,
                        ))
                    }
                }
                RoadsideZone::Wilderness => {
                    if slope_deg > 40.0 || ditch_clearance <= 2.0 {
                        None
                    } else {
                        let prob = 0.55;
                        (roll < prob).then_some((
                            RoadsideScatterKind::WildernessTree,
                            0.90,
                            1.65,
                            1.0,
                        ))
                    }
                }
            };

            let Some((kind, s_min, s_max, density_weight)) = maybe_spawn else {
                continue;
            };

            let scale_t = (((h_jit >> 16) & 0xFF) as f32) / 255.0;
            let scale = s_min + (s_max - s_min) * scale_t;
            let radius = kind.footprint_radius_m() * scale;
            if travel_clearance <= radius + 0.05
                || (kind == RoadsideScatterKind::WildernessTree && ditch_clearance <= radius)
            {
                continue;
            }

            let y = height.sample_bilinear(wp);
            let normal = height.normal_at(wp);
            let yaw_rad = ((((h_jit >> 24) & 0xFF) as f32) / 255.0) * std::f32::consts::TAU;

            scatter_points.push(ScatterPoint {
                position: Vec3::new(wp.x, y, wp.y),
                normal,
                scale,
                yaw_rad,
                kind_id: kind.kind_id(),
                density_weight,
            });
        }
    }

    let furniture = generate_roadside_furniture(height, roadside, roads);
    let decal_anchors = generate_roadside_decals(height, roads, seed32, authored_road);

    RoadsideEcologyOutput {
        scatter_points,
        furniture,
        decal_anchors,
    }
}

fn scatter_road_context(
    point: Vec2,
    roads: &[GradedRoadPolyline],
) -> Option<(RoadWidthProfile, f32, f32, f32)> {
    let mut owner = None;
    let mut owner_distance = f32::INFINITY;
    let mut travel_clearance = f32::INFINITY;
    let mut ditch_clearance = f32::INFINITY;
    for road in roads {
        let Some(sample) = road.closest_sample(point) else {
            continue;
        };
        let distance = sample.signed_dist.abs();
        let profile = road.profile;
        travel_clearance = travel_clearance.min(distance - profile.roadway_edge());
        ditch_clearance = ditch_clearance.min(distance - profile.ditch_outer());
        let normalized = distance / profile.ditch_outer().max(0.01);
        if normalized < owner_distance {
            owner = Some((profile, sample.signed_dist));
            owner_distance = normalized;
        }
    }
    owner.map(|(profile, distance)| (profile, distance, travel_clearance, ditch_clearance))
}

/// Convert `foreplay-terrain` [`ScatterPoint`]s into [`crate::PcgPoint`]s
/// for hierarchical PCG pruning and assembly spawning.
#[must_use]
pub fn to_pcg_points(points: &[ScatterPoint]) -> Vec<PcgPoint> {
    points
        .iter()
        .map(|pt| {
            let normal = pt.normal.normalize_or(Vec3::Y);
            let steepness = libm::acosf(normal.y.clamp(-1.0, 1.0));
            let (biome_tag, base_radius) = match RoadsideScatterKind::from_kind_id(pt.kind_id) {
                Some(kind) => (kind.biome_tag().to_owned(), kind.footprint_radius_m()),
                None => (format!("terrain_kind_{}", pt.kind_id), 0.75),
            };
            let qx = (pt.position.x * 100.0).round() as i32;
            let qz = (pt.position.z * 100.0).round() as i32;
            let lo = hash2_u32(qx, qz, pt.kind_id.wrapping_mul(0x9E37_79B9));
            let hi = hash2_u32(qz, qx, pt.kind_id ^ 0x517C_C1B7);
            PcgPoint {
                position: pt.position,
                rotation_yaw: pt.yaw_rad,
                scale: Vec3::splat(pt.scale.max(0.05)),
                bounds_radius: (base_radius * pt.scale).max(0.1),
                density: pt.density_weight.clamp(0.0, 1.0),
                steepness,
                biome_tag,
                seed: (u64::from(hi) << 32) | u64::from(lo),
                ..Default::default()
            }
        })
        .collect()
}

/// Evaluate RainGame-compatible crown-to-gutter drainage wetness, depth, downhill flow,
/// capillary wave ripple, and wave normal at `world_xz` across the roadside field.
#[must_use]
pub fn roadside_wetness_sample(
    world_xz: Vec2,
    height: &HeightField,
    roadside: &RoadsideField,
    roads: &[GradedRoadPolyline],
    rain: f32,
    time: f32,
) -> WaterSample {
    if !rain.is_finite()
        || rain <= 0.0
        || height.width < 2
        || height.height < 2
        || roadside.width != height.width
        || roadside.height != height.height
    {
        return WaterSample {
            wetness: 0.0,
            depth: 0.0,
            flow: Vec2::ZERO,
            ripple: 0.0,
            normal: Vec3::Y,
        };
    }

    let rain = rain.clamp(0.0, 1.0);
    let ext = height.world_extent().max(Vec2::splat(height.cell_size));
    let u = ((world_xz.x - height.bounds_min.x) / ext.x).clamp(0.0, 1.0);
    let v = ((world_xz.y - height.bounds_min.y) / ext.y).clamp(0.0, 1.0);
    let cell = roadside.sample_bilinear_uv(u, v);

    let closest = closest_road_across(world_xz, roads);
    let (depth, wetness, flow) = if let Some((r_idx, sample)) = closest {
        let profile = roads[r_idx].profile;
        let zone = classify_roadside_zone(cell, &profile);
        let w_r = profile.roadway_edge();
        let right = Vec2::new(-sample.tangent.y, sample.tangent.x);
        let abs_d = sample.signed_dist.abs();
        let side = if sample.signed_dist < 0.0 { -1.0 } else { 1.0 };

        match zone {
            RoadsideZone::TravelledWay => {
                // Parabolic crown pushes water outward from centerline (d=0) to curb/gutter (|d|=w_r).
                let norm_d = (abs_d / w_r).clamp(0.0, 1.0);
                let crown_slope = (2.0 * profile.crown_height.max(0.0) / (w_r * w_r)) * abs_d;
                let bank_tan = libm::tanf(sample.superelevation_rad);
                let lateral_dir = right * (side * crown_slope - bank_tan);
                let long_dir = -sample.tangent * sample.grade;
                let runoff_slope = lateral_dir + long_dir;
                let slope_mag = runoff_slope.length();
                let flow_vec = if slope_mag > 1e-4 {
                    (runoff_slope / slope_mag) * (0.25 + 1.15 * slope_mag.min(1.0)) * rain
                } else {
                    right * (side * 0.15 * rain)
                };
                // Thin sheen at crown apex, modest wheel-rut puddling (~0.45*w_r) and curb gutter (~w_r).
                let rut_dist = ((norm_d - 0.45).abs() / 0.16).min(1.0);
                let rut_pool = (1.0 - rut_dist * rut_dist) * 0.0022;
                let gutter_film = norm_d * norm_d * 0.0025;
                let d = rain * (0.00025 + gutter_film + rut_pool);
                let w_val = (rain * 0.20 + d * 165.0).clamp(0.0, 1.0);
                (d, w_val, flow_vec)
            }
            RoadsideZone::VergeShoulder => {
                let d = rain * (0.0022 + 0.003 * cell.moisture.clamp(0.0, 1.0));
                let flow_vec = (right * side * 0.35 - sample.tangent * sample.grade * 0.8) * rain;
                let w_val = (rain * 0.28 + d * 120.0 + cell.moisture * 0.25).clamp(0.0, 1.0);
                (d, w_val, flow_vec)
            }
            RoadsideZone::DrainageDitch => {
                // Accumulated crown + hillside runoff pools in the recessed drainage swale.
                let m = cell.moisture.clamp(0.25, 1.5);
                let d = rain * (0.006 + 0.016 * (m / 1.5));
                let long_dir = if sample.grade.abs() > 1e-3 {
                    -sample.tangent * sample.grade.signum()
                } else {
                    sample.tangent
                };
                let flow_vec = long_dir * (0.45 + 0.85 * sample.grade.abs().min(0.25)) * rain;
                let w_val = (rain * 0.45 + d * 55.0 + m * 0.35).clamp(0.0, 1.0);
                (d, w_val, flow_vec)
            }
            RoadsideZone::CutOrFillSlope
            | RoadsideZone::ForestEcotone
            | RoadsideZone::Wilderness => {
                let grad = height.gradient_at(world_xz);
                let downhill = -grad;
                let mag = downhill.length();
                let flow_vec = if mag > 1e-4 {
                    (downhill / mag) * mag.min(1.0) * 0.6 * rain
                } else {
                    Vec2::ZERO
                };
                let d = rain * (0.00025 + 0.0025 * cell.moisture.clamp(0.0, 1.0));
                let w_val = (rain * 0.18 + d * 110.0 + cell.moisture * 0.2).clamp(0.0, 1.0);
                (d, w_val, flow_vec)
            }
        }
    } else {
        let grad = height.gradient_at(world_xz);
        let downhill = -grad;
        let mag = downhill.length();
        let flow_vec = if mag > 1e-4 {
            (downhill / mag) * mag.min(1.0) * 0.6 * rain
        } else {
            Vec2::ZERO
        };
        let d = rain * 0.00025;
        let w_val = (rain * 0.18 + d * 140.0).clamp(0.0, 1.0);
        (d, w_val, flow_vec)
    };

    // RainGame crossed finite-depth capillary-gravity wave perturbation.
    let mut ripple = 0.0_f32;
    let mut normal = Vec3::Y;
    if depth > 0.0 && time.is_finite() {
        let p = world_xz - height.bounds_min;
        let amplitude = (0.09 * depth).min(0.00075);
        let mut wave_grad = Vec2::ZERO;
        for (dir, k) in [
            (Vec2::new(0.8, 0.6), 47.0_f32),
            (Vec2::new(-0.6, 0.8), 79.0_f32),
        ] {
            let omega = libm::sqrtf((9.81 * k + 0.000073 * k * k * k) * libm::tanhf(k * depth));
            let phase = k * p.dot(dir) - (omega + k * flow.dot(dir)) * time;
            if phase.is_finite() {
                ripple += amplitude * libm::sinf(phase);
                wave_grad += dir * (amplitude * k * libm::cosf(phase));
            }
        }
        normal = Vec3::new(-wave_grad.x, 1.0, -wave_grad.y).normalize();
    }

    WaterSample {
        wetness,
        depth,
        flow,
        ripple,
        normal,
    }
}

// ---------------------------------------------------------------------------
// Internal Helpers: Furniture, Decals & Road Lookup
// ---------------------------------------------------------------------------

fn closest_road_across(
    p: Vec2,
    roads: &[GradedRoadPolyline],
) -> Option<(usize, ClosestRoadSample)> {
    let mut best: Option<(usize, ClosestRoadSample, f32)> = None;
    for (idx, road) in roads.iter().enumerate() {
        if let Some(sample) = road.closest_sample(p) {
            let norm = sample.signed_dist.abs() / road.profile.ditch_outer();
            if best.as_ref().is_none_or(|b| norm < b.2) {
                best = Some((idx, sample, norm));
            }
        }
    }
    best.map(|(i, s, _)| (i, s))
}

fn generate_roadside_furniture(
    height: &HeightField,
    roadside: &RoadsideField,
    roads: &[GradedRoadPolyline],
) -> Vec<RoadsideFurniture> {
    let mut furniture = Vec::new();
    let ext = height.world_extent().max(Vec2::splat(height.cell_size));

    let sample_rf = |p: Vec2| -> RoadsideCell {
        let u = ((p.x - height.bounds_min.x) / ext.x).clamp(0.0, 1.0);
        let v = ((p.y - height.bounds_min.y) / ext.y).clamp(0.0, 1.0);
        roadside.sample_bilinear_uv(u, v)
    };

    for (road_idx, road) in roads.iter().enumerate() {
        if road.stations.is_empty() {
            continue;
        }
        let profile = road.profile;
        let w_r = profile.roadway_edge();
        let w_s = profile.shoulder_outer();
        let w_d = profile.ditch_outer();

        let mut last_guardrail_s = -100.0_f32;
        let mut last_wall_s = -100.0_f32;
        let mut last_culvert_s = -100.0_f32;
        let mut next_utility_s = 15.0_f32;
        let mut next_milepost_s = 50.0_f32;

        for (i, st) in road.stations.iter().enumerate() {
            let n_side = Vec2::new(-st.tangent.y, st.tangent.x);
            let fwd3 = Vec3::new(st.tangent.x, st.grade, st.tangent.y).normalize_or(Vec3::X);

            // 1. Guardrails on high-curvature outer fill bends (or steep fill drop-offs).
            if st.arc_length - last_guardrail_s >= 6.0 && st.curvature.abs() >= 0.006 {
                let outer_sign = -st.curvature.signum();
                let outer_pos = st.position
                    + n_side * (outer_sign * (w_r + 0.5 * profile.shoulder_width.max(0.5)));
                let outer_probe = st.position + n_side * (outer_sign * (w_d + 2.0));
                let outer_rf = sample_rf(outer_probe);
                let h_outer = height.sample_bilinear(outer_probe);
                let is_fill = (st.elevation - h_outer) >= 0.45 || outer_rf.cut_fill_delta <= -0.35;
                if is_fill {
                    let y = height.sample_bilinear(outer_pos);
                    furniture.push(RoadsideFurniture {
                        kind: RoadsideFurnitureKind::Guardrail,
                        position: Vec3::new(outer_pos.x, y, outer_pos.y),
                        forward: fwd3,
                        normal: Vec3::new(-n_side.x * outer_sign, 0.0, -n_side.y * outer_sign),
                        length_m: 6.0,
                        height_m: 0.78,
                        road_index: road_idx,
                        station_arc_length: st.arc_length,
                    });
                    last_guardrail_s = st.arc_length;
                }
            }

            // 2. Retaining walls on steep road-cut faces (`cut >= 2.2m`).
            if st.arc_length - last_wall_s >= 8.0 {
                for side in [-1.0_f32, 1.0_f32] {
                    let wall_pos = st.position + n_side * (side * (w_d + 0.5));
                    let probe = st.position + n_side * (side * (w_d + 3.0));
                    let h_probe = height.sample_bilinear(probe);
                    let cut_height = h_probe - st.elevation;
                    let slope_here = height.gradient_at(probe).length();
                    if cut_height >= 2.2 && (slope_here >= 0.35 || cut_height >= 3.2) {
                        let y = height.sample_bilinear(wall_pos);
                        furniture.push(RoadsideFurniture {
                            kind: RoadsideFurnitureKind::RetainingWall,
                            position: Vec3::new(wall_pos.x, y, wall_pos.y),
                            forward: fwd3,
                            normal: Vec3::new(-n_side.x * side, 0.0, -n_side.y * side),
                            length_m: 8.0,
                            height_m: cut_height.clamp(1.5, 6.0),
                            road_index: road_idx,
                            station_arc_length: st.arc_length,
                        });
                        last_wall_s = st.arc_length;
                        break;
                    }
                }
            }

            // 3. Culvert pipes where cross-road terrain flow / concave gully crosses the corridor.
            if st.arc_length - last_culvert_s >= 24.0 && i >= 2 && i + 2 < road.stations.len() {
                let offset = w_d + 3.0;
                let h_pos = height.sample_bilinear(st.position + n_side * offset);
                let h_neg = height.sample_bilinear(st.position - n_side * offset);
                let cross_slope = (h_pos - h_neg).abs() / (2.0 * offset);

                let prev_st = road.stations[(i as isize - 3).max(0) as usize];
                let next_st = road.stations[(i + 3).min(road.stations.len() - 1)];
                let g_prev = prev_st.ground_elevation;
                let g_next = next_st.ground_elevation;
                let gully_dip = 0.5 * (g_prev + g_next) - st.ground_elevation;
                let rf_here = sample_rf(st.position + n_side * (w_s + 0.5));
                let is_water_flow_crossing = st.structure == RoadStructureTag::BridgeSpan
                    || (cross_slope >= 0.05 && (gully_dip >= 0.15 || rf_here.moisture >= 0.55));
                if is_water_flow_crossing {
                    let flow_sign = if h_pos >= h_neg { -1.0 } else { 1.0 };
                    let pipe_dir = Vec3::new(n_side.x * flow_sign, -0.02, n_side.y * flow_sign)
                        .normalize_or(Vec3::Z);
                    furniture.push(RoadsideFurniture {
                        kind: RoadsideFurnitureKind::CulvertPipe,
                        position: Vec3::new(st.position.x, st.elevation - 0.65, st.position.y),
                        forward: pipe_dir,
                        normal: Vec3::Y,
                        length_m: w_d * 2.0 + 1.5,
                        height_m: 0.9,
                        road_index: road_idx,
                        station_arc_length: st.arc_length,
                    });
                    last_culvert_s = st.arc_length;
                }
            }

            // 4. Utility posts at fixed arc-length intervals along the +1 side verge.
            if st.arc_length >= next_utility_s {
                let post_pos = st.position + n_side * (w_s + 0.45);
                let y = height.sample_bilinear(post_pos);
                furniture.push(RoadsideFurniture {
                    kind: RoadsideFurnitureKind::UtilityPost,
                    position: Vec3::new(post_pos.x, y, post_pos.y),
                    forward: fwd3,
                    normal: Vec3::Y,
                    length_m: 0.35,
                    height_m: 7.5,
                    road_index: road_idx,
                    station_arc_length: st.arc_length,
                });
                next_utility_s += 40.0;
            }

            // 5. Mileposts at fixed arc-length intervals along the -1 shoulder edge.
            if st.arc_length >= next_milepost_s {
                let post_pos =
                    st.position - n_side * (w_r + 0.55 * profile.shoulder_width.max(0.6));
                let y = height.sample_bilinear(post_pos);
                furniture.push(RoadsideFurniture {
                    kind: RoadsideFurnitureKind::Milepost,
                    position: Vec3::new(post_pos.x, y, post_pos.y),
                    forward: fwd3,
                    normal: Vec3::Y,
                    length_m: 0.25,
                    height_m: 1.1,
                    road_index: road_idx,
                    station_arc_length: st.arc_length,
                });
                next_milepost_s += 100.0;
            }
        }
    }

    furniture
}

fn generate_roadside_decals(
    height: &HeightField,
    roads: &[GradedRoadPolyline],
    seed32: u32,
    authored_road: Option<&AuthoredRoad>,
) -> Vec<RoadsideDecal> {
    let mut decals = Vec::new();
    for (r_idx, road) in roads.iter().enumerate() {
        let w_r = road.profile.roadway_edge();
        let w_s = road.profile.shoulder_outer();
        let wheel_offset = authored_road.map_or(0.45 * w_r, |road| road.wheel_offset_m);
        let paved_seams = authored_road.is_none_or(|road| {
            matches!(
                road.material,
                RoadMaterial::Asphalt | RoadMaterial::CrackedConcrete
            )
        });
        let mut next_wear_s = 4.0_f32;
        let mut next_fray_s = 6.0_f32;
        let mut next_crack_s = 12.0_f32;

        for st in &road.stations {
            let n_side = Vec2::new(-st.tangent.y, st.tangent.x);
            let fwd3 = Vec3::new(st.tangent.x, st.grade, st.tangent.y).normalize_or(Vec3::X);

            // Tire wear tracks along both cooked wheel paths in Zone 0.
            if st.arc_length >= next_wear_s {
                let curve_boost = (st.curvature.abs() * 35.0).clamp(0.0, 0.45);
                let intensity = (0.45 + curve_boost + st.grade.abs() * 1.2).clamp(0.25, 1.0);
                for wheel_side in [-1.0_f32, 1.0_f32] {
                    let wp = st.position + n_side * (wheel_side * wheel_offset);
                    let y = height.sample_bilinear(wp);
                    let normal = height.normal_at(wp);
                    decals.push(RoadsideDecal {
                        kind: RoadsideDecalKind::TireWear,
                        position: Vec3::new(wp.x, y, wp.y),
                        normal,
                        tangent: fwd3,
                        size: Vec2::new(0.65, 6.0),
                        intensity,
                    });
                }
                next_wear_s += 8.0;
            }

            // Gravel fray straddling Zone 0/1 shoulder border.
            if st.arc_length >= next_fray_s {
                let h = hash2_u32(
                    (st.arc_length * 10.0) as i32,
                    r_idx as i32,
                    seed32 ^ 0x4752_4156,
                );
                let side = if h & 1 == 0 { 1.0 } else { -1.0 };
                let jitter_off = (((h >> 8) & 0xFF) as f32 / 255.0 - 0.5) * 0.5;
                let wp = st.position + n_side * (side * (w_r + 0.35 * (w_s - w_r) + jitter_off));
                let y = height.sample_bilinear(wp);
                let normal = height.normal_at(wp);
                decals.push(RoadsideDecal {
                    kind: RoadsideDecalKind::GravelFray,
                    position: Vec3::new(wp.x, y, wp.y),
                    normal,
                    tangent: fwd3,
                    size: Vec2::new(1.4, 4.5),
                    intensity: 0.55 + (((h >> 16) & 0xFF) as f32 / 255.0) * 0.35,
                });
                next_fray_s += 9.0;
            }

            // Crack / tar seams across Zone 0 roadway.
            if paved_seams && st.arc_length >= next_crack_s {
                let h = hash2_u32(
                    (st.arc_length * 7.0) as i32,
                    r_idx as i32,
                    seed32 ^ 0x4352_4143,
                );
                if (h & 3) != 0 {
                    let wp = st.position;
                    let y = height.sample_bilinear(wp);
                    let normal = height.normal_at(wp);
                    decals.push(RoadsideDecal {
                        kind: RoadsideDecalKind::CrackTarSeam,
                        position: Vec3::new(wp.x, y, wp.y),
                        normal,
                        tangent: Vec3::new(n_side.x, 0.0, n_side.y),
                        size: Vec2::new(w_r * 1.75, 0.35),
                        intensity: 0.5 + (((h >> 8) & 0xFF) as f32 / 255.0) * 0.45,
                    });
                }
                next_crack_s += 14.0;
            }
        }
    }
    decals
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roads::{
        RoadSpline, RoadStation, RoadStructureTag, grade_terrain_with_roads, refit_road_elevation,
    };

    fn make_curved_cut_fill_test_scene() -> (HeightField, RoadsideField, GradedRoadPolyline) {
        let w = 128_u32;
        let h = 128_u32;
        let mut hf = HeightField::new(w, h, Vec2::ZERO, 1.0).unwrap();
        for gz in 0..h {
            for gx in 0..w {
                let p = hf.cell_world_pos(gx, gz);
                // Steep hill north of Z=64 (cut side) & valley south of Z=64 (fill side) + gully at X=64.
                let base = if p.y >= 64.0 { 16.0 } else { 4.0 };
                let gully = -4.5 * libm::expf(-((p.x - 64.0) * (p.x - 64.0)) / 72.0);
                hf.set(gx, gz, base + gully);
            }
        }
        let profile = RoadWidthProfile::default();
        let spline = RoadSpline::new(
            vec![
                Vec2::new(10.0, 64.0),
                Vec2::new(45.0, 56.0),
                Vec2::new(82.0, 72.0),
                Vec2::new(118.0, 64.0),
            ],
            profile,
        );
        let mut road = refit_road_elevation(&spline, &hf, 0.12, 0.01);
        // Set roadbed elevation to 10.0m near edges so north=+6m cut and south=-6m fill,
        // while keeping the gully dip in ground_elevation for culvert detection.
        for st in &mut road.stations {
            st.elevation = 10.0;
        }
        let (graded, rf) = grade_terrain_with_roads(&hf, &[road.clone()], None);
        (graded, rf, road)
    }

    #[test]
    fn six_zone_classification_covers_all_zones() {
        let profile = RoadWidthProfile::default();
        assert_eq!(
            classify_roadside_zone(
                RoadsideCell {
                    signed_dist: 1.5,
                    cut_fill_delta: 0.0,
                    moisture: 0.05,
                    zone_blend: 0.03,
                },
                &profile
            ),
            RoadsideZone::TravelledWay
        );
        assert_eq!(
            classify_roadside_zone(
                RoadsideCell {
                    signed_dist: -5.4,
                    cut_fill_delta: 0.1,
                    moisture: 0.18,
                    zone_blend: 0.25,
                },
                &profile
            ),
            RoadsideZone::VergeShoulder
        );
        assert_eq!(
            classify_roadside_zone(
                RoadsideCell {
                    signed_dist: 7.5,
                    cut_fill_delta: 0.4,
                    moisture: 0.85,
                    zone_blend: 0.50,
                },
                &profile
            ),
            RoadsideZone::DrainageDitch
        );
        assert_eq!(
            classify_roadside_zone(
                RoadsideCell {
                    signed_dist: -7.5,
                    cut_fill_delta: -3.5,
                    moisture: 0.12,
                    zone_blend: 0.64,
                },
                &profile
            ),
            RoadsideZone::CutOrFillSlope
        );
        assert_eq!(
            classify_roadside_zone(
                RoadsideCell {
                    signed_dist: 18.0,
                    cut_fill_delta: 0.0,
                    moisture: 0.03,
                    zone_blend: 0.90,
                },
                &profile
            ),
            RoadsideZone::ForestEcotone
        );
        assert_eq!(
            classify_roadside_zone(RoadsideCell::default(), &profile),
            RoadsideZone::Wilderness
        );
    }

    #[test]
    fn roadside_scatter_excludes_roadway_and_emits_ecology_furniture_decals() {
        let (graded, rf, road) = make_curved_cut_fill_test_scene();
        let out_a = generate_roadside_scatter(&graded, &rf, std::slice::from_ref(&road), 42);
        let out_b = generate_roadside_scatter(&graded, &rf, std::slice::from_ref(&road), 42);
        assert_eq!(
            out_a, out_b,
            "roadside generation must be seed-deterministic"
        );
        assert!(!out_a.scatter_points.is_empty());

        // Strict Zone 0 exclusion: zero scatter points or trees on TravelledWay!
        let w_r = road.profile.roadway_edge();
        for pt in &out_a.scatter_points {
            let sample = road
                .closest_sample(Vec2::new(pt.position.x, pt.position.z))
                .unwrap();
            assert!(
                sample.signed_dist.abs() > w_r,
                "scatter kind {} landed on roadway at |d|={} <= {w_r}",
                pt.kind_id,
                sample.signed_dist.abs()
            );
            if pt.kind_id == KIND_WILDERNESS_TREE {
                assert!(
                    sample.signed_dist.abs() > road.profile.ditch_outer(),
                    "tree spawned inside road corridor at |d|={}",
                    sample.signed_dist.abs()
                );
            }
        }

        // Verify ecological stratification across Zones 1, 2, 3, and 4.
        assert!(
            out_a
                .scatter_points
                .iter()
                .any(|p| p.kind_id == KIND_CRACK_WEED),
            "expected Zone 1 crack weeds"
        );
        assert!(
            out_a
                .scatter_points
                .iter()
                .any(|p| p.kind_id == KIND_DITCH_REED_FERN),
            "expected Zone 2 ditch reeds/ferns"
        );
        assert!(
            out_a
                .scatter_points
                .iter()
                .any(|p| p.kind_id == KIND_CUT_TALUS_BOULDER),
            "expected Zone 3 cut-side talus boulders"
        );
        assert!(
            out_a
                .scatter_points
                .iter()
                .any(|p| p.kind_id == KIND_FILL_RIPRAP_SHRUB),
            "expected Zone 3 fill-side riprap/shrubs"
        );
        assert!(
            out_a
                .scatter_points
                .iter()
                .any(|p| p.kind_id == KIND_ECOTONE_UNDERSTORY),
            "expected Zone 4 ecotone understory shrubs"
        );

        // Verify furniture: guardrails, retaining walls, culverts, utility posts, mileposts.
        assert!(
            out_a
                .furniture
                .iter()
                .any(|f| f.kind == RoadsideFurnitureKind::Guardrail),
            "expected guardrails on curved outer fill bend"
        );
        assert!(
            out_a
                .furniture
                .iter()
                .any(|f| f.kind == RoadsideFurnitureKind::RetainingWall),
            "expected retaining walls on steep cut"
        );
        assert!(
            out_a
                .furniture
                .iter()
                .any(|f| f.kind == RoadsideFurnitureKind::CulvertPipe),
            "expected culvert pipe where cross-road gully drains"
        );
        assert!(
            out_a
                .furniture
                .iter()
                .any(|f| f.kind == RoadsideFurnitureKind::UtilityPost)
        );
        assert!(
            out_a
                .furniture
                .iter()
                .any(|f| f.kind == RoadsideFurnitureKind::Milepost)
        );

        // Verify decals: tire wear, gravel fray, crack/tar seams.
        assert!(
            out_a
                .decal_anchors
                .iter()
                .any(|d| d.kind == RoadsideDecalKind::TireWear)
        );
        assert!(
            out_a
                .decal_anchors
                .iter()
                .any(|d| d.kind == RoadsideDecalKind::GravelFray)
        );
        assert!(
            out_a
                .decal_anchors
                .iter()
                .any(|d| d.kind == RoadsideDecalKind::CrackTarSeam)
        );

        // Verify PcgPoint conversion invariants.
        let pcg_pts = to_pcg_points(&out_a.scatter_points);
        assert_eq!(pcg_pts.len(), out_a.scatter_points.len());
        assert!(
            pcg_pts
                .iter()
                .all(|p| !p.biome_tag.is_empty() && p.steepness.is_finite())
        );
    }

    #[test]
    fn corridor_scatter_preserves_biome_and_matches_overlapping_terrain_windows() {
        let broad = HeightField::new(96, 80, Vec2::new(-12.0, -8.0), 1.0).unwrap();
        let cropped = HeightField::new(48, 32, Vec2::new(11.0, 4.0), 1.0).unwrap();
        let spline = RoadSpline::new(
            vec![Vec2::new(-4.0, 20.0), Vec2::new(76.0, 20.0)],
            RoadWidthProfile::default(),
        );
        let road = refit_road_elevation(&spline, &broad, 0.12, 0.01);
        let roads = std::slice::from_ref(&road);
        let (broad_height, broad_zones) = grade_terrain_with_roads(&broad, roads, None);
        let (cropped_height, cropped_zones) = grade_terrain_with_roads(&cropped, roads, None);
        let seed = 14;
        let broad_scatter = generate_corridor_scatter(&broad_height, &broad_zones, roads, seed);
        let cropped_scatter =
            generate_corridor_scatter(&cropped_height, &cropped_zones, roads, seed);

        // Terrain normals and edge interpolation have full neighbor coverage inside this window.
        let interior = |points: Vec<ScatterPoint>| {
            points
                .into_iter()
                .filter(|point| {
                    (13.0..56.0).contains(&point.position.x)
                        && (6.0..33.0).contains(&point.position.z)
                })
                .collect::<Vec<_>>()
        };
        assert!(
            broad_scatter
                .scatter_points
                .iter()
                .all(|point| point.kind_id != KIND_WILDERNESS_TREE)
        );
        assert!(
            generate_roadside_scatter(&broad_height, &broad_zones, roads, seed)
                .scatter_points
                .iter()
                .any(|point| point.kind_id == KIND_WILDERNESS_TREE)
        );
        let broad_interior = interior(broad_scatter.scatter_points);
        let cropped_interior = interior(cropped_scatter.scatter_points);
        assert!(!broad_interior.is_empty());
        assert_eq!(broad_interior.len(), cropped_interior.len());
        for (a, b) in broad_interior.iter().zip(cropped_interior) {
            assert_eq!(a.position.x, b.position.x);
            assert_eq!(a.position.z, b.position.z);
            assert!((a.position.y - b.position.y).abs() < 1e-5);
            assert_eq!(a.kind_id, b.kind_id);
            assert_eq!(a.yaw_rad, b.yaw_rad);
            assert_eq!(a.scale, b.scale);
            assert!((a.density_weight - b.density_weight).abs() < 1e-5);
        }
    }

    #[test]
    fn junction_scatter_keeps_instance_footprints_clear_of_both_lanes() {
        let height = HeightField::new(64, 64, Vec2::ZERO, 1.0).unwrap();
        let wide_corridor = RoadWidthProfile {
            roadway_half_width: 1.2,
            shoulder_width: 2.8,
            ditch_width: 8.0,
            ..RoadWidthProfile::default()
        };
        let narrow_corridor = RoadWidthProfile {
            roadway_half_width: 1.5,
            shoulder_width: 1.0,
            ditch_width: 0.7,
            ..RoadWidthProfile::default()
        };
        let east = RoadSpline::new(
            vec![Vec2::new(5.0, 30.0), Vec2::new(58.0, 30.0)],
            wide_corridor,
        );
        let north = RoadSpline::new(
            vec![Vec2::new(30.0, 5.0), Vec2::new(30.0, 58.0)],
            narrow_corridor,
        );
        let roads = [
            refit_road_elevation(&east, &height, 0.12, 0.01),
            refit_road_elevation(&north, &height, 0.12, 0.01),
        ];
        let (owner, _, clearance, _) = scatter_road_context(Vec2::new(31.2, 32.0), &roads).unwrap();
        assert_eq!(owner, wide_corridor);
        assert!(
            clearance < 0.0,
            "the narrower road still owns its drive lane"
        );

        let (height, roadside) = grade_terrain_with_roads(&height, &roads, None);
        let output = generate_corridor_scatter(&height, &roadside, &roads, 93);
        let pcg = to_pcg_points(&output.scatter_points);
        assert!(!pcg.is_empty());
        for point in pcg {
            let position = Vec2::new(point.position.x, point.position.z);
            for road in &roads {
                let sample = road.closest_sample(position).unwrap();
                assert!(
                    sample.signed_dist.abs() > road.profile.roadway_edge() + point.bounds_radius
                );
            }
        }
    }

    #[test]
    fn authored_gravel_anchors_follow_wheel_paths_and_refined_support() {
        use crate::roads::authored::cook_authored_road;
        use crate::schema::RoadSpec;

        let height = HeightField::new(64, 48, Vec2::ZERO, 1.0).unwrap();
        let spec = RoadSpec {
            points_m: vec![[10.0, 0.0, 24.0], [53.0, 0.0, 24.0]],
            seed: 73,
            ..RoadSpec::default()
        };
        let road = cook_authored_road(&height, &spec).unwrap();
        let output = generate_authored_roadside(&road, spec.seed);
        assert!(!output.scatter_points.is_empty());
        assert!(!output.furniture.is_empty());
        for point in &output.scatter_points {
            let xz = Vec2::new(point.position.x, point.position.z);
            assert_eq!(Some(point.position.y), road.sample_height(xz));
        }
        assert!(
            output
                .decal_anchors
                .iter()
                .all(|decal| decal.kind != RoadsideDecalKind::CrackTarSeam)
        );
        let mut wheel_anchor_with_refined_height = false;
        for decal in output
            .decal_anchors
            .iter()
            .filter(|decal| decal.kind == RoadsideDecalKind::TireWear)
        {
            let xz = Vec2::new(decal.position.x, decal.position.z);
            assert_eq!(Some(decal.position.y), road.sample_height(xz));
            assert!(decal.normal.dot(decal.tangent).abs() < 1e-5);
            let sample = road.centerline.closest_sample(xz).unwrap();
            assert!((sample.signed_dist.abs() - road.wheel_offset_m).abs() < 1e-5);
            let coarse_height = road.surface.sample_bilinear(xz);
            wheel_anchor_with_refined_height |= (coarse_height - decal.position.y).abs() > 0.001;
        }
        assert!(wheel_anchor_with_refined_height);
    }

    #[test]
    fn roadside_wetness_models_raingame_crown_to_gutter_runoff() {
        let mut hf = HeightField::new(64, 64, Vec2::ZERO, 1.0).unwrap();
        for gz in 0..64 {
            for gx in 0..64 {
                hf.set(gx, gz, if gz >= 32 { 12.0 } else { 9.5 });
            }
        }
        let profile = RoadWidthProfile::default();
        let road = GradedRoadPolyline {
            stations: vec![
                RoadStation {
                    position: Vec2::new(4.0, 32.0),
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
                    position: Vec2::new(60.0, 32.0),
                    tangent: Vec2::X,
                    arc_length: 56.0,
                    elevation: 10.0,
                    ground_elevation: 10.0,
                    grade: 0.0,
                    curvature: 0.0,
                    superelevation_rad: 0.0,
                    structure: RoadStructureTag::Normal,
                },
            ],
            profile,
            total_length: 56.0,
            max_grade: 0.12,
            max_v_curvature: 0.01,
        };
        let (graded, rf) = grade_terrain_with_roads(&hf, std::slice::from_ref(&road), None);

        let dry = roadside_wetness_sample(
            Vec2::new(32.0, 32.0),
            &graded,
            &rf,
            std::slice::from_ref(&road),
            0.0,
            1.0,
        );
        assert_eq!(dry.depth, 0.0);
        assert_eq!(dry.wetness, 0.0);

        let crown = roadside_wetness_sample(
            Vec2::new(32.0, 32.0),
            &graded,
            &rf,
            std::slice::from_ref(&road),
            0.9,
            1.0,
        );
        let curb = roadside_wetness_sample(
            Vec2::new(32.0, 36.2),
            &graded,
            &rf,
            std::slice::from_ref(&road),
            0.9,
            1.0,
        );
        let ditch = roadside_wetness_sample(
            Vec2::new(32.0, 39.5),
            &graded,
            &rf,
            std::slice::from_ref(&road),
            0.9,
            1.0,
        );

        assert!(
            curb.depth > crown.depth,
            "curb water film {} > crown {}",
            curb.depth,
            crown.depth
        );
        assert!(
            ditch.depth > curb.depth,
            "ditch depth {} > curb {}",
            ditch.depth,
            curb.depth
        );
        assert!(ditch.wetness >= curb.wetness);
        assert!(
            curb.flow.y > 0.0,
            "crown runoff on +Z side should flow toward +Z ditch, got {:?}",
            curb.flow
        );
        assert!(ditch.normal.is_normalized());

        // -Z side of crown flows toward -Z curb (`flow.y < 0`), and NaN/negative rain returns dry.
        let south_curb = roadside_wetness_sample(
            Vec2::new(32.0, 27.8),
            &graded,
            &rf,
            std::slice::from_ref(&road),
            0.9,
            1.0,
        );
        assert!(south_curb.flow.y < 0.0);
        let invalid_rain =
            roadside_wetness_sample(Vec2::new(32.0, 32.0), &graded, &rf, &[road], f32::NAN, 1.0);
        assert_eq!(invalid_rain.depth, 0.0);
        assert_eq!(invalid_rain.wetness, 0.0);
    }

    #[test]
    fn edge_cases_and_pcg_conversion_metadata_are_consistent() {
        let hf = HeightField::new(16, 16, Vec2::ZERO, 1.0).unwrap();
        let rf_mismatch = RoadsideField::new(8, 8).unwrap();
        assert_eq!(
            generate_roadside_scatter(&hf, &rf_mismatch, &[], 99),
            RoadsideEcologyOutput::default()
        );

        let prof_from_graph = RoadWidthProfile::from(&crate::roads::RoadNetworkConfig::default());
        assert_eq!(prof_from_graph.roadway_half_width, 4.5);

        let pts = vec![
            ScatterPoint {
                position: Vec3::new(10.0, 2.0, 20.0),
                normal: Vec3::new(0.0, 1.0, 0.0),
                scale: 1.2,
                yaw_rad: 0.5,
                kind_id: KIND_CRACK_WEED,
                density_weight: 0.8,
            },
            ScatterPoint {
                position: Vec3::new(25.0, 5.0, 40.0),
                normal: Vec3::new(0.6, 0.8, 0.0),
                scale: 1.0,
                yaw_rad: 1.0,
                kind_id: KIND_WILDERNESS_TREE,
                density_weight: 1.0,
            },
        ];
        let pcg = to_pcg_points(&pts);
        assert_eq!(pcg.len(), 2);
        assert_eq!(pcg[0].biome_tag, "roadside_crack_weed");
        assert!(pcg[0].steepness.abs() < 1e-4);
        assert_eq!(pcg[1].biome_tag, "wilderness_tree");
        assert!(pcg[1].steepness > 0.5);
        assert!(pcg[1].bounds_radius > pcg[0].bounds_radius);
        assert_ne!(pcg[0].seed, pcg[1].seed);
        assert_eq!(
            RoadsideScatterKind::from_kind_id(KIND_DITCH_REED_FERN),
            Some(RoadsideScatterKind::DitchReedFern)
        );
        assert_eq!(RoadsideScatterKind::from_kind_id(9999), None);
    }
}
