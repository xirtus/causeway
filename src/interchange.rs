// SPDX-License-Identifier: MPL-2.0

//! Metric divided-road diamond with separate grade-separated support owners.
//! The same indexed triangles drive rendering and wheel queries.

use std::collections::BTreeMap;

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::road_family::{Paint, RoadFamily};

const MAIN_END: f32 = 650.0;
const CONNECTOR_END: f32 = 200.0;
const RAMP_SEAM: f32 = 268.0;
const EXIT_GORE_LENGTH: f32 = 28.0;
const EXIT_GORE_HALF: f32 = 0.62;
const EDGE_PAINT_INSET: f32 = 0.07;
const TAPER_EDGE: f32 = 462.0;
const TAPER_FULL: f32 = 308.0;
const COLLECTOR_HALF: f32 = 5.6;
const COLLECTOR_LANE: f32 = 1.8;
const RAMP_PORTAL: f32 = 122.0;
const SPAN_HEIGHT: f32 = 6.5;
const SUPPORT_PITCH: f32 = 1.0;
const BIN_PITCH: f32 = 6.0;
const SHOULDER_STEPS: usize = 8;
const RUMBLE_INNER: f32 = 0.09;
const RUMBLE_OUTER: f32 = 0.20;
const RUMBLE_PITCH_M: f32 = 0.75;
const RUMBLE_DEPTH_M: f32 = 0.017;
const SHELF_END: f32 = 0.58;
const LIP_END: f32 = 0.62;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InterchangeSpec {
    pub family: RoadFamily,
    pub origin_m: Vec3,
    /// Positive angles rotate local +X towards world +Z.
    pub heading_rad: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupportId {
    Eastbound,
    Westbound,
    EastExit,
    WestExit,
    EastEntry,
    WestEntry,
    Overpass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteId {
    EastboundThrough,
    WestboundThrough,
    EastboundExit,
    WestboundExit,
    EastboundEntry,
    WestboundEntry,
    Overpass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaneId {
    pub support: SupportId,
    pub ordinal: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConnectionKind {
    Diverge,
    Merge,
    Junction,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LaneConnection {
    pub from: LaneId,
    pub to: LaneId,
    pub kind: ConnectionKind,
    pub position_m: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RouteKnot {
    pub position_m: Vec3,
    pub speed_mps: f32,
    pub support: SupportId,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InterchangeRoute {
    pub id: RouteId,
    pub knots: Vec<RouteKnot>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct InterchangeMarking {
    pub paint: Paint,
    pub vertices: Vec<Vec3>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct InterchangeSurface {
    pub id: SupportId,
    pub vertices: Vec<Vec3>,
    pub indices: Vec<u32>,
    /// One value per vertex. Lane paving is 1 and the coarse shoulder is 0.
    pub pavement_weights: Vec<f32>,
    pub markings: Vec<InterchangeMarking>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupportHit {
    pub id: SupportId,
    pub position_m: Vec3,
    pub normal: Vec3,
}

/// Mainline right shoulder dimensions. Lateral dimensions other than the lane
/// edge are measured outward from the edge, on both carriageways.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ShoulderProfile {
    /// Positive local distance from the center of the divided median.
    pub outer_lane_edge_m: f32,
    pub total_width_m: f32,
    pub rumble_center_m: f32,
    pub rumble_full_depth_m: [f32; 2],
    pub rumble_depth_m: f32,
    pub rumble_pitch_m: f32,
    pub paved_shelf_m: f32,
    pub pavement_lip_end_m: f32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum InterchangeError {
    #[error("interchanges require the divided highway or freeway family")]
    UnsupportedFamily,
    #[error("the interchange origin or heading is non-finite")]
    InvalidPose,
    #[error("a declared route did not land on its road surface")]
    MissingRouteSupport,
}

#[derive(Debug)]
pub struct CookedInterchange {
    pub surfaces: Vec<InterchangeSurface>,
    pub routes: Vec<InterchangeRoute>,
    pub connections: Vec<LaneConnection>,
    /// Lane count on each through carriageway, excluding the auxiliary lane.
    pub through_lanes_per_direction: u8,
    pub shoulder: ShoulderProfile,
    bins: BTreeMap<[i32; 2], Vec<[usize; 2]>>,
}

#[derive(Clone, Copy)]
struct Layout {
    origin: Vec3,
    rotation: Vec2,
    lanes: u8,
    width: f32,
    shoulder: f32,
    median: f32,
    through_speed: f32,
}

#[derive(Clone, Copy)]
enum Travel {
    East,
    West,
}

impl Travel {
    fn sign(self) -> f32 {
        match self {
            Self::East => 1.0,
            Self::West => -1.0,
        }
    }

    fn place(self, u: f32, q: f32, y: f32) -> Vec3 {
        Vec3::new(self.sign() * u, y, -self.sign() * q)
    }

    fn main(self) -> SupportId {
        match self {
            Self::East => SupportId::Eastbound,
            Self::West => SupportId::Westbound,
        }
    }

    fn ramp(self, exit: bool) -> SupportId {
        match (self, exit) {
            (Self::East, true) => SupportId::EastExit,
            (Self::West, true) => SupportId::WestExit,
            (Self::East, false) => SupportId::EastEntry,
            (Self::West, false) => SupportId::WestEntry,
        }
    }

    fn route(self, exit: Option<bool>) -> RouteId {
        match (self, exit) {
            (Self::East, None) => RouteId::EastboundThrough,
            (Self::West, None) => RouteId::WestboundThrough,
            (Self::East, Some(true)) => RouteId::EastboundExit,
            (Self::West, Some(true)) => RouteId::WestboundExit,
            (Self::East, Some(false)) => RouteId::EastboundEntry,
            (Self::West, Some(false)) => RouteId::WestboundEntry,
        }
    }
}

impl CookedInterchange {
    pub fn cook(spec: InterchangeSpec) -> Result<Self, InterchangeError> {
        let (lanes, width, shoulder, median) = spec
            .family
            .interchange_dimensions()
            .ok_or(InterchangeError::UnsupportedFamily)?;
        if !spec.origin_m.is_finite() || !spec.heading_rad.is_finite() {
            return Err(InterchangeError::InvalidPose);
        }
        let layout = Layout {
            origin: spec.origin_m,
            rotation: Vec2::from_angle(spec.heading_rad),
            lanes,
            width,
            shoulder,
            median: median * 0.5,
            through_speed: if lanes == 3 { 33.3 } else { 29.2 },
        };
        let mut surfaces = Vec::new();
        let mut connections = Vec::new();
        for travel in [Travel::East, Travel::West] {
            surfaces.push(layout.main_surface(travel));
            for exit in [true, false] {
                surfaces.push(layout.ramp_surface(travel, exit));
                connections.extend(layout.ramp_connections(travel, exit));
            }
        }
        surfaces.push(layout.collector_surface());
        let mut result = Self {
            bins: index_surfaces(&surfaces),
            surfaces,
            routes: Vec::new(),
            connections,
            through_lanes_per_direction: lanes,
            shoulder: ShoulderProfile {
                outer_lane_edge_m: layout.lane_edge(),
                total_width_m: shoulder,
                rumble_center_m: (RUMBLE_INNER + RUMBLE_OUTER) * 0.5 * shoulder,
                rumble_full_depth_m: [RUMBLE_INNER * shoulder, RUMBLE_OUTER * shoulder],
                rumble_depth_m: RUMBLE_DEPTH_M,
                rumble_pitch_m: RUMBLE_PITCH_M,
                paved_shelf_m: SHELF_END * shoulder,
                pavement_lip_end_m: LIP_END * shoulder,
            },
        };
        for travel in [Travel::East, Travel::West] {
            result
                .routes
                .push(layout.make_route(&result, travel, None)?);
            for exit in [true, false] {
                result
                    .routes
                    .push(layout.make_route(&result, travel, Some(exit))?);
            }
        }
        let points = walk(-189.0, 189.0, 1.0).map(|z| {
            let x = COLLECTOR_LANE;
            (
                Vec3::new(x, collector_height(x, z), z),
                17.0,
                SupportId::Overpass,
            )
        });
        result
            .routes
            .push(layout.finish_route(&result, RouteId::Overpass, points)?);
        Ok(result)
    }

    /// Highest drivable triangle at XZ at or below an explicit Y ceiling.
    /// A low ceiling under the collector cannot pick the upper bridge deck.
    pub fn sample_below(&self, xz: Vec2, ceiling_m: f32) -> Option<SupportHit> {
        if !xz.is_finite() || ceiling_m.is_nan() {
            return None;
        }
        let mut best: Option<SupportHit> = None;
        for &[surface_index, first_index] in self.bins.get(&bin(xz))? {
            let surface = &self.surfaces[surface_index];
            let [a, b, c] = [0, 1, 2]
                .map(|offset| surface.vertices[surface.indices[first_index + offset] as usize]);
            let ab = b.xz() - a.xz();
            let ac = c.xz() - a.xz();
            let det = ab.perp_dot(ac);
            if det.abs() < 1e-6 {
                continue;
            }
            let rel = xz - a.xz();
            let u = rel.perp_dot(ac) / det;
            let v = ab.perp_dot(rel) / det;
            if u < -0.00001 || v < -0.00001 || u + v > 1.00001 {
                continue;
            }
            let y = a.y + u * (b.y - a.y) + v * (c.y - a.y);
            if y <= ceiling_m && best.is_none_or(|hit| y > hit.position_m.y) {
                best = Some(SupportHit {
                    id: surface.id,
                    position_m: Vec3::new(xz.x, y, xz.y),
                    normal: (b - a).cross(c - a).normalize_or(Vec3::Y),
                });
            }
        }
        best
    }
}

impl Layout {
    fn transform(self, p: Vec3) -> Vec3 {
        let xz = self.rotation.rotate(p.xz());
        self.origin + Vec3::new(xz.x, p.y, xz.y)
    }

    fn lane_edge(self) -> f32 {
        self.median + self.shoulder + f32::from(self.lanes) * self.width
    }

    fn main_height(self, travel: Travel, u: f32, q: f32) -> f32 {
        let x = travel.sign() * u;
        0.34 * (x / 190.0).sin() - (q - self.median) * 0.022
    }

    fn aux(self, u: f32) -> f32 {
        smoother((TAPER_EDGE - u.abs()) / (TAPER_EDGE - TAPER_FULL)) * self.width
    }

    fn ramp_inner(self, t: f32) -> f32 {
        self.lane_edge() + (RAMP_PORTAL - self.width * 0.5 - self.lane_edge()) * smoother(t)
    }

    fn main_shoulder(self, u: f32, aux: bool) -> f32 {
        if aux {
            return self.shoulder;
        }
        let progress = (RAMP_SEAM - u.abs()) / (RAMP_SEAM - COLLECTOR_HALF);
        (self.ramp_inner(progress) - self.lane_edge()).clamp(0.0, self.shoulder)
    }

    fn exit_gore_half(u: f32) -> f32 {
        let split = u + RAMP_SEAM;
        let open = smoother((split + EXIT_GORE_LENGTH) / EXIT_GORE_LENGTH);
        let close = smoother(split / 15.0);
        EDGE_PAINT_INSET + (EXIT_GORE_HALF - EDGE_PAINT_INSET) * open * (1.0 - close)
    }

    fn main_surface(self, travel: Travel) -> InterchangeSurface {
        let mut surface = surface(travel.main());
        let pave = |u, q| self.transform(travel.place(u, q, self.main_height(travel, u, q)));
        for (start, end, has_aux) in [
            (-MAIN_END, -RAMP_SEAM, true),
            (-RAMP_SEAM, RAMP_SEAM, false),
            (RAMP_SEAM, MAIN_END, true),
        ] {
            let mut prior = None;
            let mut shoulder = Vec::new();
            for u in walk(start, end, SUPPORT_PITCH) {
                let mut row = vec![(self.median, 0.0), (self.median + self.shoulder, 1.0)];
                for lane in 1..=self.lanes {
                    let q = self.median + self.shoulder + f32::from(lane) * self.width;
                    row.push((q - self.width * 0.5, 1.0));
                    row.push((q, 1.0));
                }
                let aux_width = if has_aux { self.aux(u) } else { 0.0 };
                let outer = self.lane_edge() + aux_width;
                row.extend([(self.lane_edge() + aux_width * 0.5, 1.0), (outer, 1.0)]);
                let index = append_row(
                    &mut surface,
                    row.into_iter().map(|(q, weight)| (pave(u, q), weight)),
                );
                join_row(&mut surface, &mut prior, index);
                let strength = if has_aux {
                    smoother((u.abs() - TAPER_EDGE - 1.0) / 12.0)
                } else {
                    smoother((RAMP_SEAM - 55.0 - u.abs()) / 14.0)
                };
                shoulder.push(ShoulderSection {
                    station_m: u,
                    edge: pave(u, outer),
                    verge: pave(u, outer + self.main_shoulder(u, has_aux)),
                    strength,
                });
            }
            append_shoulder(&mut surface, &shoulder, false);
        }
        let inner = self.median + self.shoulder;
        line(
            &mut surface,
            Paint::Yellow,
            -MAIN_END,
            MAIN_END,
            None,
            |_| (inner + 0.07, 0.13),
            pave,
        );
        for lane in 1..self.lanes {
            let q = inner + f32::from(lane) * self.width;
            line(
                &mut surface,
                Paint::White,
                -MAIN_END,
                MAIN_END,
                Some((3.0, 9.0)),
                |_| (q, 0.13),
                pave,
            );
        }
        for (start, end, has_aux) in [
            (-MAIN_END, -RAMP_SEAM, true),
            (-RAMP_SEAM, RAMP_SEAM, false),
            (RAMP_SEAM, MAIN_END, true),
        ] {
            line(
                &mut surface,
                Paint::White,
                start,
                end,
                None,
                |u| {
                    let aux = if has_aux { self.aux(u) } else { 0.0 };
                    let inset = if has_aux {
                        EDGE_PAINT_INSET
                    } else {
                        Self::exit_gore_half(u)
                    };
                    (self.lane_edge() + aux - inset, 0.13)
                },
                pave,
            );
        }
        let gore_start = -RAMP_SEAM - EXIT_GORE_LENGTH;
        for (from, to) in [(-TAPER_EDGE, gore_start), (RAMP_SEAM, TAPER_EDGE)] {
            line(
                &mut surface,
                Paint::White,
                from,
                to,
                Some((2.1, 3.5)),
                |u| {
                    (
                        self.lane_edge(),
                        if self.aux(u) > 0.35 { 0.13 } else { 0.0 },
                    )
                },
                pave,
            );
        }
        for side in [-1.0, 1.0] {
            line(
                &mut surface,
                Paint::White,
                gore_start,
                -RAMP_SEAM,
                None,
                |u| (self.lane_edge() + side * Self::exit_gore_half(u), 0.13),
                pave,
            );
        }
        let mut chevrons = InterchangeMarking {
            paint: Paint::White,
            vertices: Vec::new(),
            indices: Vec::new(),
        };
        let center = self.lane_edge();
        for from_split in [18.0, 13.0, 8.0, 3.0] {
            let u = -RAMP_SEAM - from_split;
            let arm = Self::exit_gore_half(u - 0.7) - 0.09;
            let first = chevrons.vertices.len();
            for (du, dq) in [
                (0.7, 0.0),
                (-0.7, -arm),
                (-0.43, -arm),
                (0.97, 0.0),
                (-0.43, arm),
                (-0.7, arm),
            ] {
                chevrons
                    .vertices
                    .push(pave(u + du, center + dq) + Vec3::Y * 0.008);
            }
            for face in [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]] {
                triangle(
                    &chevrons.vertices,
                    &mut chevrons.indices,
                    face.map(|i| first + i),
                );
            }
        }
        surface.markings.push(chevrons);
        surface
    }

    fn ramp_t(self, u: f32) -> f32 {
        ((RAMP_SEAM - u.abs()) / (RAMP_SEAM - COLLECTOR_HALF)).clamp(0.0, 1.0)
    }

    fn ramp_height(self, travel: Travel, u: f32, q: f32) -> f32 {
        let local = travel.place(u, q, 0.0);
        let approach = self.main_height(travel, u, q.min(self.lane_edge() + 2.0 * self.width));
        let terminal = collector_height(COLLECTOR_HALF, local.z);
        let t = smoother(self.ramp_t(u));
        approach * (1.0 - t) + terminal * t
    }

    fn ramp_surface(self, travel: Travel, exit: bool) -> InterchangeSurface {
        let mut surface = surface(travel.ramp(exit));
        let (start, end) = if exit {
            (-RAMP_SEAM, -COLLECTOR_HALF)
        } else {
            (COLLECTOR_HALF, RAMP_SEAM)
        };
        let pave = |u, q| self.transform(travel.place(u, q, self.ramp_height(travel, u, q)));
        let mut prior = None;
        let mut shoulder = Vec::new();
        for u in walk(start, end, SUPPORT_PITCH) {
            let q = self.ramp_inner(self.ramp_t(u));
            let outer = q + self.width;
            let row = [q, q + 0.5 * self.width, outer];
            let index = append_row(&mut surface, row.into_iter().map(|q| (pave(u, q), 1.0)));
            join_row(&mut surface, &mut prior, index);
            shoulder.push(ShoulderSection {
                station_m: u,
                edge: pave(u, outer),
                verge: pave(u, outer + self.shoulder),
                strength: smoother((u.abs() - COLLECTOR_HALF - 23.0) / 15.0)
                    * smoother((RAMP_SEAM - 28.0 - u.abs()) / 20.0),
            });
        }
        append_shoulder(&mut surface, &shoulder, false);
        for inner in [true, false] {
            line(
                &mut surface,
                Paint::White,
                start,
                end,
                None,
                |u| {
                    let inset = if inner && exit {
                        Self::exit_gore_half(u)
                    } else if inner {
                        EDGE_PAINT_INSET
                    } else {
                        self.width - EDGE_PAINT_INSET
                    };
                    (self.ramp_inner(self.ramp_t(u)) + inset, 0.13)
                },
                pave,
            );
        }
        surface
    }

    fn collector_surface(self) -> InterchangeSurface {
        let mut surface = surface(SupportId::Overpass);
        let pave = |z, x| self.transform(Vec3::new(x, collector_height(x, z), z));
        let mut prior = None;
        for z in walk(-CONNECTOR_END, CONNECTOR_END, SUPPORT_PITCH) {
            let row = [-3.6, -1.8, 0.0, 1.8, 3.6];
            let index = append_row(&mut surface, row.into_iter().map(|x| (pave(z, x), 1.0)));
            join_row(&mut surface, &mut prior, index);
        }
        for side in [-1.0, 1.0] {
            let shoulder = walk(-CONNECTOR_END, CONNECTOR_END, SUPPORT_PITCH)
                .map(|z| ShoulderSection {
                    station_m: z,
                    edge: pave(z, side * 3.6),
                    verge: pave(z, side * COLLECTOR_HALF),
                    // Keep the elevated span, crossing junctions and tunnel approaches planar.
                    strength: smoother((z.abs() - 42.0) / 12.0)
                        * smoother(((z.abs() - RAMP_PORTAL).abs() - 12.0) / 9.0)
                        * smoother((167.0 - z.abs()) / 12.0),
                })
                .collect::<Vec<_>>();
            append_shoulder(&mut surface, &shoulder, side < 0.0);
        }
        line(
            &mut surface,
            Paint::Yellow,
            -CONNECTOR_END,
            CONNECTOR_END,
            Some((2.8, 5.2)),
            |_| (0.0, 0.13),
            pave,
        );
        let mouth_half = self.width * 0.5 + 0.55;
        for offset in [-3.5, 3.5] {
            for (start, end) in [
                (-CONNECTOR_END, -RAMP_PORTAL - mouth_half),
                (-RAMP_PORTAL + mouth_half, RAMP_PORTAL - mouth_half),
                (RAMP_PORTAL + mouth_half, CONNECTOR_END),
            ] {
                line(
                    &mut surface,
                    Paint::White,
                    start,
                    end,
                    None,
                    |_| (offset, 0.13),
                    pave,
                );
            }
        }
        surface
    }

    fn ramp_connections(self, travel: Travel, exit: bool) -> [LaneConnection; 2] {
        let main = LaneId {
            support: travel.main(),
            ordinal: self.lanes - 1,
        };
        let ramp = LaneId {
            support: travel.ramp(exit),
            ordinal: 0,
        };
        let collector = LaneId {
            support: SupportId::Overpass,
            ordinal: u8::from(matches!(travel, Travel::West) == exit),
        };
        let (u, gate_u) = if exit {
            (-RAMP_SEAM, -COLLECTOR_HALF)
        } else {
            (RAMP_SEAM, COLLECTOR_HALF)
        };
        let q = self.lane_edge() + self.width * 0.5;
        let freeway = self.transform(travel.place(u, q, self.main_height(travel, u, q)));
        let crossroad = travel.place(gate_u, RAMP_PORTAL, 0.0);
        let junction = self.transform(crossroad.with_y(collector_height(crossroad.x, crossroad.z)));
        if exit {
            [
                LaneConnection {
                    from: main,
                    to: ramp,
                    kind: ConnectionKind::Diverge,
                    position_m: freeway,
                },
                LaneConnection {
                    from: ramp,
                    to: collector,
                    kind: ConnectionKind::Junction,
                    position_m: junction,
                },
            ]
        } else {
            [
                LaneConnection {
                    from: collector,
                    to: ramp,
                    kind: ConnectionKind::Junction,
                    position_m: junction,
                },
                LaneConnection {
                    from: ramp,
                    to: main,
                    kind: ConnectionKind::Merge,
                    position_m: freeway,
                },
            ]
        }
    }

    fn make_route(
        self,
        cooked: &CookedInterchange,
        travel: Travel,
        exit: Option<bool>,
    ) -> Result<InterchangeRoute, InterchangeError> {
        let id = travel.route(exit);
        let main_q = self.lane_edge() - self.width * 0.5;
        let main = |u, q, speed| {
            (
                travel.place(u, q, self.main_height(travel, u, q)),
                speed,
                travel.main(),
            )
        };
        let Some(exit) = exit else {
            return self.finish_route(
                cooked,
                id,
                walk(-622.0, 622.0, 1.0).map(|u| main(u, main_q, self.through_speed)),
            );
        };
        let ramp = |u, speed| {
            let q = self.ramp_inner(self.ramp_t(u)) + self.width * 0.5;
            (
                travel.place(u, q, self.ramp_height(travel, u, q)),
                speed,
                travel.ramp(exit),
            )
        };
        let collector = |u, q, speed| {
            let p = travel.place(u, q, 0.0);
            (
                p.with_y(collector_height(p.x, p.z)),
                speed,
                SupportId::Overpass,
            )
        };
        let turning_radius = COLLECTOR_HALF - COLLECTOR_LANE;
        let mut route = Vec::new();
        if exit {
            route.extend(walk(-620.0, -RAMP_SEAM - 0.02, 1.0).map(|u| {
                let move_over = smoother((u + 360.0) / 84.0);
                let speed = self.through_speed
                    + (24.5 - self.through_speed) * smoother((u + 454.0) / 180.0);
                main(u, main_q + self.width * move_over, speed)
            }));
            route.extend(
                walk(-RAMP_SEAM + 0.02, -COLLECTOR_HALF - 0.02, 0.9).map(|u| {
                    let t = self.ramp_t(u);
                    let speed = if t < 0.60 {
                        24.5 - 7.0 * t / 0.60
                    } else {
                        17.5 - 13.2 * (t - 0.60) / 0.40
                    };
                    ramp(u, speed)
                }),
            );
            for theta in walk(0.004, std::f32::consts::FRAC_PI_2, 0.10) {
                route.push(collector(
                    -COLLECTOR_HALF + turning_radius * theta.sin(),
                    RAMP_PORTAL + turning_radius * (1.0 - theta.cos()),
                    4.3,
                ));
            }
            route.extend(
                walk(RAMP_PORTAL + turning_radius + 0.4, 173.0, 1.0).map(|q| {
                    collector(-COLLECTOR_LANE, q, 4.3 + 7.7 * smoother((q - 126.0) / 40.0))
                }),
            );
        } else {
            route.extend(
                walk(170.0, RAMP_PORTAL + turning_radius + 0.4, 1.0).map(|q| {
                    collector(COLLECTOR_LANE, q, 4.3 + 5.0 * smoother((q - 126.0) / 38.0))
                }),
            );
            for theta in walk(0.0, std::f32::consts::FRAC_PI_2 - 0.004, 0.10) {
                route.push(collector(
                    COLLECTOR_HALF - turning_radius * theta.cos(),
                    RAMP_PORTAL + turning_radius * (1.0 - theta.sin()),
                    4.3,
                ));
            }
            route.extend(walk(COLLECTOR_HALF + 0.02, RAMP_SEAM - 0.02, 0.9).map(|u| {
                let speed = 4.3 + 20.2 * (1.0 - self.ramp_t(u)).sqrt();
                ramp(u, speed)
            }));
            route.extend(walk(RAMP_SEAM + 0.02, 620.0, 1.0).map(|u| {
                let move_in = smoother((u - 280.0) / 84.0);
                let speed = 24.5 + (self.through_speed - 24.5) * smoother((u - RAMP_SEAM) / 140.0);
                main(u, main_q + self.width * (1.0 - move_in), speed)
            }));
        }
        self.finish_route(cooked, id, route)
    }

    fn finish_route(
        self,
        cooked: &CookedInterchange,
        id: RouteId,
        points: impl IntoIterator<Item = (Vec3, f32, SupportId)>,
    ) -> Result<InterchangeRoute, InterchangeError> {
        let knots = points
            .into_iter()
            .map(|(point, speed_mps, support)| {
                let world = self.transform(point);
                let hit = cooked
                    .sample_below(world.xz(), world.y + 0.25)
                    .filter(|hit| hit.id == support)
                    .ok_or(InterchangeError::MissingRouteSupport)?;
                Ok(RouteKnot {
                    position_m: hit.position_m,
                    speed_mps,
                    support,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(InterchangeRoute { id, knots })
    }
}

fn smoother(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
}

fn collector_height(x: f32, z: f32) -> f32 {
    // Constant basic grade with rounded starts and ends. The 19 m vertical
    // transitions bound the descending approach grade without kinking the deck.
    let distance = (z.abs() - 36.0).clamp(0.0, 121.0);
    let easing = 19.0;
    let drop_run = if distance < easing {
        distance * distance / (2.0 * easing)
    } else if distance > 121.0 - easing {
        let remaining = 121.0 - distance;
        121.0 - easing - remaining * remaining / (2.0 * easing)
    } else {
        distance - easing * 0.5
    };
    SPAN_HEIGHT * (1.0 - drop_run / (121.0 - easing))
        + 0.045 * (1.0 - (x / COLLECTOR_HALF).abs()).max(0.0)
}

fn walk(start: f32, end: f32, pitch: f32) -> impl Iterator<Item = f32> {
    let count = ((end - start).abs() / pitch).ceil().max(1.0) as usize;
    (0..=count).map(move |i| {
        if i == count {
            end
        } else {
            start + (end - start) * (i as f32 / count as f32)
        }
    })
}

fn surface(id: SupportId) -> InterchangeSurface {
    InterchangeSurface {
        id,
        vertices: Vec::new(),
        indices: Vec::new(),
        pavement_weights: Vec::new(),
        markings: Vec::new(),
    }
}

#[derive(Clone, Copy)]
struct ShoulderSection {
    station_m: f32,
    edge: Vec3,
    verge: Vec3,
    strength: f32,
}

fn append_shoulder(
    surface: &mut InterchangeSurface,
    sections: &[ShoulderSection],
    verge_first: bool,
) {
    let mut previous = None;
    let mut previous_detail = false;
    for [start, end] in sections.array_windows() {
        let detailed = start.strength > 0.0 || end.strength > 0.0;
        if previous.is_none() || previous_detail != detailed {
            previous = Some(append_shoulder_row(surface, *start, detailed, verge_first));
        }
        let count = if detailed { SHOULDER_STEPS } else { 1 };
        for step in 1..=count {
            let row = if step == count {
                *end
            } else {
                let t = step as f32 / count as f32;
                ShoulderSection {
                    station_m: start.station_m + t * (end.station_m - start.station_m),
                    edge: start.edge.lerp(end.edge, t),
                    verge: start.verge.lerp(end.verge, t),
                    strength: start.strength + t * (end.strength - start.strength),
                }
            };
            let index = append_shoulder_row(surface, row, detailed, verge_first);
            join_row(surface, &mut previous, index);
        }
        previous_detail = detailed;
    }
}

fn append_shoulder_row(
    surface: &mut InterchangeSurface,
    row: ShoulderSection,
    detailed: bool,
    verge_first: bool,
) -> [usize; 2] {
    const RUMBLE_START: f32 = 0.055;
    const RUMBLE_END: f32 = 0.24;
    let columns: &[f32] = if detailed {
        &[
            0.0,
            RUMBLE_START,
            RUMBLE_INNER,
            RUMBLE_OUTER,
            RUMBLE_END,
            SHELF_END,
            LIP_END,
            0.76,
            1.0,
        ]
    } else {
        &[0.0, 1.0]
    };
    let width = row.edge.xz().distance(row.verge.xz());
    let station = row.station_m;
    let phase = std::f32::consts::TAU * (station.rem_euclid(RUMBLE_PITCH_M) / RUMBLE_PITCH_M);
    let groove = RUMBLE_DEPTH_M * (0.5 + 0.5 * phase.cos()).powi(3);
    append_row(
        surface,
        (0..columns.len()).map(|index| {
            let fraction = if verge_first {
                columns[columns.len() - index - 1]
            } else {
                columns[index]
            };
            let mut point = row.edge.lerp(row.verge, fraction);
            let rumble_mask = smoother((fraction - RUMBLE_START) / (RUMBLE_INNER - RUMBLE_START))
                * smoother((RUMBLE_END - fraction) / (RUMBLE_END - RUMBLE_OUTER));
            let lip = 0.042 * smoother((fraction - SHELF_END) / (LIP_END - SHELF_END));
            let camber = width * (0.023 * fraction + 0.048 * (fraction - LIP_END).max(0.0));
            let roughness = smoother((fraction - LIP_END) / 0.14)
                * (0.017 * (station * 3.17 + fraction * 12.3).sin()
                    + 0.012 * (station * 10.1 - fraction * 31.7).sin());
            point.y += row.strength * (roughness - camber - lip - rumble_mask * groove);
            let paved = 1.0 - smoother((fraction - SHELF_END) / (0.76 - SHELF_END));
            let legacy_weight = 1.0 - fraction;
            let weight = legacy_weight + row.strength * (paved - legacy_weight);
            (point, weight)
        }),
    )
}

fn append_row(
    surface: &mut InterchangeSurface,
    row: impl IntoIterator<Item = (Vec3, f32)>,
) -> [usize; 2] {
    let start = surface.vertices.len();
    for (p, weight) in row {
        surface.vertices.push(p);
        surface.pavement_weights.push(weight);
    }
    [start, surface.vertices.len() - start]
}

fn join_row(
    surface: &mut InterchangeSurface,
    previous: &mut Option<[usize; 2]>,
    current: [usize; 2],
) {
    if let Some([a, count]) = *previous {
        debug_assert_eq!(count, current[1]);
        let b = current[0];
        for col in 0..count - 1 {
            triangle(
                &surface.vertices,
                &mut surface.indices,
                [a + col, b + col, a + col + 1],
            );
            triangle(
                &surface.vertices,
                &mut surface.indices,
                [a + col + 1, b + col, b + col + 1],
            );
        }
    }
    *previous = Some(current);
}

fn triangle(vertices: &[Vec3], indices: &mut Vec<u32>, mut face: [usize; 3]) {
    let [a, b, c] = face.map(|i| vertices[i]);
    let y = (b - a).cross(c - a).y;
    if y.abs() <= 1e-6 {
        return;
    }
    if y < 0.0 {
        face.swap(1, 2);
    }
    indices.extend(face.map(|i| i as u32));
}

fn line(
    surface: &mut InterchangeSurface,
    paint: Paint,
    start: f32,
    end: f32,
    dashes: Option<(f32, f32)>,
    cross_section: impl Fn(f32) -> (f32, f32),
    place: impl Fn(f32, f32) -> Vec3,
) {
    let mut mesh = InterchangeMarking {
        paint,
        vertices: Vec::new(),
        indices: Vec::new(),
    };
    let (dash, cycle) = dashes.map_or((end - start, end - start), |(dash, gap)| (dash, dash + gap));
    // Absolute datum keeps dash phase across adjacent mesh batches.
    let mut from = if dashes.is_some() {
        (start / cycle).floor() * cycle
    } else {
        start
    };
    while from < end {
        let lo = from.max(start);
        let hi = (from + dash).min(end);
        if hi > lo {
            let first = mesh.vertices.len();
            for t in walk(lo, hi, 0.55) {
                let (center, width) = cross_section(t);
                for offset in [-width * 0.5, width * 0.5] {
                    mesh.vertices
                        .push(place(t, center + offset) + Vec3::Y * 0.008);
                }
            }
            for a in (first..mesh.vertices.len() - 2).step_by(2) {
                triangle(&mesh.vertices, &mut mesh.indices, [a, a + 2, a + 1]);
                triangle(&mesh.vertices, &mut mesh.indices, [a + 1, a + 2, a + 3]);
            }
        }
        from += cycle;
    }
    if !mesh.indices.is_empty() {
        surface.markings.push(mesh);
    }
}

fn bin(point: Vec2) -> [i32; 2] {
    let cell = (point / BIN_PITCH).floor();
    [cell.x as i32, cell.y as i32]
}

fn index_surfaces(surfaces: &[InterchangeSurface]) -> BTreeMap<[i32; 2], Vec<[usize; 2]>> {
    let mut bins = BTreeMap::<_, Vec<_>>::new();
    for (surface_index, surface) in surfaces.iter().enumerate() {
        for (face_index, face) in surface.indices.chunks_exact(3).enumerate() {
            let [a, b, c] = [face[0], face[1], face[2]].map(|i| surface.vertices[i as usize].xz());
            let [x0, z0] = bin(a.min(b).min(c));
            let [x1, z1] = bin(a.max(b).max(c));
            for z in z0..=z1 {
                for x in x0..=x1 {
                    bins.entry([x, z])
                        .or_default()
                        .push([surface_index, face_index * 3]);
                }
            }
        }
    }
    bins
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cook(family: RoadFamily, origin_m: Vec3, heading_rad: f32) -> CookedInterchange {
        CookedInterchange::cook(InterchangeSpec {
            family,
            origin_m,
            heading_rad,
        })
        .unwrap()
    }

    #[test]
    fn both_families_have_directed_routes_and_a_separate_overpass() {
        for (family, lane_count, speed) in [
            (RoadFamily::DividedHighway, 2, 29.2),
            (RoadFamily::Freeway, 3, 33.3),
        ] {
            let road = cook(family, Vec3::ZERO, 0.0);
            assert_eq!(road.through_lanes_per_direction, lane_count);
            assert_eq!(road.surfaces.len(), 7);
            assert_eq!(road.routes.len(), 7);
            assert_eq!(
                road.connections
                    .iter()
                    .filter(|edge| edge.kind == ConnectionKind::Merge)
                    .count(),
                2
            );
            assert_eq!(
                road.connections
                    .iter()
                    .filter(|edge| edge.kind == ConnectionKind::Diverge)
                    .count(),
                2
            );
            assert_eq!(
                road.connections
                    .iter()
                    .filter(|edge| edge.kind == ConnectionKind::Junction)
                    .count(),
                4
            );
            assert!(
                road.sample_below(Vec2::ZERO, 2.0).is_none(),
                "median is clear"
            );
            for (z, id) in [(-12.0, SupportId::Eastbound), (12.0, SupportId::Westbound)] {
                let low = road.sample_below(Vec2::new(0.0, z), 2.0).unwrap();
                let high = road.sample_below(Vec2::new(0.0, z), 12.0).unwrap();
                assert_eq!(low.id, id);
                assert_eq!(high.id, SupportId::Overpass);
                assert!(high.position_m.y - low.position_m.y > 6.0);
            }
            for route in &road.routes {
                assert!(route.knots.len() >= 300, "{:?}", route.id);
                if matches!(
                    route.id,
                    RouteId::EastboundThrough | RouteId::WestboundThrough
                ) {
                    assert!(route.knots.iter().all(|point| point.speed_mps == speed));
                    assert!(route.knots.first().unwrap().position_m.x.abs() > 600.0);
                    assert!(route.knots.last().unwrap().position_m.x.abs() > 600.0);
                }
                for pair in route.knots.windows(2) {
                    let [a, b] = [pair[0], pair[1]];
                    let dz = b.position_m - a.position_m;
                    assert!(dz.length() < 1.35);
                    assert!(dz.y.abs() < 0.1, "{:?} {a:?} {b:?}", route.id);
                    if a.support != b.support {
                        assert!(
                            road.connections
                                .iter()
                                .any(|edge| edge.from.support == a.support
                                    && edge.to.support == b.support)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn every_rotated_mesh_is_finite_and_aliases_exact_route_support() {
        let origin = Vec3::new(43.25, 18.0, -136.0);
        let road = cook(RoadFamily::Freeway, origin, 0.72);
        for surface in &road.surfaces {
            assert_eq!(surface.vertices.len(), surface.pavement_weights.len());
            assert!(surface.vertices.iter().all(|v| v.is_finite()));
            assert!(!surface.markings.is_empty());
            for triangle in surface.indices.chunks_exact(3) {
                let [a, b, c] =
                    [triangle[0], triangle[1], triangle[2]].map(|i| surface.vertices[i as usize]);
                assert!((b - a).cross(c - a).y > 0.0);
            }
        }
        for route in &road.routes {
            for point in &route.knots {
                let sample = road
                    .sample_below(point.position_m.xz(), point.position_m.y + 0.002)
                    .unwrap();
                assert_eq!(sample.id, point.support);
                assert!(sample.position_m.distance(point.position_m) < 0.00001);
            }
        }
    }

    #[test]
    fn wheel_path_resolves_rumble_and_lip_outside_the_edge_line() {
        for family in [RoadFamily::DividedHighway, RoadFamily::Freeway] {
            let road = cook(family, Vec3::ZERO, 0.0);
            let profile = road.shoulder;
            let (_, _, _, median) = family.interchange_dimensions().unwrap();
            let residual = |station: f32, offset: f32| {
                let q = profile.outer_lane_edge_m + offset;
                let support = road.sample_below(Vec2::new(station, -q), 2.0).unwrap();
                assert_eq!(support.id, SupportId::Eastbound);
                let crown = 0.34 * (station / 190.0).sin() - (q - median * 0.5) * 0.022;
                support.position_m.y - crown
            };
            let groove_station = 120.0;
            let crest_station = groove_station + profile.rumble_pitch_m * 0.5;
            for station in [groove_station, crest_station] {
                assert!(residual(station, -EDGE_PAINT_INSET).abs() < 0.0001);
                assert!(residual(station, -0.9).abs() < 0.0001);
            }
            for offset in [
                profile.rumble_full_depth_m[0],
                profile.rumble_center_m,
                profile.rumble_full_depth_m[1],
            ] {
                let depth = residual(crest_station, offset) - residual(groove_station, offset);
                assert!((depth - profile.rumble_depth_m).abs() < 0.0002, "{depth}");
            }
            assert!(
                residual(crest_station, profile.paved_shelf_m)
                    - residual(crest_station, profile.pavement_lip_end_m)
                    > 0.04
            );
            assert!(residual(crest_station, profile.total_width_m) < -0.08);
            assert!(
                residual(RAMP_SEAM - 24.0, profile.rumble_center_m).abs() < 0.0001,
                "shoulder should return to the original surface before the junction"
            );
        }
    }

    #[test]
    fn exit_chevrons_sit_on_asphalt_and_collector_paint_leaves_four_open_mouths() {
        for family in [RoadFamily::DividedHighway, RoadFamily::Freeway] {
            let road = cook(family, Vec3::ZERO, 0.0);
            let collector = road
                .surfaces
                .iter()
                .find(|s| s.id == SupportId::Overpass)
                .unwrap();
            let (lanes, width, shoulder, median) = family.interchange_dimensions().unwrap();
            let middle = median * 0.5 + shoulder + f32::from(lanes) * width;
            let mouth_half = width * 0.5 + 0.55;
            assert_eq!(
                collector
                    .markings
                    .iter()
                    .filter(|m| m.paint == Paint::White)
                    .count(),
                6
            );
            for stripe in collector
                .markings
                .iter()
                .filter(|m| m.paint == Paint::White)
            {
                let mut z_min = f32::INFINITY;
                let mut z_max = f32::NEG_INFINITY;
                for p in &stripe.vertices {
                    assert!((p.x.abs() - 3.5).abs() < 0.07);
                    z_min = z_min.min(p.z);
                    z_max = z_max.max(p.z);
                }
                for mouth in [-RAMP_PORTAL, RAMP_PORTAL] {
                    assert!(
                        z_max <= mouth - mouth_half + 0.0001
                            || z_min >= mouth + mouth_half - 0.0001
                    );
                }
            }
            for (sign, owner) in [(1.0, SupportId::Eastbound), (-1.0, SupportId::Westbound)] {
                let main = road.surfaces.iter().find(|s| s.id == owner).unwrap();
                let arrows = main.markings.last().unwrap();
                assert_eq!(arrows.paint, Paint::White);
                assert_eq!(arrows.indices.len(), 48);
                for face in arrows.indices.chunks_exact(3) {
                    let [a, b, c] =
                        [face[0], face[1], face[2]].map(|i| arrows.vertices[i as usize]);
                    let point = (a + b + c) / 3.0;
                    let u = point.x * sign;
                    let q = -point.z * sign;
                    assert!((-RAMP_SEAM - EXIT_GORE_LENGTH..-RAMP_SEAM).contains(&u));
                    assert!((q - middle).abs() < Layout::exit_gore_half(u) - 0.065);
                    let support = road.sample_below(point.xz(), point.y).unwrap();
                    assert_eq!(support.id, owner);
                    assert!((point.y - support.position_m.y - 0.008).abs() < 0.001);
                }
            }
        }
    }

    #[test]
    fn invalid_surveys_do_not_allocate_a_mesh() {
        let spec = InterchangeSpec {
            family: RoadFamily::Freeway,
            origin_m: Vec3::ZERO,
            heading_rad: 0.0,
        };
        let mut json = serde_json::to_value(spec).unwrap();
        assert_eq!(
            serde_json::from_value::<InterchangeSpec>(json.clone()).unwrap(),
            spec
        );
        json["heading_degrees"] = 0.into();
        assert!(serde_json::from_value::<InterchangeSpec>(json).is_err());
        assert!(matches!(
            CookedInterchange::cook(InterchangeSpec {
                family: RoadFamily::TownStreet,
                origin_m: Vec3::ZERO,
                heading_rad: 0.0,
            }),
            Err(InterchangeError::UnsupportedFamily)
        ));
        assert!(matches!(
            CookedInterchange::cook(InterchangeSpec {
                family: RoadFamily::Freeway,
                origin_m: Vec3::ZERO,
                heading_rad: f32::INFINITY,
            }),
            Err(InterchangeError::InvalidPose)
        ));
    }
}
