// SPDX-License-Identifier: MPL-2.0

//! Survey-pinned pavement and deck support for a single two-lane reach.
//!
//! A cooked strip uses one triangulation for emitted meshes, wheel queries,
//! pavement features, and drain sampling. Terrain and receiving water remain
//! with the host.

use std::f32::consts::TAU;
use std::ops::Range;

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::corridor::RoadCorridorStyle;
use super::support::triangle_indices;
use super::{RoadSpline, RoadWidthProfile};

const MAX_VERTICES: usize = 262_144;
const EDGE_EPSILON_M: f32 = 0.000_025;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PavedLayer {
    WestApproach,
    BridgeDeck,
    EastApproach,
}

#[derive(Clone, Copy, Debug)]
pub struct PavedHit {
    pub point: Vec3,
    pub normal: Vec3,
    pub fraction: f32,
    pub id: PavedLayer,
    pub offset: f32,
    pub station_m: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct PavedSection {
    pub arc: f32,
    /// Surveyed center elevation, including the vertical datum lift.
    pub center: Vec3,
    pub tangent: Vec2,
    /// Signed lateral slope from banking and deck drainage.
    pub bank: f32,
    /// Drop from the center of the crowned section to either lane edge.
    pub crown: f32,
}

/// Surveyed controls on either side of the deck. The deck runs between the
/// controls at `deck_knots.start` and `deck_knots.end`. Transition tangents
/// match the adjacent stretches of the host road.
#[derive(Clone, Debug)]
pub struct PavedSurvey<'a> {
    pub knots: &'a [Vec3],
    pub deck_knots: Range<usize>,
    pub start_tangent: Vec2,
    pub end_tangent: Vec2,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SettledPatch {
    pub station_m: f32,
    pub offset_m: f32,
    pub longitudinal_radius_m: f32,
    pub lateral_radius_m: f32,
    pub depth_m: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RumbleStrip {
    pub start_m: f32,
    pub end_m: f32,
    pub offset_m: f32,
    pub half_width_m: f32,
    pub pitch_m: f32,
    pub depth_m: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeckJoint {
    /// Offset along the deck from the first abutment.
    pub from_abutment_m: f32,
    pub half_width_m: f32,
    pub depth_m: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PavedProfile {
    pub half_width_m: f32,
    pub apron_half_width_m: f32,
    pub spacing_m: f32,
    pub datum_lift_m: f32,
    pub settled_patch: SettledPatch,
    pub rumble: RumbleStrip,
    pub deck_joint: DeckJoint,
}

impl PavedProfile {
    #[must_use]
    pub const fn fernbank(half_width_m: f32, lift_m: f32) -> Self {
        Self {
            half_width_m,
            apron_half_width_m: 8.0,
            spacing_m: 0.25,
            datum_lift_m: lift_m,
            settled_patch: SettledPatch {
                station_m: 20.0,
                offset_m: 1.2,
                longitudinal_radius_m: 1.9,
                lateral_radius_m: 0.9,
                depth_m: 0.032,
            },
            rumble: RumbleStrip {
                start_m: 26.0,
                end_m: 39.0,
                offset_m: -3.75,
                half_width_m: 0.25,
                pitch_m: 0.8,
                depth_m: 0.011,
            },
            deck_joint: DeckJoint {
                from_abutment_m: 0.36,
                half_width_m: 0.30,
                depth_m: 0.012,
            },
        }
    }

    fn offsets(self) -> Result<Vec<f32>, PavedError> {
        let patch = self.settled_patch;
        let rumble = self.rumble;
        let joint = self.deck_joint;
        let positive = [
            patch.longitudinal_radius_m,
            patch.lateral_radius_m,
            rumble.half_width_m,
            rumble.pitch_m,
            joint.half_width_m,
        ];
        let bounded_depth = [patch.depth_m, rumble.depth_m, joint.depth_m];
        let stations = [
            patch.station_m,
            patch.offset_m,
            rumble.start_m,
            rumble.end_m,
            rumble.offset_m,
            joint.from_abutment_m,
        ];
        if !(0.25..=2.0).contains(&self.spacing_m)
            || !(1.0..=16.0).contains(&self.half_width_m)
            || !(self.half_width_m + 0.25..=32.0).contains(&self.apron_half_width_m)
            || !self.datum_lift_m.is_finite()
            || positive
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            || bounded_depth
                .iter()
                .any(|value| !(0.0..=0.25).contains(value))
            || stations.iter().any(|value| !value.is_finite())
            || patch.station_m < 0.0
            || patch.offset_m.abs() + patch.lateral_radius_m > self.half_width_m
            || rumble.start_m < 0.0
            || rumble.end_m <= rumble.start_m
            || rumble.offset_m.abs() + rumble.half_width_m > self.half_width_m
            || joint.from_abutment_m < joint.half_width_m
        {
            return Err(PavedError::InvalidProfile);
        }

        // Sample the shoulders separately so the physical slab edge always
        // appears as a vertex column even with a non-integral width.
        let edge = self.half_width_m;
        let apron = self.apron_half_width_m;
        let lanes = (edge / self.spacing_m).ceil() as usize;
        let shoulders = ((apron - edge) / self.spacing_m).ceil() as usize;
        let positive: Vec<_> = (1..lanes)
            .map(|slot| edge * (slot as f32 / lanes as f32))
            .chain([edge])
            .chain(
                (1..shoulders).map(|slot| edge + (apron - edge) * (slot as f32 / shoulders as f32)),
            )
            .chain([apron])
            .collect();
        Ok(positive
            .iter()
            .rev()
            .map(|&offset| -offset)
            .chain([0.0])
            .chain(positive.iter().copied())
            .collect())
    }

    fn relief(self, station: f32, offset: f32, deck: Range<f32>) -> f32 {
        let patch = self.settled_patch;
        let rumble = self.rumble;
        let joint = self.deck_joint;
        let patch_position = ((station - patch.station_m) / patch.longitudinal_radius_m).powi(2)
            + ((offset - patch.offset_m) / patch.lateral_radius_m).powi(2);
        let settled = -patch.depth_m * (-patch_position).exp();
        let rumble_band = (1.0 - ((offset - rumble.offset_m) / rumble.half_width_m).abs()).max(0.0)
            * smooth((station - rumble.start_m) / 2.0)
            * smooth((rumble.end_m - station) / 2.0);
        let grooves = (0.5 + 0.5 * (station * TAU / rumble.pitch_m).cos()).powi(2);
        let seam =
            1.0 - ((station - deck.start - joint.from_abutment_m) / joint.half_width_m).abs();

        if deck.contains(&station) {
            -joint.depth_m * smooth(seam)
        } else {
            let tie = smooth((deck.start - station).max(station - deck.end) / 1.0);
            (settled - rumble.depth_m * rumble_band * grooves) * tie
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PavedError {
    #[error("pavement needs finite, separated controls and two interior abutments")]
    InvalidSurvey,
    #[error("pavement cross-section or feature dimensions are invalid")]
    InvalidProfile,
    #[error("pavement exceeds the strip vertex budget")]
    VertexBudget,
    #[error("terrain returned a nonfinite pavement tie-in height")]
    InvalidTerrain,
}

#[derive(Debug)]
pub struct PavedRoad {
    pub sections: Vec<PavedSection>,
    pub vertices: Vec<Vec3>,
    /// Row ownership for the deck. Both endpoint rows are shared by the
    /// adjacent land support and deck; the upper bound is the final deck row.
    pub deck: Range<usize>,
    profile: PavedProfile,
    offsets: Vec<f32>,
    bounds: Bounds,
    strips: Vec<Bounds>,
}

#[derive(Clone, Copy, Debug)]
struct Bounds {
    min: Vec3,
    max: Vec3,
}

impl Bounds {
    fn from_points(points: impl IntoIterator<Item = Vec3>) -> Self {
        points.into_iter().fold(
            Self {
                min: Vec3::splat(f32::INFINITY),
                max: Vec3::splat(f32::NEG_INFINITY),
            },
            |bounds, point| Self {
                min: bounds.min.min(point),
                max: bounds.max.max(point),
            },
        )
    }

    fn overlaps(self, other: Self) -> bool {
        let slack = Vec3::splat(EDGE_EPSILON_M);
        (self.min - slack).cmple(other.max).all() && (self.max + slack).cmpge(other.min).all()
    }
}

impl PavedRoad {
    pub fn cook(
        survey: PavedSurvey<'_>,
        profile: PavedProfile,
        terrain_height: impl Fn(Vec2) -> f32,
    ) -> Result<Self, PavedError> {
        let offsets = profile.offsets()?;
        let PavedSurvey {
            knots,
            deck_knots,
            start_tangent,
            end_tangent,
        } = survey;
        if !(4..=4096).contains(&knots.len())
            || deck_knots.start == 0
            || deck_knots.start >= deck_knots.end
            || deck_knots.end >= knots.len() - 1
            || knots.iter().any(|knot| !knot.is_finite())
            || [start_tangent, end_tangent].iter().any(|tangent| {
                !tangent.is_finite() || !(0.999..=1.001).contains(&tangent.length_squared())
            })
            || knots.windows(2).any(|pair| {
                !(0.01..=profile.spacing_m * 64.0).contains(&pair[0].xz().distance(pair[1].xz()))
            })
        {
            return Err(PavedError::InvalidSurvey);
        }
        let estimated_rows: usize = knots
            .windows(2)
            .map(|pair| (pair[0].xz().distance(pair[1].xz()) / profile.spacing_m).ceil() as usize)
            .sum::<usize>()
            + 1;
        if estimated_rows.saturating_mul(offsets.len()) > MAX_VERTICES {
            return Err(PavedError::VertexBudget);
        }
        let plan = RoadSpline::new(
            knots.iter().map(|point| point.xz()).collect(),
            RoadWidthProfile::default(),
        );
        let samples = plan.sample_c2(profile.spacing_m);
        let mut next_pin = 0;
        let mut pins = Vec::with_capacity(knots.len());
        for (index, knot) in knots.iter().enumerate() {
            let skip = usize::from(index != 0);
            next_pin += skip
                + samples
                    .get(next_pin + skip..)
                    .ok_or(PavedError::InvalidSurvey)?
                    .iter()
                    .position(|sample| sample.position.distance_squared(knot.xz()) < 1.0e-6)
                    .ok_or(PavedError::InvalidSurvey)?;
            pins.push(next_pin);
        }
        let deck = pins[deck_knots.start]..pins[deck_knots.end];
        let deck_station = samples[deck.start].arc_length..samples[deck.end].arc_length;
        let last_arc = samples.last().ok_or(PavedError::InvalidSurvey)?.arc_length;
        if !last_arc.is_finite()
            || profile.settled_patch.station_m > last_arc
            || profile.rumble.end_m > last_arc
            || profile.deck_joint.from_abutment_m + profile.deck_joint.half_width_m
                > deck_station.end - deck_station.start
        {
            return Err(PavedError::InvalidProfile);
        }

        let edge = profile.half_width_m;
        let mut segment = 0;
        let mut sections = Vec::with_capacity(samples.len());
        let mut vertices = Vec::with_capacity(samples.len() * offsets.len());
        for (row, sample) in samples.iter().enumerate() {
            if row > pins[segment + 1] {
                segment += 1;
            }
            let station = sample.arc_length;
            let [a, b] = [knots[segment], knots[segment + 1]];
            let t = (station - samples[pins[segment]].arc_length)
                / (samples[pins[segment + 1]].arc_length - samples[pins[segment]].arc_length);
            let tangent = if row == 0 {
                start_tangent
            } else if row + 1 == samples.len() {
                end_tangent
            } else {
                sample.tangent
            };
            let right = Vec2::new(tangent.y, -tangent.x);
            let join = smooth(station.min(last_arc - station) / 8.0);
            let land = smooth((deck_station.start - station).max(station - deck_station.end) / 5.0);
            let bank_factor = ((sample.curvature.abs() - 0.001) / 0.012).clamp(0.0, 1.0);
            let bank = (-sample.curvature.signum() * bank_factor * 0.055 * land
                + (1.0 - land) * 0.008)
                * join;
            let crown = (0.038 + land * (0.052 - 0.09 * bank_factor)) * join;
            let center_y = a.y + (b.y - a.y) * t + profile.datum_lift_m;
            sections.push(PavedSection {
                arc: station,
                center: Vec3::new(sample.position.x, center_y, sample.position.y),
                tangent,
                bank,
                crown,
            });
            for &offset in &offsets {
                let xz = sample.position + right * offset;
                let cross = (offset / edge).clamp(-1.0, 1.0);
                let pavement = center_y - crown * cross * cross
                    + bank * offset.clamp(-edge, edge)
                    + profile.relief(station, offset, deck_station.clone()) * join;
                let shoulder = ((offset.abs() - edge).max(0.0)
                    / (profile.apron_half_width_m - edge))
                    .clamp(0.0, 1.0);
                let y = if shoulder == 0.0 {
                    pavement
                } else {
                    let ground = terrain_height(xz);
                    if !ground.is_finite() {
                        return Err(PavedError::InvalidTerrain);
                    }
                    if shoulder == 1.0 {
                        ground
                    } else {
                        let roadside =
                            RoadCorridorStyle::ASPHALT_ROAD.cross_section(station, offset, edge);
                        let apron = pavement + land * join * roadside.relief_m - shoulder * 0.15;
                        apron + (ground - apron) * smooth(shoulder)
                    }
                };
                vertices.push(Vec3::new(xz.x, y, xz.y));
            }
        }
        let cols = offsets.len();
        let bounds = Bounds::from_points(vertices.iter().copied());
        let strips = (0..sections.len() - 1)
            .map(|row| Bounds::from_points(vertices[row * cols..(row + 2) * cols].iter().copied()))
            .collect();

        Ok(Self {
            sections,
            vertices,
            deck,
            profile,
            offsets,
            bounds,
            strips,
        })
    }

    #[must_use]
    pub fn profile(&self) -> PavedProfile {
        self.profile
    }

    #[must_use]
    pub fn columns(&self) -> usize {
        self.offsets.len()
    }

    #[must_use]
    pub fn offset(&self, col: usize) -> f32 {
        self.offsets[col]
    }

    #[must_use]
    pub fn strip_layer(&self, row: usize) -> PavedLayer {
        if row < self.deck.start {
            PavedLayer::WestApproach
        } else if row < self.deck.end {
            PavedLayer::BridgeDeck
        } else {
            PavedLayer::EastApproach
        }
    }

    #[must_use]
    pub fn supports_cell(&self, row: usize, col: usize) -> bool {
        self.strip_layer(row) != PavedLayer::BridgeDeck
            || (self.offset(col) >= -self.profile.half_width_m
                && self.offset(col + 1) <= self.profile.half_width_m)
    }

    #[must_use]
    pub fn triangles(&self, row: usize, col: usize) -> [[usize; 3]; 2] {
        // The cook caps the mesh well below the u32 GPU index limit.
        let a = (row * self.columns() + col) as u32;
        let c = a + self.columns() as u32;
        let [a, b, c, d, e, f] = triangle_indices([a, a + 1, c, c + 1]).map(|index| index as usize);
        [[a, b, c], [d, e, f]]
    }

    #[must_use]
    pub fn support_at(&self, point: Vec2) -> Option<PavedHit> {
        self.raycast(
            Vec3::new(point.x, self.bounds.max.y + 1.0, point.y),
            Vec3::new(point.x, self.bounds.min.y - 1.0, point.y),
        )
    }

    #[must_use]
    pub fn raycast(&self, from: Vec3, to: Vec3) -> Option<PavedHit> {
        if !from.is_finite() || !to.is_finite() {
            return None;
        }
        let bounds = Bounds {
            min: from.min(to),
            max: from.max(to),
        };
        if !self.bounds.overlaps(bounds) {
            return None;
        }
        let dir = to - from;
        let mut best: Option<PavedHit> = None;
        let columns = self.columns();
        for (row, strip) in self.strips.iter().enumerate() {
            if !strip.overlaps(bounds) {
                continue;
            }
            let id = self.strip_layer(row);
            for col in 0..columns - 1 {
                if !self.supports_cell(row, col) {
                    continue;
                }
                for indices in self.triangles(row, col) {
                    let points = indices.map(|index| self.vertices[index]);
                    if !Bounds::from_points(points).overlaps(bounds) {
                        continue;
                    }
                    let Some((fraction, u, v, normal)) = intersect(from, dir, points) else {
                        continue;
                    };
                    if best.is_some_and(|hit| fraction >= hit.fraction) {
                        continue;
                    }
                    let [a, b, c] = indices.map(|index| {
                        Vec2::new(
                            self.offset(index % columns),
                            self.sections[index / columns].arc,
                        )
                    });
                    let chart = a + (b - a) * u + (c - a) * v;
                    best = Some(PavedHit {
                        point: from + dir * fraction,
                        normal,
                        fraction,
                        id,
                        offset: chart.x,
                        station_m: chart.y,
                    });
                }
            }
        }
        best
    }
}

fn intersect(from: Vec3, dir: Vec3, [a, b, c]: [Vec3; 3]) -> Option<(f32, f32, f32, Vec3)> {
    let ab = b - a;
    let ac = c - a;
    let p = dir.cross(ac);
    let det = ab.dot(p);
    if det.abs() < 1.0e-7 {
        return None;
    }
    let delta = from - a;
    let u = delta.dot(p) / det;
    let q = delta.cross(ab);
    let v = dir.dot(q) / det;
    let fraction = ac.dot(q) / det;
    if u < -1.0e-5 || v < -1.0e-5 || u + v > 1.00001 || !(0.0..=1.0).contains(&fraction) {
        return None;
    }
    Some((fraction, u, v, ab.cross(ac).normalize_or_zero()))
}

fn smooth(value: f32) -> f32 {
    let t = value.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct FernbankSurvey {
        schema: String,
        centerline_xyz_m: Vec<[f32; 3]>,
        deck_knots: [usize; 2],
        start_tangent_xz: [f32; 2],
        end_tangent_xz: [f32; 2],
        half_width_m: f32,
        datum_lift_m: f32,
    }

    fn fernbank() -> FernbankSurvey {
        let fixture: FernbankSurvey =
            serde_json::from_str(include_str!("../../fixtures/fernbank-paved/survey.json"))
                .unwrap();
        assert_eq!(fixture.schema, "causeway.paved-survey/1");
        fixture
    }

    fn cook_fixture(turn: fn(Vec2) -> Vec2, raise_m: f32) -> PavedRoad {
        let fixture = fernbank();
        let knots: Vec<Vec3> = fixture
            .centerline_xyz_m
            .iter()
            .map(|&point| {
                let [x, y, z] = point;
                let xz = turn(Vec2::new(x, z));
                Vec3::new(xz.x, y + raise_m, xz.y)
            })
            .collect();
        let [first, last] = fixture.deck_knots;
        PavedRoad::cook(
            PavedSurvey {
                knots: &knots,
                deck_knots: first..last,
                start_tangent: turn(Vec2::from_array(fixture.start_tangent_xz)),
                end_tangent: turn(Vec2::from_array(fixture.end_tangent_xz)),
            },
            PavedProfile::fernbank(fixture.half_width_m, fixture.datum_lift_m),
            |point| 2.0 + point.x * 0.001 + raise_m,
        )
        .unwrap()
    }

    #[test]
    fn fernbank_bridge_pins_share_geometry_without_claiming_riverbed() {
        let road = cook_fixture(|point| point, 0.0);
        let fixture = fernbank();
        for (pin, knot, ids) in [
            (
                road.deck.start,
                fixture.deck_knots[0],
                [PavedLayer::WestApproach, PavedLayer::BridgeDeck],
            ),
            (
                road.deck.end,
                fixture.deck_knots[1],
                [PavedLayer::BridgeDeck, PavedLayer::EastApproach],
            ),
        ] {
            let section = road.sections[pin];
            assert!(
                (section.center.y - fixture.centerline_xyz_m[knot][1] - fixture.datum_lift_m).abs()
                    < 1.0e-6
            );
            for lateral in [-4.5, -3.0, 0.0, 3.0, 4.5] {
                let cols = road.columns();
                let col = (0..cols).find(|&col| road.offset(col) == lateral).unwrap();
                let shared_vertex = road.vertices[pin * cols + col];
                assert!(
                    ((shared_vertex.xz() - section.center.xz()).length() - lateral.abs()).abs()
                        < 0.00002
                );
                let heights = [pin - 1, pin + 1].map(|neighbor| {
                    let edge = shared_vertex.lerp(road.vertices[neighbor * cols + col], 0.04);
                    let center = section.center.lerp(road.sections[neighbor].center, 0.04);
                    // Stay a fraction of a millimetre inside the finite slab.
                    let hit = road
                        .support_at(edge.xz().lerp(center.xz(), 0.0001))
                        .unwrap();
                    assert_eq!(hit.id, ids[usize::from(neighbor > pin)]);
                    hit.point.y
                });
                assert!((heights[0] - heights[1]).abs() < 0.001);
            }
        }
        let center = road.sections[(road.deck.start + road.deck.end) / 2].center;
        assert!(
            road.raycast(center - 0.5 * Vec3::Y, center - 4.0 * Vec3::Y)
                .is_none()
        );
        let outside = road.sections[(road.deck.start + road.deck.end) / 2];
        let outfall_side = Vec2::new(outside.tangent.y, -outside.tangent.x);
        assert!(
            road.support_at(outside.center.xz() + outfall_side * 5.5)
                .is_none()
        );
    }

    #[test]
    fn support_and_mesh_share_vertices_under_rotation_and_elevation_change() {
        let road = cook_fixture(|point| Vec2::new(-point.y, point.x), 40.0);
        for row in (1..road.sections.len() - 1).step_by(23) {
            for col in [17, 33, 47] {
                assert!(road.supports_cell(row, col));
                for indices in road.triangles(row, col) {
                    let center = indices.into_iter().map(|i| road.vertices[i]).sum::<Vec3>() / 3.0;
                    let hit = road.support_at(center.xz()).unwrap();
                    assert!((hit.point.y - center.y).abs() < 0.001);
                    assert_eq!(hit.id, road.strip_layer(row));
                    assert!(hit.normal.y > 0.9);
                    assert!(
                        (road.sections[row].arc..road.sections[row + 1].arc)
                            .contains(&hit.station_m)
                    );
                }
            }
        }
    }

    #[test]
    fn pavement_features_are_physical_and_roadside_returns_to_terrain() {
        let road = cook_fixture(|point| point, 0.0);
        let profile = road.profile();
        let exact_station = |station: f32| {
            road.sections
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    (a.arc - station).abs().total_cmp(&(b.arc - station).abs())
                })
                .unwrap()
                .0
        };
        let depth_at = |row: usize, col: usize| {
            let section = road.sections[row];
            let offset = road.offset(col);
            let expected = section.center.y + section.bank * offset
                - section.crown * (offset / profile.half_width_m).powi(2);
            expected - road.vertices[row * road.columns() + col].y
        };
        let patch_row = exact_station(profile.settled_patch.station_m);
        let patch_col = (0..road.columns())
            .find(|&col| (road.offset(col) - 1.25).abs() < 1e-6)
            .unwrap();
        assert!(depth_at(patch_row, patch_col) > 0.030);
        let rumble_col = (0..road.columns())
            .find(|&col| (road.offset(col) - profile.rumble.offset_m).abs() < 1e-6)
            .unwrap();
        let rumble_max = (exact_station(28.0)..exact_station(37.0))
            .map(|row| depth_at(row, rumble_col))
            .fold(0.0_f32, f32::max);
        assert!(rumble_max > 0.009);
        let joint_row =
            exact_station(road.sections[road.deck.start].arc + profile.deck_joint.from_abutment_m);
        assert!(depth_at(joint_row, road.columns() / 2) > 0.006);
        let crown = road
            .sections
            .iter()
            .take(road.deck.start)
            .map(|section| section.crown)
            .fold(0.0_f32, f32::max);
        let bank = road
            .sections
            .iter()
            .take(road.deck.start)
            .map(|section| section.bank.abs())
            .fold(0.0_f32, f32::max);
        assert!(crown > 0.04 && bank > 0.025, "crown {crown} m, bank {bank}");
        for vertex in road.vertices.iter().step_by(road.columns()) {
            assert!((vertex.y - (2.0 + vertex.x * 0.001)).abs() < 1e-6);
        }
    }

    #[test]
    fn deck_runoff_conserves_a_capacity_limited_transfer_and_retains_checkpoint() {
        use crate::roads::surface_state::{RoadDrainOutlet, RoadRainStep, RoadSurfaceState};
        use crate::schema::RoadMaterial;

        let road = cook_fixture(|point| point, 0.0);
        let outlet = RoadDrainOutlet {
            inlet_xz_m: [-2.75, -199.75],
            receiver_xyz_m: [-18.0, 0.0, -200.0],
        };
        let bake = |outlet| {
            RoadSurfaceState::from_support_grid(
                Vec2::new(-51.0, -204.0),
                [132, 40],
                0.5,
                RoadMaterial::Asphalt,
                &[outlet],
                |point| {
                    road.support_at(point)
                        .filter(|hit| hit.id == PavedLayer::BridgeDeck)
                        .map(|hit| hit.point.y)
                },
            )
            .unwrap()
        };
        let support = bake(outlet);
        let mut state = support.clone();
        let mut rain_m3 = 0.0;
        for step in 0..160 {
            let receipt = state
                .step_water(RoadRainStep {
                    dt_s: 0.25,
                    rain_m_per_s: if step < 40 { 0.0008 } else { 0.0 },
                    infiltration_m_per_s: 0.0,
                    evaporation_m_per_s: 0.0,
                })
                .unwrap();
            rain_m3 += receipt.rainfall_m3;
        }
        assert_eq!(state.water_depth_at(Vec2::new(-50.0, -188.0)), None);
        assert!(
            state
                .water_depth_at(Vec2::from_array(outlet.inlet_xz_m))
                .is_some()
        );
        let queued_at_outlet = state.queued_outflow_m3();
        assert!(queued_at_outlet > 0.0);
        let accepted = state
            .transfer_outlet(0, |target, offered| {
                assert_eq!(target, outlet);
                offered * 0.5
            })
            .unwrap();
        assert_eq!(state.queued_outflow_m3(), accepted);
        assert!(
            (rain_m3 - state.stored_water_m3() - state.queued_outflow_m3() - accepted).abs() < 1e-9
        );

        let serialized = serde_json::to_vec(&state).unwrap();
        let restored: RoadSurfaceState = serde_json::from_slice(&serialized).unwrap();
        restored.validate_against_support(&support).unwrap();
        assert_eq!(restored.queued_outflow_m3(), accepted);
        let other_outlet = RoadDrainOutlet {
            receiver_xyz_m: [-17.0, 0.0, -200.0],
            ..outlet
        };
        assert!(
            restored
                .validate_against_support(&bake(other_outlet))
                .is_err()
        );
    }
}
