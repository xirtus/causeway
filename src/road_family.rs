// SPDX-License-Identifier: MPL-2.0

//! Lane layout and strips flattened onto the existing authored terrain cooker.

use std::collections::BTreeMap;

use bevy_math::Vec2;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    roads::{
        RoadSpline, RoadWidthProfile,
        authored::{AuthoredRoad, AuthoredRoadError, cook_bound_road},
    },
    schema::{RoadEdgeStyle, RoadMaterial, RoadSpec, RoadTerrain},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoadFamily {
    RuralTwoLane,
    TownStreet,
    DividedHighway,
    Freeway,
    ConcreteService,
    CobbledAccess,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Carriageway {
    Shared,
    Negative,
    Positive,
}

/// Persist the corridor key alongside the saved road-node IDs. Re-cooking the
/// same corridor keeps these keys even when the spline, texture or seed changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoadSupportId {
    pub corridor: u64,
    pub carriageway: Carriageway,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TravelDirection {
    Forward,
    Reverse,
    Shared,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TravelLane {
    /// Ordinal from the negative to the positive side of this carriageway.
    pub ordinal: u8,
    /// Local signed metre offsets from this carriageway's own centerline.
    pub interval_m: [f32; 2],
    pub direction: TravelDirection,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Paint {
    White,
    Yellow,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MarkingPattern {
    Solid,
    Dashed { dash_m: f32, gap_m: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoadMarking {
    pub offset_m: f32,
    pub width_m: f32,
    pub paint: Paint,
    pub pattern: MarkingPattern,
}

impl RoadMarking {
    /// Test chainage in metres on the same cooked carriageway that draws the line.
    pub fn is_painted_at(&self, chainage_m: f32) -> bool {
        chainage_m.is_finite()
            && chainage_m >= 0.0
            && match self.pattern {
                MarkingPattern::Solid => true,
                MarkingPattern::Dashed { dash_m, gap_m } => {
                    chainage_m.rem_euclid(dash_m + gap_m) < dash_m
                }
            }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CarriagewayPlan {
    pub support_id: RoadSupportId,
    pub offset_from_reference_m: f32,
    pub lanes: Vec<TravelLane>,
    pub markings: Vec<RoadMarking>,
    pub spec: RoadSpec,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoadFamilyPlan {
    pub family: RoadFamily,
    pub median_clear_m: f32,
    pub carriageways: Vec<CarriagewayPlan>,
}

#[derive(Debug, Error)]
pub enum RoadFamilyError {
    #[error("invalid corridor reference: {0}")]
    InvalidReference(String),
    #[error("the carriageway offset inverts the road section near station {station_m:.1} m")]
    OffsetFolds { station_m: f32 },
    #[error("two carriageways claim terrain cell {cell:?}")]
    SharedSupport { cell: [u32; 2] },
    #[error(transparent)]
    Cook(#[from] AuthoredRoadError),
}

struct Profile {
    lane_count: u8,
    lane_width_m: f32,
    shoulder_m: f32,
    apron_m: f32,
    median_clear_m: f32,
    material: RoadMaterial,
}

impl RoadFamily {
    fn profile(self) -> Profile {
        let (lane_count, lane_width_m, shoulder_m, apron_m, median_clear_m, material) = match self {
            Self::RuralTwoLane => (2, 3.60, 1.20, 4.50, 0.0, RoadMaterial::Asphalt),
            Self::TownStreet => (2, 3.20, 0.65, 1.50, 0.0, RoadMaterial::Asphalt),
            Self::DividedHighway => (2, 3.60, 2.00, 1.75, 8.0, RoadMaterial::Asphalt),
            Self::Freeway => (3, 3.65, 2.50, 2.25, 12.0, RoadMaterial::Asphalt),
            Self::ConcreteService => (2, 3.10, 0.55, 1.65, 0.0, RoadMaterial::CrackedConcrete),
            Self::CobbledAccess => (1, 4.40, 0.45, 0.90, 0.0, RoadMaterial::Cobblestone),
        };
        Profile {
            lane_count,
            lane_width_m,
            shoulder_m,
            apron_m,
            median_clear_m,
            material,
        }
    }

    pub(crate) fn interchange_dimensions(self) -> Option<(u8, f32, f32, f32)> {
        if !matches!(self, Self::DividedHighway | Self::Freeway) {
            return None;
        }
        let profile = self.profile();
        Some((profile.lane_count, profile.lane_width_m, profile.shoulder_m, profile.median_clear_m))
    }

    /// Create ordinary authored RoadSpecs from surveyed XYZ control points.
    /// The current road cooker refits the vertical alignment from the bound terrain.
    /// World points lying on a positive offset follow the existing signed road chart.
    pub fn plan(
        self,
        corridor_key: u64,
        points_m: &[[f32; 3]],
        seed: u64,
    ) -> Result<RoadFamilyPlan, RoadFamilyError> {
        let dims = self.profile();
        let half_width_m = f32::from(dims.lane_count) * dims.lane_width_m * 0.5;
        let source = RoadSpec {
            points_m: points_m.to_vec(),
            material: dims.material,
            half_width_m,
            shoulder_m: dims.shoulder_m,
            apron_m: dims.apron_m,
            seed,
            ..Default::default()
        };
        source
            .validate()
            .map_err(RoadFamilyError::InvalidReference)?;
        let divided = dims.median_clear_m > 0.0;
        let offset_m = half_width_m + dims.shoulder_m + dims.median_clear_m * 0.5;
        let strips: &[Carriageway] = if divided {
            &[Carriageway::Negative, Carriageway::Positive]
        } else {
            &[Carriageway::Shared]
        };
        let stations = divided
            .then(|| divider_stations(points_m, offset_m + half_width_m + dims.shoulder_m))
            .transpose()?;
        let mut carriageways = Vec::with_capacity(strips.len());
        for &strip in strips {
            let offset_from_reference_m = match strip {
                Carriageway::Negative => -offset_m,
                Carriageway::Positive => offset_m,
                Carriageway::Shared => 0.0,
            };
            let mut spec = source.clone();
            spec.edges = match (self, strip) {
                (_, Carriageway::Negative) => {
                    [RoadEdgeStyle::AngledDitch, RoadEdgeStyle::SoftVerge]
                }
                (_, Carriageway::Positive) => {
                    [RoadEdgeStyle::SoftVerge, RoadEdgeStyle::AngledDitch]
                }
                (Self::RuralTwoLane, _) => [RoadEdgeStyle::AngledDitch; 2],
                _ => [RoadEdgeStyle::SoftVerge; 2],
            };
            if let Some(stations) = &stations {
                spec.points_m = stations
                    .iter()
                    .map(|&(xz, normal, y)| {
                        let shifted = xz + normal * offset_from_reference_m;
                        [shifted.x, y, shifted.y]
                    })
                    .collect();
                spec.validate().map_err(RoadFamilyError::InvalidReference)?;
            }
            let lanes = (0..dims.lane_count)
                .map(|ordinal| {
                    let left_m = -half_width_m + f32::from(ordinal) * dims.lane_width_m;
                    let direction = match strip {
                        Carriageway::Negative => TravelDirection::Reverse,
                        Carriageway::Positive => TravelDirection::Forward,
                        Carriageway::Shared if dims.lane_count == 1 => TravelDirection::Shared,
                        Carriageway::Shared if ordinal == 0 => TravelDirection::Reverse,
                        Carriageway::Shared => TravelDirection::Forward,
                    };
                    TravelLane {
                        ordinal,
                        interval_m: [left_m, left_m + dims.lane_width_m],
                        direction,
                    }
                })
                .collect();
            carriageways.push(CarriagewayPlan {
                support_id: RoadSupportId {
                    corridor: corridor_key,
                    carriageway: strip,
                },
                offset_from_reference_m,
                lanes,
                markings: markings(self, strip, dims.lane_count, dims.lane_width_m),
                spec,
            });
        }
        Ok(RoadFamilyPlan {
            family: self,
            median_clear_m: dims.median_clear_m,
            carriageways,
        })
    }
}

fn markings(family: RoadFamily, strip: Carriageway, lanes: u8, width: f32) -> Vec<RoadMarking> {
    let half = f32::from(lanes) * width * 0.5;
    let edges = match family {
        RoadFamily::CobbledAccess | RoadFamily::ConcreteService => return Vec::new(),
        RoadFamily::TownStreet => [None; 2],
        RoadFamily::RuralTwoLane => [Some(Paint::White); 2],
        _ if strip == Carriageway::Negative => [Some(Paint::White), Some(Paint::Yellow)],
        _ => [Some(Paint::Yellow), Some(Paint::White)],
    };
    let dash = match family {
        RoadFamily::TownStreet => MarkingPattern::Dashed {
            dash_m: 1.50,
            gap_m: 4.50,
        },
        RoadFamily::RuralTwoLane => MarkingPattern::Dashed {
            dash_m: 3.00,
            gap_m: 6.00,
        },
        _ => MarkingPattern::Dashed {
            dash_m: 3.00,
            gap_m: 9.00,
        },
    };
    let mut out = Vec::new();
    if let Some(paint) = edges[0] {
        out.push(RoadMarking {
            offset_m: -half + 0.06,
            width_m: 0.12,
            paint,
            pattern: MarkingPattern::Solid,
        });
    }
    for lane in 1..lanes {
        out.push(RoadMarking {
            offset_m: -half + f32::from(lane) * width,
            width_m: 0.12,
            paint: if strip == Carriageway::Shared {
                Paint::Yellow
            } else {
                Paint::White
            },
            pattern: dash,
        });
    }
    if let Some(paint) = edges[1] {
        out.push(RoadMarking {
            offset_m: half - 0.06,
            width_m: 0.12,
            paint,
            pattern: MarkingPattern::Solid,
        });
    }
    out
}

fn divider_stations(
    points_m: &[[f32; 3]],
    paved_envelope_m: f32,
) -> Result<Vec<(Vec2, Vec2, f32)>, RoadFamilyError> {
    let xz: Vec<_> = points_m.iter().map(|&[x, _, z]| Vec2::new(x, z)).collect();
    let horizontal = xz
        .windows(2)
        .map(|pair| pair[0].distance(pair[1]))
        .sum::<f32>();
    // Keep the uniform offset samples and their eventual authored roads inside
    // the same length and point budgets as the regular corridor cook.
    if horizontal > 8192.0 || xz.windows(2).any(|pair| pair[0].distance(pair[1]) <= 0.001) {
        return Err(RoadFamilyError::InvalidReference(
            "offset survey exceeds 8192 m or has coincident knots".into(),
        ));
    }
    let stations = RoadSpline::new(xz, RoadWidthProfile::default()).sample_c2(4.0);
    let mut height_segment = 0;
    stations
        .into_iter()
        .map(|s| {
            if !s.position.is_finite()
                || !s.tangent.is_finite()
                || !s.curvature.is_finite()
                || s.curvature.abs() * paved_envelope_m >= 0.8
            {
                return Err(RoadFamilyError::OffsetFolds {
                    station_m: s.arc_length,
                });
            }
            // The sampled Y values are provenance. The normal terrain cook
            // independently surveys elevations on either side of the median.
            if height_segment + 2 < points_m.len()
                && s.position.distance_squared(Vec2::new(
                    points_m[height_segment + 1][0],
                    points_m[height_segment + 1][2],
                )) < 1.0e-6
            {
                height_segment += 1;
            }
            let [a, b] = [points_m[height_segment], points_m[height_segment + 1]];
            let start = Vec2::new(a[0], a[2]);
            let delta = Vec2::new(b[0], b[2]) - start;
            let t = ((s.position - start).dot(delta) / delta.length_squared()).clamp(0.0, 1.0);
            Ok((s.position, s.tangent.perp(), a[1] + (b[1] - a[1]) * t))
        })
        .collect()
}

impl RoadFamilyPlan {
    /// Cook exactly the normally authored terrain support of every carriageway.
    /// A divided layout is accepted only when its refined patches have distinct owners.
    pub fn cook_support(
        &self,
        terrain: &RoadTerrain,
    ) -> Result<CookedFamilySupport, RoadFamilyError> {
        let mut roads = Vec::with_capacity(self.carriageways.len());
        let mut owners = BTreeMap::new();
        for (index, carriageway) in self.carriageways.iter().enumerate() {
            let road = cook_bound_road(terrain, &carriageway.spec)?;
            for patch in &road.patches {
                if owners.insert(patch.cell, index).is_some() {
                    return Err(RoadFamilyError::SharedSupport { cell: patch.cell });
                }
            }
            roads.push((carriageway.support_id, road));
        }
        Ok(CookedFamilySupport { roads, owners })
    }
}

pub struct CookedFamilySupport {
    roads: Vec<(RoadSupportId, AuthoredRoad)>,
    owners: BTreeMap<[u32; 2], usize>,
}

impl CookedFamilySupport {
    pub fn owned_cells(&self, id: RoadSupportId) -> usize {
        self.owners
            .values()
            .filter(|&&index| self.roads[index].0 == id)
            .count()
    }

    /// Sample a painted marking on its accepted render and contact triangles.
    /// Returns no point in a dash gap or past a carriageway endpoint.
    pub fn marking_point(
        &self,
        id: RoadSupportId,
        marking: RoadMarking,
        station_m: f32,
    ) -> Option<[f32; 3]> {
        if !marking.is_painted_at(station_m) {
            return None;
        }
        let (_, road) = self.roads.iter().find(|(key, _)| *key == id)?;
        let stations = &road.centerline.stations;
        if station_m > stations.last()?.arc_length {
            return None;
        }
        let previous = stations
            .partition_point(|s| s.arc_length < station_m)
            .saturating_sub(1)
            .min(stations.len() - 2);
        let a = stations[previous];
        let b = stations[previous + 1];
        let t = (station_m - a.arc_length) / (b.arc_length - a.arc_length);
        // Match the projection frame of this same authored support segment.
        let perpendicular = (b.position - a.position).normalize_or(a.tangent).perp();
        let point = a.position.lerp(b.position, t) + perpendicular * marking.offset_m;
        let (owner, height_m) = self.sample(point)?;
        (owner == id).then_some([point.x, height_m, point.y])
    }

    /// For the regular combined draw mesh pass the plan's specs to cook_bound_network.
    /// Ownership is half-open in interior tile cells and closed at the outer tile edge.
    pub fn sample(&self, point: Vec2) -> Option<(RoadSupportId, f32)> {
        let base = &self.roads.first()?.1.surface;
        if !point.is_finite()
            || point.cmplt(base.bounds_min).any()
            || point.cmpgt(base.bounds_max()).any()
        {
            return None;
        }
        let grid = (point - base.bounds_min) / base.cell_size;
        let cell = [
            (grid.x.floor() as u32).min(base.width - 2),
            (grid.y.floor() as u32).min(base.height - 2),
        ];
        let &(id, ref road) = self.roads.get(*self.owners.get(&cell)?)?;
        Some((id, road.sample_height(point)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roads::authored::cook_bound_network;

    const STRAIGHT: [[f32; 3]; 3] = [[-10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [10.0, 0.0, 0.0]];

    #[test]
    fn family_presets_resolve_lanes_materials_and_chainage() {
        let fixtures = [
            (RoadFamily::RuralTwoLane, [1, 2, 3], RoadMaterial::Asphalt),
            (RoadFamily::TownStreet, [1, 2, 1], RoadMaterial::Asphalt),
            (RoadFamily::DividedHighway, [2, 2, 3], RoadMaterial::Asphalt),
            (RoadFamily::Freeway, [2, 3, 4], RoadMaterial::Asphalt),
            (
                RoadFamily::ConcreteService,
                [1, 2, 0],
                RoadMaterial::CrackedConcrete,
            ),
            (
                RoadFamily::CobbledAccess,
                [1, 1, 0],
                RoadMaterial::Cobblestone,
            ),
        ];
        for (family, [strips, lane_count, paint_count], material) in fixtures {
            let plan = family.plan(82, &STRAIGHT, 7).unwrap();
            let changed_seed = family.plan(82, &STRAIGHT, 9).unwrap();
            assert_eq!(plan.carriageways.len(), strips);
            for (road, rerolled) in plan.carriageways.iter().zip(changed_seed.carriageways) {
                assert_eq!(road.spec.material, material);
                assert_eq!(road.support_id, rerolled.support_id);
                assert_eq!(road.lanes.len(), lane_count);
                assert_eq!(road.markings.len(), paint_count);
                assert!((road.lanes[0].interval_m[0] + road.spec.half_width_m).abs() < 1e-5);
                assert!(
                    (road.lanes[lane_count - 1].interval_m[1] - road.spec.half_width_m).abs()
                        < 1e-5
                );
                assert!(
                    road.lanes
                        .windows(2)
                        .all(|pair| (pair[0].interval_m[1] - pair[1].interval_m[0]).abs() < 1e-5)
                );
            }
        }
        let plan = RoadFamily::RuralTwoLane.plan(82, &STRAIGHT, 7).unwrap();
        let route = &plan.carriageways[0];
        assert_eq!(route.lanes[0].direction, TravelDirection::Reverse);
        assert_eq!(route.lanes[1].direction, TravelDirection::Forward);
        assert_eq!(route.markings[1].paint, Paint::Yellow);
        assert!(route.markings[1].is_painted_at(1.0));
        assert!(!route.markings[1].is_painted_at(5.0));
        assert!(route.markings[1].is_painted_at(10.0));
        assert!(route.markings[0].is_painted_at(5.0));
    }

    #[test]
    fn freeway_plans_opposing_carriageways_and_keeps_the_median() {
        let plan = RoadFamily::Freeway.plan(82, &STRAIGHT, 7).unwrap();
        let [negative, positive] = plan.carriageways.as_slice() else {
            panic!("two strips")
        };
        assert_ne!(negative.support_id, positive.support_id);
        assert!(
            negative
                .lanes
                .iter()
                .all(|lane| lane.direction == TravelDirection::Reverse)
        );
        assert!(
            positive
                .lanes
                .iter()
                .all(|lane| lane.direction == TravelDirection::Forward)
        );
        assert_eq!(negative.markings.last().unwrap().paint, Paint::Yellow);
        assert_eq!(positive.markings.first().unwrap().paint, Paint::Yellow);
        let clear = positive.offset_from_reference_m
            - negative.offset_from_reference_m
            - 2.0 * (positive.spec.half_width_m + positive.spec.shoulder_m);
        assert!((clear - plan.median_clear_m).abs() < 1e-5);
        assert_eq!(
            negative.spec.points_m[0][2],
            negative.offset_from_reference_m
        );
        assert_eq!(
            positive.spec.points_m[0][2],
            positive.offset_from_reference_m
        );
    }

    #[test]
    fn cooked_divided_highway_owns_distinct_cells_and_matches_combined_draw_support() {
        let (width, height) = (43, 49);
        let terrain = RoadTerrain {
            width,
            height,
            origin_xz_m: [-21.0, -24.0],
            cell_size_m: 1.0,
            heights_m: (0..height)
                .flat_map(|z| (0..width).map(move |x| x as f32 * 0.026 + z as f32 * 0.014))
                .collect(),
        };
        let plan = RoadFamily::DividedHighway.plan(606, &STRAIGHT, 17).unwrap();
        let support = plan.cook_support(&terrain).unwrap();
        let specs = plan
            .carriageways
            .iter()
            .map(|road| road.spec.clone())
            .collect::<Vec<_>>();
        let combined = cook_bound_network(&terrain, &specs).unwrap();
        let mut surveyed_heights = Vec::new();
        for strip in &plan.carriageways {
            assert!(support.owned_cells(strip.support_id) > 100);
            let center = Vec2::new(0.0, strip.offset_from_reference_m);
            let (owner, ground) = support.sample(center).unwrap();
            assert_eq!(owner, strip.support_id);
            assert_eq!(
                ground.to_bits(),
                combined.sample_height(center).unwrap().to_bits()
            );
            surveyed_heights.push(ground);
            let solid = strip.markings[0];
            let point = support.marking_point(strip.support_id, solid, 8.0).unwrap();
            assert_eq!(
                combined.sample_height(Vec2::new(point[0], point[2])),
                Some(point[1])
            );
            assert!(
                support
                    .marking_point(strip.support_id, strip.markings[1], 8.0)
                    .is_none()
            );
            assert!(
                support
                    .marking_point(strip.support_id, solid, 100.0)
                    .is_none()
            );
        }
        assert!((surveyed_heights[0] - surveyed_heights[1]).abs() > 0.10);
        assert!(
            support.sample(Vec2::ZERO).is_none(),
            "median must be the source terrain"
        );
        let unmodified_median = terrain.heights_m[24 * width as usize + 21];
        assert_eq!(combined.sample_height(Vec2::ZERO), Some(unmodified_median));
    }

    #[test]
    fn sharp_offsets_and_conflicting_ownership_are_rejected() {
        let sharp = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 10.0]];
        assert!(matches!(
            RoadFamily::Freeway.plan(82, &sharp, 7),
            Err(RoadFamilyError::OffsetFolds { .. })
        ));
        let mut plan = RoadFamily::DividedHighway.plan(82, &STRAIGHT, 7).unwrap();
        plan.carriageways[1].spec = plan.carriageways[0].spec.clone();
        let terrain = RoadTerrain {
            width: 41,
            height: 43,
            origin_xz_m: [-20., -21.],
            cell_size_m: 1.0,
            heights_m: vec![0.0; 41 * 43],
        };
        assert!(matches!(
            plan.cook_support(&terrain),
            Err(RoadFamilyError::SharedSupport { .. })
        ));
    }
}
