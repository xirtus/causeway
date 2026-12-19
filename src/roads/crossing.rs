// SPDX-License-Identifier: MPL-2.0

//! Authored crossing supports. A bridge adds a deck over its existing bed, while a
//! ford keeps the bed and borrows depth and current from its existing water owner.

use crate::WaterSample;
use crate::schema::RoadTerrain;
pub use crate::schema::{RoadCrossingKind, RoadCrossingSpec};
use bevy_math::{Vec2, Vec3};
use thiserror::Error;

use crate::field::HeightField;

use super::authored::{AuthoredRoadNetwork, RoadPatchMesh};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoadSupportLayer {
    Bed,
    Deck,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossingSupport {
    pub layer: RoadSupportLayer,
    pub height_m: f32,
    pub normal: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedFordWater {
    pub bed_height_m: f32,
    pub sample: WaterSample,
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum RoadCrossingError {
    #[error("invalid crossing coordinates, width or thickness")]
    InvalidSpec,
    #[error("crossing footprint must fit in the bound ground")]
    OutsideTerrain,
    #[error("invalid crossing terrain")]
    InvalidTerrain,
    #[error("the bridge interior requires clearance below the deck")]
    BlockedDeck,
    #[error("a bridge approach has more than 12% longitudinal grade")]
    SteepDeck,
    #[error(
        "a road changes the authored ford bed; end or trim the road approaches outside the ford"
    )]
    ChangedFordBed,
}

/// A span described in the horizontal frame of its authored endpoints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoadCrossingSpan {
    start: Vec3,
    end: Vec3,
    forward: Vec2,
    length: f32,
    half_width: f32,
}

impl RoadCrossingSpan {
    /// Construct a span for a previously shaped site, using its measured deck heights.
    pub fn new(start: Vec3, end: Vec3, half_width_m: f32) -> Result<Self, RoadCrossingError> {
        let delta = xz(end) - xz(start);
        let length = delta.length();
        if !start.is_finite()
            || !end.is_finite()
            || !half_width_m.is_finite()
            || !(0.1..=100.0).contains(&half_width_m)
            || !length.is_finite()
            || !(0.1..=2_000.0).contains(&length)
        {
            return Err(RoadCrossingError::InvalidSpec);
        }
        Ok(Self {
            start,
            end,
            forward: delta / length,
            length,
            half_width: half_width_m,
        })
    }

    fn right(self) -> Vec2 {
        Vec2::new(-self.forward.y, self.forward.x)
    }

    fn distance_along(self, point: Vec2) -> Option<f32> {
        if !point.is_finite() {
            return None;
        }
        let from_start = point - xz(self.start);
        let distance = from_start.dot(self.forward);
        let lateral = self.forward.perp_dot(from_start);
        ((-1e-4..=self.length + 1e-4).contains(&distance)
            && lateral.abs() <= self.half_width + 1e-4)
            .then(|| distance.clamp(0.0, self.length))
    }

    fn center_at(self, t: f32) -> Vec3 {
        self.start.lerp(self.end, t)
    }

    fn grade(self) -> f32 {
        (self.end.y - self.start.y) / self.length
    }

    #[must_use]
    pub fn deck_height(self, point: Vec2) -> Option<f32> {
        self.distance_along(point)
            .map(|d| self.center_at(d / self.length).y)
    }

    #[must_use]
    pub fn deck_support_below(self, point: Vec3) -> Option<CrossingSupport> {
        let height_m = self.deck_height(xz(point))?;
        if !point.y.is_finite() || point.y < height_m - 1e-4 {
            return None;
        }
        let grade = self.grade();
        Some(CrossingSupport {
            layer: RoadSupportLayer::Deck,
            height_m,
            normal: Vec3::new(-grade * self.forward.x, 1.0, -grade * self.forward.y).normalize(),
        })
    }

    /// Actual segment/deck-plane intersection for native wheel suspension.
    #[must_use]
    pub fn raycast_deck(self, from: Vec3, to: Vec3) -> Option<(f32, CrossingSupport)> {
        if !from.is_finite() || !to.is_finite() {
            return None;
        }
        let delta = to - from;
        let grade = self.grade();
        let plane_at_from = self.start.y + grade * (xz(from) - xz(self.start)).dot(self.forward);
        let approach = delta.y - grade * xz(delta).dot(self.forward);
        if approach >= -1e-6 {
            return None;
        }
        let fraction = (plane_at_from - from.y) / approach;
        if !(0.0..=1.0).contains(&fraction) {
            return None;
        }
        let point = from + delta * fraction;
        let height_m = self.deck_height(xz(point))?;
        Some((
            fraction,
            CrossingSupport {
                layer: RoadSupportLayer::Deck,
                height_m,
                normal: Vec3::new(-grade * self.forward.x, 1.0, -grade * self.forward.y)
                    .normalize(),
            },
        ))
    }

    fn deck_corners(self) -> [Vec3; 4] {
        let side = self.right() * self.half_width;
        let off = Vec3::new(side.x, 0.0, side.y);
        [
            self.start - off,
            self.start + off,
            self.end - off,
            self.end + off,
        ]
    }

    fn closed_deck_mesh(self, thickness: f32) -> RoadPatchMesh {
        let corners = self.deck_corners();
        let positions_m = corners
            .into_iter()
            .chain(corners.into_iter().map(|p| p - Vec3::Y * thickness))
            .map(|p| p.to_array())
            .collect();
        let triangle_indices = vec![
            0, 1, 2, 1, 3, 2, // top
            4, 6, 5, 5, 6, 7, // bottom
            0, 2, 4, 2, 6, 4, // left
            1, 5, 3, 3, 5, 7, // right
            0, 4, 1, 1, 4, 5, // first end
            2, 3, 6, 3, 7, 6, // last end
        ];
        RoadPatchMesh {
            positions_m,
            triangle_indices,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CookedRoadCrossing {
    span: RoadCrossingSpan,
    deck: Option<RoadPatchMesh>,
}

impl CookedRoadCrossing {
    #[must_use]
    pub fn deck_mesh(&self) -> Option<&RoadPatchMesh> {
        self.deck.as_ref()
    }

    #[must_use]
    pub fn deck_height(&self, point: Vec2) -> Option<f32> {
        self.deck.as_ref()?;
        self.span.deck_height(point)
    }

    /// Return the highest solid surface below the observer. The river bed remains
    /// available to actors under a bridge and is never set to the bridge height.
    #[must_use]
    pub fn surface_below(&self, terrain: &HeightField, point: Vec3) -> Option<CrossingSupport> {
        self.span.distance_along(xz(point))?;
        if !point.y.is_finite() {
            return None;
        }
        let deck = self
            .deck
            .as_ref()
            .and_then(|_| self.span.deck_support_below(point));
        let bed = bed_height(terrain, xz(point)).filter(|&height| height <= point.y + 1e-4);
        if let Some(deck) = deck
            && bed.is_none_or(|bed| deck.height_m >= bed)
        {
            return Some(deck);
        }
        let height_m = bed?;
        Some(CrossingSupport {
            layer: RoadSupportLayer::Bed,
            height_m,
            normal: terrain.normal_at(xz(point)),
        })
    }

    /// Bind a ford to the scene's water authority. No water or terrain state is
    /// synthesized here. The query position uses the ford bed and the response is
    /// forwarded, including its depth, velocity, normal and wave displacement.
    pub fn ford_water_at(
        &self,
        terrain: &HeightField,
        point: Vec2,
        query: impl FnOnce(Vec3) -> Option<WaterSample>,
    ) -> Option<SharedFordWater> {
        if self.deck.is_some() {
            return None;
        }
        self.span.distance_along(point)?;
        let bed_height_m = bed_height(terrain, point)?;
        let sample = query(Vec3::new(point.x, bed_height_m, point.y))?;
        Some(SharedFordWater {
            bed_height_m,
            sample,
        })
    }
}

/// Cook only an explicit crossing. An authored ford reuses the installed river
/// bed, so a terrain or river author can preserve the crossing grade exactly.
pub fn cook_road_crossing(
    terrain: &HeightField,
    spec: &RoadCrossingSpec,
) -> Result<CookedRoadCrossing, RoadCrossingError> {
    spec.validate()
        .map_err(|_| RoadCrossingError::InvalidSpec)?;
    let span = RoadCrossingSpan::new(
        Vec3::from_array(spec.start_m),
        Vec3::from_array(spec.end_m),
        spec.half_width_m,
    )?;
    if terrain.width < 2
        || terrain.height < 2
        || !terrain.bounds_min.is_finite()
        || !terrain.bounds_max().is_finite()
        || !terrain.cell_size.is_finite()
        || terrain.cell_size <= 0.0
        || terrain.data.len() != (u64::from(terrain.width) * u64::from(terrain.height)) as usize
        || terrain.data.iter().any(|h| !h.is_finite())
    {
        return Err(RoadCrossingError::InvalidTerrain);
    }
    if span
        .deck_corners()
        .into_iter()
        .any(|p| !contains(terrain, xz(p)))
    {
        return Err(RoadCrossingError::OutsideTerrain);
    }
    let deck = match spec.kind {
        RoadCrossingKind::Ford => None,
        RoadCrossingKind::Bridge { thickness_m } => {
            if !thickness_m.is_finite() || !(0.05..=5.0).contains(&thickness_m) {
                return Err(RoadCrossingError::InvalidSpec);
            }
            if span.grade().abs() > 0.12 {
                return Err(RoadCrossingError::SteepDeck);
            }
            // The interior needs a separate underpass. At the endpoint sections
            // the existing approach bank may meet the bridge slab.
            let sections = ((span.length / terrain.cell_size * 2.0).ceil() as usize).clamp(8, 4096);
            let offsets =
                ((span.half_width * 4.0 / terrain.cell_size).ceil() as usize).clamp(2, 512);
            for i in 1..sections {
                let t = i as f32 / sections as f32;
                if !(0.2..=0.8).contains(&t) {
                    continue;
                }
                let center = span.center_at(t);
                for j in 0..=offsets {
                    let d = (2.0 * (j as f32 / offsets as f32) - 1.0) * span.half_width;
                    let p = xz(center) + span.right() * d;
                    let bed = bed_height(terrain, p).ok_or(RoadCrossingError::OutsideTerrain)?;
                    if center.y - thickness_m - bed < 0.02 {
                        return Err(RoadCrossingError::BlockedDeck);
                    }
                }
            }
            Some(span.closed_deck_mesh(thickness_m))
        }
    };
    Ok(CookedRoadCrossing { span, deck })
}

pub fn cook_bound_crossing(
    terrain: &RoadTerrain,
    spec: &RoadCrossingSpec,
) -> Result<CookedRoadCrossing, RoadCrossingError> {
    terrain
        .validate()
        .map_err(|_| RoadCrossingError::InvalidTerrain)?;
    let field = HeightField::from_data(
        terrain.width,
        terrain.height,
        Vec2::from_array(terrain.origin_xz_m),
        terrain.cell_size_m,
        terrain.heights_m.clone(),
    )
    .map_err(|_| RoadCrossingError::InvalidTerrain)?;
    cook_road_crossing(&field, spec)
}

/// Check a crossing against the scene's final support mesh as well as its
/// authored base. A graded approach must preserve the bed beneath a ford.
pub fn cook_scene_crossing(
    terrain: &RoadTerrain,
    network: &AuthoredRoadNetwork,
    spec: &RoadCrossingSpec,
) -> Result<CookedRoadCrossing, RoadCrossingError> {
    let crossing = cook_bound_crossing(terrain, spec)?;
    if network.patches.is_empty() {
        return Ok(crossing);
    }
    let span = crossing.span;
    let divisions = network
        .patches
        .iter()
        .map(|p| p.subdivisions)
        .max()
        .unwrap_or(1) as f32;
    let spacing = (network.surface.cell_size / divisions).min(0.125);
    let steps = (span.length / spacing).ceil().clamp(2.0, 4096.0) as usize;
    let shoulders = (2.0 * span.half_width / spacing).ceil().clamp(2.0, 512.0) as usize;
    let base = match spec.kind {
        RoadCrossingKind::Bridge { .. } => None,
        RoadCrossingKind::Ford => Some(
            HeightField::from_data(
                terrain.width,
                terrain.height,
                Vec2::from_array(terrain.origin_xz_m),
                terrain.cell_size_m,
                terrain.heights_m.clone(),
            )
            .map_err(|_| RoadCrossingError::InvalidTerrain)?,
        ),
    };
    for i in 0..=steps {
        let center = span.center_at(i as f32 / steps as f32);
        for j in 0..=shoulders {
            let offset = (2.0 * j as f32 / shoulders as f32 - 1.0) * span.half_width;
            let point = xz(center) + span.right() * offset;
            let cooked = network
                .sample_height(point)
                .ok_or(RoadCrossingError::OutsideTerrain)?;
            if let Some(base) = &base {
                let bed = bed_height(base, point).ok_or(RoadCrossingError::OutsideTerrain)?;
                if (bed - cooked).abs() > 0.001 {
                    return Err(RoadCrossingError::ChangedFordBed);
                }
            } else if let RoadCrossingKind::Bridge { thickness_m } = spec.kind
                && i > 0
                && i < steps
                && center.y - thickness_m - cooked < 0.02
            {
                return Err(RoadCrossingError::BlockedDeck);
            }
        }
    }
    Ok(crossing)
}

fn xz(point: Vec3) -> Vec2 {
    Vec2::new(point.x, point.z)
}

fn contains(terrain: &HeightField, point: Vec2) -> bool {
    point.is_finite()
        && point.cmpge(terrain.bounds_min).all()
        && point.cmple(terrain.bounds_max()).all()
}

/// Match the shared terrain triangle diagonal at the ford and under a bridge.
fn bed_height(terrain: &HeightField, point: Vec2) -> Option<f32> {
    if !contains(terrain, point) {
        return None;
    }
    let grid = terrain.world_to_grid(point);
    let x = (grid.x.floor() as u32).min(terrain.width - 2);
    let z = (grid.y.floor() as u32).min(terrain.height - 2);
    let u = (grid.x - x as f32).clamp(0.0, 1.0);
    let v = (grid.y - z as f32).clamp(0.0, 1.0);
    let a = terrain.get(x, z)?;
    let b = terrain.get(x + 1, z)?;
    let c = terrain.get(x, z + 1)?;
    let d = terrain.get(x + 1, z + 1)?;
    Some(if u + v <= 1.0 {
        a + (b - a) * u + (c - a) * v
    } else {
        d + (c - d) * (1.0 - u) + (b - d) * (1.0 - v)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> HeightField {
        let mut ground = HeightField::new(25, 25, Vec2::splat(-12.0), 1.0).unwrap();
        for (index, height) in ground.data.iter_mut().enumerate() {
            let x = index % ground.width as usize;
            *height = if x < 8 || x > 16 {
                2.0
            } else {
                -0.4 + (x as f32 - 12.0).abs() * 0.03
            };
        }
        ground
    }

    fn span(kind: RoadCrossingKind) -> RoadCrossingSpec {
        RoadCrossingSpec {
            start_m: [-6.0, 2.0, 0.0],
            end_m: [6.0, 2.0, 0.0],
            half_width_m: 1.8,
            kind,
        }
    }

    #[test]
    fn bridge_preserves_a_distinct_bed_and_is_a_watertight_slab() {
        let terrain = base();
        let bridge = cook_road_crossing(
            &terrain,
            &span(RoadCrossingKind::Bridge { thickness_m: 0.25 }),
        )
        .unwrap();
        let deck = bridge.surface_below(&terrain, Vec3::Y * 3.0).unwrap();
        let under = bridge.surface_below(&terrain, Vec3::Y * 0.5).unwrap();
        assert_eq!(deck.layer, RoadSupportLayer::Deck);
        assert_eq!(deck.height_m, 2.0);
        assert_eq!(under.layer, RoadSupportLayer::Bed);
        assert!((under.height_m + 0.4).abs() < 1e-6);
        let (fraction, hit) = bridge
            .span
            .raycast_deck(Vec3::Y * 3.0, Vec3::new(0.5, 1.0, 0.0))
            .unwrap();
        assert_eq!(fraction, 0.5);
        assert_eq!(hit, deck);
        assert!(bridge.span.raycast_deck(Vec3::Y, -Vec3::Y).is_none());
        let mesh = bridge.deck_mesh().unwrap();
        let mut usages = std::collections::BTreeMap::new();
        for tri in mesh.triangle_indices.chunks_exact(3) {
            for [a, b] in [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]] {
                *usages.entry([a.min(b), a.max(b)]).or_insert(0) += 1;
            }
        }
        assert!(usages.values().all(|&n| n == 2));
    }

    #[test]
    fn ford_reuses_bed_grade_and_forwards_existing_water_authority() {
        let terrain = base();
        let original = terrain.clone();
        let ford = cook_road_crossing(&terrain, &span(RoadCrossingKind::Ford)).unwrap();
        assert!(ford.deck_mesh().is_none());
        let wet = WaterSample {
            depth: 0.34,
            wetness: 0.8,
            flow: Vec2::new(0.15, -1.3),
            ripple: 0.02,
            normal: Vec3::Y,
        };
        let shared = ford
            .ford_water_at(&terrain, Vec2::ZERO, |bed| {
                assert!((bed.y + 0.4).abs() < 1e-6);
                Some(wet)
            })
            .unwrap();
        assert_eq!(shared.sample, wet);
        assert_eq!(terrain, original);
        assert_eq!(
            ford.surface_below(&terrain, Vec3::Y).unwrap().height_m,
            shared.bed_height_m
        );
        assert!(
            ford.ford_water_at(&terrain, Vec2::new(0.0, 2.5), |_| unreachable!())
                .is_none()
        );
    }

    #[test]
    fn bridge_rejects_blocked_clearance_and_out_of_tile_bounds() {
        let terrain = base();
        let mut bridge = span(RoadCrossingKind::Bridge { thickness_m: 0.25 });
        bridge.start_m[1] = -0.3;
        bridge.end_m[1] = -0.3;
        assert!(matches!(
            cook_road_crossing(&terrain, &bridge),
            Err(RoadCrossingError::BlockedDeck)
        ));
        bridge.end_m[0] = 15.0;
        assert!(matches!(
            cook_road_crossing(&terrain, &bridge),
            Err(RoadCrossingError::OutsideTerrain)
        ));
    }
}
