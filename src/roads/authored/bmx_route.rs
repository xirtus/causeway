// SPDX-License-Identifier: MPL-2.0

//! An opt-in route candidate for an authored BMX corridor.

use super::{bound_heightfield, cook_bound_road};
use crate::field::MaskField;
use crate::roads::{RoadRouteConfig, RoadStructureTag, route_road_anisotropic_with_tags};
use crate::schema::{BmxTrailProfile, RoadEdgeStyle, RoadMaterial, RoadSpec, RoadTerrain};
use bevy_math::Vec2;
use std::collections::BTreeSet;

/// Suggest a trail between two pins. The protected grid vertices are supplied
/// by the scene owner, for example from the baked stream or other road masks.
/// The normal scene transaction still owns insertion and overlap checks.
pub fn suggest_bmx_route(
    terrain: &RoadTerrain,
    start: Vec2,
    goal: Vec2,
    protected: &[[u32; 2]],
    seed: u64,
    profile: BmxTrailProfile,
) -> Result<RoadSpec, String> {
    let source = bound_heightfield(terrain).map_err(|error| error.to_string())?;
    let mut spec = RoadSpec {
        material: RoadMaterial::Dirt,
        edges: [RoadEdgeStyle::SoftVerge, RoadEdgeStyle::AngledDitch],
        half_width_m: 1.25,
        shoulder_m: 0.40,
        apron_m: 2.0,
        bmx: Some(profile),
        seed,
        ..RoadSpec::default()
    };
    let radius = spec.half_width_m + spec.shoulder_m + spec.apron_m;
    let pad = Vec2::splat(radius);
    if [start, goal].into_iter().any(|pin| {
        !pin.is_finite()
            || pin.cmplt(source.bounds_min + pad).any()
            || pin.cmpgt(source.bounds_max() - pad).any()
    }) || start.distance(goal) < source.cell_size.max(4.0)
    {
        return Err(
            "BMX route pins must have room for the apron and be meaningfully separated".into(),
        );
    }
    if protected.len() > 4096
        || protected
            .iter()
            .any(|p| p[0] >= source.width || p[1] >= source.height)
    {
        return Err("invalid BMX route protection mask coordinates or budget".into());
    }
    profile.validate()?;
    let protected: BTreeSet<_> = protected.iter().copied().collect();
    let mut mask = MaskField::new_f32("BMX protected drainage", source.width, source.height, 0.0)
        .map_err(|error| error.to_string())?;
    // A separable, bounded dilation gives planning clearance for the whole
    // corridor without visiting a neighborhood separately for each protected cell.
    let cells = ((radius / source.cell_size).ceil() as u32)
        .saturating_add(1)
        .min(source.width.max(source.height));
    for z in 0..source.height {
        let mut blocked_until = None;
        for x in 0..source.width {
            let search = x.saturating_add(cells).min(source.width - 1);
            let first = if x == 0 { 0 } else { search };
            if (x == 0 || x.saturating_add(cells) < source.width)
                && (first..=search).any(|candidate| protected.contains(&[candidate, z]))
            {
                blocked_until = Some(search.saturating_add(cells));
            }
            if blocked_until.is_some_and(|last| last >= x) {
                mask.set_f32(x, z, 1.0);
            }
        }
    }
    let mut clearance = mask.clone();
    for x in 0..source.width {
        let mut blocked_until = None;
        for z in 0..source.height {
            let search = z.saturating_add(cells).min(source.height - 1);
            let first = if z == 0 { 0 } else { search };
            if (z == 0 || z.saturating_add(cells) < source.height)
                && (first..=search).any(|candidate| mask.get_f32(x, candidate) > 0.5)
            {
                blocked_until = Some(search.saturating_add(cells));
            }
            if blocked_until.is_some_and(|last| last >= z) {
                clearance.set_f32(x, z, 1.0);
            }
        }
    }
    let route = route_road_anisotropic_with_tags(
        &source,
        Some(&clearance),
        None,
        None,
        start,
        goal,
        &RoadRouteConfig {
            water_weight: 4_000.0,
            bridge_fill_threshold: 1.5,
            tunnel_cut_threshold: 2.0,
            ..RoadRouteConfig::default()
        },
    );
    if route
        .structure_tags
        .iter()
        .any(|tag| *tag != RoadStructureTag::Normal)
    {
        return Err("BMX route would need an explicit crossing".into());
    }
    spec.points_m = route
        .waypoints
        .iter()
        .zip(route.elevations)
        .map(|(p, y)| [p.x, y, p.y])
        .collect();

    // The spline can swing beyond the planning polyline and the router has a
    // straight fallback. Verify actual refined cell ownership before proposing.
    let road = cook_bound_road(terrain, &spec).map_err(|error| error.to_string())?;
    if road.patches.iter().any(|patch| {
        let [x, z] = patch.cell;
        [[x, z], [x + 1, z], [x, z + 1], [x + 1, z + 1]]
            .iter()
            .any(|corner| protected.contains(corner))
    }) {
        return Err("BMX route apron overlaps protected drainage or terrain".into());
    }
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_route_passes_cook_and_refuses_a_protected_swale() {
        let size = 37;
        let terrain = RoadTerrain {
            width: size,
            height: size,
            origin_xz_m: [-18.0; 2],
            cell_size_m: 1.0,
            heights_m: (0..size * size)
                .map(|i| {
                    let x = (i % size) as f32 - 18.0;
                    let z = (i / size) as f32 - 18.0;
                    0.025 * x + 0.035 * z - 0.12 * (-(z / 1.5).powi(2)).exp()
                })
                .collect(),
        };
        let start = Vec2::new(-12.0, -2.0);
        let goal = Vec2::new(12.0, -2.0);
        let profile = BmxTrailProfile::default();
        let control = suggest_bmx_route(&terrain, start, goal, &[[7, 28]], 52, profile).unwrap();
        assert_eq!(control.bmx, Some(profile));
        assert_eq!(control.points_m[0][0], start.x);
        assert_eq!(control.points_m.last().unwrap()[0], goal.x);
        let protected: Vec<_> = (0..size).map(|z| [18, z]).collect();
        assert!(suggest_bmx_route(&terrain, start, goal, &protected, 52, profile).is_err());
    }
}
