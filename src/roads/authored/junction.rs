// SPDX-License-Identifier: MPL-2.0

//! Explicit at-grade tie-in between one through road and the end of one branch.

use bevy_math::Vec2;
use serde::{Deserialize, Serialize};

use super::*;

const SNAP_TOLERANCE_M: f32 = 0.05;
const MAX_PIN_ADJUSTMENT_M: f32 = 0.18;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AtGradeTJunction {
    pub position_xz_m: [f32; 2],
    pub pinned_height_m: f32,
}

/// Fit and join a single explicitly authored T. An overlap elsewhere still fails.
/// Through and branch are returned in that order. The joined core uses through material.
pub fn cook_bound_t_junction(
    terrain: &RoadTerrain,
    through: &RoadSpec,
    branch: &RoadSpec,
    junction: AtGradeTJunction,
) -> Result<AuthoredRoadNetwork, AuthoredRoadError> {
    if through.bmx.is_some() {
        return Err(AuthoredRoadError::InvalidJunction(
            "an active BMX tread cannot serve as the through route of a road junction",
        ));
    }
    let source = bound_heightfield(terrain)?;
    let point = Vec2::from_array(junction.position_xz_m);
    if !point.is_finite() || !junction.pinned_height_m.is_finite() {
        return Err(AuthoredRoadError::InvalidJunction(
            "pin must have finite coordinates",
        ));
    }
    let a = cook_authored_road(&source, through)?;
    let b = cook_authored_road(&source, branch)?;
    let cross = a
        .centerline
        .closest_sample(point)
        .ok_or(AuthoredRoadError::InvalidJunction("through road is empty"))?;
    let distance_to_ends = cross
        .arc_length
        .min(a.centerline.total_length - cross.arc_length);
    if cross.signed_dist.abs() > SNAP_TOLERANCE_M || distance_to_ends < through.half_width_m * 2.0 {
        return Err(AuthoredRoadError::InvalidJunction(
            "pin must snap to the interior of the through centerline",
        ));
    }
    let stations = &b.centerline.stations;
    let (end, along_branch) = if point.distance(stations[0].position) <= SNAP_TOLERANCE_M {
        (stations[0], stations[0].tangent)
    } else {
        let last = stations[stations.len() - 1];
        if point.distance(last.position) > SNAP_TOLERANCE_M {
            return Err(AuthoredRoadError::InvalidJunction(
                "branch must end at the pin",
            ));
        }
        (last, -last.tangent)
    };
    let cosine = cross.tangent.dot(along_branch);
    if cosine.abs() > 0.5 {
        return Err(AuthoredRoadError::InvalidJunction(
            "entry angle must be between 60 and 120 degrees",
        ));
    }
    let mut plane_span =
        (through.half_width_m + branch.half_width_m) / libm::sqrtf(1.0 - cosine * cosine);
    plane_span = plane_span.max(1.0);
    let height_a = a
        .sample_height(point)
        .ok_or(AuthoredRoadError::OutsideTerrain)?;
    let height_b = b
        .sample_height(point)
        .ok_or(AuthoredRoadError::OutsideTerrain)?;
    let pin_y = junction.pinned_height_m;
    let right = Vec2::new(-cross.tangent.y, cross.tangent.x);
    let gradient = cross.grade * cross.tangent - libm::tanf(cross.superelevation_rad) * right;
    let branch_grade = end.grade * end.tangent.dot(along_branch);
    if (height_a - pin_y).abs().max((height_b - pin_y).abs()) > MAX_PIN_ADJUSTMENT_M
        || (gradient.dot(along_branch) - branch_grade).abs() > 0.12
    {
        return Err(AuthoredRoadError::InvalidJunction(
            "pinned grade does not match both approaches",
        ));
    }
    let plane = JunctionPlane {
        point,
        pin_y,
        gradient,
        away_from_pin: along_branch,
        inner_m: (through.half_width_m.min(branch.half_width_m) * 0.75)
            .max(source.cell_size * 2.0 / MAX_SUBDIVISIONS as f32),
        outer_m: plane_span + source.cell_size,
        back_m: through.half_width_m * 0.85,
    };
    let reach = |spec: &RoadSpec| spec.half_width_m + spec.shoulder_m + spec.apron_m;
    let overlap_limit = reach(through).hypot(reach(branch)) / libm::sqrtf(1.0 - cosine * cosine);
    let cell_pad = source.cell_size * std::f32::consts::SQRT_2;
    let modify_radius = overlap_limit.max(plane.outer_m) + cell_pad;
    let pitch_subdivisions = a
        .patches
        .first()
        .or(b.patches.first())
        .ok_or(AuthoredRoadError::InvalidJunction(
            "neither approach covers terrain",
        ))?
        .subdivisions;
    let cell_samples = ((pitch_subdivisions + 1) * (pitch_subdivisions + 1)) as usize;

    let mut ownership = BTreeMap::<[u32; 2], [bool; 2]>::new();
    for (index, road) in [&a, &b].into_iter().enumerate() {
        for patch in &road.patches {
            ownership.entry(patch.cell).or_default()[index] = true;
        }
    }
    if ownership.len() > MAX_REFINED_VERTICES / cell_samples {
        return Err(AuthoredRoadError::Budget(
            "junction needs too many refined vertices",
        ));
    }

    let mut network = AuthoredRoadNetwork {
        centerlines: vec![a.centerline.clone(), b.centerline.clone()],
        surface: source.clone(),
        roadside: RoadsideField::new(source.width, source.height)
            .map_err(|_| AuthoredRoadError::InvalidTerrain)?,
        patches: Vec::with_capacity(ownership.len()),
        patch_materials: Vec::with_capacity(ownership.len()),
        ecology: RoadsideEcologyOutput::default(),
    };
    for (cell, [has_a, has_b]) in ownership {
        let start = source.cell_world_pos(cell[0], cell[1]);
        let is_near = start.distance(point) <= modify_radius;
        if has_a && has_b && !is_near {
            return Err(AuthoredRoadError::RoadOwnershipConflict { cell });
        }

        let original = corners(&source, cell);
        let n = pitch_subdivisions;
        let mut heights_m = Vec::with_capacity(cell_samples);
        for z in 0..=n {
            for x in 0..=n {
                let xz = patch_point(&source, cell, n, x, z);
                let upstream = triangle_height(original, x as f32 / n as f32, z as f32 / n as f32);
                let shape = if is_near {
                    plane.shape(xz, upstream, &a, through, &b, branch)
                } else if has_a {
                    (a.sample_height(xz).unwrap_or(upstream), 0.0, false)
                } else {
                    (b.sample_height(xz).unwrap_or(upstream), 1.0, false)
                };
                heights_m.push(shape.0);
                if (x == 0 || x == n) && (z == 0 || z == n) {
                    let gx = cell[0] + u32::from(x == n);
                    let gz = cell[1] + u32::from(z == n);
                    let i = gz as usize * source.width as usize + gx as usize;
                    network.surface.data[i] = shape.0;
                    let mut mask = if shape.2 {
                        RoadsideCell {
                            cut_fill_delta: upstream - shape.0,
                            zone_blend: 0.0,
                            ..Default::default()
                        }
                    } else if shape.1 > 0.5 {
                        b.roadside.cells[i]
                    } else {
                        a.roadside.cells[i]
                    };
                    mask.cut_fill_delta = upstream - shape.0;
                    network.roadside.cells[i] = mask;
                }
            }
        }
        network.patches.push(RoadSurfacePatch {
            cell,
            subdivisions: n,
            heights_m,
        });
        let cell_center = start + Vec2::splat(source.cell_size * 0.5);
        let nearest = |road: &AuthoredRoad, width: f32| {
            road.centerline
                .closest_sample(cell_center)
                .map_or(f32::INFINITY, |sample| sample.signed_dist.abs() / width)
        };
        let through_material = has_a
            && (!has_b
                || cell_center.distance(point) <= plane.inner_m
                || nearest(&a, through.half_width_m) <= nearest(&b, branch.half_width_m));
        network.patch_materials.push(if through_material {
            through.material
        } else {
            branch.material
        });
    }
    network.ecology = junction_ecology(&network, &a, through.seed, &b, branch.seed, &plane);
    Ok(network)
}

struct JunctionPlane {
    point: Vec2,
    pin_y: f32,
    gradient: Vec2,
    away_from_pin: Vec2,
    inner_m: f32,
    outer_m: f32,
    back_m: f32,
}

impl JunctionPlane {
    fn shape(
        &self,
        xz: Vec2,
        base: f32,
        through: &AuthoredRoad,
        through_spec: &RoadSpec,
        branch: &AuthoredRoad,
        branch_spec: &RoadSpec,
    ) -> (f32, f32, bool) {
        let delta = xz - self.point;
        let clip_branch = smoothstep((delta.dot(self.away_from_pin) + self.back_m) / self.back_m);
        let a_influence = road_influence(through, through_spec, xz);
        let b_influence = road_influence(branch, branch_spec, xz) * clip_branch;
        let base_a = through.sample_height(xz).unwrap_or(base);
        let branch_surface = branch.sample_height(xz).unwrap_or(base);
        let base_b = if clip_branch >= 1.0 {
            branch_surface
        } else {
            base + (branch_surface - base) * clip_branch
        };
        let branch_weight = if b_influence <= 0.0 {
            0.0
        } else {
            b_influence / (a_influence + b_influence)
        };
        let inherited = if branch_weight <= 0.0 {
            base_a
        } else if branch_weight >= 1.0 {
            base_b
        } else {
            base_a + (base_b - base_a) * branch_weight
        };
        let pin_weight = (1.0
            - smoothstep((delta.length() - self.inner_m) / (self.outer_m - self.inner_m)))
            * a_influence.max(b_influence);
        let height = inherited + (self.pin_y + self.gradient.dot(delta) - inherited) * pin_weight;
        (height, branch_weight, pin_weight >= 0.5)
    }
}

fn road_influence(road: &AuthoredRoad, spec: &RoadSpec, point: Vec2) -> f32 {
    road.centerline.closest_sample(point).map_or(0.0, |sample| {
        1.0 - smoothstep(
            (sample.signed_dist.abs() - spec.half_width_m - spec.shoulder_m) / spec.apron_m,
        )
    })
}

fn junction_ecology(
    network: &AuthoredRoadNetwork,
    a: &AuthoredRoad,
    seed_a: u64,
    b: &AuthoredRoad,
    seed_b: u64,
    plane: &JunctionPlane,
) -> RoadsideEcologyOutput {
    let mut combined = RoadsideEcologyOutput::default();
    let seat = |road: &AuthoredRoad, position: &mut bevy_math::Vec3| {
        let p = Vec2::new(position.x, position.z);
        if p.distance(plane.point) < plane.outer_m {
            return false;
        }
        if let (Some(height), Some(original)) = (network.sample_height(p), road.sample_height(p)) {
            position.y += height - original;
            true
        } else {
            false
        }
    };
    for (road, seed, other) in [(a, seed_a, b), (b, seed_b, a)] {
        let clear_other = |position: bevy_math::Vec3| {
            other
                .centerline
                .closest_sample(Vec2::new(position.x, position.z))
                .is_none_or(|p| p.signed_dist.abs() > other.centerline.profile.shoulder_outer())
        };
        let mut output = generate_authored_roadside(road, seed);
        output
            .scatter_points
            .retain_mut(|p| clear_other(p.position) && seat(road, &mut p.position));
        output
            .furniture
            .retain_mut(|p| clear_other(p.position) && seat(road, &mut p.position));
        output
            .decal_anchors
            .retain_mut(|p| clear_other(p.position) && seat(road, &mut p.position));
        combined.scatter_points.append(&mut output.scatter_points);
        combined.furniture.append(&mut output.furniture);
        combined.decal_anchors.append(&mut output.decal_anchors);
    }
    combined
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crossing() -> (RoadTerrain, RoadSpec, RoadSpec, AtGradeTJunction) {
        let terrain = RoadTerrain {
            width: 47,
            height: 47,
            origin_xz_m: [-23.0, -23.0],
            cell_size_m: 1.0,
            heights_m: vec![0.0; 47 * 47],
        };
        let through = RoadSpec {
            points_m: vec![[-14.0, 0.0, 0.0], [14.0, 0.0, 0.0]],
            edges: [RoadEdgeStyle::SoftVerge; 2],
            apron_m: 2.0,
            ..RoadSpec::default()
        };
        let branch = RoadSpec {
            points_m: vec![[0.0, 0.0, 13.0], [0.0, 0.0, 0.0]],
            ..through.clone()
        };
        let pin = AtGradeTJunction {
            position_xz_m: [0.0, 0.0],
            pinned_height_m: 0.09,
        };
        (terrain, through, branch, pin)
    }

    #[test]
    fn authored_t_junction_pins_shared_support_and_preserves_outer_approaches() {
        let (terrain, through, branch, pin) = crossing();
        let road = cook_bound_t_junction(&terrain, &through, &branch, pin).unwrap();
        assert!(matches!(
            cook_bound_network(&terrain, &[through.clone(), branch.clone()]),
            Err(AuthoredRoadError::RoadOwnershipConflict { .. })
        ));
        assert_eq!(road.centerlines.len(), 2);
        assert!((road.sample_height(Vec2::ZERO).unwrap() - pin.pinned_height_m).abs() < 1e-6);
        let a = cook_bound_road(&terrain, &through).unwrap();
        let b = cook_bound_road(&terrain, &branch).unwrap();
        for (point, independent) in [(Vec2::new(-10.0, 0.0), a), (Vec2::new(0.0, 10.0), b)] {
            assert_eq!(road.sample_height(point), independent.sample_height(point));
        }
        for patch in &road.patches {
            let [x, z] = patch.cell;
            let side = (patch.subdivisions + 1) as usize;
            if let Some(next) = find_patch(&road.patches, [x + 1, z]) {
                for row in 0..side {
                    assert_eq!(
                        patch.heights_m[row * side + side - 1],
                        next.heights_m[row * side],
                        "vertical seam at ({x}, {z}) row {row}"
                    );
                }
            }
            if let Some(next) = find_patch(&road.patches, [x, z + 1]) {
                for col in 0..side {
                    assert_eq!(
                        patch.heights_m[(side - 1) * side + col],
                        next.heights_m[col],
                        "horizontal seam at ({x}, {z}) column {col}"
                    );
                }
            }
        }
    }

    #[test]
    fn authored_t_junction_rejects_unattached_branch_and_grade_conflict() {
        let (terrain, through, mut branch, pin) = crossing();
        let elevated_pin = AtGradeTJunction {
            pinned_height_m: 1.0,
            ..pin
        };
        assert!(matches!(
            cook_bound_t_junction(&terrain, &through, &branch, elevated_pin),
            Err(AuthoredRoadError::InvalidJunction(
                "pinned grade does not match both approaches"
            ))
        ));
        branch.points_m[1][2] = 0.5;
        assert!(matches!(
            cook_bound_t_junction(&terrain, &through, &branch, pin),
            Err(AuthoredRoadError::InvalidJunction(
                "branch must end at the pin"
            ))
        ));
    }
}
