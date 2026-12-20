// SPDX-License-Identifier: MPL-2.0

//! Deterministic terrain and support baking for an authored road in a scene.

use std::collections::{BTreeMap, HashMap};

mod bmx_route;
mod junction;
pub use bmx_route::suggest_bmx_route;
pub use junction::{AtGradeTJunction, cook_bound_t_junction};

use crate::bmx::{BmxSection, BmxTrailProfile};
use crate::schema::{RoadEdgeStyle, RoadMaterial, RoadSpec, RoadTerrain};
use bevy_math::Vec2;
use serde::Serialize;
use thiserror::Error;

use crate::field::{HeightField, RoadsideCell, RoadsideField};
use crate::roadside::{RoadsideEcologyOutput, generate_authored_roadside};

use super::corridor::{RoadCorridorStyle, RoadEdge, RoadMaterial as TerrainMaterial};
use super::support::{refined_height, triangle_height, triangle_indices as support_indices};
use super::{
    GradedRoadPolyline, RoadSpline, RoadStructureTag, RoadWidthProfile, refit_road_elevation,
};

const MAX_CONTROL_LENGTH_M: f32 = 8_192.0;
const REFINEMENT_PITCH_M: f32 = 0.04;
const MAX_SUBDIVISIONS: u32 = 64;
const MAX_REFINED_VERTICES: usize = 8_000_000;
const MAX_SEGMENT_CELL_REFERENCES: usize = 1_000_000;

#[derive(Debug, Error)]
pub enum AuthoredRoadError {
    #[error("invalid road: {0}")]
    InvalidRoad(String),
    #[error("terrain must contain at least two finite samples per axis at a positive cell size")]
    InvalidTerrain,
    #[error("road and its shoulders and apron must fit within the terrain")]
    OutsideTerrain,
    #[error("road fit requires an explicit bridge or tunnel near station {station_m:.1} m")]
    StructureRequired { station_m: f32 },
    #[error("road turns too sharply for its width near station {station_m:.1} m")]
    BendTooTight { station_m: f32 },
    #[error(
        "road crosses itself near station {station_m:.1} m; use separate road segments and an explicit junction"
    )]
    SelfIntersection { station_m: f32 },
    #[error("roads claim the same support cell {cell:?}; an explicit junction is required")]
    RoadOwnershipConflict { cell: [u32; 2] },
    #[error("invalid T-junction: {0}")]
    InvalidJunction(&'static str),
    #[error("road exceeds the authored cook budget: {0}")]
    Budget(&'static str),
}

/// Replaces a single upstream terrain quad with shared render and contact heights.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RoadSurfacePatch {
    pub cell: [u32; 2],
    pub subdivisions: u32,
    /// Row-major samples, including the shared boundary knots.
    pub heights_m: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RoadPatchMesh {
    pub positions_m: Vec<[f32; 3]>,
    pub triangle_indices: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AuthoredRoad {
    pub centerline: GradedRoadPolyline,
    pub material: RoadMaterial,
    pub wheel_offset_m: f32,
    /// Coarse grade retaining the original input dimensions, origin and pitch.
    pub surface: HeightField,
    pub roadside: RoadsideField,
    /// Sorted by base cell. Replace these coarse quads when emitting render triangles.
    pub patches: Vec<RoadSurfacePatch>,
}

impl AuthoredRoad {
    fn patch(&self, cell: [u32; 2]) -> Option<&RoadSurfacePatch> {
        find_patch(&self.patches, cell)
    }

    /// Query the same triangle surface as the renderer on any point within this terrain.
    #[must_use]
    pub fn sample_height(&self, point: Vec2) -> Option<f32> {
        sample_height(&self.surface, &self.patches, point)
    }

    /// Emit replacement triangles in the same diagonal convention as the support query.
    #[must_use]
    pub fn patch_mesh(&self, cell: [u32; 2]) -> Option<RoadPatchMesh> {
        let patch = self.patch(cell)?;
        let n = patch.subdivisions;
        let row = n + 1;
        let positions_m = patch
            .heights_m
            .iter()
            .enumerate()
            .map(|(i, y)| {
                let xz = patch_point(&self.surface, cell, n, i as u32 % row, i as u32 / row);
                [xz.x, *y, xz.y]
            })
            .collect();
        let mut triangle_indices = Vec::with_capacity((n * n * 6) as usize);
        for z in 0..n {
            for x in 0..n {
                let i = z * row + x;
                triangle_indices.extend_from_slice(&support_indices([
                    i,
                    i + 1,
                    i + row,
                    i + row + 1,
                ]));
            }
        }
        Some(RoadPatchMesh {
            positions_m,
            triangle_indices,
        })
    }

    /// Emit the whole bound terrain with local quads replaced and stitched to the base mesh.
    #[must_use]
    pub fn surface_mesh(&self) -> RoadPatchMesh {
        surface_mesh(&self.surface, &self.patches)
    }
}

/// Independent corridors sharing one base tile and one render/physics surface.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AuthoredRoadNetwork {
    /// Road order matches the supplied specs.
    pub centerlines: Vec<GradedRoadPolyline>,
    pub surface: HeightField,
    pub roadside: RoadsideField,
    pub patches: Vec<RoadSurfacePatch>,
    /// Material owner of each refined cell, in the same order as `patches`.
    pub patch_materials: Vec<RoadMaterial>,
    pub ecology: RoadsideEcologyOutput,
}

impl AuthoredRoadNetwork {
    #[must_use]
    pub fn surface_mesh(&self) -> RoadPatchMesh {
        surface_mesh(&self.surface, &self.patches)
    }

    #[must_use]
    pub fn sample_height(&self, point: Vec2) -> Option<f32> {
        sample_height(&self.surface, &self.patches, point)
    }
}

fn find_patch(patches: &[RoadSurfacePatch], cell: [u32; 2]) -> Option<&RoadSurfacePatch> {
    let index = patches
        .binary_search_by_key(&cell, |patch| patch.cell)
        .ok()?;
    patches.get(index)
}

fn sample_height(surface: &HeightField, patches: &[RoadSurfacePatch], point: Vec2) -> Option<f32> {
    if !point.is_finite()
        || point.cmplt(surface.bounds_min).any()
        || point.cmpgt(surface.bounds_max()).any()
    {
        return None;
    }
    let grid = (point - surface.bounds_min) / surface.cell_size;
    let x = (grid.x.floor() as u32).min(surface.width - 2);
    let z = (grid.y.floor() as u32).min(surface.height - 2);
    let u = (grid.x - x as f32).clamp(0.0, 1.0);
    let v = (grid.y - z as f32).clamp(0.0, 1.0);
    if let Some(patch) = find_patch(patches, [x, z]) {
        return Some(refined_height(patch.subdivisions as usize, u, v, |i| {
            patch.heights_m[i]
        }));
    }
    Some(triangle_height(corners(surface, [x, z]), u, v))
}

fn surface_mesh(terrain: &HeightField, patches: &[RoadSurfacePatch]) -> RoadPatchMesh {
    let positions_m = terrain
        .data
        .iter()
        .enumerate()
        .map(|(index, height)| {
            let index = index as u32;
            let xz = terrain.cell_world_pos(index % terrain.width, index / terrain.width);
            [xz.x, *height, xz.y]
        })
        .collect();
    let mut builder = SurfaceMeshBuilder {
        terrain,
        mesh: RoadPatchMesh {
            positions_m,
            triangle_indices: Vec::new(),
        },
        shared_edges: HashMap::new(),
    };
    for z in 0..terrain.height - 1 {
        for x in 0..terrain.width - 1 {
            if let Some(patch) = find_patch(patches, [x, z]) {
                let side = patch.subdivisions + 1;
                let mut ids = Vec::with_capacity((side * side) as usize);
                for pz in 0..side {
                    for px in 0..side {
                        ids.push(builder.patch_vertex(patch, px, pz));
                    }
                }
                for pz in 0..patch.subdivisions as usize {
                    for px in 0..patch.subdivisions as usize {
                        let i = pz * side as usize + px;
                        let row = side as usize;
                        builder
                            .mesh
                            .triangle_indices
                            .extend_from_slice(&support_indices([
                                ids[i],
                                ids[i + 1],
                                ids[i + row],
                                ids[i + row + 1],
                            ]));
                    }
                }
                continue;
            }

            let i00 = z * terrain.width + x;
            let i01 = i00 + terrain.width;
            let i10 = i00 + 1;
            let i11 = i01 + 1;
            // Preserve the two original planes. Insert shared fine edge indices
            // only where a neighboring quad was refined.
            let left = x
                .checked_sub(1)
                .and_then(|x_left| find_patch(patches, [x_left, z]));
            let top = z
                .checked_sub(1)
                .and_then(|z_top| find_patch(patches, [x, z_top]));
            let right = find_patch(patches, [x + 1, z]);
            let bottom = find_patch(patches, [x, z + 1]);
            if left.is_none() && top.is_none() && right.is_none() && bottom.is_none() {
                builder
                    .mesh
                    .triangle_indices
                    .extend_from_slice(&support_indices([i00, i10, i01, i11]));
                continue;
            }
            let mut first = vec![i00];
            if let Some(patch) = left {
                first.extend(
                    (1..patch.subdivisions)
                        .map(|k| builder.patch_vertex(patch, patch.subdivisions, k)),
                );
            }
            first.extend([i01, i10]);
            if let Some(patch) = top {
                first.extend(
                    (1..patch.subdivisions)
                        .rev()
                        .map(|k| builder.patch_vertex(patch, k, patch.subdivisions)),
                );
            }
            builder.stitch_triangle(&first, [i00, i01, i10]);
            let mut second = vec![i10, i01];
            if let Some(patch) = bottom {
                second.extend((1..patch.subdivisions).map(|k| builder.patch_vertex(patch, k, 0)));
            }
            second.push(i11);
            if let Some(patch) = right {
                second.extend(
                    (1..patch.subdivisions)
                        .rev()
                        .map(|k| builder.patch_vertex(patch, 0, k)),
                );
            }
            builder.stitch_triangle(&second, [i10, i01, i11]);
        }
    }
    builder.mesh
}

struct SurfaceMeshBuilder<'a> {
    terrain: &'a HeightField,
    mesh: RoadPatchMesh,
    shared_edges: HashMap<[u64; 2], u32>,
}

impl SurfaceMeshBuilder<'_> {
    fn patch_vertex(&mut self, patch: &RoadSurfacePatch, x: u32, z: u32) -> u32 {
        let n = patch.subdivisions;
        let edge_x = x == 0 || x == n;
        let edge_z = z == 0 || z == n;
        if edge_x && edge_z {
            let gx = patch.cell[0] + u32::from(x == n);
            let gz = patch.cell[1] + u32::from(z == n);
            return gz * self.terrain.width + gx;
        }
        let position = || {
            let xz = patch_point(self.terrain, patch.cell, n, x, z);
            [xz.x, patch.heights_m[(z * (n + 1) + x) as usize], xz.y]
        };
        let positions = &mut self.mesh.positions_m;
        let mut push = || {
            let id = positions.len() as u32;
            positions.push(position());
            id
        };
        if edge_x || edge_z {
            let key = [
                u64::from(patch.cell[0]) * u64::from(n) + u64::from(x),
                u64::from(patch.cell[1]) * u64::from(n) + u64::from(z),
            ];
            *self.shared_edges.entry(key).or_insert_with(push)
        } else {
            push()
        }
    }

    fn stitch_triangle(&mut self, perimeter: &[u32], corners: [u32; 3]) {
        if perimeter.len() == 3 {
            self.mesh.triangle_indices.extend_from_slice(perimeter);
            return;
        }
        let [a, b, c] = corners.map(|index| self.mesh.positions_m[index as usize]);
        let center_id = self.mesh.positions_m.len() as u32;
        self.mesh
            .positions_m
            .push(std::array::from_fn(|k| (a[k] + b[k] + c[k]) / 3.0));
        for (a, b) in perimeter.iter().zip(perimeter.iter().cycle().skip(1)) {
            self.mesh
                .triangle_indices
                .extend_from_slice(&[*a, *b, center_id]);
        }
    }
}

/// Cook scene-owned base terrain data through the same deterministic path as native terrain.
pub fn cook_bound_road(
    terrain: &RoadTerrain,
    spec: &RoadSpec,
) -> Result<AuthoredRoad, AuthoredRoadError> {
    cook_authored_road(&bound_heightfield(terrain)?, spec)
}

fn bound_heightfield(terrain: &RoadTerrain) -> Result<HeightField, AuthoredRoadError> {
    terrain
        .validate()
        .map_err(|_| AuthoredRoadError::InvalidTerrain)?;
    HeightField::from_data(
        terrain.width,
        terrain.height,
        Vec2::from_array(terrain.origin_xz_m),
        terrain.cell_size_m,
        terrain.heights_m.clone(),
    )
    .map_err(|_| AuthoredRoadError::InvalidTerrain)
}

/// Fit independent roads to one base tile and compose their disjoint support cells.
/// Overlapping cell ownership is rejected pending an explicit junction.
pub fn cook_bound_network(
    terrain: &RoadTerrain,
    specs: &[RoadSpec],
) -> Result<AuthoredRoadNetwork, AuthoredRoadError> {
    let source = bound_heightfield(terrain)?;
    let mut surface = source.clone();
    let mut roadside = RoadsideField::new(source.width, source.height)
        .map_err(|_| AuthoredRoadError::InvalidTerrain)?;
    let mut centerlines = Vec::with_capacity(specs.len());
    let mut outputs = Vec::with_capacity(specs.len());
    let mut patches = BTreeMap::new();
    let mut refined_count = 0;
    for spec in specs {
        let road = cook_authored_road(&source, spec)?;
        if let Some(conflict) = road.patches.iter().find(|p| patches.contains_key(&p.cell)) {
            return Err(AuthoredRoadError::RoadOwnershipConflict {
                cell: conflict.cell,
            });
        }
        let mut ecology = generate_authored_roadside(&road, spec.seed);
        if spec.bmx.is_some() {
            ecology.furniture.clear();
            ecology.decal_anchors.clear();
        }
        outputs.push(ecology);
        centerlines.push(road.centerline);
        for patch in road.patches {
            let [x, z] = patch.cell;
            refined_count += patch.heights_m.len();
            if refined_count > MAX_REFINED_VERTICES {
                return Err(AuthoredRoadError::Budget(
                    "network requires too many refined vertices",
                ));
            }
            // Coarse knots shared by separate patches must have zero displacement
            // at the adjoining edge. Ignore wilderness masks from either patch.
            let i = z as usize * surface.width as usize + x as usize;
            for knot in [
                i,
                i + 1,
                i + surface.width as usize,
                i + surface.width as usize + 1,
            ] {
                let mask = road.roadside.cells[knot];
                if mask != RoadsideCell::default() {
                    surface.data[knot] = road.surface.data[knot];
                    roadside.cells[knot] = mask;
                }
            }
            patches.insert(patch.cell, (patch, road.material));
        }
    }

    let mut ecology = RoadsideEcologyOutput::default();
    for (index, mut output) in outputs.into_iter().enumerate() {
        let clear_other_road = |x: f32, z: f32| {
            centerlines.iter().enumerate().all(|(other, line)| {
                index == other
                    || line.closest_sample(Vec2::new(x, z)).is_none_or(|sample| {
                        sample.signed_dist.abs() > line.profile.shoulder_outer()
                    })
            })
        };
        output
            .scatter_points
            .retain(|point| clear_other_road(point.position.x, point.position.z));
        output
            .furniture
            .retain(|prop| clear_other_road(prop.position.x, prop.position.z));
        output
            .decal_anchors
            .retain(|decal| clear_other_road(decal.position.x, decal.position.z));
        ecology.scatter_points.append(&mut output.scatter_points);
        ecology.furniture.append(&mut output.furniture);
        ecology.decal_anchors.append(&mut output.decal_anchors);
    }
    let (patches, patch_materials) = patches.into_values().unzip();
    Ok(AuthoredRoadNetwork {
        centerlines,
        surface,
        roadside,
        patches,
        patch_materials,
        ecology,
    })
}

/// Fit an at-grade scene road and bake only the local support cells it touches.
/// Waypoints select the XZ route. The road grade is fitted against the supplied base terrain.
pub fn cook_authored_road(
    upstream: &HeightField,
    spec: &RoadSpec,
) -> Result<AuthoredRoad, AuthoredRoadError> {
    spec.validate().map_err(AuthoredRoadError::InvalidRoad)?;
    if spec.half_width_m < 0.5 {
        return Err(AuthoredRoadError::InvalidRoad(
            "road half-width must be at least 0.5 m".into(),
        ));
    }
    if upstream.width < 2
        || upstream.height < 2
        || !upstream.bounds_min.is_finite()
        || !upstream.bounds_max().is_finite()
        || !upstream.cell_size.is_finite()
        || upstream.cell_size <= 0.0
        || upstream.width as usize * upstream.height as usize != upstream.data.len()
        || upstream.data.iter().any(|height| !height.is_finite())
    {
        return Err(AuthoredRoadError::InvalidTerrain);
    }

    let extent = spec.half_width_m + spec.shoulder_m + spec.apron_m;
    let points: Vec<Vec2> = spec
        .points_m
        .iter()
        .map(|p| Vec2::new(p[0], p[2]))
        .collect();
    if points.windows(2).map(|p| p[0].distance(p[1])).sum::<f32>() > MAX_CONTROL_LENGTH_M {
        return Err(AuthoredRoadError::Budget(
            "control polyline is longer than 8192 m",
        ));
    }

    let min = upstream.bounds_min + Vec2::splat(extent);
    let max = upstream.bounds_max() - Vec2::splat(extent);
    let in_bounds = |p: Vec2| p.is_finite() && p.cmpge(min).all() && p.cmple(max).all();
    if !points.iter().copied().all(in_bounds) {
        return Err(AuthoredRoadError::OutsideTerrain);
    }
    let profile = RoadWidthProfile {
        roadway_half_width: spec.half_width_m,
        shoulder_width: spec.shoulder_m,
        ditch_width: spec.apron_m,
        crown_height: (spec.half_width_m * 0.025).min(0.08),
        ..RoadWidthProfile::default()
    };
    let centerline = refit_road_elevation(&RoadSpline::new(points, profile), upstream, 0.12, 0.018);
    if centerline.stations.len() < 2 {
        return Err(AuthoredRoadError::InvalidRoad(
            "road needs a nonzero horizontal span".into(),
        ));
    }
    for station in &centerline.stations {
        if !in_bounds(station.position) {
            return Err(AuthoredRoadError::OutsideTerrain);
        }
        if !station.elevation.is_finite()
            || !station.curvature.is_finite()
            || !station.arc_length.is_finite()
        {
            return Err(AuthoredRoadError::InvalidTerrain);
        }
        if station.structure != RoadStructureTag::Normal {
            return Err(AuthoredRoadError::StructureRequired {
                station_m: station.arc_length,
            });
        }
        if station.curvature.abs() * spec.half_width_m >= 0.95 {
            return Err(AuthoredRoadError::BendTooTight {
                station_m: station.arc_length,
            });
        }
    }
    reject_crossing(&centerline)?;

    let style = road_style(spec);
    let subdivisions = (upstream.cell_size / REFINEMENT_PITCH_M)
        .ceil()
        .clamp(1.0, MAX_SUBDIVISIONS as f32) as u32;
    let pitch = Vec2::splat(upstream.cell_size / subdivisions as f32);
    let lower = upstream.bounds_min;
    let upper = upstream.bounds_max();
    if (lower + pitch).cmple(lower).any() || (upper - pitch).cmpge(upper).any() {
        return Err(AuthoredRoadError::Budget(
            "terrain world coordinates cannot represent the refined sample spacing",
        ));
    }
    let side = subdivisions + 1;
    let samples_per_cell = (side * side) as usize;
    let nearby = segment_cells(upstream, &centerline, extent, samples_per_cell)?;
    let mut surface = upstream.clone();
    let mut roadside = RoadsideField::new(upstream.width, upstream.height)
        .map_err(|_| AuthoredRoadError::InvalidTerrain)?;
    let mut patches = Vec::with_capacity(nearby.len());
    let seed_phase = (spec.seed ^ (spec.seed >> 32)) as u32;

    for (cell, segments) in nearby {
        let base = corners(upstream, cell);
        let mut heights_m = Vec::with_capacity(samples_per_cell);
        let mut affected = false;
        for z in 0..side {
            for x in 0..side {
                let point = patch_point(upstream, cell, subdivisions, x, z);
                let original = triangle_height(
                    base,
                    x as f32 / subdivisions as f32,
                    z as f32 / subdivisions as f32,
                );
                let station = project(&centerline, &segments, point)
                    .ok_or(AuthoredRoadError::InvalidTerrain)?;
                let (height, masks) = shaped_height(
                    station,
                    style,
                    profile,
                    original,
                    seed_phase,
                    spec.bmx.map(|bmx| (bmx, centerline.total_length)),
                );
                if !height.is_finite() {
                    return Err(AuthoredRoadError::InvalidTerrain);
                }
                affected |= masks.is_some();
                heights_m.push(height);
                if (x == 0 || x == subdivisions)
                    && (z == 0 || z == subdivisions)
                    && let Some(masks) = masks
                {
                    let gx = cell[0] + u32::from(x == subdivisions);
                    let gz = cell[1] + u32::from(z == subdivisions);
                    let index = gz as usize * upstream.width as usize + gx as usize;
                    surface.data[index] = height;
                    roadside.cells[index] = masks;
                }
            }
        }
        if affected {
            patches.push(RoadSurfacePatch {
                cell,
                subdivisions,
                heights_m,
            });
        }
    }
    Ok(AuthoredRoad {
        centerline,
        material: spec.material,
        wheel_offset_m: style.wheel_offset_m,
        surface,
        roadside,
        patches,
    })
}

fn road_style(spec: &RoadSpec) -> RoadCorridorStyle {
    let material = match spec.material {
        RoadMaterial::Dirt => TerrainMaterial::Dirt,
        RoadMaterial::Gravel => TerrainMaterial::Gravel,
        RoadMaterial::Cobblestone => TerrainMaterial::Cobblestone,
        RoadMaterial::CrackedConcrete => TerrainMaterial::CrackedConcrete,
        RoadMaterial::Asphalt => TerrainMaterial::Asphalt,
    };
    let edges = spec.edges.map(|edge| match edge {
        RoadEdgeStyle::SoftVerge => RoadEdge::SoftVerge,
        RoadEdgeStyle::RaisedBank => RoadEdge::RaisedBank,
        RoadEdgeStyle::AngledDitch => RoadEdge::AngledDitch,
        RoadEdgeStyle::Divider => RoadEdge::Divider,
    });
    RoadCorridorStyle {
        material,
        edges,
        shoulder_m: spec.shoulder_m,
        transition_m: spec.apron_m,
        wheel_offset_m: (spec.half_width_m * 0.45).min(0.85),
    }
}

fn segment_cells(
    terrain: &HeightField,
    road: &GradedRoadPolyline,
    extent: f32,
    samples_per_cell: usize,
) -> Result<BTreeMap<[u32; 2], Vec<usize>>, AuthoredRoadError> {
    let mut cells = BTreeMap::<[u32; 2], Vec<usize>>::new();
    let mut references = 0usize;
    let pad = Vec2::splat(extent);
    let world_to_grid = |p: Vec2| (p - terrain.bounds_min) / terrain.cell_size;
    for (index, pair) in road.stations.windows(2).enumerate() {
        let lower = world_to_grid(pair[0].position.min(pair[1].position) - pad);
        let upper = world_to_grid(pair[0].position.max(pair[1].position) + pad);
        let x0 = (lower.x.floor() as u32).saturating_sub(1);
        let z0 = (lower.y.floor() as u32).saturating_sub(1);
        let x1 = (upper.x.floor() as u32).min(terrain.width - 2);
        let z1 = (upper.y.floor() as u32).min(terrain.height - 2);
        for z in z0..=z1 {
            for x in x0..=x1 {
                cells.entry([x, z]).or_default().push(index);
                references += 1;
                if references > MAX_SEGMENT_CELL_REFERENCES {
                    return Err(AuthoredRoadError::Budget(
                        "too many segments overlap terrain cells",
                    ));
                }
                if cells.len() > MAX_REFINED_VERTICES / samples_per_cell {
                    return Err(AuthoredRoadError::Budget(
                        "too many terrain cells require refinement",
                    ));
                }
            }
        }
    }
    Ok(cells)
}

fn reject_crossing(road: &GradedRoadPolyline) -> Result<(), AuthoredRoadError> {
    for (index, a) in road.stations.windows(2).enumerate() {
        // Adjacent segments share their endpoints by construction.
        for b in road.stations.windows(2).skip(index + 2) {
            let a0 = a[0].position;
            let a1 = a[1].position;
            let b0 = b[0].position;
            let b1 = b[1].position;
            if a0.min(a1).cmpgt(b0.max(b1)).any() || b0.min(b1).cmpgt(a0.max(a1)).any() {
                continue;
            }
            let da = a1 - a0;
            let db = b1 - b0;
            let side_a0 = db.perp_dot(a0 - b0);
            let side_a1 = db.perp_dot(a1 - b0);
            let side_b0 = da.perp_dot(b0 - a0);
            let side_b1 = da.perp_dot(b1 - a0);
            let straddles = |a: f32, b: f32| (a <= 0.0 && b >= 0.0) || (a >= 0.0 && b <= 0.0);
            if straddles(side_a0, side_a1) && straddles(side_b0, side_b1) {
                return Err(AuthoredRoadError::SelfIntersection {
                    station_m: b[0].arc_length,
                });
            }
        }
    }
    Ok(())
}

struct ProjectedStation {
    arc_m: f32,
    lateral_m: f32,
    beyond_m: f32,
    elevation: f32,
    bank_rad: f32,
    curvature: f32,
    grade: f32,
}

fn project(road: &GradedRoadPolyline, indices: &[usize], point: Vec2) -> Option<ProjectedStation> {
    let mut closest = None;
    let mut best_sq = f32::INFINITY;
    for &index in indices {
        let a = road.stations[index];
        let b = road.stations[index + 1];
        let segment = b.position - a.position;
        let len_sq = segment.length_squared();
        let t = if len_sq > 1e-8 {
            ((point - a.position).dot(segment) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let delta = point - (a.position + segment * t);
        let distance_sq = delta.length_squared();
        if !distance_sq.is_finite() || distance_sq >= best_sq {
            continue;
        }
        best_sq = distance_sq;
        let direction = segment.normalize_or(a.tangent);
        let lateral_m = libm::sqrtf(distance_sq).copysign(direction.perp_dot(delta));
        let beyond_m = if index == 0 && t == 0.0 {
            -(point - a.position).dot(a.tangent)
        } else if index + 2 == road.stations.len() && t == 1.0 {
            (point - b.position).dot(b.tangent)
        } else {
            0.0
        };
        let lerp = |x: f32, y: f32| x + (y - x) * t;
        closest = Some(ProjectedStation {
            arc_m: lerp(a.arc_length, b.arc_length),
            lateral_m,
            beyond_m: beyond_m.max(0.0),
            elevation: lerp(a.elevation, b.elevation),
            bank_rad: lerp(a.superelevation_rad, b.superelevation_rad),
            curvature: lerp(a.curvature, b.curvature),
            grade: lerp(a.grade, b.grade),
        });
    }
    closest
}

fn shaped_height(
    station: ProjectedStation,
    style: RoadCorridorStyle,
    profile: RoadWidthProfile,
    terrain_y: f32,
    seed_phase: u32,
    bmx: Option<(BmxTrailProfile, f32)>,
) -> (f32, Option<RoadsideCell>) {
    let d = station.lateral_m;
    let abs_d = d.abs();
    let width = profile.roadway_half_width;
    let end_weight = 1.0 - smoothstep(station.beyond_m / style.transition_m);
    let section = style.cross_section(station.arc_m, d, width);
    let edge_weight = 1.0 - smoothstep((abs_d - profile.shoulder_outer()) / style.transition_m);
    let weight = edge_weight * end_weight;
    if weight <= 0.0 {
        return (terrain_y, None);
    }

    let cross = (abs_d / width).min(1.0);
    let roadbase = station.elevation + profile.crown_height * (1.0 - cross * cross)
        - d.clamp(-width, width) * libm::tanf(station.bank_rad)
        - 0.05 * (abs_d - width).clamp(0.0, style.shoulder_m);
    let center = if let Some((bmx, length_m)) = bmx {
        bmx.relief_m(
            BmxSection {
                station_m: station.arc_m,
                length_m,
                lateral_m: d,
                half_width_m: width,
                curvature: station.curvature,
                grade: station.grade,
            },
            seed_phase,
        ) - section.wheel_relief_m
    } else {
        center_relief(station.arc_m, d, style, seed_phase)
            + style.paved_relief_m(station.arc_m, d, width, seed_phase)
    };
    let height = terrain_y + (roadbase + section.relief_m + center - terrain_y) * weight;
    let zone_blend = if abs_d <= width {
        0.1 * cross
    } else if abs_d <= profile.shoulder_outer() {
        0.23
    } else if section.drainage > 0.06 {
        0.42 + 0.14 * section.drainage
    } else {
        0.65 + 0.35 * (1.0 - weight)
    };
    let zone_blend = 1.0 - (1.0 - zone_blend) * end_weight;
    (
        height,
        Some(RoadsideCell {
            signed_dist: d,
            cut_fill_delta: terrain_y - height,
            moisture: section.drainage * weight,
            zone_blend,
        }),
    )
}

/// Signed changes between the wheel paths: skewed deposits and shorter worn saddles.
fn center_relief(s: f32, d: f32, style: RoadCorridorStyle, seed: u32) -> f32 {
    let scale = style.material.rut_depth_m();
    if scale == 0.0 {
        return 0.0;
    }
    let phase = (seed % 4093) as f32 * (std::f32::consts::TAU / 4093.0);
    let wheel = style.wheel_offset_m;
    let center_weight = 1.0 - smoothstep((d.abs() / wheel - 0.28) / 0.60);
    let axis = wheel * 0.25 * libm::sinf(s * 0.78 + phase);
    let crest = smoothstep((libm::sinf(s * 1.31 + d * 2.4 + phase) - 0.25) / 0.75);
    let crest_across = 1.0 - smoothstep((d - axis).abs() / (wheel * 0.64));
    let saddle = smoothstep((libm::sinf(s * 0.67 - d * 3.0 + phase + 1.57) - 0.53) / 0.47);
    scale * center_weight * (0.75 * crest * crest_across * (1.0 - saddle) - 0.47 * saddle)
}

fn patch_point(terrain: &HeightField, cell: [u32; 2], n: u32, x: u32, z: u32) -> Vec2 {
    let grid = Vec2::new(
        cell[0] as f32 + x as f32 / n as f32,
        cell[1] as f32 + z as f32 / n as f32,
    );
    terrain.bounds_min + grid * terrain.cell_size
}

fn corners(terrain: &HeightField, [x, z]: [u32; 2]) -> [f32; 4] {
    let i = z as usize * terrain.width as usize + x as usize;
    let row = terrain.width as usize;
    [
        terrain.data[i],
        terrain.data[i + 1],
        terrain.data[i + row],
        terrain.data[i + row + 1],
    ]
}

fn smoothstep(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (HeightField, RoadSpec) {
        let terrain = HeightField::new(41, 35, Vec2::new(-10.0, -17.0), 1.0).unwrap();
        let road = RoadSpec {
            points_m: vec![[0.0, 0.0, 0.0], [15.0, 0.0, 0.0]],
            apron_m: 3.0,
            seed: 22,
            ..RoadSpec::default()
        };
        (terrain, road)
    }

    #[test]
    fn authored_wheel_ruts_and_varied_center_survive_a_metre_base_grid() {
        let (terrain, spec) = fixture();
        let road = cook_authored_road(&terrain, &spec).unwrap();
        assert_eq!(road, cook_authored_road(&terrain, &spec).unwrap());
        let height_at = |x, z| road.sample_height(Vec2::new(x, z)).unwrap();
        assert!(height_at(8.2, 0.0) - height_at(8.2, 0.85) > 0.025);
        assert!(height_at(8.2, 0.0) - height_at(8.2, -0.85) > 0.025);
        let center: Vec<_> = (3..13).map(|x| height_at(x as f32, 0.0)).collect();
        let (lowest, highest) = center
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &y| {
                (lo.min(y), hi.max(y))
            });
        assert!(highest - lowest > 0.04, "{center:?}");
        assert_eq!(height_at(8.2, 11.0), 0.0);
        assert_eq!(height_at(-8.2, 0.0), 0.0);
        assert_eq!(road.sample_height(Vec2::new(2000.0, 0.0)), None);
        assert_eq!(road.surface.width, terrain.width);
        assert_eq!(road.surface.bounds_min, terrain.bounds_min);
        assert_eq!(road.roadside.cells[0], RoadsideCell::default());
    }

    #[test]
    fn authored_patch_triangles_match_support_and_share_edge_knots() {
        let (terrain, spec) = fixture();
        let road = cook_authored_road(&terrain, &spec).unwrap();
        let a = road.patch([18, 17]).unwrap();
        let b = road.patch([19, 17]).unwrap();
        let side = a.subdivisions as usize + 1;
        for z in 0..side {
            assert_eq!(a.heights_m[z * side + side - 1], b.heights_m[z * side]);
        }
        let mesh = road.patch_mesh(a.cell).unwrap();
        assert_eq!(mesh.positions_m.len(), side * side);
        for triangle in mesh.triangle_indices.chunks_exact(3).step_by(41) {
            let [a, b, c] =
                [triangle[0], triangle[1], triangle[2]].map(|i| mesh.positions_m[i as usize]);
            let p = Vec2::new((a[0] + b[0] + c[0]) / 3.0, (a[2] + b[2] + c[2]) / 3.0);
            let rendered = (a[1] + b[1] + c[1]) / 3.0;
            assert!((road.sample_height(p).unwrap() - rendered).abs() < 1e-5);
        }
    }

    #[test]
    fn authored_mesh_stitches_coarse_and_refined_cells() {
        let (terrain, spec) = fixture();
        let road = cook_authored_road(&terrain, &spec).unwrap();
        let patch = road
            .patches
            .iter()
            .find(|patch| {
                let [x, z] = patch.cell;
                x > 0 && road.patch([x - 1, z]).is_none()
            })
            .unwrap();
        let mesh = road.surface_mesh();
        let boundary = terrain.cell_world_pos(patch.cell[0], patch.cell[1]);
        let on_edge = |p: [f32; 3]| {
            p[0] == boundary.x && p[2] >= boundary.y && p[2] <= boundary.y + terrain.cell_size
        };
        let mut edge_uses = BTreeMap::<[u32; 2], usize>::new();
        for tri in mesh.triangle_indices.chunks_exact(3) {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                if on_edge(mesh.positions_m[a as usize]) && on_edge(mesh.positions_m[b as usize]) {
                    *edge_uses.entry([a.min(b), a.max(b)]).or_default() += 1;
                }
            }
        }
        assert_eq!(edge_uses.len(), patch.subdivisions as usize);
        assert!(edge_uses.values().all(|&count| count == 2));
    }

    #[test]
    fn authored_road_reports_fit_errors_instead_of_clamping_route() {
        let (terrain, mut spec) = fixture();
        spec.points_m[0][0] = -9.0;
        assert!(matches!(
            cook_authored_road(&terrain, &spec),
            Err(AuthoredRoadError::OutsideTerrain)
        ));
        spec.points_m = vec![[0.0, 0.0, 0.0], [0.0, 0.5, 0.0]];
        assert!(matches!(
            cook_authored_road(&terrain, &spec),
            Err(AuthoredRoadError::InvalidRoad(_))
        ));
    }

    #[test]
    fn authored_network_is_order_independent_for_disjoint_support_and_rejects_overlap() {
        let (terrain, mut first) = fixture();
        let bound = RoadTerrain {
            width: terrain.width,
            height: terrain.height,
            origin_xz_m: terrain.bounds_min.to_array(),
            cell_size_m: terrain.cell_size,
            heights_m: terrain.data,
        };
        let mut second = first.clone();
        second.material = RoadMaterial::Asphalt;
        for point in &mut first.points_m {
            point[2] += 7.0;
        }
        for point in &mut second.points_m {
            point[2] -= 7.0;
        }
        assert!(matches!(
            cook_bound_network(&bound, &[first.clone(), first.clone()]),
            Err(AuthoredRoadError::RoadOwnershipConflict { .. })
        ));
        let a = cook_bound_network(&bound, &[first.clone(), second.clone()]).unwrap();
        let b = cook_bound_network(&bound, &[second, first.clone()]).unwrap();
        let alone = cook_bound_road(&bound, &first).unwrap();
        assert_eq!(a.centerlines.len(), 2);
        assert_eq!(a.surface, b.surface);
        assert_eq!(a.patches, b.patches);
        assert_eq!(a.patch_materials, b.patch_materials);
        assert!(a.patch_materials.contains(&RoadMaterial::Gravel));
        assert!(a.patch_materials.contains(&RoadMaterial::Asphalt));
        assert_eq!(a.roadside, b.roadside);
        assert_eq!(a.sample_height(Vec2::new(8.0, 0.0)), Some(0.0));
        assert_eq!(
            a.sample_height(Vec2::new(8.0, 7.8)),
            alone.sample_height(Vec2::new(8.0, 7.8)),
        );
    }
}
