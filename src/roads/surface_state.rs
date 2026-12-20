// SPDX-License-Identifier: MPL-2.0
//! Persistent runoff and wear on the same support used by collision and rendering.

use std::collections::BTreeSet;

use crate::schema::RoadMaterial;
use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::authored::AuthoredRoadNetwork;

const MAX_SAMPLES: usize = 131_072;
const MAX_DEPTH_M: f64 = 50.0;
const MAX_RUT_M: f32 = 0.12;
const SEDIMENT_SHARE: f64 = 0.45;
const SOURCE_VERSION: u32 = 1;
const NEIGHBORS: [[i32; 2]; 8] = [
    [-1, -1],
    [-1, 0],
    [-1, 1],
    [0, -1],
    [0, 1],
    [1, -1],
    [1, 0],
    [1, 1],
];

type Cell = [i32; 2];

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadDrainOutlet {
    pub inlet_xz_m: [f32; 2],
    /// Position on a downstream receiver owned and selected by the caller.
    pub receiver_xyz_m: [f32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadRainStep {
    pub dt_s: f64,
    pub rain_m_per_s: f64,
    pub infiltration_m_per_s: f64,
    pub evaporation_m_per_s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadWearEvent {
    pub position_xz_m: [f32; 2],
    pub slip_work_j: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct RoadWaterReceipt {
    pub rainfall_m3: f64,
    pub infiltrated_m3: f64,
    pub evaporated_m3: f64,
    pub routed_to_outlets_m3: f64,
    pub stored_m3: f64,
    pub queued_outflow_m3: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct RoadWearReceipt {
    pub rut_added_m: f32,
    pub moved_sediment_m3: f64,
    pub consolidated_m3: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadStateSample {
    cell: Cell,
    pub position_xz_m: [f32; 2],
    pub support_y_m: f32,
    pub material: RoadMaterial,
    pub water_m3: f64,
    pub rut_m: f32,
    pub compaction: f32,
    pub sediment_m3: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadOutletState {
    pub outlet: RoadDrainOutlet,
    inlet: Cell,
    pub queued_m3: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadSurfaceState {
    version: u32,
    support_fingerprint: u64,
    origin_xz_m: [f32; 2],
    pitch_m: f32,
    samples: Vec<RoadStateSample>,
    outlets: Vec<RoadOutletState>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum RoadStateError {
    #[error("invalid authored road support for surface state")]
    InvalidSupport,
    #[error("road surface state exceeds its cell budget")]
    Budget,
    #[error("a road outlet must be unique, on road support and above its receiver")]
    InvalidOutlet,
    #[error("road surface checkpoint does not match the cooked support or contains invalid data")]
    InvalidCheckpoint,
    #[error(
        "rain, evaporation and infiltration must be finite and bounded, with a fixed step in (0, 1] seconds"
    )]
    InvalidRain,
    #[error("road wear needs finite slip work and a point on road support")]
    InvalidWear,
    #[error("road water field transfer needs an existing outlet and valid receiver input")]
    InvalidTransfer,
}

impl RoadSurfaceState {
    pub fn from_network(
        network: &AuthoredRoadNetwork,
        outlets: &[RoadDrainOutlet],
    ) -> Result<Self, RoadStateError> {
        let base_pitch = network.surface.cell_size;
        let origin = network.surface.bounds_min;
        if !base_pitch.is_finite()
            || base_pitch <= 0.0
            || !origin.is_finite()
            || network.patches.is_empty()
            || network.patches.len() != network.patch_materials.len()
            || network.surface.width < 2
            || network.surface.height < 2
        {
            return Err(RoadStateError::InvalidSupport);
        }
        let subdivisions = (base_pitch / 0.5).ceil().clamp(1.0, 8.0) as i32;
        let pitch_m = base_pitch / subdivisions as f32;
        let count = network
            .patches
            .len()
            .saturating_mul((subdivisions * subdivisions) as usize);
        if count > MAX_SAMPLES || outlets.len() > count {
            return Err(RoadStateError::Budget);
        }
        let mut samples = Vec::with_capacity(count);
        for (patch, &material) in network.patches.iter().zip(&network.patch_materials) {
            let corner = [
                patch.cell[0] as i32 * subdivisions,
                patch.cell[1] as i32 * subdivisions,
            ];
            for z in 0..subdivisions {
                for x in 0..subdivisions {
                    let cell = [corner[0] + x, corner[1] + z];
                    let position =
                        origin + (Vec2::new(cell[0] as f32, cell[1] as f32) + 0.5) * pitch_m;
                    let support_y_m = network
                        .sample_height(position)
                        .filter(|y| y.is_finite())
                        .ok_or(RoadStateError::InvalidSupport)?;
                    samples.push(RoadStateSample {
                        cell,
                        position_xz_m: position.to_array(),
                        support_y_m,
                        material,
                        water_m3: 0.0,
                        rut_m: 0.0,
                        compaction: 0.0,
                        sediment_m3: 0.0,
                    });
                }
            }
        }
        Self {
            version: SOURCE_VERSION,
            support_fingerprint: fingerprint(network),
            origin_xz_m: origin.to_array(),
            pitch_m,
            samples,
            outlets: Vec::new(),
        }
        .bind_outlets(outlets)
    }

    /// Bind runoff to the exact support of an explicitly bounded surface layer.
    /// A missing sample is outside the catchment, even if another layer is underneath.
    pub fn from_support_grid(
        origin: Vec2,
        dimensions: [u32; 2],
        pitch_m: f32,
        material: RoadMaterial,
        outlets: &[RoadDrainOutlet],
        mut support: impl FnMut(Vec2) -> Option<f32>,
    ) -> Result<Self, RoadStateError> {
        let [width, height] = dimensions;
        if !origin.is_finite() || !(0.05..=10.0).contains(&pitch_m) || width == 0 || height == 0 {
            return Err(RoadStateError::InvalidSupport);
        }
        if u64::from(width) * u64::from(height) > MAX_SAMPLES as u64 {
            return Err(RoadStateError::Budget);
        }
        let end_xz = origin + Vec2::new(width as f32, height as f32) * pitch_m;
        if !end_xz.is_finite()
            || (origin + Vec2::splat(pitch_m)).cmple(origin).any()
            || (end_xz - Vec2::splat(pitch_m)).cmpge(end_xz).any()
        {
            return Err(RoadStateError::InvalidSupport);
        }
        let mut samples = Vec::new();
        let mut hash = 0xcbf29ce484222325_u64;
        let mut add = |bits: u32| {
            hash = (hash ^ u64::from(bits)).wrapping_mul(0x100000001b3);
        };
        for value in [
            origin.x.to_bits(),
            origin.y.to_bits(),
            width,
            height,
            pitch_m.to_bits(),
            material as u32,
        ] {
            add(value);
        }
        for z in 0..height {
            for x in 0..width {
                let position = origin + (Vec2::new(x as f32, z as f32) + 0.5) * pitch_m;
                let Some(y) = support(position) else { continue };
                if !y.is_finite() || !position.is_finite() {
                    return Err(RoadStateError::InvalidSupport);
                }
                add(x);
                add(z);
                add(y.to_bits());
                samples.push(RoadStateSample {
                    cell: [x as i32, z as i32],
                    position_xz_m: position.to_array(),
                    support_y_m: y,
                    material,
                    water_m3: 0.0,
                    rut_m: 0.0,
                    compaction: 0.0,
                    sediment_m3: 0.0,
                });
            }
        }
        Self {
            version: SOURCE_VERSION,
            support_fingerprint: hash,
            origin_xz_m: origin.to_array(),
            pitch_m,
            samples,
            outlets: Vec::new(),
        }
        .bind_outlets(outlets)
    }

    fn bind_outlets(mut self, outlets: &[RoadDrainOutlet]) -> Result<Self, RoadStateError> {
        self.samples.sort_unstable_by_key(|sample| sample.cell);
        if self.samples.is_empty()
            || self
                .samples
                .windows(2)
                .any(|pair| pair[0].cell == pair[1].cell)
        {
            return Err(RoadStateError::InvalidSupport);
        }
        let mut used = BTreeSet::new();
        for &outlet in outlets {
            let Some(inlet) = self.at_position(outlet.inlet_xz_m) else {
                return Err(RoadStateError::InvalidOutlet);
            };
            if outlet.receiver_xyz_m.iter().any(|v| !v.is_finite())
                || outlet.receiver_xyz_m[1] >= self.samples[inlet].support_y_m
                || !used.insert(self.samples[inlet].cell)
            {
                return Err(RoadStateError::InvalidOutlet);
            }
            self.outlets.push(RoadOutletState {
                outlet,
                inlet: self.samples[inlet].cell,
                queued_m3: 0.0,
            });
        }
        Ok(self)
    }

    pub fn water_depth_at(&self, position: Vec2) -> Option<f32> {
        let index = self.at_position(position.to_array())?;
        Some((self.samples[index].water_m3 / self.cell_area_m2()) as f32)
    }

    pub fn samples(&self) -> &[RoadStateSample] {
        &self.samples
    }
    pub fn outlets(&self) -> &[RoadOutletState] {
        &self.outlets
    }

    /// Current supporting elevation at the culvert inlet, after road wear.
    pub fn outlet_inlet_elevation_m(&self, outlet: usize) -> Option<f32> {
        let inlet = self.outlets.get(outlet)?.inlet;
        self.index(inlet).map(|index| self.surface_y(index) as f32)
    }
    pub fn cell_area_m2(&self) -> f64 {
        f64::from(self.pitch_m).powi(2)
    }
    pub fn stored_water_m3(&self) -> f64 {
        self.samples.iter().map(|cell| cell.water_m3).sum()
    }
    pub fn queued_outflow_m3(&self) -> f64 {
        self.outlets.iter().map(|outlet| outlet.queued_m3).sum()
    }

    /// Shader-facing wetness over the physically owned road surface.
    pub fn wetness_at(&self, xz_m: Vec2) -> f32 {
        if self.at_position(xz_m.to_array()).is_none() {
            return 0.0;
        }
        let reference_volume = self.cell_area_m2() * 0.015;
        self.interpolate(xz_m, |sample| {
            (sample.water_m3 / reference_volume).clamp(0.0, 1.0) as f32
        })
    }

    /// Validate deserialized state against the original immutable support before using it.
    pub fn validate_against(&self, network: &AuthoredRoadNetwork) -> Result<(), RoadStateError> {
        if self.version != SOURCE_VERSION
            || self.support_fingerprint != fingerprint(network)
            || self.samples.len() > MAX_SAMPLES
            || self.outlets.len() > self.samples.len()
        {
            return Err(RoadStateError::InvalidCheckpoint);
        }
        let outlets: Vec<_> = self.outlets.iter().map(|outlet| outlet.outlet).collect();
        let expected = Self::from_network(network, &outlets)?;
        self.validate_against_support(&expected)
    }

    /// Validate a portable checkpoint against a newly cooked state template,
    /// including its explicit layer footprint and downstream outlet ownership.
    pub fn validate_against_support(&self, expected: &Self) -> Result<(), RoadStateError> {
        let area = expected.cell_area_m2();
        if self.version != SOURCE_VERSION
            || expected.version != SOURCE_VERSION
            || self.support_fingerprint != expected.support_fingerprint
            || self.origin_xz_m != expected.origin_xz_m
            || self.pitch_m != expected.pitch_m
            || self.samples.len() != expected.samples.len()
            || self.outlets.len() != expected.outlets.len()
            || self.samples.iter().zip(&expected.samples).any(|(a, b)| {
                a.cell != b.cell
                    || a.position_xz_m != b.position_xz_m
                    || a.support_y_m != b.support_y_m
                    || a.material != b.material
                    || !(0.0..=area * MAX_DEPTH_M).contains(&a.water_m3)
                    || !(0.0..=MAX_RUT_M).contains(&a.rut_m)
                    || !(0.0..=1.0).contains(&a.compaction)
                    || !(0.0..=area * f64::from(MAX_RUT_M)).contains(&a.sediment_m3)
            })
            || self.outlets.iter().zip(&expected.outlets).any(|(a, b)| {
                a.outlet != b.outlet
                    || a.inlet != b.inlet
                    || !a.queued_m3.is_finite()
                    || a.queued_m3 < 0.0
            })
        {
            return Err(RoadStateError::InvalidCheckpoint);
        }
        Ok(())
    }

    fn at_position(&self, p: [f32; 2]) -> Option<usize> {
        let grid = (Vec2::from_array(p) - Vec2::from_array(self.origin_xz_m)) / self.pitch_m;
        if !grid.is_finite() {
            return None;
        }
        self.index([grid.x.floor() as i32, grid.y.floor() as i32])
    }

    fn index(&self, cell: Cell) -> Option<usize> {
        self.samples
            .binary_search_by_key(&cell, |sample| sample.cell)
            .ok()
    }

    /// A simultaneous, volume-conserving downhill step. The evolving head, not an
    /// artificial slope at the edge of the road mask, controls spill between cells.
    pub fn step_water(&mut self, step: RoadRainStep) -> Result<RoadWaterReceipt, RoadStateError> {
        if !step.dt_s.is_finite()
            || step.dt_s <= 0.0
            || step.dt_s > 1.0
            || [
                step.rain_m_per_s,
                step.infiltration_m_per_s,
                step.evaporation_m_per_s,
            ]
            .into_iter()
            .any(|rate| !(0.0..=0.05).contains(&rate))
        {
            return Err(RoadStateError::InvalidRain);
        }
        let area = self.cell_area_m2();
        let rain = step.rain_m_per_s * step.dt_s * area;
        let mut receipt = RoadWaterReceipt {
            rainfall_m3: rain * self.samples.len() as f64,
            ..Default::default()
        };
        let mut wet: Vec<_> = self
            .samples
            .iter()
            .map(|cell| {
                let water = cell.water_m3 + rain;
                let permeability = match cell.material {
                    RoadMaterial::Dirt | RoadMaterial::Gravel => {
                        1.0 - 0.75 * f64::from(cell.compaction)
                    }
                    _ => 0.0,
                };
                let infiltrated =
                    water.min(step.infiltration_m_per_s * step.dt_s * area * permeability);
                let remaining = water - infiltrated;
                let evaporated = remaining.min(step.evaporation_m_per_s * step.dt_s * area);
                receipt.infiltrated_m3 += infiltrated;
                receipt.evaporated_m3 += evaporated;
                remaining - evaporated
            })
            .collect();
        let outlet_cells: BTreeSet<_> = self.outlets.iter().map(|outlet| outlet.inlet).collect();
        let mut delta = vec![0.0; wet.len()];
        let rate = (step.dt_s * 4.0).min(0.25);
        for (index, sample) in self.samples.iter().enumerate() {
            if wet[index] <= 0.0 || outlet_cells.contains(&sample.cell) {
                continue;
            }
            let head = |i: usize| self.surface_y(i) + wet[i] / area;
            let own_head = head(index);
            let mut downhill = None::<(usize, f64, f64)>;
            for [dx, dz] in NEIGHBORS {
                let Some(neighbor) = self.index([sample.cell[0] + dx, sample.cell[1] + dz]) else {
                    continue;
                };
                if dx != 0
                    && dz != 0
                    && (self.index([sample.cell[0] + dx, sample.cell[1]]).is_none()
                        || self.index([sample.cell[0], sample.cell[1] + dz]).is_none())
                {
                    continue;
                }
                let head_drop = own_head - head(neighbor);
                let slope =
                    head_drop / (f64::from(self.pitch_m) * f64::from(dx * dx + dz * dz).sqrt());
                if slope > 1e-6 && downhill.is_none_or(|(_, value, _)| slope > value) {
                    downhill = Some((neighbor, slope, head_drop));
                }
            }
            if let Some((neighbor, _, head_drop)) = downhill {
                let moved = wet[index].min(head_drop * area * 0.5) * rate;
                delta[index] -= moved;
                delta[neighbor] += moved;
            }
        }
        let drains: Vec<_> = self
            .outlets
            .iter()
            .map(|outlet| {
                let index = self
                    .index(outlet.inlet)
                    .expect("outlet belongs to state grid");
                let head = self.surface_y(index) + wet[index] / area;
                let downhill = (head - f64::from(outlet.outlet.receiver_xyz_m[1])).max(0.0);
                let outgoing = wet[index].min(downhill * area) * (step.dt_s * 6.0).min(0.5);
                (index, outgoing)
            })
            .collect();
        for &(index, outgoing) in &drains {
            delta[index] -= outgoing;
        }
        for (water, flow) in wet.iter_mut().zip(delta) {
            *water += flow;
        }
        if wet
            .iter()
            .any(|volume| !(0.0..=area * MAX_DEPTH_M).contains(volume))
            || self
                .outlets
                .iter()
                .zip(&drains)
                .any(|(outlet, &(_, outgoing))| !(outlet.queued_m3 + outgoing).is_finite())
        {
            return Err(RoadStateError::InvalidRain);
        }
        for (sample, water) in self.samples.iter_mut().zip(wet) {
            sample.water_m3 = water;
        }
        for (outlet, (_, outgoing)) in self.outlets.iter_mut().zip(drains) {
            outlet.queued_m3 += outgoing;
            receipt.routed_to_outlets_m3 += outgoing;
        }
        receipt.stored_m3 = self.stored_water_m3();
        receipt.queued_outflow_m3 = self.queued_outflow_m3();
        Ok(receipt)
    }

    /// Route pending discharge into another authoritative downstream owner.
    /// The receiver callback returns the volume actually stored after any
    /// capacity check or quantization, keeping rejected volume at the outlet.
    pub fn transfer_outlet(
        &mut self,
        index: usize,
        accept: impl FnOnce(RoadDrainOutlet, f64) -> f64,
    ) -> Result<f64, RoadStateError> {
        let state = self
            .outlets
            .get_mut(index)
            .ok_or(RoadStateError::InvalidTransfer)?;
        let accepted = accept(state.outlet, state.queued_m3);
        if !(0.0..=state.queued_m3).contains(&accepted) {
            return Err(RoadStateError::InvalidTransfer);
        }
        state.queued_m3 -= accepted;
        Ok(accepted)
    }

    fn surface_y(&self, index: usize) -> f64 {
        let cell = &self.samples[index];
        f64::from(cell.support_y_m) + cell.sediment_m3 / self.cell_area_m2() - f64::from(cell.rut_m)
    }

    /// Apply solved slip work. Wheels that share a cell should be submitted in
    /// stable vehicle/wheel order. Only deformable authored road materials wear.
    pub fn apply_wear(&mut self, event: RoadWearEvent) -> Result<RoadWearReceipt, RoadStateError> {
        if !(0.0..=1.0e6).contains(&event.slip_work_j) {
            return Err(RoadStateError::InvalidWear);
        }
        let at = self
            .at_position(event.position_xz_m)
            .ok_or(RoadStateError::InvalidWear)?;
        let material = self.samples[at].material;
        let yield_gain = match material {
            RoadMaterial::Dirt => 1.2e-6,
            RoadMaterial::Gravel => 0.75e-6,
            _ => return Ok(RoadWearReceipt::default()),
        };
        let area = self.cell_area_m2();
        let from = &self.samples[at];
        let previous = from.rut_m;
        let moisture = (from.water_m3 / (0.015 * area)).clamp(0.0, 1.0) as f32;
        let next = (previous
            + event.slip_work_j
                * yield_gain
                * (1.0 + moisture * 0.6)
                * (1.0 - from.compaction * 0.7))
            .min(MAX_RUT_M);
        let excavated = f64::from(next - previous) * area;
        let allowed = area * f64::from(MAX_RUT_M);
        let mut displaced: f64 = excavated * SEDIMENT_SHARE;
        let [x, z] = from.cell;
        self.samples[at].rut_m = next;
        self.samples[at].compaction =
            (self.samples[at].compaction + event.slip_work_j * 0.00001).min(1.0);
        let neighbors: Vec<_> = NEIGHBORS
            .into_iter()
            .filter_map(|[dx, dz]| self.index([x + dx, z + dz]))
            .filter(|&i| self.samples[i].material == material)
            .collect();
        let share = displaced / neighbors.len().max(1) as f64;
        for neighbor in neighbors {
            let destination = &mut self.samples[neighbor];
            let moved = share
                .min(displaced.max(0.0))
                .min((allowed - destination.sediment_m3).max(0.0));
            displaced -= moved;
            destination.sediment_m3 += moved;
        }
        // If there is no receiver for displaced grains, keep them locally;
        // any residual at capacity is effectively reconsolidated into the bed.
        let local = displaced.min((allowed - self.samples[at].sediment_m3).max(0.0));
        self.samples[at].sediment_m3 += local;
        displaced -= local;
        Ok(RoadWearReceipt {
            rut_added_m: next - previous,
            moved_sediment_m3: excavated * SEDIMENT_SHARE - displaced,
            consolidated_m3: excavated * (1.0 - SEDIMENT_SHARE) + displaced,
        })
    }

    /// Reapply wear to a fresh copy of the authored support. Never call this on
    /// a previous deformation result. Outer knots are pinned to the base, and
    /// the same world-space interpolation is used at every internal seam.
    pub fn deformed_network(
        &self,
        network: &AuthoredRoadNetwork,
    ) -> Result<AuthoredRoadNetwork, RoadStateError> {
        self.validate_against(network)?;
        let mut out = network.clone();
        if !self
            .samples
            .iter()
            .any(|s| s.rut_m > 0.0 || s.sediment_m3 > 0.0)
        {
            return Ok(out);
        }
        let patch_cells: BTreeSet<_> = network.patches.iter().map(|p| p.cell).collect();
        let pick_patch =
            |x: i64, z: i64| x >= 0 && z >= 0 && patch_cells.contains(&[x as u32, z as u32]);
        for patch in &mut out.patches {
            let [x, z] = patch.cell;
            let n = patch.subdivisions;
            for j in 0..=n {
                for i in 0..=n {
                    let min_x = i64::from(x) + if i == 0 { -1 } else { 0 };
                    let max_x = i64::from(x) + if i == n { 1 } else { 0 };
                    let min_z = i64::from(z) + if j == 0 { -1 } else { 0 };
                    let max_z = i64::from(z) + if j == n { 1 } else { 0 };
                    if !(min_x..=max_x).all(|a| (min_z..=max_z).all(|b| pick_patch(a, b))) {
                        continue;
                    }
                    let grid = Vec2::new(
                        x as f32 + i as f32 / n as f32,
                        z as f32 + j as f32 / n as f32,
                    );
                    let p = network.surface.bounds_min + grid * network.surface.cell_size;
                    let value = &mut patch.heights_m[(j * (n + 1) + i) as usize];
                    *value += self.height_delta(p);
                    if (i == 0 || i == n) && (j == 0 || j == n) {
                        out.surface
                            .set(x + u32::from(i == n), z + u32::from(j == n), *value);
                    }
                }
            }
        }
        // Keep authored offsets and rotations. Sample the actual old and new
        // triangle support so pinned edge knots follow the render/physics rule.
        let mut ecology = std::mem::take(&mut out.ecology);
        let reseat = |position: &mut Vec3| {
            let xz = Vec2::new(position.x, position.z);
            if let (Some(before), Some(after)) = (network.sample_height(xz), out.sample_height(xz))
            {
                position.y += after - before;
            }
        };
        for item in &mut ecology.scatter_points {
            reseat(&mut item.position);
        }
        for item in &mut ecology.decal_anchors {
            reseat(&mut item.position);
        }
        for item in &mut ecology.furniture {
            reseat(&mut item.position);
        }
        out.ecology = ecology;
        Ok(out)
    }

    fn height_delta(&self, world_xz: Vec2) -> f32 {
        let area = self.cell_area_m2();
        self.interpolate(world_xz, |sample| {
            (sample.sediment_m3 / area) as f32 - sample.rut_m
        })
    }

    fn interpolate(&self, world_xz: Vec2, value: impl Fn(&RoadStateSample) -> f32) -> f32 {
        let grid = (world_xz - Vec2::from_array(self.origin_xz_m)) / self.pitch_m - 0.5;
        let min = grid.floor();
        let uv = grid - min;
        let delta = |x: i32, z: i32| {
            self.index([min.x as i32 + x, min.y as i32 + z])
                .map_or(0.0, |i| value(&self.samples[i]))
        };
        let a = delta(0, 0) * (1.0 - uv.x) + delta(1, 0) * uv.x;
        let b = delta(0, 1) * (1.0 - uv.x) + delta(1, 1) * uv.x;
        a * (1.0 - uv.y) + b * uv.y
    }
}

fn fingerprint(network: &AuthoredRoadNetwork) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    let mut mix = |n: u32| {
        hash ^= u64::from(n);
        hash = hash.wrapping_mul(0x100000001b3);
    };
    mix(network.surface.width);
    mix(network.surface.height);
    mix(network.surface.bounds_min.x.to_bits());
    mix(network.surface.bounds_min.y.to_bits());
    mix(network.surface.cell_size.to_bits());
    for &y in &network.surface.data {
        mix(y.to_bits());
    }
    for (patch, material) in network.patches.iter().zip(&network.patch_materials) {
        for cell in patch.cell {
            mix(cell);
        }
        mix(patch.subdivisions);
        mix(*material as u32);
        for &y in &patch.heights_m {
            mix(y.to_bits());
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roads::authored::cook_bound_network;
    use crate::schema::{RoadSpec, RoadTerrain};

    fn road() -> AuthoredRoadNetwork {
        let terrain = RoadTerrain {
            width: 53,
            height: 39,
            origin_xz_m: [-26.0, -19.0],
            cell_size_m: 1.0,
            heights_m: (0..39)
                .flat_map(|_| (0..53).map(|x| (26.0 - x as f32) * 0.05))
                .collect(),
        };
        let spec = RoadSpec {
            points_m: vec![[-9.0, 0.0, -0.4], [0.0, 0.0, 0.0], [9.0, 0.0, 1.6]],
            ..Default::default()
        };
        cook_bound_network(&terrain, &[spec]).unwrap()
    }

    #[test]
    fn road_runoff_connects_grade_and_accounts_for_actual_downstream_storage() {
        let network = road();
        let template = RoadSurfaceState::from_network(&network, &[]).unwrap();
        let travel = template.at_position([0.25, 0.25]).unwrap();
        let source = &template.samples[travel];
        let [ix, iz] = source.cell;
        let target = NEIGHBORS
            .iter()
            .filter_map(|[dx, dz]| {
                let receiver = &template.samples[template.index([ix + dx, iz + dz])?];
                let slope = (source.support_y_m - receiver.support_y_m)
                    / ((*dx * *dx + *dz * *dz) as f32).sqrt();
                Some((slope, receiver))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap()
            .1;
        assert!(target.support_y_m < source.support_y_m);
        let [x, z] = target.position_xz_m;
        let outlet = RoadDrainOutlet {
            inlet_xz_m: target.position_xz_m,
            receiver_xyz_m: [x, target.support_y_m - 1.0, z],
        };
        let mut state = RoadSurfaceState::from_network(&network, &[outlet]).unwrap();
        let seed = 0.001;
        state.samples[travel].water_m3 = seed;
        let step = RoadRainStep {
            dt_s: 0.25,
            rain_m_per_s: 0.0,
            infiltration_m_per_s: 0.0,
            evaporation_m_per_s: 0.0,
        };
        for _ in 0..80 {
            state.step_water(step).unwrap();
        }
        assert!(state.queued_outflow_m3() > seed * 0.4);
        assert!((state.queued_outflow_m3() + state.stored_water_m3() - seed).abs() < 1e-10);
        let receipt = state
            .step_water(RoadRainStep {
                rain_m_per_s: 0.001,
                infiltration_m_per_s: 0.0002,
                evaporation_m_per_s: 0.0001,
                ..step
            })
            .unwrap();
        let expected = seed + receipt.rainfall_m3 - receipt.evaporated_m3 - receipt.infiltrated_m3;
        assert!((expected - receipt.stored_m3 - receipt.queued_outflow_m3).abs() < 1e-9);
        let queued = state.queued_outflow_m3();
        let deposited = state
            .transfer_outlet(0, |received, offered| {
                assert_eq!(received, outlet);
                assert_eq!(offered, queued);
                offered * 0.5
            })
            .unwrap();
        assert!(deposited > 0.0);
        assert!((state.queued_outflow_m3() + deposited - queued).abs() < 1e-12);
    }

    #[test]
    fn road_wear_checkpoint_restores_shared_ruts_and_preserves_boundary() {
        let mut network = road();
        let center = Vec2::new(0.25, 0.25);
        let anchor = network.sample_height(center).unwrap() - 0.015;
        network
            .ecology
            .scatter_points
            .push(crate::field::ScatterPoint {
                position: Vec3::new(center.x, anchor, center.y),
                ..Default::default()
            });
        let mut state = RoadSurfaceState::from_network(&network, &[]).unwrap();
        let event = RoadWearEvent {
            position_xz_m: center.to_array(),
            slip_work_j: 65_000.0,
        };
        let receipt = state.apply_wear(event).unwrap();
        assert!(receipt.rut_added_m > 0.03);
        assert!(
            (receipt.moved_sediment_m3 + receipt.consolidated_m3
                - f64::from(receipt.rut_added_m) * state.cell_area_m2())
            .abs()
                < 1e-12
        );
        let roundtrip: RoadSurfaceState =
            serde_json::from_str(&serde_json::to_string(&state).unwrap()).unwrap();
        let mut changed = network.clone();
        changed.patches[0].heights_m[0] += 0.001;
        assert_eq!(
            roundtrip.validate_against(&changed),
            Err(RoadStateError::InvalidCheckpoint)
        );
        let after = roundtrip.deformed_network(&network).unwrap();
        let before_y = network.sample_height(center).unwrap();
        let after_y = after.sample_height(center).unwrap();
        assert!(before_y - after_y > 0.03);
        assert!(
            (after.ecology.scatter_points.last().unwrap().position.y - (after_y - 0.015)).abs()
                < 1e-5
        );
        assert_eq!(
            network.sample_height(Vec2::new(-22.5, 0.0)),
            after.sample_height(Vec2::new(-22.5, 0.0))
        );
        assert_eq!(after, state.deformed_network(&network).unwrap());
    }
}
