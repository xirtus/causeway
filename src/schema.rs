// SPDX-License-Identifier: MPL-2.0
//! Host-independent authored road and crossing data.

pub use crate::bmx::BmxTrailProfile;
use serde::{Deserialize, Serialize};

/// Maximum control points in one corridor.
pub const MAX_ROAD_POINTS: usize = 4096;
/// Maximum height samples in one authored terrain binding.
pub const MAX_ROAD_TERRAIN_SAMPLES: usize = 262_144;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoadCrossingKind {
    Bridge { thickness_m: f32 },
    Ford,
}

/// Stable geometry and layer intent for one authored crossing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadCrossingSpec {
    pub start_m: [f32; 3],
    pub end_m: [f32; 3],
    pub half_width_m: f32,
    pub kind: RoadCrossingKind,
}

impl RoadCrossingSpec {
    pub fn validate(&self) -> Result<(), String> {
        if self
            .start_m
            .iter()
            .chain(&self.end_m)
            .any(|v| !v.is_finite())
            || !self.half_width_m.is_finite()
            || self.half_width_m < 0.5
        {
            return Err(
                "a crossing requires finite endpoints and a half-width of at least 0.5 m".into(),
            );
        }
        let length = (self.end_m[0] - self.start_m[0]).hypot(self.end_m[2] - self.start_m[2]);
        if !length.is_finite() || length < 0.01 {
            return Err("crossing endpoints must be separated in XZ".into());
        }
        if let RoadCrossingKind::Bridge { thickness_m } = self.kind
            && (!thickness_m.is_finite() || thickness_m <= 0.0)
        {
            return Err("bridge deck thickness must be positive and finite".into());
        }
        Ok(())
    }
}

/// Vertex-aligned base terrain for an independently playable corridor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadTerrain {
    pub width: u32,
    pub height: u32,
    pub origin_xz_m: [f32; 2],
    pub cell_size_m: f32,
    /// Row-major world height, with X varying fastest.
    pub heights_m: Vec<f32>,
}

impl RoadTerrain {
    pub fn bounds_max_xz_m(&self) -> [f32; 2] {
        [
            self.origin_xz_m[0] + self.width.saturating_sub(1) as f32 * self.cell_size_m,
            self.origin_xz_m[1] + self.height.saturating_sub(1) as f32 * self.cell_size_m,
        ]
    }

    pub fn overlaps_interior(&self, other: &Self) -> bool {
        let a_max = self.bounds_max_xz_m();
        let b_max = other.bounds_max_xz_m();
        (0..2).all(|axis| {
            self.origin_xz_m[axis] < b_max[axis] && other.origin_xz_m[axis] < a_max[axis]
        })
    }

    pub fn validate(&self) -> Result<(), String> {
        let count = u64::from(self.width) * u64::from(self.height);
        if self.width < 2 || self.height < 2 || count > MAX_ROAD_TERRAIN_SAMPLES as u64 {
            return Err(format!(
                "road terrain must have at least 2×2 and at most {MAX_ROAD_TERRAIN_SAMPLES} samples"
            ));
        }
        if self.heights_m.len() as u64 != count {
            return Err(format!("road terrain expects {count} height samples"));
        }
        if !self.cell_size_m.is_finite()
            || self.cell_size_m <= 0.0
            || self.heights_m.iter().any(|height| !height.is_finite())
            || self.origin_xz_m.iter().any(|coord| !coord.is_finite())
        {
            return Err(
                "road terrain requires finite bounds, positive spacing, and finite heights".into(),
            );
        }
        for (origin, samples) in self.origin_xz_m.into_iter().zip([self.width, self.height]) {
            let first_step = origin + self.cell_size_m;
            let end = origin + (samples - 1) as f32 * self.cell_size_m;
            if first_step <= origin || !end.is_finite() || end - self.cell_size_m >= end {
                return Err("road terrain coordinates cannot represent the sample spacing".into());
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoadMaterial {
    Dirt,
    Gravel,
    Cobblestone,
    CrackedConcrete,
    Asphalt,
}

impl RoadMaterial {
    pub const ALL: [Self; 5] = [
        Self::Dirt,
        Self::Gravel,
        Self::Cobblestone,
        Self::CrackedConcrete,
        Self::Asphalt,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dirt => "dirt",
            Self::Gravel => "gravel",
            Self::Cobblestone => "cobblestone",
            Self::CrackedConcrete => "cracked_concrete",
            Self::Asphalt => "asphalt",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoadEdgeStyle {
    SoftVerge,
    RaisedBank,
    AngledDitch,
    Divider,
}

impl RoadEdgeStyle {
    pub const ALL: [Self; 4] = [
        Self::SoftVerge,
        Self::RaisedBank,
        Self::AngledDitch,
        Self::Divider,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SoftVerge => "soft_verge",
            Self::RaisedBank => "raised_bank",
            Self::AngledDitch => "angled_ditch",
            Self::Divider => "divider",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoadSpec {
    /// World-space XYZ points in metres. The terrain cook fits their XZ route.
    pub points_m: Vec<[f32; 3]>,
    pub material: RoadMaterial,
    /// Negative and positive sides of the signed road chart, in that order.
    pub edges: [RoadEdgeStyle; 2],
    pub half_width_m: f32,
    pub shoulder_m: f32,
    pub apron_m: f32,
    pub seed: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bmx: Option<BmxTrailProfile>,
}

impl Default for RoadSpec {
    fn default() -> Self {
        Self {
            points_m: Vec::new(),
            material: RoadMaterial::Gravel,
            edges: [RoadEdgeStyle::RaisedBank, RoadEdgeStyle::AngledDitch],
            half_width_m: 2.0,
            shoulder_m: 0.75,
            apron_m: 5.5,
            seed: 0,
            bmx: None,
        }
    }
}

impl RoadSpec {
    pub fn validate(&self) -> Result<(), String> {
        if let Some(bmx) = self.bmx {
            bmx.validate()?;
            if self.material != RoadMaterial::Dirt || self.half_width_m > 2.0 {
                return Err("BMX singletrack requires dirt and a half-width of at most 2 m".into());
            }
        }
        if !(2..=MAX_ROAD_POINTS).contains(&self.points_m.len()) {
            return Err(format!("road requires 2–{MAX_ROAD_POINTS} control points"));
        }
        if self
            .points_m
            .iter()
            .flatten()
            .any(|coord| !coord.is_finite())
        {
            return Err("road points must have finite world coordinates".into());
        }
        for pair in self.points_m.windows(2) {
            let [x0, _, z0] = pair[0];
            let [x1, _, z1] = pair[1];
            let distance = (x1 - x0).hypot(z1 - z0);
            if !distance.is_finite() || distance < 0.001 {
                return Err("adjacent road points must be at least 1 mm apart in XZ".into());
            }
        }
        if !self.half_width_m.is_finite()
            || self.half_width_m < 0.5
            || !self.shoulder_m.is_finite()
            || self.shoulder_m < 0.0
            || !self.apron_m.is_finite()
            || self.apron_m <= 0.0
            || !(self.half_width_m + self.shoulder_m + self.apron_m).is_finite()
        {
            return Err(
                "road half-width must be at least 0.5 m, apron must be positive, and shoulder must be nonnegative".into(),
            );
        }
        Ok(())
    }
}
