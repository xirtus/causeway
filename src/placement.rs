// SPDX-License-Identifier: MPL-2.0
//! Deterministic roadside placement points and their environmental channels.

use std::collections::BTreeMap;

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

/// Dynamic GA-compatible per-point geological & CausalField attribute channels
/// (`@moisture`, `@twi`, `@scree`, `@horizon_ao`, `@strata_hardness`, `@moss_weight`,
/// `@response_card_id`, plus arbitrary dynamic `@attr` scalar slots).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PcgPointChannels {
    /// `@moisture` in `[0.0, 1.0]`.
    pub moisture: f32,
    /// `@twi` Topographic Wetness Index.
    pub twi: f32,
    /// `@scree` talus/scree accumulation mask `[0.0, 1.0]`.
    pub scree: f32,
    /// `@horizon_ao` horizon ambient occlusion / sky visibility `[0.0, 1.0]`.
    pub horizon_ao: f32,
    /// `@strata_hardness` geological rock hardness `[0.0, 1.0]`.
    pub strata_hardness: f32,
    /// `@moss_weight` biological moss/lichen coverage `[0.0, 1.0]`.
    pub moss_weight: f32,
    /// `@response_card_id` CausalField `ResponseCardGpu128` palette index.
    pub response_card_id: u16,
    /// Dynamic GA-compatible `@attr` scalar map for custom channels (`@mineral`, `@crevice_ao`, etc.).
    #[serde(default)]
    pub dynamic_f32: BTreeMap<String, f32>,
}

impl Default for PcgPointChannels {
    fn default() -> Self {
        Self {
            moisture: 0.0,
            twi: 0.0,
            scree: 0.0,
            horizon_ao: 1.0,
            strata_hardness: 0.5,
            moss_weight: 0.0,
            response_card_id: 0,
            dynamic_f32: BTreeMap::new(),
        }
    }
}

impl PcgPointChannels {
    #[inline]
    fn strip_at(attr: &str) -> &str {
        attr.strip_prefix('@').unwrap_or(attr)
    }

    /// Reads a canonical or dynamic GA scalar attribute (accepts `@name` or `name`).
    #[must_use]
    pub fn get(&self, attr: &str) -> Option<f32> {
        let key = Self::strip_at(attr);
        match key {
            "moisture" => Some(self.moisture),
            "twi" => Some(self.twi),
            "scree" => Some(self.scree),
            "horizon_ao" => Some(self.horizon_ao),
            "strata_hardness" => Some(self.strata_hardness),
            "moss_weight" => Some(self.moss_weight),
            "response_card_id" => Some(f32::from(self.response_card_id)),
            _ => self.dynamic_f32.get(key).copied(),
        }
    }

    /// Writes a canonical or dynamic GA scalar attribute (accepts `@name` or `name`).
    pub fn set(&mut self, attr: &str, value: f32) {
        let key = Self::strip_at(attr);
        match key {
            "moisture" => self.moisture = value,
            "twi" => self.twi = value,
            "scree" => self.scree = value,
            "horizon_ao" => self.horizon_ao = value,
            "strata_hardness" => self.strata_hardness = value,
            "moss_weight" => self.moss_weight = value,
            "response_card_id" => {
                self.response_card_id = value.round().clamp(0.0, f32::from(u16::MAX)) as u16;
            }
            _ => {
                self.dynamic_f32.insert(key.to_owned(), value);
            }
        }
    }
}

/// Single procedural point in a hierarchical PCG point cloud.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PcgPoint {
    pub position: Vec3,
    pub rotation_yaw: f32,
    pub scale: Vec3,
    pub bounds_radius: f32,
    pub density: f32,
    /// Terrain slope angle in radians (`0.0` = flat horizontal, `FRAC_PI_2` = vertical cliff).
    pub steepness: f32,
    pub biome_tag: String,
    pub seed: u64,
    /// GA-compatible attribute channels (`@moisture`, `@twi`, `@scree`, `@horizon_ao`,
    /// `@strata_hardness`, `@moss_weight`, `@response_card_id`, and custom `@attr`s).
    #[serde(default)]
    pub channels: PcgPointChannels,
}

impl Default for PcgPoint {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation_yaw: 0.0,
            scale: Vec3::ONE,
            bounds_radius: 0.5,
            density: 1.0,
            steepness: 0.0,
            biome_tag: String::new(),
            seed: 0,
            channels: PcgPointChannels::default(),
        }
    }
}

impl PcgPoint {
    /// Creates a new [`PcgPoint`] at `position` with `seed` and default channels.
    #[must_use]
    pub fn new(position: Vec3, seed: u64) -> Self {
        Self {
            position,
            seed,
            ..Self::default()
        }
    }

    /// Builder helper setting a GA channel (`@moisture`, `@twi`, etc.) on this point.
    #[must_use]
    pub fn with_channel(mut self, attr: &str, value: f32) -> Self {
        self.channels.set(attr, value);
        self
    }

    /// Builder helper setting `@response_card_id`.
    #[must_use]
    pub fn with_response_card_id(mut self, card_id: u16) -> Self {
        self.channels.response_card_id = card_id;
        self
    }

    /// Reads a GA channel value (returning `0.0` if unset).
    #[must_use]
    pub fn channel(&self, attr: &str) -> f32 {
        self.channels.get(attr).unwrap_or(0.0)
    }

    /// Sets a GA channel value (`@moisture`, `@twi`, `@scree`, etc.).
    pub fn set_channel(&mut self, attr: &str, value: f32) {
        self.channels.set(attr, value);
    }
}
