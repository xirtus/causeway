// SPDX-License-Identifier: MPL-2.0

use serde::{Deserialize, Serialize};

/// Metric features for a rolled, earthen singletrack.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BmxTrailProfile {
    /// Nominal center-to-center roller spacing, in metres.
    pub spacing_m: f32,
    /// Straight, level maximum roller rise above the fitted grade.
    pub roller_height_m: f32,
    /// Straight, level maximum grade-reversal depth.
    pub dip_depth_m: f32,
    /// Maximum outer-edge rise in a fully developed turn.
    pub berm_height_m: f32,
}

impl Default for BmxTrailProfile {
    fn default() -> Self {
        Self {
            spacing_m: 9.0,
            roller_height_m: 0.34,
            dip_depth_m: 0.15,
            berm_height_m: 0.34,
        }
    }
}

impl BmxTrailProfile {
    pub fn validate(self) -> Result<(), String> {
        if !(5.0..=25.0).contains(&self.spacing_m)
            || !(0.0..=0.65).contains(&self.roller_height_m)
            || !(0.0..=0.30).contains(&self.dip_depth_m)
            || !(0.0..=0.60).contains(&self.berm_height_m)
        {
            return Err("BMX spacing must be 5–25 m, roller rise 0–0.65 m, dip depth 0–0.30 m, and berm rise 0–0.60 m".into());
        }
        Ok(())
    }

    /// Signed support offset evaluated in the local route chart. Positive
    /// curvature turns toward positive lateral, so its outer bank is negative.
    /// The narrow diagonal dips shed into the existing roadside apron.
    pub fn relief_m(self, chart: BmxSection, seed: u32) -> f32 {
        let BmxSection {
            station_m,
            length_m,
            lateral_m,
            half_width_m,
            curvature,
            grade,
        } = chart;
        let lateral_ratio = (lateral_m / half_width_m).clamp(-1.0, 1.0);
        let envelope = smooth(station_m.min(length_m - station_m) / self.spacing_m);
        let turn = smooth((curvature.abs() * half_width_m - 0.02) / 0.18);
        let grade_capacity = (0.30 - grade.abs()).clamp(0.0, 0.24);
        let storm_side = if grade < 0.0 { -1.0 } else { 1.0 };

        // Each seed selects a reproducible longitudinal phase. Compact
        // quintic shoulders make adjacent feature groups independent.
        let cycle = station_m / self.spacing_m + (seed % 1009) as f32 / 1009.0;
        let phase = cycle.fract();
        let rolling = compact((phase - 0.32) / 0.28);
        let draining = compact((phase - 0.77 - 0.055 * lateral_ratio * storm_side) / 0.16);
        let rise = self
            .roller_height_m
            .min(grade_capacity * self.spacing_m * 0.28 / 1.718);
        let dip = self
            .dip_depth_m
            .min(grade_capacity * self.spacing_m * 0.16 / 1.718);
        let outer = (-lateral_ratio * curvature.signum()).max(0.0);
        let berm_limit = self.berm_height_m.min(half_width_m * 0.36);
        let berm = berm_limit * turn * outer * outer;
        envelope * ((rise * rolling - dip * draining) * (1.0 - turn) + berm)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BmxSection {
    pub station_m: f32,
    pub length_m: f32,
    pub lateral_m: f32,
    pub half_width_m: f32,
    pub curvature: f32,
    pub grade: f32,
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn compact(t: f32) -> f32 {
    let base = (1.0 - t * t).max(0.0);
    base * base * base
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turn_selects_the_outer_edge_and_features_fade_at_pins() {
        let config = BmxTrailProfile::default();
        let section = BmxSection {
            station_m: 16.0,
            length_m: 45.0,
            lateral_m: -1.25,
            half_width_m: 1.25,
            curvature: 0.22,
            grade: 0.02,
        };
        assert!(config.relief_m(section, 29) > 0.30);
        let relief = |station_m, lateral_m, curvature| {
            config.relief_m(
                BmxSection {
                    station_m,
                    lateral_m,
                    curvature,
                    ..section
                },
                29,
            )
        };
        assert_eq!(relief(16.0, 1.25, 0.22), 0.0);
        assert_eq!(relief(16.0, -1.25, -0.22), 0.0);
        assert!(relief(16.0, 1.25, -0.22) > 0.30);
        assert_eq!(relief(0.0, -1.25, 0.22), 0.0);
        assert_eq!(relief(45.0, -1.25, 0.22), 0.0);
    }

    #[test]
    fn straight_track_has_signed_relief_instead_of_a_uniform_lift() {
        let config = BmxTrailProfile::default();
        let relief = |station_m| {
            config.relief_m(
                BmxSection {
                    station_m,
                    length_m: 45.0,
                    lateral_m: 0.0,
                    half_width_m: 1.25,
                    curvature: 0.0,
                    grade: 0.02,
                },
                29,
            )
        };
        let profile: Vec<_> = (100..350).map(|i| relief(i as f32 * 0.10)).collect();
        assert!(profile.iter().copied().fold(0.0, f32::max) > 0.25);
        assert!(profile.iter().copied().fold(0.0, f32::min) < -0.12);
        assert!(
            profile
                .windows(2)
                .all(|pair| (pair[1] - pair[0]).abs() < 0.025)
        );
    }
}
