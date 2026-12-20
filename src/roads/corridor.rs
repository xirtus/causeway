// SPDX-License-Identifier: MPL-2.0
//! Road and trail cross-sections sampled in metres along an authored spline.

use serde::{Deserialize, Serialize};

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
    /// Depth of the initial, baked wheel tracks. Dynamic wear is a separate input.
    pub const fn rut_depth_m(self) -> f32 {
        match self {
            Self::Dirt => 0.075,
            Self::Gravel => 0.088,
            Self::Cobblestone | Self::CrackedConcrete | Self::Asphalt => 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoadEdge {
    SoftVerge,
    RaisedBank,
    AngledDitch,
    Divider,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoadCorridorStyle {
    pub material: RoadMaterial,
    /// Styles on the negative and positive sides of the spline, respectively.
    pub edges: [RoadEdge; 2],
    pub shoulder_m: f32,
    pub transition_m: f32,
    /// Centre of either worn wheel path. Set to zero for single-track trails.
    pub wheel_offset_m: f32,
}

impl RoadCorridorStyle {
    pub const FOREST_TRAIL: Self = Self {
        material: RoadMaterial::Dirt,
        edges: [RoadEdge::RaisedBank, RoadEdge::SoftVerge],
        shoulder_m: 0.35,
        transition_m: 2.5,
        wheel_offset_m: 0.0,
    };

    pub const LOGGING_ROAD: Self = Self {
        material: RoadMaterial::Gravel,
        edges: [RoadEdge::RaisedBank, RoadEdge::AngledDitch],
        shoulder_m: 0.75,
        transition_m: 5.5,
        wheel_offset_m: 0.8,
    };

    pub const COBBLE_LANE: Self = Self {
        material: RoadMaterial::Cobblestone,
        edges: [RoadEdge::SoftVerge, RoadEdge::SoftVerge],
        shoulder_m: 0.45,
        transition_m: 2.25,
        wheel_offset_m: 0.8,
    };

    pub const WEATHERED_CONCRETE: Self = Self {
        material: RoadMaterial::CrackedConcrete,
        edges: [RoadEdge::SoftVerge, RoadEdge::Divider],
        shoulder_m: 0.60,
        transition_m: 3.0,
        wheel_offset_m: 0.8,
    };

    pub const ASPHALT_ROAD: Self = Self {
        material: RoadMaterial::Asphalt,
        edges: [RoadEdge::AngledDitch, RoadEdge::AngledDitch],
        shoulder_m: 0.85,
        transition_m: 4.75,
        wheel_offset_m: 0.85,
    };

    /// Tire-scale relief in metres. Surface grain below the mesh pitch stays in the material.
    ///
    /// Asphalt wears in isolated settled patches. Concrete carries transverse panel joints.
    /// Cobble represents the rounded tops and staggered beds of the larger setts.
    #[must_use]
    pub fn paved_relief_m(
        self,
        station_m: f32,
        offset_m: f32,
        half_width_m: f32,
        seed: u32,
    ) -> f32 {
        if half_width_m <= 0.0 || offset_m.abs() >= half_width_m {
            return 0.0;
        }
        let edge = smooth(0.0, 0.35, half_width_m - offset_m.abs());
        let phase = (seed % 1021) as f32 * 0.016;
        let relief = match self.material {
            RoadMaterial::Asphalt => {
                let s = station_m + phase;
                let bay = (s / 14.0).floor();
                let local = s.rem_euclid(14.0);
                let side = (bay * 2.41 + phase).sin() * 0.50 * half_width_m;
                let across = (offset_m - side) / (0.37 + half_width_m * 0.19);
                let along = (local - 6.8) / (1.6 + 0.32 * (bay + phase).cos());
                let footprint = (1.0 - across * across - along * along).max(0.0);
                -0.031 * footprint.powi(3)
            }
            RoadMaterial::CrackedConcrete => {
                let s = station_m + phase + 0.038 * offset_m;
                let span = 4.65;
                let progress = s.rem_euclid(span);
                let joint_dist = progress.min(span - progress);
                let joint = 1.0 - smooth(0.026, 0.17, joint_dist);
                let raised_panel = (std::f32::consts::PI * progress / span).sin().powi(2);
                raised_panel * 0.010 - joint * 0.016
            }
            RoadMaterial::Cobblestone => {
                let s = station_m + phase + offset_m * 0.20;
                let row = (s / 0.245).floor();
                let cross = (offset_m + row.rem_euclid(2.0) * 0.119).rem_euclid(0.238);
                let along = s.rem_euclid(0.245);
                let sett_x = (cross / 0.119 - 1.0).abs();
                let sett_y = (along / 0.1225 - 1.0).abs();
                let rounded =
                    (1.0 - smooth(0.15, 0.98, sett_x)) * (1.0 - smooth(0.15, 0.98, sett_y));
                let bedding = 0.0025 * (station_m * 0.76 + offset_m * 1.23 + phase).sin();
                rounded * 0.017 - 0.007 + bedding
            }
            RoadMaterial::Dirt | RoadMaterial::Gravel => 0.0,
        };
        relief * edge
    }

    /// Changes the supporting height inside the cut-and-fill envelope.
    /// `edge_m` includes the local width of a turnout, when one is present.
    pub fn cross_section(self, chainage_m: f32, offset_m: f32, edge_m: f32) -> RoadSection {
        let outside_m = offset_m.abs() - edge_m;
        let side = self.edges[usize::from(offset_m >= 0.0)];
        let s = chainage_m;
        let phase = if offset_m < 0.0 { 2.7 } else { -0.6 };
        // Broad longitudinal variation prevents ruler-straight cuts and lets
        // the two sides vary independently.
        let edge_wander = 0.23 * (s * 0.43 + phase).sin() + 0.13 * (s * 1.19 - phase).sin();
        let secondary = 0.5 + 0.5 * (s * 0.71 + phase).sin();
        let shoulder = self.shoulder_m.max(0.0);
        let distance = outside_m - shoulder - edge_wander;
        let ditch = crest(distance, -0.12, 0.86, 2.28);
        let relief = match side {
            RoadEdge::SoftVerge => 0.0,
            RoadEdge::RaisedBank => crest(distance, 0.0, 1.27, 3.25) * (0.44 + 0.14 * secondary),
            RoadEdge::AngledDitch => {
                -ditch * (0.49 + 0.12 * secondary)
                    + crest(distance, 1.60, 2.67, 4.0) * (0.30 + 0.17 * secondary)
            }
            RoadEdge::Divider => crest(distance, -0.20, 0.35, 1.15) * 0.22,
        } * smooth(0.0, 0.40, outside_m);
        let wheel = self.wheel_offset_m + 0.045 * (s * 0.52 + phase).sin();
        let track_width = 0.40 + 0.055 * (s * 0.59 + phase).sin();
        let distance_to_wheel = (offset_m.abs() - wheel).abs();
        let compaction = 0.80 + 0.14 * (s * 0.46 + phase).sin() + 0.06 * (s * 1.73).sin();
        let rut = (1.0 - smooth(0.10, track_width, distance_to_wheel))
            * (1.0 - smooth(-0.58, 0.0, outside_m))
            * self.material.rut_depth_m()
            * compaction;
        // Dirt displaced toward the seam and the outside of the worn wheel path.
        let rut_lip = crest(
            distance_to_wheel,
            track_width - 0.14,
            track_width,
            track_width + 0.22,
        ) * (1.0 - smooth(-0.58, 0.0, outside_m))
            * self.material.rut_depth_m()
            * 0.24
            * compaction;
        RoadSection {
            cut_fill_weight: 1.0
                - smooth(shoulder, shoulder + self.transition_m.max(0.01), outside_m),
            relief_m: relief + rut_lip - rut,
            wheel_relief_m: rut_lip - rut,
            edge_wander_m: edge_wander,
            drainage: if side == RoadEdge::AngledDitch {
                ditch
            } else {
                0.0
            },
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RoadSection {
    pub cut_fill_weight: f32,
    pub relief_m: f32,
    /// The portion of relief from wheel wear and displaced tread material.
    pub wheel_relief_m: f32,
    pub edge_wander_m: f32,
    /// Relative depth of the local ditch. Feed drainage and wetland ecology from this mask.
    pub drainage: f32,
}

fn crest(x: f32, start: f32, peak: f32, end: f32) -> f32 {
    smooth(start, peak, x) * (1.0 - smooth(peak, end, x))
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::HeightField;
    use crate::roads::{RoadRouteConfig, RoadSpline, RoadWidthProfile, cook_road_corridor};
    use bevy_math::Vec2;

    #[test]
    fn logging_profile_incises_treads_and_grades_each_side_independently() {
        let style = RoadCorridorStyle::LOGGING_ROAD;
        let edge = 2.65;
        let sample = |offset| style.cross_section(12.0, offset, edge);
        assert!(sample(0.8).relief_m < sample(0.0).relief_m - 0.035);
        assert!(sample(-4.8).relief_m > 0.35);
        assert!(sample(4.4).relief_m < -0.38);
        assert_eq!(sample(12.0).cut_fill_weight, 0.0);
        assert_eq!(sample(12.0).relief_m, 0.0);
    }

    #[test]
    fn paved_materials_resolve_distinct_tire_scale_relief_and_fade_at_the_edge() {
        let asphalt = RoadCorridorStyle::ASPHALT_ROAD;
        let concrete = RoadCorridorStyle::WEATHERED_CONCRETE;
        let cobble = RoadCorridorStyle::COBBLE_LANE;
        let width = 3.50;
        assert_eq!(asphalt.paved_relief_m(0.0, 0.0, width, 0), 0.0);
        assert!((asphalt.paved_relief_m(6.8, 0.0, width, 0) + 0.031).abs() < 1e-7);
        assert!(concrete.paved_relief_m(4.65, 0.0, width, 0) < -0.015);
        assert!(concrete.paved_relief_m(2.325, 0.0, width, 0) > 0.009);
        assert!(cobble.paved_relief_m(0.1225, 0.119, width, 0) > 0.009);
        assert!(cobble.paved_relief_m(0.1225, 0.0, width, 0) < -0.005);
        for style in [asphalt, concrete, cobble] {
            assert_eq!(style.paved_relief_m(6.8, width, width, 0), 0.0);
            for station in 0..500 {
                let s = station as f32 * 0.02;
                let left = style.paved_relief_m(s, 0.3, width, 761);
                let right = style.paved_relief_m(s + 0.001, 0.3, width, 761);
                assert!((left - right).abs() < 0.00055);
            }
        }
        assert_eq!(
            RoadCorridorStyle::LOGGING_ROAD.paved_relief_m(6.8, 0.0, width, 0),
            0.0
        );
    }

    #[test]
    fn laying_a_styled_spline_writes_support_and_drainage_to_the_same_side() {
        let upstream = HeightField::new(193, 193, Vec2::ZERO, 0.25).unwrap();
        let spline = RoadSpline::new(
            vec![Vec2::new(5.0, 20.0), Vec2::new(40.0, 20.0)],
            RoadWidthProfile {
                roadway_half_width: 2.65,
                ..RoadWidthProfile::default()
            },
        );
        let (road, height, roadside) = cook_road_corridor(
            &upstream,
            &spline,
            RoadCorridorStyle::LOGGING_ROAD,
            RoadRouteConfig::default(),
        );
        let left = Vec2::new(17.0, 15.25);
        let right = Vec2::new(17.0, 24.25);
        assert!(height.sample_bilinear(left) > 0.25);
        assert!(height.sample_bilinear(right) < -0.30);
        let ditch = roadside.cells[97 * upstream.width as usize + 68];
        let bank = roadside.cells[61 * upstream.width as usize + 68];
        assert!(ditch.moisture > bank.moisture + 0.30);
        let sample = road.closest_sample(right).unwrap();
        assert!((sample.arc_length - 12.0).abs() < 0.01);
        assert!((sample.signed_dist - 4.25).abs() < 0.01);
        assert_eq!(height.sample_bilinear(Vec2::new(17.0, 35.0)), 0.0);
    }
}
