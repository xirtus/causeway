// SPDX-License-Identifier: MPL-2.0

//! A shared road or crossing water sample.

use bevy_math::{Vec2, Vec3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterSample {
    /// Dimensionless tire contact and surface sheen, 0..1.
    pub wetness: f32,
    /// Mean water film plus trapped depth, metres.
    pub depth: f32,
    /// Downhill XZ surface velocity in metres per second.
    pub flow: Vec2,
    /// Wave displacement from mean depth, metres.
    pub ripple: f32,
    /// Unit Y-up normal of the local wave perturbation.
    pub normal: Vec3,
}
