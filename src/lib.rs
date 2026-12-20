// SPDX-License-Identifier: MPL-2.0

//! Metric terrain road cooking, shared support, roadside ecology and runoff.

#![forbid(unsafe_code)]

pub mod bmx;
pub mod field;
pub mod interchange;
pub mod noise;
pub mod road_family;
pub mod roads;
pub mod roadside;
pub mod schema;

mod field_encoding;
mod placement;
mod water;

pub use placement::{PcgPoint, PcgPointChannels};
pub use water::WaterSample;

use thiserror::Error;

/// Errors returned by heightfield and roadside field operations.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TerrainError {
    /// Grid width or height was zero or overflowed element count.
    #[error("invalid grid dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },

    /// Input field dimensions did not match the expected dimensions.
    #[error("grid dimension mismatch: expected {expected_w}x{expected_h}, got {got_w}x{got_h}")]
    DimensionMismatch {
        expected_w: u32,
        expected_h: u32,
        got_w: u32,
        got_h: u32,
    },

    /// Buffer or byte slice length did not match grid dimensions.
    #[error("data length mismatch for {context}: expected {expected}, got {got}")]
    LengthMismatch {
        context: &'static str,
        expected: usize,
        got: usize,
    },

    /// Invalid scalar parameter, cell size, or range.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
}

pub type Result<T> = std::result::Result<T, TerrainError>;
