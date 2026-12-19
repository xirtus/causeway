// SPDX-License-Identifier: MPL-2.0

//! Shared heightfield triangles for cooked roads and terrain support queries.

/// Emit the upward-facing triangles for four row-major XZ grid corners.
#[must_use]
pub const fn triangle_indices([a, b, c, d]: [u32; 4]) -> [u32; 6] {
    [a, c, b, b, c, d]
}

/// Interpolate the rendered surface at local cell coordinates in 0..=1.
#[must_use]
pub fn triangle_height([h00, h10, h01, h11]: [f32; 4], u: f32, v: f32) -> f32 {
    // Keep untouched knots bit-exact and evaluate a shared edge identically
    // from either incident cell.
    match (u, v) {
        (0.0, 0.0) => h00,
        (1.0, 0.0) => h10,
        (0.0, 1.0) => h01,
        (1.0, 1.0) => h11,
        (0.0, _) => h00 + (h01 - h00) * v,
        (1.0, _) => h10 + (h11 - h10) * v,
        (_, 0.0) => h00 + (h10 - h00) * u,
        (_, 1.0) => h01 + (h11 - h01) * u,
        _ if u + v <= 1.0 => h00 + (h10 - h00) * u + (h01 - h00) * v,
        _ => h11 + (h01 - h11) * (1.0 - u) + (h10 - h11) * (1.0 - v),
    }
}

/// Query a refined cell whose row-major knots match [triangle_indices].
///
/// The grid has at least one subdivision per axis, with all boundary knots
/// present. Coordinates are in 0..=1 over the enclosing base cell.
#[must_use]
pub fn refined_height(subdivisions: usize, u: f32, v: f32, knot: impl Fn(usize) -> f32) -> f32 {
    debug_assert!(subdivisions > 0);
    let fx = u * subdivisions as f32;
    let fz = v * subdivisions as f32;
    let ix = (fx.floor() as usize).min(subdivisions - 1);
    let iz = (fz.floor() as usize).min(subdivisions - 1);
    let row = subdivisions + 1;
    let i = iz * row + ix;
    triangle_height(
        [knot(i), knot(i + 1), knot(i + row), knot(i + row + 1)],
        fx - ix as f32,
        fz - iz as f32,
    )
}
