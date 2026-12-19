// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Terrain spatial fields: [`HeightField`], [`MaskField`], [`RoadsideField`], and scatter points.

use crate::field_encoding::{f16_bits_to_f32, pack_rgba32f_to_rgba16f_bytes_into};
use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::{Result, TerrainError};

/// Curvature metrics at a terrain sample (in `1 / meters`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CurvatureInfo {
    /// Total Laplacian curvature (`d^2h/dx^2 + d^2h/dz^2`). Positive = concave bowl, negative = convex ridge.
    pub laplacian: f32,
    /// Profile curvature along the steepest slope direction (positive = concave upward, negative = convex crest).
    pub profile: f32,
    /// Plan (contour) curvature perpendicular to slope direction (positive = convergent valley, negative = divergent ridge).
    pub plan: f32,
}

/// 16-bit unsigned quantized heightfield export suitable for lossless-bounded PNG16/RAW16 interchange.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantizedHeightMap {
    pub width: u32,
    pub height: u32,
    pub bounds_min: Vec2,
    pub cell_size: f32,
    pub min_height: f32,
    pub max_height: f32,
    pub data: Vec<u16>,
}

/// Row-major `f32` terrain elevation grid with world-space bounds and analytical queries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeightField {
    pub width: u32,
    pub height: u32,
    pub bounds_min: Vec2,
    pub cell_size: f32,
    pub data: Vec<f32>,
}

impl HeightField {
    /// Allocate a zero-initialized heightfield of `width x height` samples.
    pub fn new(width: u32, height: u32, bounds_min: Vec2, cell_size: f32) -> Result<Self> {
        let len = checked_grid_len(width, height)?;
        validate_bounds_and_cell(bounds_min, cell_size)?;
        Ok(Self {
            width,
            height,
            bounds_min,
            cell_size,
            data: vec![0.0; len],
        })
    }

    /// Construct a heightfield from an existing row-major `f32` buffer.
    pub fn from_data(
        width: u32,
        height: u32,
        bounds_min: Vec2,
        cell_size: f32,
        data: Vec<f32>,
    ) -> Result<Self> {
        let len = checked_grid_len(width, height)?;
        validate_bounds_and_cell(bounds_min, cell_size)?;
        if data.len() != len {
            return Err(TerrainError::LengthMismatch {
                context: "HeightField::from_data",
                expected: len,
                got: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            bounds_min,
            cell_size,
            data,
        })
    }

    /// Construct a vertex-aligned square chunk covering `[bounds_min, bounds_min + world_size_m]`.
    pub fn cell_size_for_world_extent(res: u32, world_size_m: f32) -> Result<f32> {
        if res == 0 {
            return Err(TerrainError::InvalidDimensions {
                width: res,
                height: res,
            });
        }
        if !world_size_m.is_finite() || world_size_m <= 0.0 {
            return Err(TerrainError::InvalidParameter(format!(
                "world_size_m must be finite and > 0, got {world_size_m}"
            )));
        }
        Ok(if res > 1 {
            world_size_m / (res - 1) as f32
        } else {
            world_size_m
        })
    }

    /// World-space XZ extent spanned from cell `(0, 0)` to `(width - 1, height - 1)`.
    #[inline]
    #[must_use]
    pub fn world_extent(&self) -> Vec2 {
        Vec2::new(
            self.width.saturating_sub(1) as f32 * self.cell_size,
            self.height.saturating_sub(1) as f32 * self.cell_size,
        )
    }

    /// World-space XZ maximum corner coordinate.
    #[inline]
    #[must_use]
    pub fn bounds_max(&self) -> Vec2 {
        self.bounds_min + self.world_extent()
    }

    /// World-space XZ position of grid cell `(x, z)`.
    #[inline]
    #[must_use]
    pub fn cell_world_pos(&self, x: u32, z: u32) -> Vec2 {
        Vec2::new(
            self.bounds_min.x + x as f32 * self.cell_size,
            self.bounds_min.y + z as f32 * self.cell_size,
        )
    }

    /// Read elevation at `(x, z)` clamped to grid bounds.
    #[inline]
    #[must_use]
    pub fn get_clamped(&self, x: i32, z: i32) -> f32 {
        let cx = x.clamp(0, (self.width - 1) as i32) as u32;
        let cz = z.clamp(0, (self.height - 1) as i32) as u32;
        self.data[cz as usize * self.width as usize + cx as usize]
    }

    /// Read elevation at `(x, z)` if in bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, x: u32, z: u32) -> Option<f32> {
        if x < self.width && z < self.height {
            Some(self.data[z as usize * self.width as usize + x as usize])
        } else {
            None
        }
    }

    /// Write elevation at `(x, z)` if in bounds.
    #[inline]
    pub fn set(&mut self, x: u32, z: u32, value: f32) -> bool {
        if x < self.width && z < self.height {
            self.data[z as usize * self.width as usize + x as usize] = value;
            true
        } else {
            false
        }
    }

    /// Minimum and maximum finite elevation values in the grid.
    #[must_use]
    pub fn min_max(&self) -> (f32, f32) {
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        for &v in &self.data {
            if v.is_finite() {
                if v < min_h {
                    min_h = v;
                }
                if v > max_h {
                    max_h = v;
                }
            }
        }
        if !min_h.is_finite() || !max_h.is_finite() {
            (0.0, 0.0)
        } else {
            (min_h, max_h)
        }
    }

    /// Quantize elevations into `u16` using the field's exact `[min, max]` elevation range.
    #[must_use]
    pub fn to_u16(&self) -> QuantizedHeightMap {
        let (min_h, max_h) = self.min_max();
        let span = max_h - min_h;
        let data = if span <= 1e-12 {
            vec![0_u16; self.data.len()]
        } else {
            let inv_span = 65_535.0 / span;
            self.data
                .iter()
                .map(|&h| {
                    let clean = if h.is_finite() { h } else { min_h };
                    ((clean - min_h) * inv_span).round().clamp(0.0, 65_535.0) as u16
                })
                .collect()
        };
        QuantizedHeightMap {
            width: self.width,
            height: self.height,
            bounds_min: self.bounds_min,
            cell_size: self.cell_size,
            min_height: min_h,
            max_height: max_h,
            data,
        }
    }

    /// Quantize elevations into `u16` over an explicit `[min_height, max_height]` elevation range.
    pub fn to_u16_with_range(
        &self,
        min_height: f32,
        max_height: f32,
    ) -> Result<QuantizedHeightMap> {
        if !min_height.is_finite() || !max_height.is_finite() || max_height < min_height {
            return Err(TerrainError::InvalidParameter(format!(
                "invalid quantization height range [{min_height}, {max_height}]"
            )));
        }
        let span = max_height - min_height;
        let data = if span <= 1e-12 {
            vec![0_u16; self.data.len()]
        } else {
            let inv_span = 65_535.0 / span;
            self.data
                .iter()
                .map(|&h| {
                    let clean = if h.is_finite() { h } else { min_height };
                    ((clean - min_height) * inv_span)
                        .round()
                        .clamp(0.0, 65_535.0) as u16
                })
                .collect()
        };
        Ok(QuantizedHeightMap {
            width: self.width,
            height: self.height,
            bounds_min: self.bounds_min,
            cell_size: self.cell_size,
            min_height,
            max_height,
            data,
        })
    }

    /// Reconstruct an `f32` [`HeightField`] from a `u16` [`QuantizedHeightMap`].
    pub fn from_u16(q: &QuantizedHeightMap) -> Result<Self> {
        let len = checked_grid_len(q.width, q.height)?;
        validate_bounds_and_cell(q.bounds_min, q.cell_size)?;
        if !q.min_height.is_finite() || !q.max_height.is_finite() || q.max_height < q.min_height {
            return Err(TerrainError::InvalidParameter(format!(
                "invalid quantized height range [{}, {}]",
                q.min_height, q.max_height
            )));
        }
        if q.data.len() != len {
            return Err(TerrainError::LengthMismatch {
                context: "HeightField::from_u16",
                expected: len,
                got: q.data.len(),
            });
        }
        let span = q.max_height - q.min_height;
        let scale = span / 65_535.0;
        let data = q
            .data
            .iter()
            .map(|&v| q.min_height + f32::from(v) * scale)
            .collect();
        Ok(Self {
            width: q.width,
            height: q.height,
            bounds_min: q.bounds_min,
            cell_size: q.cell_size,
            data,
        })
    }

    /// Convert world-space XZ coordinates to clamped fractional grid coordinates.
    #[inline]
    #[must_use]
    pub fn world_to_grid(&self, world_xz: Vec2) -> Vec2 {
        let max_x = (self.width - 1) as f32;
        let max_z = (self.height - 1) as f32;
        let gx = ((world_xz.x - self.bounds_min.x) / self.cell_size).clamp(0.0, max_x);
        let gz = ((world_xz.y - self.bounds_min.y) / self.cell_size).clamp(0.0, max_z);
        Vec2::new(gx, gz)
    }

    /// Bilinear interpolation at fractional grid coordinates `(gx, gz)`.
    #[inline]
    #[must_use]
    pub fn sample_bilinear_grid(&self, gx: f32, gz: f32) -> f32 {
        let max_x = (self.width - 1) as f32;
        let max_z = (self.height - 1) as f32;
        let cx = gx.clamp(0.0, max_x);
        let cz = gz.clamp(0.0, max_z);
        let x0 = libm::floorf(cx) as i32;
        let z0 = libm::floorf(cz) as i32;
        let x1 = (x0 + 1).min((self.width - 1) as i32);
        let z1 = (z0 + 1).min((self.height - 1) as i32);
        let tx = cx - x0 as f32;
        let tz = cz - z0 as f32;

        let h00 = self.get_clamped(x0, z0);
        let h10 = self.get_clamped(x1, z0);
        let h01 = self.get_clamped(x0, z1);
        let h11 = self.get_clamped(x1, z1);
        let a = h00 + (h10 - h00) * tx;
        let b = h01 + (h11 - h01) * tx;
        a + (b - a) * tz
    }

    /// Bilinear interpolation at world-space XZ coordinate `world_xz`.
    #[inline]
    #[must_use]
    pub fn sample_bilinear(&self, world_xz: Vec2) -> f32 {
        let g = self.world_to_grid(world_xz);
        self.sample_bilinear_grid(g.x, g.y)
    }

    /// Bilinear interpolation at normalized UV coordinates `(u, v)` in `[0, 1]^2`.
    #[inline]
    #[must_use]
    pub fn sample_bilinear_uv(&self, u: f32, v: f32) -> f32 {
        let gx = u.clamp(0.0, 1.0) * (self.width - 1) as f32;
        let gz = v.clamp(0.0, 1.0) * (self.height - 1) as f32;
        self.sample_bilinear_grid(gx, gz)
    }

    /// Catmull-Rom 4x4 bicubic interpolation at fractional grid coordinates `(gx, gz)`.
    #[must_use]
    pub fn sample_bicubic_grid(&self, gx: f32, gz: f32) -> f32 {
        let max_x = (self.width - 1) as f32;
        let max_z = (self.height - 1) as f32;
        let cx = gx.clamp(0.0, max_x);
        let cz = gz.clamp(0.0, max_z);
        let ix = libm::floorf(cx) as i32;
        let iz = libm::floorf(cz) as i32;
        let tx = cx - ix as f32;
        let tz = cz - iz as f32;

        let mut rows = [0.0_f32; 4];
        for (row_idx, dz) in (-1_i32..=2).enumerate() {
            let pz = iz + dz;
            let p0 = self.get_clamped(ix - 1, pz);
            let p1 = self.get_clamped(ix, pz);
            let p2 = self.get_clamped(ix + 1, pz);
            let p3 = self.get_clamped(ix + 2, pz);
            rows[row_idx] = catmull_rom(p0, p1, p2, p3, tx);
        }
        catmull_rom(rows[0], rows[1], rows[2], rows[3], tz)
    }

    /// Catmull-Rom 4x4 bicubic interpolation at world-space XZ coordinate `world_xz`.
    #[inline]
    #[must_use]
    pub fn sample_bicubic(&self, world_xz: Vec2) -> f32 {
        let g = self.world_to_grid(world_xz);
        self.sample_bicubic_grid(g.x, g.y)
    }

    /// Central finite-difference spatial gradient `(dh/dx, dh/dz)` at grid cell `(x, z)`.
    #[must_use]
    pub fn gradient_at_cell(&self, x: u32, z: u32) -> Vec2 {
        let cx = x.min(self.width - 1);
        let cz = z.min(self.height - 1);
        let x_lo = cx.saturating_sub(1);
        let x_hi = (cx + 1).min(self.width - 1);
        let z_lo = cz.saturating_sub(1);
        let z_hi = (cz + 1).min(self.height - 1);

        let dx = (x_hi - x_lo) as f32 * self.cell_size;
        let dz = (z_hi - z_lo) as f32 * self.cell_size;

        let dh_dx = if dx > 0.0 {
            (self.get_clamped(x_hi as i32, cz as i32) - self.get_clamped(x_lo as i32, cz as i32))
                / dx
        } else {
            0.0
        };
        let dh_dz = if dz > 0.0 {
            (self.get_clamped(cx as i32, z_hi as i32) - self.get_clamped(cx as i32, z_lo as i32))
                / dz
        } else {
            0.0
        };
        Vec2::new(dh_dx, dh_dz)
    }

    /// Finite-difference spatial gradient `(dh/dx, dh/dz)` at arbitrary world XZ coordinate.
    #[must_use]
    pub fn gradient_at(&self, world_xz: Vec2) -> Vec2 {
        let g = self.world_to_grid(world_xz);
        let max_x = (self.width - 1) as f32;
        let max_z = (self.height - 1) as f32;

        let x_lo = (g.x - 1.0).max(0.0);
        let x_hi = (g.x + 1.0).min(max_x);
        let z_lo = (g.y - 1.0).max(0.0);
        let z_hi = (g.y + 1.0).min(max_z);

        let dx = (x_hi - x_lo) * self.cell_size;
        let dz = (z_hi - z_lo) * self.cell_size;

        let dh_dx = if dx > 1e-6 {
            (self.sample_bilinear_grid(x_hi, g.y) - self.sample_bilinear_grid(x_lo, g.y)) / dx
        } else {
            0.0
        };
        let dh_dz = if dz > 1e-6 {
            (self.sample_bilinear_grid(g.x, z_hi) - self.sample_bilinear_grid(g.x, z_lo)) / dz
        } else {
            0.0
        };
        Vec2::new(dh_dx, dh_dz)
    }

    /// Unit Y-up surface normal at grid cell `(x, z)`.
    #[inline]
    #[must_use]
    pub fn normal_at_cell(&self, x: u32, z: u32) -> Vec3 {
        let grad = self.gradient_at_cell(x, z);
        Vec3::new(-grad.x, 1.0, -grad.y).normalize()
    }

    /// Unit Y-up surface normal at world XZ coordinate `world_xz`.
    #[inline]
    #[must_use]
    pub fn normal_at(&self, world_xz: Vec2) -> Vec3 {
        let grad = self.gradient_at(world_xz);
        Vec3::new(-grad.x, 1.0, -grad.y).normalize()
    }

    /// Terrain slope angle in radians `[0, pi/2)` at grid cell `(x, z)`.
    #[inline]
    #[must_use]
    pub fn slope_radians_at_cell(&self, x: u32, z: u32) -> f32 {
        let grad = self.gradient_at_cell(x, z);
        libm::atan2f(libm::hypotf(grad.x, grad.y), 1.0)
    }

    /// Terrain slope angle in degrees `[0, 90)` at grid cell `(x, z)`.
    #[inline]
    #[must_use]
    pub fn slope_degrees_at_cell(&self, x: u32, z: u32) -> f32 {
        self.slope_radians_at_cell(x, z).to_degrees()
    }

    /// Terrain slope angle in radians `[0, pi/2)` at world XZ coordinate `world_xz`.
    #[inline]
    #[must_use]
    pub fn slope_at(&self, world_xz: Vec2) -> f32 {
        let grad = self.gradient_at(world_xz);
        libm::atan2f(libm::hypotf(grad.x, grad.y), 1.0)
    }

    /// Laplacian curvature (`d^2h/dx^2 + d^2h/dz^2`) at grid cell `(x, z)`.
    #[must_use]
    pub fn curvature_at_cell(&self, x: u32, z: u32) -> f32 {
        self.curvature_info_at_cell(x, z).laplacian
    }

    /// Full curvature decomposition (Laplacian, profile, plan) at grid cell `(x, z)`.
    #[must_use]
    pub fn curvature_info_at_cell(&self, x: u32, z: u32) -> CurvatureInfo {
        let ix = x.min(self.width - 1) as i32;
        let iz = z.min(self.height - 1) as i32;
        let inv_c2 = 1.0 / (self.cell_size * self.cell_size);

        let hc = self.get_clamped(ix, iz);
        let hl = self.get_clamped(ix - 1, iz);
        let hr = self.get_clamped(ix + 1, iz);
        let hd = self.get_clamped(ix, iz - 1);
        let hu = self.get_clamped(ix, iz + 1);

        let h_ld = self.get_clamped(ix - 1, iz - 1);
        let h_rd = self.get_clamped(ix + 1, iz - 1);
        let h_lu = self.get_clamped(ix - 1, iz + 1);
        let h_ru = self.get_clamped(ix + 1, iz + 1);

        let r = (hl - 2.0 * hc + hr) * inv_c2;
        let t = (hd - 2.0 * hc + hu) * inv_c2;
        let s = (h_ru - h_lu - h_rd + h_ld) * (0.25 * inv_c2);
        let laplacian = r + t;

        let grad = self.gradient_at_cell(x, z);
        let p = grad.x;
        let q = grad.y;
        let g2 = p * p + q * q;
        if g2 <= 1e-12 {
            return CurvatureInfo {
                laplacian,
                profile: 0.5 * laplacian,
                plan: 0.0,
            };
        }

        let one_plus_g2 = 1.0 + g2;
        let profile =
            (r * p * p + 2.0 * s * p * q + t * q * q) / (g2 * libm::powf(one_plus_g2, 1.5));
        let plan = (r * q * q - 2.0 * s * p * q + t * p * p) / libm::powf(g2, 1.5);

        CurvatureInfo {
            laplacian,
            profile,
            plan,
        }
    }

    /// Resample this heightfield to `new_width x new_height` preserving world extent.
    pub fn resample(&self, new_width: u32, new_height: u32) -> Result<Self> {
        let len = checked_grid_len(new_width, new_height)?;
        if new_width == self.width && new_height == self.height {
            return Ok(self.clone());
        }
        let ext = self.world_extent();
        let new_cell_size = if new_width > 1 {
            ext.x.max(self.cell_size) / (new_width - 1) as f32
        } else if new_height > 1 {
            ext.y.max(self.cell_size) / (new_height - 1) as f32
        } else {
            self.cell_size
        };

        let mut data = Vec::with_capacity(len);
        for z in 0..new_height {
            let v = if new_height > 1 {
                z as f32 / (new_height - 1) as f32
            } else {
                0.0
            };
            for x in 0..new_width {
                let u = if new_width > 1 {
                    x as f32 / (new_width - 1) as f32
                } else {
                    0.0
                };
                data.push(self.sample_bilinear_uv(u, v));
            }
        }
        Ok(Self {
            width: new_width,
            height: new_height,
            bounds_min: self.bounds_min,
            cell_size: new_cell_size,
            data,
        })
    }
}

/// Backing storage for a named terrain mask layer (`f32` linear or `u8` normalized `[0, 1]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MaskData {
    F32(Vec<f32>),
    U8(Vec<u8>),
}

/// Named scalar mask layer aligned to terrain chunk dimensions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaskField {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub data: MaskData,
}

impl MaskField {
    /// Allocate an `f32` mask layer filled with `fill`.
    pub fn new_f32(name: impl Into<String>, width: u32, height: u32, fill: f32) -> Result<Self> {
        let len = checked_grid_len(width, height)?;
        Ok(Self {
            name: name.into(),
            width,
            height,
            data: MaskData::F32(vec![fill; len]),
        })
    }

    /// Allocate a `u8` mask layer filled with `fill`.
    pub fn new_u8(name: impl Into<String>, width: u32, height: u32, fill: u8) -> Result<Self> {
        let len = checked_grid_len(width, height)?;
        Ok(Self {
            name: name.into(),
            width,
            height,
            data: MaskData::U8(vec![fill; len]),
        })
    }

    /// Construct an `f32` mask layer from an existing buffer.
    pub fn from_f32(
        name: impl Into<String>,
        width: u32,
        height: u32,
        values: Vec<f32>,
    ) -> Result<Self> {
        let len = checked_grid_len(width, height)?;
        if values.len() != len {
            return Err(TerrainError::LengthMismatch {
                context: "MaskField::from_f32",
                expected: len,
                got: values.len(),
            });
        }
        Ok(Self {
            name: name.into(),
            width,
            height,
            data: MaskData::F32(values),
        })
    }

    /// Construct a `u8` mask layer from an existing buffer.
    pub fn from_u8(
        name: impl Into<String>,
        width: u32,
        height: u32,
        values: Vec<u8>,
    ) -> Result<Self> {
        let len = checked_grid_len(width, height)?;
        if values.len() != len {
            return Err(TerrainError::LengthMismatch {
                context: "MaskField::from_u8",
                expected: len,
                got: values.len(),
            });
        }
        Ok(Self {
            name: name.into(),
            width,
            height,
            data: MaskData::U8(values),
        })
    }

    /// Read cell `(x, z)` as normalized `f32` (for `u8`, divides by `255.0`).
    #[inline]
    #[must_use]
    pub fn get_f32(&self, x: u32, z: u32) -> f32 {
        let cx = x.min(self.width - 1) as usize;
        let cz = z.min(self.height - 1) as usize;
        let idx = cz * self.width as usize + cx;
        match &self.data {
            MaskData::F32(v) => v[idx],
            MaskData::U8(v) => f32::from(v[idx]) / 255.0,
        }
    }

    /// Read cell `(x, z)` as `u8` (for `f32`, clamps to `[0, 1]` and scales by `255.0`).
    #[inline]
    #[must_use]
    pub fn get_u8(&self, x: u32, z: u32) -> u8 {
        let cx = x.min(self.width - 1) as usize;
        let cz = z.min(self.height - 1) as usize;
        let idx = cz * self.width as usize + cx;
        match &self.data {
            MaskData::F32(v) => (v[idx] * 255.0).round().clamp(0.0, 255.0) as u8,
            MaskData::U8(v) => v[idx],
        }
    }

    /// Write `f32` value into cell `(x, z)` (converting if backed by `u8`).
    #[inline]
    pub fn set_f32(&mut self, x: u32, z: u32, val: f32) -> bool {
        if x >= self.width || z >= self.height {
            return false;
        }
        let idx = z as usize * self.width as usize + x as usize;
        match &mut self.data {
            MaskData::F32(v) => v[idx] = val,
            MaskData::U8(v) => v[idx] = (val * 255.0).round().clamp(0.0, 255.0) as u8,
        }
        true
    }

    /// Write `u8` value into cell `(x, z)` (converting if backed by `f32`).
    #[inline]
    pub fn set_u8(&mut self, x: u32, z: u32, val: u8) -> bool {
        if x >= self.width || z >= self.height {
            return false;
        }
        let idx = z as usize * self.width as usize + x as usize;
        match &mut self.data {
            MaskData::F32(v) => v[idx] = f32::from(val) / 255.0,
            MaskData::U8(v) => v[idx] = val,
        }
        true
    }

    /// Bilinearly sample the mask at normalized UV coordinates `(u, v)` in `[0, 1]^2`.
    #[must_use]
    pub fn sample_bilinear_uv(&self, u: f32, v: f32) -> f32 {
        let gx = u.clamp(0.0, 1.0) * (self.width - 1) as f32;
        let gz = v.clamp(0.0, 1.0) * (self.height - 1) as f32;
        let x0 = libm::floorf(gx) as u32;
        let z0 = libm::floorf(gz) as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let z1 = (z0 + 1).min(self.height - 1);
        let tx = gx - x0 as f32;
        let tz = gz - z0 as f32;

        let a = self.get_f32(x0, z0);
        let b = self.get_f32(x1, z0);
        let c = self.get_f32(x0, z1);
        let d = self.get_f32(x1, z1);
        let r0 = a + (b - a) * tx;
        let r1 = c + (d - c) * tx;
        r0 + (r1 - r0) * tz
    }

    /// Resample this mask to `new_width x new_height`, preserving `f32`/`u8` storage variant.
    pub fn resample(&self, new_width: u32, new_height: u32) -> Result<Self> {
        let len = checked_grid_len(new_width, new_height)?;
        if new_width == self.width && new_height == self.height {
            return Ok(self.clone());
        }
        let mut f32_vals = Vec::with_capacity(len);
        for z in 0..new_height {
            let v = if new_height > 1 {
                z as f32 / (new_height - 1) as f32
            } else {
                0.0
            };
            for x in 0..new_width {
                let u = if new_width > 1 {
                    x as f32 / (new_width - 1) as f32
                } else {
                    0.0
                };
                f32_vals.push(self.sample_bilinear_uv(u, v));
            }
        }
        match &self.data {
            MaskData::F32(_) => Self::from_f32(self.name.clone(), new_width, new_height, f32_vals),
            MaskData::U8(_) => {
                let u8_vals = f32_vals
                    .into_iter()
                    .map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
                    .collect();
                Self::from_u8(self.name.clone(), new_width, new_height, u8_vals)
            }
        }
    }
}

/// One texel of the unified `RGBA16F`-compatible Roadside Field.
///
/// Layout matches `[f32; 4]`:
/// - `signed_dist`: Signed lateral distance `d` to nearest road centerline (meters; sign = side).
/// - `cut_fill_delta`: `H_orig - H_graded` (positive = cut face, negative = fill bank, `0` = undisturbed).
/// - `moisture`: Ditch/runoff moisture accumulation `[0, +inf)`.
/// - `zone_blend`: Packed roadside ecological zone & fray blend (`0.0` = road .. `1.0` = wilderness).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct RoadsideCell {
    pub signed_dist: f32,
    pub cut_fill_delta: f32,
    pub moisture: f32,
    pub zone_blend: f32,
}

impl Default for RoadsideCell {
    fn default() -> Self {
        Self {
            signed_dist: 1000.0,
            cut_fill_delta: 0.0,
            moisture: 0.0,
            zone_blend: 1.0,
        }
    }
}

impl RoadsideCell {
    /// Convert to packed `[f32; 4]`.
    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f32; 4] {
        [
            self.signed_dist,
            self.cut_fill_delta,
            self.moisture,
            self.zone_blend,
        ]
    }

    /// Construct from `[f32; 4]`.
    #[inline]
    #[must_use]
    pub const fn from_array(v: [f32; 4]) -> Self {
        Self {
            signed_dist: v[0],
            cut_fill_delta: v[1],
            moisture: v[2],
            zone_blend: v[3],
        }
    }
}

/// `RGBA16F`-compatible `[f32; 4]` roadside corridor grid driving shading, foliage, decals, and physics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoadsideField {
    pub width: u32,
    pub height: u32,
    pub cells: Vec<RoadsideCell>,
}

impl RoadsideField {
    /// Allocate a wilderness-default [`RoadsideField`] (`zone_blend = 1.0`).
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let len = checked_grid_len(width, height)?;
        Ok(Self {
            width,
            height,
            cells: vec![RoadsideCell::default(); len],
        })
    }

    /// Construct from raw `[f32; 4]` cells (`[signed_dist, cut_fill_delta, moisture, zone_blend]`).
    pub fn from_raw_f32x4(width: u32, height: u32, raw: &[[f32; 4]]) -> Result<Self> {
        let len = checked_grid_len(width, height)?;
        if raw.len() != len {
            return Err(TerrainError::LengthMismatch {
                context: "RoadsideField::from_raw_f32x4",
                expected: len,
                got: raw.len(),
            });
        }
        Ok(Self {
            width,
            height,
            cells: raw.iter().copied().map(RoadsideCell::from_array).collect(),
        })
    }

    /// Zero-copy view as `[[f32; 4]]`.
    #[inline]
    #[must_use]
    pub fn as_raw_f32x4(&self) -> &[[f32; 4]] {
        bytemuck::cast_slice(&self.cells)
    }

    /// Pack into little-endian `wgpu::TextureFormat::Rgba16Float` bytes (8 bytes per cell).
    #[must_use]
    pub fn to_rgba16f_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.cells.len() * 8);
        pack_rgba32f_to_rgba16f_bytes_into(self.as_raw_f32x4(), &mut out);
        out
    }

    /// Unpack from little-endian `wgpu::TextureFormat::Rgba16Float` bytes.
    pub fn from_rgba16f_bytes(width: u32, height: u32, bytes: &[u8]) -> Result<Self> {
        let len = checked_grid_len(width, height)?;
        let expected_bytes = len * 8;
        if bytes.len() != expected_bytes {
            return Err(TerrainError::LengthMismatch {
                context: "RoadsideField::from_rgba16f_bytes",
                expected: expected_bytes,
                got: bytes.len(),
            });
        }
        let mut cells = Vec::with_capacity(len);
        for chunk in bytes.chunks_exact(8) {
            let r = f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            let g = f16_bits_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
            let b = f16_bits_to_f32(u16::from_le_bytes([chunk[4], chunk[5]]));
            let a = f16_bits_to_f32(u16::from_le_bytes([chunk[6], chunk[7]]));
            cells.push(RoadsideCell::from_array([r, g, b, a]));
        }
        Ok(Self {
            width,
            height,
            cells,
        })
    }

    /// Bilinearly sample `[signed_dist, cut_fill_delta, moisture, zone_blend]` at UV `(u, v)`.
    #[must_use]
    pub fn sample_bilinear_uv(&self, u: f32, v: f32) -> RoadsideCell {
        let gx = u.clamp(0.0, 1.0) * (self.width - 1) as f32;
        let gz = v.clamp(0.0, 1.0) * (self.height - 1) as f32;
        let x0 = libm::floorf(gx) as usize;
        let z0 = libm::floorf(gz) as usize;
        let x1 = (x0 + 1).min((self.width - 1) as usize);
        let z1 = (z0 + 1).min((self.height - 1) as usize);
        let tx = gx - x0 as f32;
        let tz = gz - z0 as f32;
        let w = self.width as usize;

        let c00 = self.cells[z0 * w + x0].to_array();
        let c10 = self.cells[z0 * w + x1].to_array();
        let c01 = self.cells[z1 * w + x0].to_array();
        let c11 = self.cells[z1 * w + x1].to_array();

        let out = std::array::from_fn(|i| {
            let a = c00[i] + (c10[i] - c00[i]) * tx;
            let b = c01[i] + (c11[i] - c01[i]) * tx;
            a + (b - a) * tz
        });
        RoadsideCell::from_array(out)
    }

    /// Resample roadside field to `new_width x new_height`.
    pub fn resample(&self, new_width: u32, new_height: u32) -> Result<Self> {
        let len = checked_grid_len(new_width, new_height)?;
        if new_width == self.width && new_height == self.height {
            return Ok(self.clone());
        }
        let mut cells = Vec::with_capacity(len);
        for z in 0..new_height {
            let v = if new_height > 1 {
                z as f32 / (new_height - 1) as f32
            } else {
                0.0
            };
            for x in 0..new_width {
                let u = if new_width > 1 {
                    x as f32 / (new_width - 1) as f32
                } else {
                    0.0
                };
                cells.push(self.sample_bilinear_uv(u, v));
            }
        }
        Ok(Self {
            width: new_width,
            height: new_height,
            cells,
        })
    }
}

/// Deterministic foliage/rock/prop scatter instance emitted by terrain synthesis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ScatterPoint {
    pub position: Vec3,
    pub normal: Vec3,
    pub scale: f32,
    pub yaw_rad: f32,
    pub kind_id: u32,
    pub density_weight: f32,
}

pub(crate) fn checked_grid_len(width: u32, height: u32) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(TerrainError::InvalidDimensions { width, height });
    }
    (width as usize)
        .checked_mul(height as usize)
        .ok_or(TerrainError::InvalidDimensions { width, height })
}

fn validate_bounds_and_cell(bounds_min: Vec2, cell_size: f32) -> Result<()> {
    if !bounds_min.x.is_finite() || !bounds_min.y.is_finite() {
        return Err(TerrainError::InvalidParameter(
            "bounds_min must be finite".into(),
        ));
    }
    if !cell_size.is_finite() || cell_size <= 0.0 {
        return Err(TerrainError::InvalidParameter(format!(
            "cell_size must be finite and > 0, got {cell_size}"
        )));
    }
    Ok(())
}

#[inline]
fn catmull_rom(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heightfield_u16_roundtrip_accuracy() {
        let w = 64_u32;
        let h = 64_u32;
        let mut hf = HeightField::new(w, h, Vec2::new(-100.0, -50.0), 2.5).unwrap();
        let min_h = -125.0_f32;
        let max_h = 875.0_f32;
        let span = max_h - min_h;
        for z in 0..h {
            for x in 0..w {
                let t = (z * w + x) as f32 / ((w * h - 1) as f32);
                hf.set(x, z, min_h + span * t);
            }
        }
        let q = hf.to_u16();
        assert!((q.min_height - min_h).abs() < 1e-5);
        assert!((q.max_height - max_h).abs() < 1e-5);
        let decoded = HeightField::from_u16(&q).unwrap();
        let max_allowed_err = span / (2.0 * 65_535.0) + 1e-4;
        for (a, b) in hf.data.iter().zip(decoded.data.iter()) {
            assert!(
                (a - b).abs() <= max_allowed_err,
                "quantization error {} exceeded {}",
                (a - b).abs(),
                max_allowed_err
            );
        }

        // Flat heightfield edge case
        let flat = HeightField::from_data(4, 4, Vec2::ZERO, 1.0, vec![42.5; 16]).unwrap();
        let flat_q = flat.to_u16();
        let flat_rt = HeightField::from_u16(&flat_q).unwrap();
        assert!(flat_rt.data.iter().all(|&v| (v - 42.5).abs() < 1e-5));
    }

    #[test]
    fn heightfield_bilinear_and_bicubic_interpolation() {
        // Linear ramp h(x, z) = 3.0 * x - 1.5 * z + 10.0
        let w = 9_u32;
        let h = 9_u32;
        let cell_size = 2.0_f32;
        let origin = Vec2::new(10.0, 20.0);
        let mut hf = HeightField::new(w, h, origin, cell_size).unwrap();
        for gz in 0..h {
            for gx in 0..w {
                let p = hf.cell_world_pos(gx, gz);
                let val = 3.0 * (p.x - origin.x) - 1.5 * (p.y - origin.y) + 10.0;
                hf.set(gx, gz, val);
            }
        }

        for sz in [20.0_f32, 21.3, 25.7, 32.0, 36.0] {
            for sx in [10.0_f32, 11.2, 17.8, 24.4, 26.0] {
                let p = Vec2::new(sx, sz);
                let expected = 3.0 * (p.x - origin.x) - 1.5 * (p.y - origin.y) + 10.0;
                let bi = hf.sample_bilinear(p);
                let cu = hf.sample_bicubic(p);
                assert!((bi - expected).abs() < 1e-4, "bilinear mismatch at {p:?}");
                if (12.0..=24.0).contains(&sx) && (22.0..=34.0).contains(&sz) {
                    assert!((cu - expected).abs() < 1e-3, "bicubic mismatch at {p:?}");
                }
            }
        }
    }

    #[test]
    fn heightfield_normal_slope_and_curvature() {
        // Plane h(x, z) = 1.0 * x + 0.0 * z -> normal = (-1, 1, 0).normalize(), slope = 45 deg
        let mut plane = HeightField::new(8, 8, Vec2::ZERO, 2.0).unwrap();
        for z in 0..8 {
            for x in 0..8 {
                let p = plane.cell_world_pos(x, z);
                plane.set(x, z, p.x);
            }
        }
        let n_interior = plane.normal_at_cell(4, 4);
        let expected_n = Vec3::new(-1.0, 1.0, 0.0).normalize();
        assert!((n_interior - expected_n).length() < 1e-5);
        // Boundary cell also matches exact plane normal!
        let n_border = plane.normal_at_cell(0, 0);
        assert!((n_border - expected_n).length() < 1e-5);
        let slope_deg = plane.slope_degrees_at_cell(4, 4);
        assert!((slope_deg - 45.0).abs() < 1e-4);
        assert!(plane.curvature_at_cell(4, 4).abs() < 1e-5);

        // Quadratic bowl h(x, z) = x^2 + z^2 -> d2h/dx2 = 2, d2h/dz2 = 2 -> laplacian = 4
        let mut bowl = HeightField::new(9, 9, Vec2::new(-4.0, -4.0), 1.0).unwrap();
        for z in 0..9 {
            for x in 0..9 {
                let p = bowl.cell_world_pos(x, z);
                bowl.set(x, z, p.x * p.x + p.y * p.y);
            }
        }
        let lap = bowl.curvature_at_cell(4, 4);
        assert!(
            (lap - 4.0).abs() < 1e-4,
            "expected laplacian 4.0, got {lap}"
        );
        assert!(bowl.normal_at_cell(4, 4).y > 0.9999);
    }

    #[test]
    fn roadside_field_rgba16f_roundtrip() {
        let mut rf = RoadsideField::new(4, 4).unwrap();
        rf.cells[5] = RoadsideCell {
            signed_dist: -3.25,
            cut_fill_delta: 1.5,
            moisture: 0.75,
            zone_blend: 0.5,
        };
        let bytes = rf.to_rgba16f_bytes();
        assert_eq!(bytes.len(), 16 * 8);
        let rt = RoadsideField::from_rgba16f_bytes(4, 4, &bytes).unwrap();
        assert!((rt.cells[5].signed_dist - (-3.25)).abs() < 1e-3);
        assert!((rt.cells[5].cut_fill_delta - 1.5).abs() < 1e-3);
        assert!((rt.cells[5].moisture - 0.75).abs() < 1e-3);
        assert!((rt.cells[5].zone_blend - 0.5).abs() < 1e-3);
    }

    #[test]
    fn mask_field_f32_u8_conversion_and_resampling() {
        let mut mask = MaskField::new_u8("erosion", 4, 4, 0).unwrap();
        assert!(mask.set_f32(2, 1, 1.0));
        assert_eq!(mask.get_u8(2, 1), 255);
        assert!((mask.get_f32(2, 1) - 1.0).abs() < 1e-5);
        let up = mask.resample(8, 8).unwrap();
        assert_eq!(up.width, 8);
        assert!(matches!(up.data, MaskData::U8(_)));
    }

    #[test]
    fn heightfield_error_paths_and_resampling_preserves_corners() {
        assert!(matches!(
            HeightField::new(0, 16, Vec2::ZERO, 1.0),
            Err(TerrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            HeightField::cell_size_for_world_extent(256, -10.0),
            Err(TerrainError::InvalidParameter(_))
        ));

        let cell_256 = HeightField::cell_size_for_world_extent(256, 512.0).unwrap();
        let mut hf = HeightField::new(256, 256, Vec2::new(-256.0, -256.0), cell_256).unwrap();
        for z in 0..256 {
            for x in 0..256 {
                let p = hf.cell_world_pos(x, z);
                hf.set(x, z, 0.25 * p.x - 0.5 * p.y + 100.0);
            }
        }
        let up = hf.resample(512, 512).unwrap();
        assert!((up.bounds_min - hf.bounds_min).length() < 1e-5);
        assert!((up.bounds_max() - hf.bounds_max()).length() < 1e-3);
        assert!((up.get(0, 0).unwrap() - hf.get(0, 0).unwrap()).abs() < 1e-4);
        assert!((up.get(511, 511).unwrap() - hf.get(255, 255).unwrap()).abs() < 1e-3);
    }
}
