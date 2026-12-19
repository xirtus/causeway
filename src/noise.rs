// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Seed-deterministic SIMD-friendly CPU and WGSL procedural noise primitives.
//!
//! All pseudo-random hashing uses exact 32-bit integer mixing (`hash2_u32`) rather
//! than transcendental `sin` hashes so CPU (`std::thread::scope` + 4-lane batch loops)
//! and `wgpu` WGSL compute shaders produce deterministic cross-platform results.

use bevy_math::Vec2;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::Result;
use crate::field::{HeightField, checked_grid_len};

/// Fundamental 2D noise basis kernel.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NoiseBasis {
    Value = 0,
    #[default]
    Gradient = 1,
    Simplex = 2,
    Voronoi = 3,
}

/// Multi-octave fractal / warp evaluation mode.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NoiseMode {
    #[default]
    Fbm = 0,
    Ridged = 1,
    DomainWarp = 2,
}

/// Configuration for deterministic 2D procedural terrain noise.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoiseConfig {
    pub seed: u64,
    pub basis: NoiseBasis,
    pub mode: NoiseMode,
    pub frequency: f32,
    pub octaves: u32,
    pub lacunarity: f32,
    pub gain: f32,
    pub amplitude: f32,
    pub warp_strength: f32,
    pub warp_frequency: f32,
    pub offset: Vec2,
}

impl Default for NoiseConfig {
    fn default() -> Self {
        Self {
            seed: 1337,
            basis: NoiseBasis::Gradient,
            mode: NoiseMode::Fbm,
            frequency: 0.004,
            octaves: 5,
            lacunarity: 2.0,
            gain: 0.5,
            amplitude: 120.0,
            warp_strength: 65.0,
            warp_frequency: 0.003,
            offset: Vec2::ZERO,
        }
    }
}

impl NoiseConfig {
    /// Convert to 16-byte-aligned GPU uniform payload for WGSL compute shaders.
    #[must_use]
    pub fn to_gpu_uniforms(
        &self,
        width: u32,
        height: u32,
        bounds_min: Vec2,
        cell_size: f32,
    ) -> GpuNoiseUniforms {
        GpuNoiseUniforms {
            dims: [width, height, fold_seed_u64(self.seed), self.basis as u32],
            fractal: [self.octaves.clamp(1, 16), self.mode as u32, 0, 0],
            world_bounds: [bounds_min.x, bounds_min.y, self.offset.x, self.offset.y],
            params0: [cell_size, self.frequency, self.lacunarity, self.gain],
            params1: [self.amplitude, self.warp_strength, self.warp_frequency, 0.0],
        }
    }
}

/// Std140/WGSL-safe uniform block shared by [`FBM_WGSL`], [`RIDGED_WGSL`], and [`DOMAIN_WARP_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuNoiseUniforms {
    /// `[width, height, folded_seed_u32, basis_u32]`
    pub dims: [u32; 4],
    /// `[octaves, mode_u32, 0, 0]`
    pub fractal: [u32; 4],
    /// `[bounds_min.x, bounds_min.y, offset.x, offset.y]`
    pub world_bounds: [f32; 4],
    /// `[cell_size, frequency, lacunarity, gain]`
    pub params0: [f32; 4],
    /// `[amplitude, warp_strength, warp_frequency, 0.0]`
    pub params1: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GpuNoiseUniforms>() == 80);

/// Fold a 64-bit seed deterministically into a 32-bit GPU/CPU lattice seed.
#[inline]
#[must_use]
pub const fn fold_seed_u64(seed: u64) -> u32 {
    (seed as u32) ^ (((seed >> 32) as u32).wrapping_mul(0x9E37_79B9))
}

/// Deterministic integer 2D lattice hash matching WGSL `hash2_u32`.
#[inline]
#[must_use]
pub const fn hash2_u32(ix: i32, iy: i32, seed: u32) -> u32 {
    let mut h =
        seed ^ (ix as u32).wrapping_mul(374_761_393) ^ (iy as u32).wrapping_mul(668_265_263);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

/// Deterministic hash mapped to `[0.0, 1.0)` matching WGSL `hash2_unit`.
#[inline]
#[must_use]
pub fn hash2_unit(ix: i32, iy: i32, seed: u32) -> f32 {
    ((hash2_u32(ix, iy, seed) >> 8) as f32) * (1.0 / 16_777_216.0)
}

#[inline]
fn quintic(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn grad2(h: u32) -> [f32; 2] {
    match h & 7 {
        0 => [1.0, 0.0],
        1 => [-1.0, 0.0],
        2 => [0.0, 1.0],
        3 => [0.0, -1.0],
        4 => [
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
        ],
        5 => [
            -std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
        ],
        6 => [
            std::f32::consts::FRAC_1_SQRT_2,
            -std::f32::consts::FRAC_1_SQRT_2,
        ],
        _ => [
            -std::f32::consts::FRAC_1_SQRT_2,
            -std::f32::consts::FRAC_1_SQRT_2,
        ],
    }
}

/// Deterministic 2D value noise in `[-1.0, 1.0]`.
#[inline]
#[must_use]
pub fn value_2d(x: f32, y: f32, seed: u32) -> f32 {
    let fx = libm::floorf(x);
    let fy = libm::floorf(y);
    let ix = fx as i32;
    let iy = fy as i32;
    let ux = quintic(x - fx);
    let uy = quintic(y - fy);

    let v00 = hash2_unit(ix, iy, seed);
    let v10 = hash2_unit(ix + 1, iy, seed);
    let v01 = hash2_unit(ix, iy + 1, seed);
    let v11 = hash2_unit(ix + 1, iy + 1, seed);

    let a = v00 + (v10 - v00) * ux;
    let b = v01 + (v11 - v01) * ux;
    (a + (b - a) * uy) * 2.0 - 1.0
}

/// Deterministic 2D Perlin-style gradient noise in `[-1.0, 1.0]`.
#[inline]
#[must_use]
pub fn gradient_2d(x: f32, y: f32, seed: u32) -> f32 {
    let fx = libm::floorf(x);
    let fy = libm::floorf(y);
    let ix = fx as i32;
    let iy = fy as i32;
    let tx = x - fx;
    let ty = y - fy;
    let ux = quintic(tx);
    let uy = quintic(ty);

    let g00 = grad2(hash2_u32(ix, iy, seed));
    let g10 = grad2(hash2_u32(ix + 1, iy, seed));
    let g01 = grad2(hash2_u32(ix, iy + 1, seed));
    let g11 = grad2(hash2_u32(ix + 1, iy + 1, seed));

    let n00 = g00[0] * tx + g00[1] * ty;
    let n10 = g10[0] * (tx - 1.0) + g10[1] * ty;
    let n01 = g01[0] * tx + g01[1] * (ty - 1.0);
    let n11 = g11[0] * (tx - 1.0) + g11[1] * (ty - 1.0);

    let a = n00 + (n10 - n00) * ux;
    let b = n01 + (n11 - n01) * ux;
    ((a + (b - a) * uy) * std::f32::consts::SQRT_2).clamp(-1.0, 1.0)
}

/// Deterministic 2D Simplex noise in `[-1.0, 1.0]`.
#[inline]
#[must_use]
pub fn simplex_2d(x: f32, y: f32, seed: u32) -> f32 {
    const F2: f32 = 0.366_025_42;
    const G2: f32 = 0.211_324_87;

    let s = (x + y) * F2;
    let i = libm::floorf(x + s) as i32;
    let j = libm::floorf(y + s) as i32;
    let t = (i + j) as f32 * G2;
    let x0 = x - (i as f32 - t);
    let y0 = y - (j as f32 - t);

    let (i1, j1) = if x0 > y0 {
        (1_i32, 0_i32)
    } else {
        (0_i32, 1_i32)
    };
    let x1 = x0 - i1 as f32 + G2;
    let y1 = y0 - j1 as f32 + G2;
    let x2 = x0 - 1.0 + 2.0 * G2;
    let y2 = y0 - 1.0 + 2.0 * G2;

    let mut sum = 0.0_f32;
    for &(cx, cy, gi, gj) in &[
        (x0, y0, i, j),
        (x1, y1, i + i1, j + j1),
        (x2, y2, i + 1, j + 1),
    ] {
        let mut t_att = 0.5 - cx * cx - cy * cy;
        if t_att > 0.0 {
            t_att *= t_att;
            let g = grad2(hash2_u32(gi, gj, seed));
            sum += t_att * t_att * (g[0] * cx + g[1] * cy);
        }
    }
    (sum * 70.0).clamp(-1.0, 1.0)
}

/// Deterministic 2D Voronoi / Worley cellular distances `(f1, f2, cell_hash)`.
#[inline]
#[must_use]
pub fn voronoi_2d(x: f32, y: f32, seed: u32) -> (f32, f32, u32) {
    let fx = libm::floorf(x);
    let fy = libm::floorf(y);
    let ix = fx as i32;
    let iy = fy as i32;
    let lx = x - fx;
    let ly = y - fy;

    let mut d1_sq = 1e9_f32;
    let mut d2_sq = 1e9_f32;
    let mut best_hash = 0_u32;

    for dy in -1_i32..=1 {
        for dx in -1_i32..=1 {
            let cx = ix + dx;
            let cy = iy + dy;
            let h = hash2_u32(cx, cy, seed);
            let jx = ((h & 0xFFFF) as f32) * (1.0 / 65_536.0);
            let jy = (((h >> 16) & 0xFFFF) as f32) * (1.0 / 65_536.0);
            let px = dx as f32 + jx - lx;
            let py = dy as f32 + jy - ly;
            let d_sq = px * px + py * py;
            if d_sq < d1_sq {
                d2_sq = d1_sq;
                d1_sq = d_sq;
                best_hash = h;
            } else if d_sq < d2_sq {
                d2_sq = d_sq;
            }
        }
    }
    (libm::sqrtf(d1_sq), libm::sqrtf(d2_sq), best_hash)
}

/// Scalar Voronoi F1 normalized into `[-1.0, 1.0]`.
#[inline]
#[must_use]
pub fn voronoi_f1_2d(x: f32, y: f32, seed: u32) -> f32 {
    let (f1, _, _) = voronoi_2d(x, y, seed);
    (f1 * std::f32::consts::SQRT_2 - 1.0).clamp(-1.0, 1.0)
}

/// Evaluate one octave of the requested [`NoiseBasis`] in `[-1.0, 1.0]`.
#[inline]
#[must_use]
pub fn sample_basis_2d(basis: NoiseBasis, x: f32, y: f32, seed: u32) -> f32 {
    match basis {
        NoiseBasis::Value => value_2d(x, y, seed),
        NoiseBasis::Gradient => gradient_2d(x, y, seed),
        NoiseBasis::Simplex => simplex_2d(x, y, seed),
        NoiseBasis::Voronoi => voronoi_f1_2d(x, y, seed),
    }
}

/// Multi-octave fractional Brownian motion evaluated at world `pos`, scaled by `cfg.amplitude`.
#[must_use]
pub fn fbm_2d(pos: Vec2, cfg: &NoiseConfig) -> f32 {
    let seed = fold_seed_u64(cfg.seed);
    let octaves = cfg.octaves.clamp(1, 16);
    let mut freq = cfg.frequency;
    let mut amp = 1.0_f32;
    let mut sum = 0.0_f32;
    let mut norm = 0.0_f32;
    let p = pos + cfg.offset;

    for oct in 0..octaves {
        let oct_seed = seed.wrapping_add(oct.wrapping_mul(1_013_904_223));
        sum += amp * sample_basis_2d(cfg.basis, p.x * freq, p.y * freq, oct_seed);
        norm += amp;
        freq *= cfg.lacunarity;
        amp *= cfg.gain;
    }
    let normalized = if norm > 1e-6 { sum / norm } else { 0.0 };
    normalized * cfg.amplitude
}

/// Musgrave-style ridged multifractal evaluated at world `pos`, scaled by `cfg.amplitude`.
#[must_use]
pub fn ridged_2d(pos: Vec2, cfg: &NoiseConfig) -> f32 {
    let seed = fold_seed_u64(cfg.seed);
    let octaves = cfg.octaves.clamp(1, 16);
    let mut freq = cfg.frequency;
    let mut amp = 1.0_f32;
    let mut weight = 1.0_f32;
    let mut sum = 0.0_f32;
    let mut norm = 0.0_f32;
    let p = pos + cfg.offset;

    for oct in 0..octaves {
        let oct_seed = seed.wrapping_add(oct.wrapping_mul(1_013_904_223));
        let n = sample_basis_2d(cfg.basis, p.x * freq, p.y * freq, oct_seed);
        let mut signal = 1.0 - n.abs();
        signal *= signal;
        signal *= weight;
        weight = (signal * 2.0).clamp(0.0, 1.0);
        sum += signal * amp;
        norm += amp;
        freq *= cfg.lacunarity;
        amp *= cfg.gain;
    }
    let normalized = if norm > 1e-6 { sum / norm } else { 0.0 };
    normalized * cfg.amplitude
}

/// Domain-warped fBm evaluated at world `pos`, scaled by `cfg.amplitude`.
#[must_use]
pub fn domain_warp_2d(pos: Vec2, cfg: &NoiseConfig) -> f32 {
    let warp_cfg = NoiseConfig {
        seed: cfg.seed ^ 0x517C_C1B7_2722_0A95,
        basis: cfg.basis,
        mode: NoiseMode::Fbm,
        frequency: cfg.warp_frequency,
        octaves: cfg.octaves.clamp(1, 4),
        lacunarity: cfg.lacunarity,
        gain: cfg.gain,
        amplitude: 1.0,
        warp_strength: 0.0,
        warp_frequency: cfg.warp_frequency,
        offset: cfg.offset,
    };
    let wx = fbm_2d(pos + Vec2::new(5.2, 1.3), &warp_cfg);
    let wy = fbm_2d(pos + Vec2::new(-3.7, 9.1), &warp_cfg);
    fbm_2d(pos + Vec2::new(wx, wy) * cfg.warp_strength, cfg)
}

/// Evaluate any configured [`NoiseMode`] (`Fbm`, `Ridged`, or `DomainWarp`) at `pos`.
#[inline]
#[must_use]
pub fn sample_noise_2d(pos: Vec2, cfg: &NoiseConfig) -> f32 {
    match cfg.mode {
        NoiseMode::Fbm => fbm_2d(pos, cfg),
        NoiseMode::Ridged => ridged_2d(pos, cfg),
        NoiseMode::DomainWarp => domain_warp_2d(pos, cfg),
    }
}

/// Auto-vectorizable 4-lane horizontal batch evaluation for tight row synthesis loops.
#[inline]
#[must_use]
pub fn sample_noise_row_batch4(xs: [f32; 4], z: f32, cfg: &NoiseConfig) -> [f32; 4] {
    [
        sample_noise_2d(Vec2::new(xs[0], z), cfg),
        sample_noise_2d(Vec2::new(xs[1], z), cfg),
        sample_noise_2d(Vec2::new(xs[2], z), cfg),
        sample_noise_2d(Vec2::new(xs[3], z), cfg),
    ]
}

/// Generate a deterministic [`HeightField`] across `width x height` using `std::thread::scope`.
///
/// Setting `thread_count == 1` executes sequentially; `thread_count == 0` picks hardware parallelism.
/// Every cell is computed independently so parallel and sequential outputs are bit-for-bit identical.
pub fn generate_noise_heightfield(
    width: u32,
    height: u32,
    bounds_min: Vec2,
    cell_size: f32,
    cfg: &NoiseConfig,
    thread_count: usize,
) -> Result<HeightField> {
    let len = checked_grid_len(width, height)?;
    let mut field = HeightField::new(width, height, bounds_min, cell_size)?;
    let w = width as usize;
    let h = height as usize;

    let workers = if thread_count == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        thread_count
    }
    .min(h.max(1));

    let fill_rows = |row_start: usize, slice: &mut [f32]| {
        for (local_z, row) in slice.chunks_exact_mut(w).enumerate() {
            let gz = (row_start + local_z) as f32;
            let wz = bounds_min.y + gz * cell_size;
            let mut x = 0_usize;
            while x + 4 <= w {
                let xs = [
                    bounds_min.x + x as f32 * cell_size,
                    bounds_min.x + (x + 1) as f32 * cell_size,
                    bounds_min.x + (x + 2) as f32 * cell_size,
                    bounds_min.x + (x + 3) as f32 * cell_size,
                ];
                let out = sample_noise_row_batch4(xs, wz, cfg);
                row[x..x + 4].copy_from_slice(&out);
                x += 4;
            }
            while x < w {
                let wx = bounds_min.x + x as f32 * cell_size;
                row[x] = sample_noise_2d(Vec2::new(wx, wz), cfg);
                x += 1;
            }
        }
    };

    if workers <= 1 || len < 256 {
        fill_rows(0, &mut field.data);
    } else {
        let rows_per_worker = h.div_ceil(workers);
        std::thread::scope(|scope| {
            let mut remaining = field.data.as_mut_slice();
            let mut row_cursor = 0_usize;
            while !remaining.is_empty() {
                let take_rows = rows_per_worker.min(h - row_cursor);
                let (chunk, rest) = remaining.split_at_mut(take_rows * w);
                let start = row_cursor;
                scope.spawn(move || fill_rows(start, chunk));
                remaining = rest;
                row_cursor += take_rows;
            }
        });
    }

    Ok(field)
}

macro_rules! define_noise_wgsl {
    ($name:ident, $doc:expr, $entry:literal) => {
        #[doc = $doc]
        pub const $name: &str = concat!(
            r#"// MPL-2.0 Foreplay Terrain Deterministic Noise WGSL
struct NoiseUniforms {
    dims: vec4<u32>,
    fractal: vec4<u32>,
    world_bounds: vec4<f32>,
    params0: vec4<f32>,
    params1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_noise: NoiseUniforms;
@group(0) @binding(1) var<storage, read_write> out_heights: array<f32>;

fn hash2_u32(ix: i32, iy: i32, seed: u32) -> u32 {
    var h: u32 = seed ^ (bitcast<u32>(ix) * 374761393u) ^ (bitcast<u32>(iy) * 668265263u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    return h ^ (h >> 16u);
}

fn hash2_unit(ix: i32, iy: i32, seed: u32) -> f32 {
    return f32(hash2_u32(ix, iy, seed) >> 8u) * (1.0 / 16777216.0);
}

fn quintic(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn grad2(h: u32) -> vec2<f32> {
    switch (h & 7u) {
        case 0u: { return vec2<f32>(1.0, 0.0); }
        case 1u: { return vec2<f32>(-1.0, 0.0); }
        case 2u: { return vec2<f32>(0.0, 1.0); }
        case 3u: { return vec2<f32>(0.0, -1.0); }
        case 4u: { return vec2<f32>(0.70710677, 0.70710677); }
        case 5u: { return vec2<f32>(-0.70710677, 0.70710677); }
        case 6u: { return vec2<f32>(0.70710677, -0.70710677); }
        default: { return vec2<f32>(-0.70710677, -0.70710677); }
    }
}

fn value_2d(x: f32, y: f32, seed: u32) -> f32 {
    let fx = floor(x);
    let fy = floor(y);
    let ix = i32(fx);
    let iy = i32(fy);
    let ux = quintic(x - fx);
    let uy = quintic(y - fy);

    let v00 = hash2_unit(ix, iy, seed);
    let v10 = hash2_unit(ix + 1, iy, seed);
    let v01 = hash2_unit(ix, iy + 1, seed);
    let v11 = hash2_unit(ix + 1, iy + 1, seed);

    let a = v00 + (v10 - v00) * ux;
    let b = v01 + (v11 - v01) * ux;
    return (a + (b - a) * uy) * 2.0 - 1.0;
}

fn gradient_2d(x: f32, y: f32, seed: u32) -> f32 {
    let fx = floor(x);
    let fy = floor(y);
    let ix = i32(fx);
    let iy = i32(fy);
    let tx = x - fx;
    let ty = y - fy;
    let ux = quintic(tx);
    let uy = quintic(ty);

    let g00 = grad2(hash2_u32(ix, iy, seed));
    let g10 = grad2(hash2_u32(ix + 1, iy, seed));
    let g01 = grad2(hash2_u32(ix, iy + 1, seed));
    let g11 = grad2(hash2_u32(ix + 1, iy + 1, seed));

    let n00 = g00.x * tx + g00.y * ty;
    let n10 = g10.x * (tx - 1.0) + g10.y * ty;
    let n01 = g01.x * tx + g01.y * (ty - 1.0);
    let n11 = g11.x * (tx - 1.0) + g11.y * (ty - 1.0);

    let a = n00 + (n10 - n00) * ux;
    let b = n01 + (n11 - n01) * ux;
    return clamp((a + (b - a) * uy) * 1.4142135, -1.0, 1.0);
}

fn simplex_corner(cx: f32, cy: f32, gi: i32, gj: i32, seed: u32) -> f32 {
    var t_att = 0.5 - cx * cx - cy * cy;
    if (t_att <= 0.0) {
        return 0.0;
    }
    t_att = t_att * t_att;
    let g = grad2(hash2_u32(gi, gj, seed));
    return t_att * t_att * (g.x * cx + g.y * cy);
}

fn simplex_2d(x: f32, y: f32, seed: u32) -> f32 {
    let F2 = 0.36602542;
    let G2 = 0.21132487;
    let s = (x + y) * F2;
    let i = i32(floor(x + s));
    let j = i32(floor(y + s));
    let t = f32(i + j) * G2;
    let x0 = x - (f32(i) - t);
    let y0 = y - (f32(j) - t);
    let i1 = select(0, 1, x0 > y0);
    let j1 = select(1, 0, x0 > y0);
    let x1 = x0 - f32(i1) + G2;
    let y1 = y0 - f32(j1) + G2;
    let x2 = x0 - 1.0 + 2.0 * G2;
    let y2 = y0 - 1.0 + 2.0 * G2;
    let sum = simplex_corner(x0, y0, i, j, seed)
        + simplex_corner(x1, y1, i + i1, j + j1, seed)
        + simplex_corner(x2, y2, i + 1, j + 1, seed);
    return clamp(sum * 70.0, -1.0, 1.0);
}

fn voronoi_f1_2d(x: f32, y: f32, seed: u32) -> f32 {
    let fx = floor(x);
    let fy = floor(y);
    let ix = i32(fx);
    let iy = i32(fy);
    let lx = x - fx;
    let ly = y - fy;
    var d1_sq: f32 = 1000000000.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let h = hash2_u32(ix + dx, iy + dy, seed);
            let jx = f32(h & 65535u) * (1.0 / 65536.0);
            let jy = f32((h >> 16u) & 65535u) * (1.0 / 65536.0);
            let px = f32(dx) + jx - lx;
            let py = f32(dy) + jy - ly;
            let d_sq = px * px + py * py;
            if (d_sq < d1_sq) {
                d1_sq = d_sq;
            }
        }
    }
    return clamp(sqrt(d1_sq) * 1.4142135 - 1.0, -1.0, 1.0);
}

fn sample_basis_2d(basis: u32, x: f32, y: f32, seed: u32) -> f32 {
    switch (basis) {
        case 0u: { return value_2d(x, y, seed); }
        case 1u: { return gradient_2d(x, y, seed); }
        case 2u: { return simplex_2d(x, y, seed); }
        default: { return voronoi_f1_2d(x, y, seed); }
    }
}

fn eval_fbm(pos: vec2<f32>, seed: u32, basis: u32, octaves: u32, freq_in: f32, lacunarity: f32, gain: f32) -> f32 {
    var freq = freq_in;
    var amp = 1.0;
    var sum = 0.0;
    var norm = 0.0;
    for (var oct: u32 = 0u; oct < octaves; oct = oct + 1u) {
        let oct_seed = seed + oct * 1013904223u;
        sum = sum + amp * sample_basis_2d(basis, pos.x * freq, pos.y * freq, oct_seed);
        norm = norm + amp;
        freq = freq * lacunarity;
        amp = amp * gain;
    }
    if (norm > 1e-6) {
        return sum / norm;
    }
    return 0.0;
}

fn eval_ridged(pos: vec2<f32>, seed: u32, basis: u32, octaves: u32, freq_in: f32, lacunarity: f32, gain: f32) -> f32 {
    var freq = freq_in;
    var amp = 1.0;
    var weight = 1.0;
    var sum = 0.0;
    var norm = 0.0;
    for (var oct: u32 = 0u; oct < octaves; oct = oct + 1u) {
        let oct_seed = seed + oct * 1013904223u;
        let n = sample_basis_2d(basis, pos.x * freq, pos.y * freq, oct_seed);
        var sig = 1.0 - abs(n);
        sig = sig * sig * weight;
        weight = clamp(sig * 2.0, 0.0, 1.0);
        sum = sum + sig * amp;
        norm = norm + amp;
        freq = freq * lacunarity;
        amp = amp * gain;
    }
    if (norm > 1e-6) {
        return sum / norm;
    }
    return 0.0;
}
"#,
            $entry
        );
    };
}

define_noise_wgsl!(
    NOISE_COMMON_WGSL,
    "Shared deterministic WGSL noise library (value, gradient, simplex, Voronoi, fBm, ridged).",
    ""
);

define_noise_wgsl!(
    FBM_WGSL,
    "Standalone WGSL compute shader (`cs_fbm`) evaluating multi-octave fBm into `out_heights`.",
    r#"
@compute @workgroup_size(8, 8, 1)
fn cs_fbm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_noise.dims.x;
    let h = u_noise.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let cell_size = u_noise.params0.x;
    let pos = u_noise.world_bounds.xy + vec2<f32>(f32(gid.x), f32(gid.y)) * cell_size + u_noise.world_bounds.zw;
    let val = eval_fbm(
        pos,
        u_noise.dims.z,
        u_noise.dims.w,
        clamp(u_noise.fractal.x, 1u, 16u),
        u_noise.params0.y,
        u_noise.params0.z,
        u_noise.params0.w
    ) * u_noise.params1.x;
    out_heights[gid.y * w + gid.x] = val;
}
"#
);

define_noise_wgsl!(
    RIDGED_WGSL,
    "Standalone WGSL compute shader (`cs_ridged`) evaluating ridged multifractal into `out_heights`.",
    r#"
@compute @workgroup_size(8, 8, 1)
fn cs_ridged(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_noise.dims.x;
    let h = u_noise.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let cell_size = u_noise.params0.x;
    let pos = u_noise.world_bounds.xy + vec2<f32>(f32(gid.x), f32(gid.y)) * cell_size + u_noise.world_bounds.zw;
    let val = eval_ridged(
        pos,
        u_noise.dims.z,
        u_noise.dims.w,
        clamp(u_noise.fractal.x, 1u, 16u),
        u_noise.params0.y,
        u_noise.params0.z,
        u_noise.params0.w
    ) * u_noise.params1.x;
    out_heights[gid.y * w + gid.x] = val;
}
"#
);

define_noise_wgsl!(
    DOMAIN_WARP_WGSL,
    "Standalone WGSL compute shader (`cs_domain_warp`) evaluating domain-warped fBm into `out_heights`.",
    r#"
@compute @workgroup_size(8, 8, 1)
fn cs_domain_warp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u_noise.dims.x;
    let h = u_noise.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let cell_size = u_noise.params0.x;
    let pos = u_noise.world_bounds.xy + vec2<f32>(f32(gid.x), f32(gid.y)) * cell_size + u_noise.world_bounds.zw;
    let warp_seed = u_noise.dims.z ^ 1277851306u;
    let warp_octs = clamp(u_noise.fractal.x, 1u, 4u);
    let warp_freq = u_noise.params1.z;
    let wx = eval_fbm(pos + vec2<f32>(5.2, 1.3), warp_seed, u_noise.dims.w, warp_octs, warp_freq, u_noise.params0.z, u_noise.params0.w);
    let wy = eval_fbm(pos + vec2<f32>(-3.7, 9.1), warp_seed, u_noise.dims.w, warp_octs, warp_freq, u_noise.params0.z, u_noise.params0.w);
    let warped = pos + vec2<f32>(wx, wy) * u_noise.params1.y;
    let val = eval_fbm(
        warped,
        u_noise.dims.z,
        u_noise.dims.w,
        clamp(u_noise.fractal.x, 1u, 16u),
        u_noise.params0.y,
        u_noise.params0.z,
        u_noise.params0.w
    ) * u_noise.params1.x;
    out_heights[gid.y * w + gid.x] = val;
}
"#
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_determinism_and_basis_bounds() {
        for basis in [
            NoiseBasis::Value,
            NoiseBasis::Gradient,
            NoiseBasis::Simplex,
            NoiseBasis::Voronoi,
        ] {
            for mode in [NoiseMode::Fbm, NoiseMode::Ridged, NoiseMode::DomainWarp] {
                let cfg = NoiseConfig {
                    seed: 9_876_543_210_123,
                    basis,
                    mode,
                    amplitude: 1.0,
                    ..Default::default()
                };
                let p = Vec2::new(43.25, -19.75);
                let a = sample_noise_2d(p, &cfg);
                let b = sample_noise_2d(p, &cfg);
                assert_eq!(a.to_bits(), b.to_bits());
                assert!(a.is_finite() && (-1.5..=1.5).contains(&a));

                let mut cfg_alt = cfg;
                cfg_alt.seed ^= 1_u64 << 48; // flip high bit only
                let c = sample_noise_2d(p, &cfg_alt);
                assert_ne!(a.to_bits(), c.to_bits());
            }
        }
    }

    #[test]
    fn parallel_thread_scope_parity_with_single_thread() {
        for mode in [NoiseMode::Fbm, NoiseMode::Ridged, NoiseMode::DomainWarp] {
            let cfg = NoiseConfig {
                seed: 42,
                basis: NoiseBasis::Simplex,
                mode,
                frequency: 0.015,
                octaves: 4,
                amplitude: 80.0,
                ..Default::default()
            };
            let single =
                generate_noise_heightfield(67, 65, Vec2::new(-50.0, 12.0), 1.5, &cfg, 1).unwrap();
            let multi =
                generate_noise_heightfield(67, 65, Vec2::new(-50.0, 12.0), 1.5, &cfg, 4).unwrap();
            assert_eq!(single.data.len(), multi.data.len());
            for (i, (s, m)) in single.data.iter().zip(multi.data.iter()).enumerate() {
                assert_eq!(
                    s.to_bits(),
                    m.to_bits(),
                    "bit mismatch at index {i} for mode {mode:?}: {s} vs {m}"
                );
            }
        }
    }
}
