// SPDX-License-Identifier: MPL-2.0

//! Roadside field texture encoding retained from Foreplay.

/// Convert IEEE 754 binary16 (`f16` bit pattern) to `f32`.
#[inline]
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Convert `f32` to IEEE 754 binary16 (`f16` bit pattern).
#[inline]
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        let nan_mant = if mant != 0 { 0x0200 } else { 0 };
        return sign | 0x7C00 | nan_mant;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let m = (mant | 0x0080_0000) >> ((-unbiased - 14) + 13);
        return sign | (m as u16);
    }

    let h_exp = ((unbiased + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    sign | h_exp | h_mant
}

/// Pack linear `RGBA32F` pixels into little-endian `Rgba16Float` bytes into a reusable `Vec<u8>`.
pub fn pack_rgba32f_to_rgba16f_bytes_into(src: &[[f32; 4]], dst: &mut Vec<u8>) {
    dst.clear();
    let needed = src.len() * 8;
    if dst.capacity() < needed {
        dst.reserve(needed - dst.capacity());
    }
    for px in src {
        for &ch in px {
            dst.extend_from_slice(&f32_to_f16_bits(ch).to_le_bytes());
        }
    }
}
