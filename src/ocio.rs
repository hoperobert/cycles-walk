//! 1:1 Blender 5.3.1 OpenColorIO LUT loader & color-management pipeline.
//!
//! Directly parses Blender's shipped LUTs:
//! - `assets/luts/AgX_Base_sRGB.cube`   (57x57x57 3D LUT in FilmLight E-Gamut Log2 [-12.47393, 12.5260688117])
//! - `assets/luts/pbrNeutral.cube`      (57x57x57 3D LUT in Linear Rec.709 Log2 [-9.0, 10.0])
//! - `assets/luts/AgX_False_Color.spi1d`(4096x3 1D LUT for exposure heatmap)

use std::fs;
use std::path::Path;

pub struct Lut3D {
    pub size: u32,
    /// Packed RGBA32F texels (size * size * size * 4 floats) in [r + g*N + b*N*N] layout (matches .cube spec)
    pub data: Vec<f32>,
}

pub struct Lut1D {
    pub length: u32,
    /// Packed RGBA32F texels (length * 4 floats)
    pub data: Vec<f32>,
}

pub fn load_cube_lut<P: AsRef<Path>>(path: P) -> Result<Lut3D, String> {
    let text = fs::read_to_string(path.as_ref())
        .map_err(|e| format!("Failed reading {}: {e}", path.as_ref().display()))?;

    let mut size: u32 = 0;
    let mut data: Vec<f32> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("LUT_3D_SIZE") {
            size = rest
                .trim()
                .parse::<u32>()
                .map_err(|e| format!("Bad LUT_3D_SIZE: {e}"))?;
            data.reserve((size * size * size * 4) as usize);
            continue;
        }
        if trimmed.starts_with("TITLE")
            || trimmed.starts_with("DOMAIN_MIN")
            || trimmed.starts_with("DOMAIN_MAX")
        {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        if let (Some(rs), Some(gs), Some(bs)) = (parts.next(), parts.next(), parts.next()) {
            if let (Ok(r), Ok(g), Ok(b)) = (rs.parse::<f32>(), gs.parse::<f32>(), bs.parse::<f32>())
            {
                data.push(r);
                data.push(g);
                data.push(b);
                data.push(1.0);
            }
        }
    }

    let expected = (size * size * size * 4) as usize;
    if size == 0 || data.len() != expected {
        return Err(format!(
            "Invalid .cube LUT {}: size={size}, got {} floats, expected {expected}",
            path.as_ref().display(),
            data.len()
        ));
    }

    Ok(Lut3D { size, data })
}

pub fn load_spi1d_lut<P: AsRef<Path>>(path: P) -> Result<Lut1D, String> {
    let text = fs::read_to_string(path.as_ref())
        .map_err(|e| format!("Failed reading {}: {e}", path.as_ref().display()))?;

    let mut length: u32 = 0;
    let mut in_body = false;
    let mut data: Vec<f32> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Length") {
            length = rest
                .trim()
                .parse::<u32>()
                .map_err(|e| format!("Bad spi1d Length: {e}"))?;
            data.reserve((length * 4) as usize);
            continue;
        }
        if trimmed == "{" {
            in_body = true;
            continue;
        }
        if trimmed == "}" {
            break;
        }
        if in_body {
            let mut parts = trimmed.split_whitespace();
            if let (Some(rs), Some(gs), Some(bs)) = (parts.next(), parts.next(), parts.next()) {
                if let (Ok(r), Ok(g), Ok(b)) =
                    (rs.parse::<f32>(), gs.parse::<f32>(), bs.parse::<f32>())
                {
                    data.push(r);
                    data.push(g);
                    data.push(b);
                    data.push(1.0);
                }
            }
        }
    }

    let expected = (length * 4) as usize;
    if length == 0 || data.len() != expected {
        return Err(format!(
            "Invalid .spi1d LUT {}: length={length}, got {} floats, expected {expected}",
            path.as_ref().display(),
            data.len()
        ));
    }

    Ok(Lut1D { length, data })
}

/// Convert f32 RGBA LUT to half-float (IEEE 754 binary16) bytes for Rgba16Float 3D/2D GPU textures
/// with hardware trilinear/bilinear filtering on Vulkan/DX12!
pub fn f32_slice_to_f16_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        let h = f32_to_f16(v);
        out.extend_from_slice(&h.to_le_bytes());
    }
    out
}

#[inline]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    sign | ((new_exp as u16) << 10) | ((mant + 0x1000) >> 13) as u16
}
