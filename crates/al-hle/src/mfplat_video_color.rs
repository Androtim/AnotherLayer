//! Pure-Rust video pixel format conversions (zero external crates).
//!
//! Covers:
//! - 10-bit `P010` (top-aligned `sample << 6`) and 16-bit `P016`
//!   (BT.2020 / BT.709 / BT.601, limited and full range -> `RGBA8` / `BGRA8` / `BGRX8` / `RGBA16F`)
//! - Packed 4:2:2 `YUY2` and `UYVY` (BT.601 / BT.709 / BT.2020, odd-width clamping,
//!   stride-padded and negative bottom-up stride planes)
//! - Planar 4:2:0 `I420` / `IYUV` and `YV12` (U/V plane swap) + semi-planar `NV12`
//! - Packed 4:4:4 `AYUV` (`[V, U, Y, A]` with exact alpha preservation)
//! - IEEE 754 binary16 (`RGBA16F`) encoder/decoder for HDR pipelines
//!
//! Written strictly from public Microsoft Media Foundation video format definitions
//! (`mfapi.h`, `mfobjects.h`) and ITU-R BT.601 / BT.709 / BT.2020 specifications.

use crate::d3d12_com::Guid;
use crate::mfplat_com::{
    MF_E_BUFFERTOOSMALL, MF_E_INVALIDMEDIATYPE, MF_E_TOPO_CODEC_NOT_FOUND, MF_VIDEO_FORMAT_ABGR32,
    MF_VIDEO_FORMAT_AYUV, MF_VIDEO_FORMAT_I420, MF_VIDEO_FORMAT_IYUV, MF_VIDEO_FORMAT_NV12,
    MF_VIDEO_FORMAT_P010, MF_VIDEO_FORMAT_P016, MF_VIDEO_FORMAT_RGB32, MF_VIDEO_FORMAT_RGBA16F,
    MF_VIDEO_FORMAT_UYVY, MF_VIDEO_FORMAT_YUY2, MF_VIDEO_FORMAT_YV12,
};
use crate::mfplat_h264::{
    MF_NOMINAL_RANGE_NORMAL, MF_NOMINAL_RANGE_WIDE, MF_VIDEO_FORMAT_ARGB32,
    MF_VIDEO_TRANSFER_MATRIX_BT2020_10, MF_VIDEO_TRANSFER_MATRIX_BT2020_12,
    MF_VIDEO_TRANSFER_MATRIX_BT601, MF_VIDEO_TRANSFER_MATRIX_BT709,
    MF_VIDEO_TRANSFER_MATRIX_SMPTE240M,
};

/// Color matrix used for `Y'CbCr -> R'G'B'` conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum YuvMatrix {
    Bt601,
    #[default]
    Bt709,
    Bt2020,
}

impl YuvMatrix {
    /// Resolves a Media Foundation `MFVideoTransferMatrix` value, falling back to
    /// `Bt2020` when `default_bt2020` is set, `Bt709` for HD (`height >= 720` or
    /// `width >= 1280`), or `Bt601` for SD.
    #[must_use]
    pub const fn from_mf_transfer_matrix(
        val: u32,
        width: u32,
        height: u32,
        default_bt2020: bool,
    ) -> Self {
        match val {
            MF_VIDEO_TRANSFER_MATRIX_BT601 | MF_VIDEO_TRANSFER_MATRIX_SMPTE240M => Self::Bt601,
            MF_VIDEO_TRANSFER_MATRIX_BT709 => Self::Bt709,
            MF_VIDEO_TRANSFER_MATRIX_BT2020_10 | MF_VIDEO_TRANSFER_MATRIX_BT2020_12 => Self::Bt2020,
            _ if default_bt2020 => Self::Bt2020,
            _ if height >= 720 || width >= 1280 => Self::Bt709,
            _ => Self::Bt601,
        }
    }

    /// Converts back to a Media Foundation `MFVideoTransferMatrix` constant.
    #[must_use]
    pub const fn to_mf_transfer_matrix(self) -> u32 {
        match self {
            Self::Bt601 => MF_VIDEO_TRANSFER_MATRIX_BT601,
            Self::Bt709 => MF_VIDEO_TRANSFER_MATRIX_BT709,
            Self::Bt2020 => MF_VIDEO_TRANSFER_MATRIX_BT2020_10,
        }
    }
}

/// Signal nominal range for `Y'CbCr` samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NominalRange {
    /// Studio / video range (`16..=235` / `16..=240` for 8-bit,
    /// `64..=940` / `64..=960` for 10-bit, `4096..=60160` / `4096..=61440` for 16-bit).
    #[default]
    Limited,
    /// Full range (`0..=255`, `0..=1023`, `0..=65535`).
    Full,
}

impl NominalRange {
    /// Parses a Media Foundation `MFNominalRange` attribute value.
    #[must_use]
    pub const fn from_mf_nominal_range(val: u32) -> Self {
        match val {
            MF_NOMINAL_RANGE_NORMAL => Self::Full,
            _ => Self::Limited,
        }
    }

    /// Returns the corresponding Media Foundation `MFNominalRange` constant.
    #[must_use]
    pub const fn to_mf_nominal_range(self) -> u32 {
        match self {
            Self::Full => MF_NOMINAL_RANGE_NORMAL,
            Self::Limited => MF_NOMINAL_RANGE_WIDE,
        }
    }
}

/// Chroma upsampling filter for subsampled `4:2:0` and `4:2:2` formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChromaUpsample {
    /// Bilinear (4:2:0) / linear horizontal (4:2:2) interpolation with edge clamping.
    #[default]
    Bilinear,
    /// Nearest-neighbor sample replication.
    Nearest,
}

/// Options controlling `Y'CbCr -> RGB` conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorConvertOptions {
    pub matrix: YuvMatrix,
    pub range: NominalRange,
    pub upsample: ChromaUpsample,
    /// When `true` and targeting `Rgba16F`, applies the sRGB/BT.709-approx EOTF
    /// so output values represent scene-linear light in `[0.0, 1.0]`.
    pub output_linear: bool,
}

impl Default for ColorConvertOptions {
    fn default() -> Self {
        Self {
            matrix: YuvMatrix::Bt709,
            range: NominalRange::Limited,
            upsample: ChromaUpsample::Bilinear,
            output_linear: false,
        }
    }
}

/// Uncompressed video pixel formats handled by the pure-Rust video processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoPixelFormat {
    /// Semi-planar 4:2:0 8-bit (`Y`, interleaved `UV`).
    Nv12,
    /// Semi-planar 4:2:0 10-bit top-aligned in `u16` LE (`sample << 6`, low 6 bits zero).
    P010,
    /// Semi-planar 4:2:0 16-bit full precision in `u16` LE.
    P016,
    /// Packed 4:2:2 `[Y0, U, Y1, V]`.
    Yuy2,
    /// Packed 4:2:2 `[U, Y0, V, Y1]`.
    Uyvy,
    /// Planar 4:2:0 `Y, U, V`.
    I420,
    /// Planar 4:2:0 `Y, U, V` (standard alias for `I420` layout).
    Iyuv,
    /// Planar 4:2:0 `Y, V, U` (swapped U/V plane order relative to `I420`).
    Yv12,
    /// Packed 4:4:4 `[V, U, Y, A]` (Windows `AYUV` byte order with alpha preservation).
    Ayuv,
    /// Packed 32-bit `BGRX` (`MFVideoFormat_RGB32`, LE `[B, G, R, 0xFF]`).
    Rgb32,
    /// Packed 32-bit `BGRA` (`MFVideoFormat_ARGB32`, LE `[B, G, R, A]`).
    Argb32,
    /// Packed 32-bit `RGBA` (`MFVideoFormat_ABGR32` / `D3DFMT_A8B8G8R8`, LE `[R, G, B, A]`).
    Abgr32,
    /// Packed 64-bit IEEE 754 `RGBA16F` (`MFVideoFormat_A16B16G16R16F`, LE `[f16 R, G, B, A]`).
    Rgba16F,
}

impl VideoPixelFormat {
    /// Returns the Media Foundation subtype GUID for this pixel format.
    #[must_use]
    pub const fn subtype_guid(self) -> Guid {
        match self {
            Self::Nv12 => MF_VIDEO_FORMAT_NV12,
            Self::P010 => MF_VIDEO_FORMAT_P010,
            Self::P016 => MF_VIDEO_FORMAT_P016,
            Self::Yuy2 => MF_VIDEO_FORMAT_YUY2,
            Self::Uyvy => MF_VIDEO_FORMAT_UYVY,
            Self::I420 => MF_VIDEO_FORMAT_I420,
            Self::Iyuv => MF_VIDEO_FORMAT_IYUV,
            Self::Yv12 => MF_VIDEO_FORMAT_YV12,
            Self::Ayuv => MF_VIDEO_FORMAT_AYUV,
            Self::Rgb32 => MF_VIDEO_FORMAT_RGB32,
            Self::Argb32 => MF_VIDEO_FORMAT_ARGB32,
            Self::Abgr32 => MF_VIDEO_FORMAT_ABGR32,
            Self::Rgba16F => MF_VIDEO_FORMAT_RGBA16F,
        }
    }

    /// Parses a Media Foundation subtype GUID into a [`VideoPixelFormat`].
    #[must_use]
    pub fn from_subtype(subtype: Guid) -> Option<Self> {
        if subtype == MF_VIDEO_FORMAT_NV12 {
            Some(Self::Nv12)
        } else if subtype == MF_VIDEO_FORMAT_P010 {
            Some(Self::P010)
        } else if subtype == MF_VIDEO_FORMAT_P016 {
            Some(Self::P016)
        } else if subtype == MF_VIDEO_FORMAT_YUY2 {
            Some(Self::Yuy2)
        } else if subtype == MF_VIDEO_FORMAT_UYVY {
            Some(Self::Uyvy)
        } else if subtype == MF_VIDEO_FORMAT_I420 {
            Some(Self::I420)
        } else if subtype == MF_VIDEO_FORMAT_IYUV {
            Some(Self::Iyuv)
        } else if subtype == MF_VIDEO_FORMAT_YV12 {
            Some(Self::Yv12)
        } else if subtype == MF_VIDEO_FORMAT_AYUV {
            Some(Self::Ayuv)
        } else if subtype == MF_VIDEO_FORMAT_RGB32 {
            Some(Self::Rgb32)
        } else if subtype == MF_VIDEO_FORMAT_ARGB32 {
            Some(Self::Argb32)
        } else if subtype == MF_VIDEO_FORMAT_ABGR32 {
            Some(Self::Abgr32)
        } else if subtype == MF_VIDEO_FORMAT_RGBA16F {
            Some(Self::Rgba16F)
        } else {
            None
        }
    }

    /// Returns `true` if this format is a supported `Y'CbCr` input format.
    #[must_use]
    pub const fn is_yuv_input(self) -> bool {
        matches!(
            self,
            Self::Nv12
                | Self::P010
                | Self::P016
                | Self::Yuy2
                | Self::Uyvy
                | Self::I420
                | Self::Iyuv
                | Self::Yv12
                | Self::Ayuv
        )
    }

    /// Returns `true` if this format is a supported RGB output format.
    #[must_use]
    pub const fn is_rgb_output(self) -> bool {
        matches!(
            self,
            Self::Rgb32 | Self::Argb32 | Self::Abgr32 | Self::Rgba16F
        )
    }

    /// Returns `true` for 10/16-bit formats where BT.2020 is the common default matrix.
    #[must_use]
    pub const fn is_high_bit_depth(self) -> bool {
        matches!(self, Self::P010 | Self::P016)
    }

    /// Minimum bytes per primary row (plane 0) required for `width` pixels.
    #[must_use]
    pub fn min_row_bytes(self, width: u32) -> Option<usize> {
        let w = usize::try_from(width).ok()?;
        match self {
            Self::Nv12 | Self::I420 | Self::Iyuv | Self::Yv12 => Some(w),
            Self::P010 | Self::P016 => w.checked_mul(2),
            Self::Yuy2 | Self::Uyvy => w.div_ceil(2).checked_mul(4),
            Self::Ayuv | Self::Rgb32 | Self::Argb32 | Self::Abgr32 => w.checked_mul(4),
            Self::Rgba16F => w.checked_mul(8),
        }
    }

    /// Tightly packed default positive row stride in bytes for `width` pixels.
    #[must_use]
    pub fn default_stride(self, width: u32) -> u32 {
        self.min_row_bytes(width)
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(0)
    }

    /// Minimum buffer byte size for `width x height` given a signed primary row stride.
    /// A stride of `0` selects the tightly packed default positive stride.
    #[must_use]
    pub fn frame_byte_size_with_stride(
        self,
        width: u32,
        height: u32,
        row_stride: i32,
    ) -> Option<usize> {
        let w = usize::try_from(width).ok()?;
        let h = usize::try_from(height).ok()?;
        if w == 0 || h == 0 {
            return None;
        }
        let min_row = self.min_row_bytes(width)?;
        let abs_stride = if row_stride == 0 {
            min_row
        } else {
            row_stride.unsigned_abs() as usize
        };
        if abs_stride < min_row {
            return None;
        }
        match self {
            Self::Nv12 | Self::P010 | Self::P016 => {
                let ch = h.div_ceil(2);
                let uv_min = match self {
                    Self::Nv12 => w.div_ceil(2).checked_mul(2)?,
                    Self::P010 | Self::P016 => w.div_ceil(2).checked_mul(4)?,
                    _ => unreachable!(),
                };
                let uv_stride = abs_stride.max(uv_min);
                abs_stride
                    .checked_mul(h)?
                    .checked_add(uv_stride.checked_mul(ch)?)
            }
            Self::I420 | Self::Iyuv | Self::Yv12 => {
                let ch = h.div_ceil(2);
                let cw = w.div_ceil(2);
                let uv_stride = abs_stride.div_ceil(2).max(cw);
                let y_bytes = abs_stride.checked_mul(h)?;
                let uv_bytes = uv_stride.checked_mul(ch)?.checked_mul(2)?;
                y_bytes.checked_add(uv_bytes)
            }
            Self::Yuy2
            | Self::Uyvy
            | Self::Ayuv
            | Self::Rgb32
            | Self::Argb32
            | Self::Abgr32
            | Self::Rgba16F => abs_stride.checked_mul(h),
        }
    }
}

/// Errors produced by pure-Rust video color conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoColorError {
    InvalidDimensions,
    StrideTooSmall,
    BufferTooSmall,
    UnsupportedFormat,
}

impl VideoColorError {
    /// Maps this error to the corresponding Media Foundation HRESULT.
    #[must_use]
    pub const fn to_hresult(self) -> i32 {
        match self {
            Self::InvalidDimensions | Self::StrideTooSmall => MF_E_INVALIDMEDIATYPE,
            Self::BufferTooSmall => MF_E_BUFFERTOOSMALL,
            Self::UnsupportedFormat => MF_E_TOPO_CODEC_NOT_FOUND,
        }
    }
}

/// Converts an IEEE 754 `f32` value to binary16 (`f16`) bits with round-to-nearest-even.
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN.
        if mant != 0 {
            return sign | 0x7E00; // quiet NaN
        }
        return sign | 0x7C00; // infinity
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // overflow to infinity
    }
    if unbiased < -24 {
        return sign; // underflow to signed zero
    }
    if unbiased < -14 {
        // Subnormal binary16.
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased + 13) as u32;
        let half = full_mant >> shift;
        let rem_mask = (1u32 << shift) - 1;
        let rem = full_mant & rem_mask;
        let halfway = 1u32 << (shift - 1);
        let round_up = rem > halfway || (rem == halfway && (half & 1) != 0);
        return sign | (half + u32::from(round_up)) as u16;
    }

    // Normalized binary16 with round-to-nearest-even.
    let half_exp = ((unbiased + 15) as u32) << 10;
    let half_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0);
    let rounded = half_exp + half_mant + u32::from(round_up);
    if rounded >= 0x7C00 {
        sign | 0x7C00
    } else {
        sign | (rounded as u16)
    }
}

/// Converts IEEE 754 binary16 (`f16`) bits back to `f32`.
#[cfg(test)]
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Normalize subnormal.
            let mut m = u32::from(mant);
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 31 {
        let f_mant = if mant == 0 {
            0
        } else {
            (u32::from(mant) << 13) | 0x0040_0000
        };
        sign | 0x7F80_0000 | f_mant
    } else {
        let f_exp = (u32::from(exp) + 112) << 23;
        sign | f_exp | (u32::from(mant) << 13)
    };
    f32::from_bits(f32_bits)
}

/// Converts normalized `Y'CbCr` (`y in [0, 1]`, `cb, cr in [-0.5, 0.5]`) to
/// clamped normalized `R'G'B'` (`[0, 1]`) for the specified matrix.
#[must_use]
#[inline]
pub fn ycbcr_norm_to_rgb_norm(y: f64, cb: f64, cr: f64, matrix: YuvMatrix) -> (f64, f64, f64) {
    let (r, g, b) = match matrix {
        YuvMatrix::Bt601 => (
            y + 1.402 * cr,
            y - 0.344_136_286_201_022_14 * cb - 0.714_136_286_201_022_1 * cr,
            y + 1.772 * cb,
        ),
        YuvMatrix::Bt709 => (
            y + 1.5748 * cr,
            y - 0.187_324_272_930_648_8 * cb - 0.468_124_272_930_648_8 * cr,
            y + 1.8556 * cb,
        ),
        YuvMatrix::Bt2020 => (
            y + 1.4746 * cr,
            y - 0.164_553_126_843_657_83 * cb - 0.571_353_126_843_657_8 * cr,
            y + 1.8814 * cb,
        ),
    };
    let clamp_unit = |v: f64| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    (clamp_unit(r), clamp_unit(g), clamp_unit(b))
}

#[inline]
fn srgb_to_linear_f64(c: f64) -> f64 {
    if c.is_nan() {
        return 0.0;
    }
    let x = c.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn normalize_u8(y: f64, cb: f64, cr: f64, range: NominalRange) -> (f64, f64, f64) {
    match range {
        NominalRange::Limited => (
            ((y - 16.0) / 219.0).clamp(0.0, 1.0),
            ((cb - 128.0) / 224.0).clamp(-0.5, 0.5),
            ((cr - 128.0) / 224.0).clamp(-0.5, 0.5),
        ),
        NominalRange::Full => (
            (y / 255.0).clamp(0.0, 1.0),
            ((cb - 128.0) / 255.0).clamp(-0.5, 0.5),
            ((cr - 128.0) / 255.0).clamp(-0.5, 0.5),
        ),
    }
}

#[inline]
fn normalize_u10(y: f64, cb: f64, cr: f64, range: NominalRange) -> (f64, f64, f64) {
    match range {
        NominalRange::Limited => (
            ((y - 64.0) / 876.0).clamp(0.0, 1.0),
            ((cb - 512.0) / 896.0).clamp(-0.5, 0.5),
            ((cr - 512.0) / 896.0).clamp(-0.5, 0.5),
        ),
        NominalRange::Full => (
            (y / 1023.0).clamp(0.0, 1.0),
            ((cb - 512.0) / 1023.0).clamp(-0.5, 0.5),
            ((cr - 512.0) / 1023.0).clamp(-0.5, 0.5),
        ),
    }
}

#[inline]
fn normalize_u16(y: f64, cb: f64, cr: f64, range: NominalRange) -> (f64, f64, f64) {
    match range {
        NominalRange::Limited => (
            ((y - 4096.0) / 56_064.0).clamp(0.0, 1.0),
            ((cb - 32_768.0) / 57_344.0).clamp(-0.5, 0.5),
            ((cr - 32_768.0) / 57_344.0).clamp(-0.5, 0.5),
        ),
        NominalRange::Full => (
            (y / 65_535.0).clamp(0.0, 1.0),
            ((cb - 32_768.0) / 65_535.0).clamp(-0.5, 0.5),
            ((cr - 32_768.0) / 65_535.0).clamp(-0.5, 0.5),
        ),
    }
}

#[inline]
fn write_rgb_pixel(
    out: &mut [u8],
    pixel_idx: usize,
    dst_fmt: VideoPixelFormat,
    rgba: [f64; 4],
    output_linear: bool,
) {
    let [r, g, b, a] = rgba;
    let a_clamped = a.clamp(0.0, 1.0);
    match dst_fmt {
        VideoPixelFormat::Rgb32 => {
            let off = pixel_idx * 4;
            out[off] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
            out[off + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
            out[off + 2] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
            out[off + 3] = 0xFF;
        }
        VideoPixelFormat::Argb32 => {
            let off = pixel_idx * 4;
            out[off] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
            out[off + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
            out[off + 2] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
            out[off + 3] = (a_clamped * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        VideoPixelFormat::Abgr32 => {
            let off = pixel_idx * 4;
            out[off] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
            out[off + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
            out[off + 2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
            out[off + 3] = (a_clamped * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        VideoPixelFormat::Rgba16F => {
            let (ro, go, bo) = if output_linear {
                (
                    srgb_to_linear_f64(r),
                    srgb_to_linear_f64(g),
                    srgb_to_linear_f64(b),
                )
            } else {
                (r, g, b)
            };
            let off = pixel_idx * 8;
            out[off..off + 2].copy_from_slice(&f32_to_f16_bits(ro as f32).to_le_bytes());
            out[off + 2..off + 4].copy_from_slice(&f32_to_f16_bits(go as f32).to_le_bytes());
            out[off + 4..off + 6].copy_from_slice(&f32_to_f16_bits(bo as f32).to_le_bytes());
            out[off + 6..off + 8].copy_from_slice(&f32_to_f16_bits(a_clamped as f32).to_le_bytes());
        }
        _ => {}
    }
}

#[inline]
fn resolve_row_offset(
    base: usize,
    row: usize,
    height: usize,
    abs_stride: usize,
    bottom_up: bool,
) -> usize {
    let mem_row = if bottom_up { height - 1 - row } else { row };
    base + mem_row * abs_stride
}

#[inline]
fn resolve_stride(signed_stride: i32, min_row: usize) -> Result<(usize, bool), VideoColorError> {
    if signed_stride == 0 {
        return Ok((min_row, false));
    }
    let abs_stride = signed_stride.unsigned_abs() as usize;
    if abs_stride < min_row {
        return Err(VideoColorError::StrideTooSmall);
    }
    Ok((abs_stride, signed_stride < 0))
}

#[inline]
fn sample_bilinear_chroma<F>(
    x: usize,
    y: usize,
    cw: usize,
    ch: usize,
    upsample: ChromaUpsample,
    read_sample: F,
) -> (f64, f64)
where
    F: Fn(usize, usize) -> (f64, f64),
{
    if upsample == ChromaUpsample::Nearest || (cw == 1 && ch == 1) {
        let cx = (x / 2).min(cw - 1);
        let cy = (y / 2).min(ch - 1);
        return read_sample(cx, cy);
    }
    let u_pos = ((x as f64) - 0.5)
        .mul_add(0.5, 0.0)
        .clamp(0.0, (cw - 1) as f64);
    let v_pos = ((y as f64) - 0.5)
        .mul_add(0.5, 0.0)
        .clamp(0.0, (ch - 1) as f64);
    let x0 = u_pos.floor() as usize;
    let y0 = v_pos.floor() as usize;
    let x1 = (x0 + 1).min(cw - 1);
    let y1 = (y0 + 1).min(ch - 1);
    let fx = u_pos - (x0 as f64);
    let fy = v_pos - (y0 as f64);

    let (u00, v00) = read_sample(x0, y0);
    let (u10, v10) = read_sample(x1, y0);
    let (u01, v01) = read_sample(x0, y1);
    let (u11, v11) = read_sample(x1, y1);

    let u0 = u00 + (u10 - u00) * fx;
    let u1 = u01 + (u11 - u01) * fx;
    let v0 = v00 + (v10 - v00) * fx;
    let v1 = v01 + (v11 - v01) * fx;
    (u0 + (u1 - u0) * fy, v0 + (v1 - v0) * fy)
}

/// Maximum single-axis dimension accepted by the pure-Rust color converter (16K).
pub const MAX_VIDEO_COLOR_DIM: u32 = 16_384;
/// Maximum output buffer allocation size accepted by the pure-Rust color converter (512 MiB).
pub const MAX_VIDEO_COLOR_OUT_BYTES: usize = 512 * 1024 * 1024;

fn validate_output_params(
    width: u32,
    height: u32,
    dst_fmt: VideoPixelFormat,
) -> Result<(usize, usize, usize), VideoColorError> {
    if width == 0 || height == 0 || width > MAX_VIDEO_COLOR_DIM || height > MAX_VIDEO_COLOR_DIM {
        return Err(VideoColorError::InvalidDimensions);
    }
    if !dst_fmt.is_rgb_output() {
        return Err(VideoColorError::UnsupportedFormat);
    }
    let w = width as usize;
    let h = height as usize;
    let bpp = if dst_fmt == VideoPixelFormat::Rgba16F {
        8usize
    } else {
        4usize
    };
    let len = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(bpp))
        .ok_or(VideoColorError::InvalidDimensions)?;
    if len > MAX_VIDEO_COLOR_OUT_BYTES {
        return Err(VideoColorError::InvalidDimensions);
    }
    Ok((w, h, len))
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

/// Converts a semi-planar 10-bit `P010` (top-aligned `sample << 6`) or 16-bit `P016`
/// frame to `RGB32`, `ARGB32`, `ABGR32` (`RGBA8`), or `RGBA16F`.
pub fn convert_p01x_to_rgb(
    src: &[u8],
    width: u32,
    height: u32,
    src_stride: i32,
    is_p010: bool,
    dst_fmt: VideoPixelFormat,
    opts: ColorConvertOptions,
) -> Result<Vec<u8>, VideoColorError> {
    let (w, h, out_len) = validate_output_params(width, height, dst_fmt)?;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let min_y_row = w.checked_mul(2).ok_or(VideoColorError::InvalidDimensions)?;
    let (abs_stride, bottom_up) = resolve_stride(src_stride, min_y_row)?;
    let uv_min_row = cw
        .checked_mul(4)
        .ok_or(VideoColorError::InvalidDimensions)?;
    let uv_stride = abs_stride.max(uv_min_row);
    let y_plane_len = abs_stride
        .checked_mul(h)
        .ok_or(VideoColorError::BufferTooSmall)?;
    let uv_plane_len = uv_stride
        .checked_mul(ch)
        .ok_or(VideoColorError::BufferTooSmall)?;
    let total_needed = y_plane_len
        .checked_add(uv_plane_len)
        .ok_or(VideoColorError::BufferTooSmall)?;
    if src.len() < total_needed {
        return Err(VideoColorError::BufferTooSmall);
    }
    let mut out = vec![0u8; out_len];

    let shift = if is_p010 { 6u32 } else { 0u32 };
    for y in 0..h {
        let y_row_off = resolve_row_offset(0, y, h, abs_stride, bottom_up);
        for x in 0..w {
            let y_raw = f64::from(read_u16_le(src, y_row_off + x * 2) >> shift);
            let (cb_raw, cr_raw) = sample_bilinear_chroma(x, y, cw, ch, opts.upsample, |cx, cy| {
                let uv_row_off = resolve_row_offset(y_plane_len, cy, ch, uv_stride, bottom_up);
                let cb = f64::from(read_u16_le(src, uv_row_off + cx * 4) >> shift);
                let cr = f64::from(read_u16_le(src, uv_row_off + cx * 4 + 2) >> shift);
                (cb, cr)
            });
            let (yn, cbn, crn) = if is_p010 {
                normalize_u10(y_raw, cb_raw, cr_raw, opts.range)
            } else {
                normalize_u16(y_raw, cb_raw, cr_raw, opts.range)
            };
            let (r, g, b) = ycbcr_norm_to_rgb_norm(yn, cbn, crn, opts.matrix);
            write_rgb_pixel(
                &mut out,
                y * w + x,
                dst_fmt,
                [r, g, b, 1.0],
                opts.output_linear,
            );
        }
    }
    Ok(out)
}

/// Converts a semi-planar 8-bit `NV12` frame to `RGB32`, `ARGB32`, `ABGR32` (`RGBA8`), or `RGBA16F`.
pub fn convert_nv12_to_rgb(
    src: &[u8],
    width: u32,
    height: u32,
    src_stride: i32,
    dst_fmt: VideoPixelFormat,
    opts: ColorConvertOptions,
) -> Result<Vec<u8>, VideoColorError> {
    let (w, h, out_len) = validate_output_params(width, height, dst_fmt)?;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let (abs_stride, bottom_up) = resolve_stride(src_stride, w)?;
    let uv_min_row = cw
        .checked_mul(2)
        .ok_or(VideoColorError::InvalidDimensions)?;
    let uv_stride = abs_stride.max(uv_min_row);
    let y_plane_len = abs_stride
        .checked_mul(h)
        .ok_or(VideoColorError::BufferTooSmall)?;
    let uv_plane_len = uv_stride
        .checked_mul(ch)
        .ok_or(VideoColorError::BufferTooSmall)?;
    let total_needed = y_plane_len
        .checked_add(uv_plane_len)
        .ok_or(VideoColorError::BufferTooSmall)?;
    if src.len() < total_needed {
        return Err(VideoColorError::BufferTooSmall);
    }
    let mut out = vec![0u8; out_len];

    for y in 0..h {
        let y_row_off = resolve_row_offset(0, y, h, abs_stride, bottom_up);
        for x in 0..w {
            let y_raw = f64::from(src[y_row_off + x]);
            let (cb_raw, cr_raw) = sample_bilinear_chroma(x, y, cw, ch, opts.upsample, |cx, cy| {
                let uv_row_off = resolve_row_offset(y_plane_len, cy, ch, uv_stride, bottom_up);
                let cb = f64::from(src[uv_row_off + cx * 2]);
                let cr = f64::from(src[uv_row_off + cx * 2 + 1]);
                (cb, cr)
            });
            let (yn, cbn, crn) = normalize_u8(y_raw, cb_raw, cr_raw, opts.range);
            let (r, g, b) = ycbcr_norm_to_rgb_norm(yn, cbn, crn, opts.matrix);
            write_rgb_pixel(
                &mut out,
                y * w + x,
                dst_fmt,
                [r, g, b, 1.0],
                opts.output_linear,
            );
        }
    }
    Ok(out)
}

/// Converts packed 4:2:2 `YUY2` (`[Y0, U, Y1, V]`) or `UYVY` (`[U, Y0, V, Y1]`)
/// to `RGB32`, `ARGB32`, `ABGR32` (`RGBA8`), or `RGBA16F`.
///
/// Properly clamps odd widths (reading `Y0, U, V` of the trailing macropixel and
/// ignoring `Y1`) and supports both positive padded strides and negative bottom-up strides.
pub fn convert_packed_422_to_rgb(
    src: &[u8],
    width: u32,
    height: u32,
    src_stride: i32,
    is_uyvy: bool,
    dst_fmt: VideoPixelFormat,
    opts: ColorConvertOptions,
) -> Result<Vec<u8>, VideoColorError> {
    let (w, h, out_len) = validate_output_params(width, height, dst_fmt)?;
    let macro_cols = w.div_ceil(2);
    let min_row = macro_cols
        .checked_mul(4)
        .ok_or(VideoColorError::InvalidDimensions)?;
    let (abs_stride, bottom_up) = resolve_stride(src_stride, min_row)?;
    let total_needed = abs_stride
        .checked_mul(h)
        .ok_or(VideoColorError::BufferTooSmall)?;
    if src.len() < total_needed {
        return Err(VideoColorError::BufferTooSmall);
    }
    let mut out = vec![0u8; out_len];

    let read_pair = |row_off: usize, cx: usize| -> (u8, u8, u8, u8) {
        let off = row_off + cx * 4;
        if is_uyvy {
            (src[off + 1], src[off], src[off + 3], src[off + 2])
        } else {
            (src[off], src[off + 1], src[off + 2], src[off + 3])
        }
    };

    for y in 0..h {
        let row_off = resolve_row_offset(0, y, h, abs_stride, bottom_up);
        for x in 0..w {
            let cx = x / 2;
            let (y0, cb0, y1, cr0) = read_pair(row_off, cx);
            let y_val = f64::from(if (x & 1) == 0 { y0 } else { y1 });
            let (cb_val, cr_val) = if (x & 1) == 0 || opts.upsample == ChromaUpsample::Nearest {
                (f64::from(cb0), f64::from(cr0))
            } else {
                let cx_next = (cx + 1).min(macro_cols - 1);
                let (_, cb1, _, cr1) = read_pair(row_off, cx_next);
                (
                    (f64::from(cb0) + f64::from(cb1)) * 0.5,
                    (f64::from(cr0) + f64::from(cr1)) * 0.5,
                )
            };
            let (yn, cbn, crn) = normalize_u8(y_val, cb_val, cr_val, opts.range);
            let (r, g, b) = ycbcr_norm_to_rgb_norm(yn, cbn, crn, opts.matrix);
            write_rgb_pixel(
                &mut out,
                y * w + x,
                dst_fmt,
                [r, g, b, 1.0],
                opts.output_linear,
            );
        }
    }
    Ok(out)
}

/// Converts planar 4:2:0 `I420` / `IYUV` (`Y, U, V`) or `YV12` (`Y, V, U`)
/// stored contiguously with optional stride padding or negative bottom-up stride.
pub fn convert_planar_420_to_rgb(
    src: &[u8],
    width: u32,
    height: u32,
    src_stride: i32,
    swap_uv: bool,
    dst_fmt: VideoPixelFormat,
    opts: ColorConvertOptions,
) -> Result<Vec<u8>, VideoColorError> {
    let (w, h, out_len) = validate_output_params(width, height, dst_fmt)?;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let (y_abs_stride, bottom_up) = resolve_stride(src_stride, w)?;
    let uv_abs_stride = y_abs_stride.div_ceil(2).max(cw);
    let y_len = y_abs_stride
        .checked_mul(h)
        .ok_or(VideoColorError::BufferTooSmall)?;
    let uv_len = uv_abs_stride
        .checked_mul(ch)
        .ok_or(VideoColorError::BufferTooSmall)?;
    let total_needed = y_len
        .checked_add(
            uv_len
                .checked_mul(2)
                .ok_or(VideoColorError::BufferTooSmall)?,
        )
        .ok_or(VideoColorError::BufferTooSmall)?;
    if src.len() < total_needed {
        return Err(VideoColorError::BufferTooSmall);
    }

    let y_plane = &src[..y_len];
    let (u_plane, v_plane) = if swap_uv {
        (
            &src[y_len + uv_len..y_len + uv_len * 2],
            &src[y_len..y_len + uv_len],
        )
    } else {
        (
            &src[y_len..y_len + uv_len],
            &src[y_len + uv_len..y_len + uv_len * 2],
        )
    };
    convert_planar_420_planes_impl(
        y_plane,
        u_plane,
        v_plane,
        w,
        h,
        cw,
        ch,
        out_len,
        y_abs_stride,
        bottom_up,
        uv_abs_stride,
        bottom_up,
        uv_abs_stride,
        bottom_up,
        dst_fmt,
        opts,
    )
}

/// Converts separate planar 4:2:0 `(Y, U, V)` planes with explicit signed row strides
/// to `RGB32`, `ARGB32`, `ABGR32` (`RGBA8`), or `RGBA16F`.
#[allow(dead_code, clippy::too_many_arguments)]
pub fn convert_planar_420_planes_to_rgb(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    width: u32,
    height: u32,
    y_stride: i32,
    u_stride: i32,
    v_stride: i32,
    dst_fmt: VideoPixelFormat,
    opts: ColorConvertOptions,
) -> Result<Vec<u8>, VideoColorError> {
    let (w, h, out_len) = validate_output_params(width, height, dst_fmt)?;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let (y_abs, y_bu) = resolve_stride(y_stride, w)?;
    let (u_abs, u_bu) = resolve_stride(u_stride, cw)?;
    let (v_abs, v_bu) = resolve_stride(v_stride, cw)?;
    let y_needed = y_abs
        .checked_mul(h)
        .ok_or(VideoColorError::BufferTooSmall)?;
    let u_needed = u_abs
        .checked_mul(ch)
        .ok_or(VideoColorError::BufferTooSmall)?;
    let v_needed = v_abs
        .checked_mul(ch)
        .ok_or(VideoColorError::BufferTooSmall)?;
    if y_plane.len() < y_needed || u_plane.len() < u_needed || v_plane.len() < v_needed {
        return Err(VideoColorError::BufferTooSmall);
    }
    convert_planar_420_planes_impl(
        y_plane, u_plane, v_plane, w, h, cw, ch, out_len, y_abs, y_bu, u_abs, u_bu, v_abs, v_bu,
        dst_fmt, opts,
    )
}

#[allow(clippy::too_many_arguments)]
fn convert_planar_420_planes_impl(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    w: usize,
    h: usize,
    cw: usize,
    ch: usize,
    out_len: usize,
    y_abs: usize,
    y_bu: bool,
    u_abs: usize,
    u_bu: bool,
    v_abs: usize,
    v_bu: bool,
    dst_fmt: VideoPixelFormat,
    opts: ColorConvertOptions,
) -> Result<Vec<u8>, VideoColorError> {
    let mut out = vec![0u8; out_len];

    for y in 0..h {
        let y_row_off = resolve_row_offset(0, y, h, y_abs, y_bu);
        for x in 0..w {
            let y_raw = f64::from(y_plane[y_row_off + x]);
            let (cb_raw, cr_raw) = sample_bilinear_chroma(x, y, cw, ch, opts.upsample, |cx, cy| {
                let u_row_off = resolve_row_offset(0, cy, ch, u_abs, u_bu);
                let v_row_off = resolve_row_offset(0, cy, ch, v_abs, v_bu);
                (
                    f64::from(u_plane[u_row_off + cx]),
                    f64::from(v_plane[v_row_off + cx]),
                )
            });
            let (yn, cbn, crn) = normalize_u8(y_raw, cb_raw, cr_raw, opts.range);
            let (r, g, b) = ycbcr_norm_to_rgb_norm(yn, cbn, crn, opts.matrix);
            write_rgb_pixel(
                &mut out,
                y * w + x,
                dst_fmt,
                [r, g, b, 1.0],
                opts.output_linear,
            );
        }
    }
    Ok(out)
}

/// Converts packed 4:4:4 `AYUV` (Windows byte order `[V, U, Y, A]`) to
/// `RGB32`, `ARGB32`, `ABGR32` (`RGBA8`), or `RGBA16F`, preserving alpha verbatim
/// for alpha-capable output formats.
pub fn convert_ayuv_to_rgb(
    src: &[u8],
    width: u32,
    height: u32,
    src_stride: i32,
    dst_fmt: VideoPixelFormat,
    opts: ColorConvertOptions,
) -> Result<Vec<u8>, VideoColorError> {
    let (w, h, out_len) = validate_output_params(width, height, dst_fmt)?;
    let min_row = w.checked_mul(4).ok_or(VideoColorError::InvalidDimensions)?;
    let (abs_stride, bottom_up) = resolve_stride(src_stride, min_row)?;
    let total_needed = abs_stride
        .checked_mul(h)
        .ok_or(VideoColorError::BufferTooSmall)?;
    if src.len() < total_needed {
        return Err(VideoColorError::BufferTooSmall);
    }
    let mut out = vec![0u8; out_len];

    for y in 0..h {
        let row_off = resolve_row_offset(0, y, h, abs_stride, bottom_up);
        for x in 0..w {
            let off = row_off + x * 4;
            let cr_raw = f64::from(src[off]);
            let cb_raw = f64::from(src[off + 1]);
            let y_raw = f64::from(src[off + 2]);
            let a_norm = f64::from(src[off + 3]) / 255.0;
            let (yn, cbn, crn) = normalize_u8(y_raw, cb_raw, cr_raw, opts.range);
            let (r, g, b) = ycbcr_norm_to_rgb_norm(yn, cbn, crn, opts.matrix);
            write_rgb_pixel(
                &mut out,
                y * w + x,
                dst_fmt,
                [r, g, b, a_norm],
                opts.output_linear,
            );
        }
    }
    Ok(out)
}

/// Top-level dispatcher converting any supported `Y'CbCr` frame buffer into a
/// tightly packed top-down RGB output frame.
pub fn convert_video_frame(
    src: &[u8],
    width: u32,
    height: u32,
    src_fmt: VideoPixelFormat,
    src_stride: i32,
    dst_fmt: VideoPixelFormat,
    opts: ColorConvertOptions,
) -> Result<Vec<u8>, VideoColorError> {
    match src_fmt {
        VideoPixelFormat::P010 => {
            convert_p01x_to_rgb(src, width, height, src_stride, true, dst_fmt, opts)
        }
        VideoPixelFormat::P016 => {
            convert_p01x_to_rgb(src, width, height, src_stride, false, dst_fmt, opts)
        }
        VideoPixelFormat::Nv12 => {
            convert_nv12_to_rgb(src, width, height, src_stride, dst_fmt, opts)
        }
        VideoPixelFormat::Yuy2 => {
            convert_packed_422_to_rgb(src, width, height, src_stride, false, dst_fmt, opts)
        }
        VideoPixelFormat::Uyvy => {
            convert_packed_422_to_rgb(src, width, height, src_stride, true, dst_fmt, opts)
        }
        VideoPixelFormat::I420 | VideoPixelFormat::Iyuv => {
            convert_planar_420_to_rgb(src, width, height, src_stride, false, dst_fmt, opts)
        }
        VideoPixelFormat::Yv12 => {
            convert_planar_420_to_rgb(src, width, height, src_stride, true, dst_fmt, opts)
        }
        VideoPixelFormat::Ayuv => {
            convert_ayuv_to_rgb(src, width, height, src_stride, dst_fmt, opts)
        }
        VideoPixelFormat::Rgb32
        | VideoPixelFormat::Argb32
        | VideoPixelFormat::Abgr32
        | VideoPixelFormat::Rgba16F => Err(VideoColorError::UnsupportedFormat),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encodes normalized `(r, g, b)` in `[0, 1]` to normalized `(y, cb, cr)`.
    fn rgb_to_ycbcr_norm(r: f64, g: f64, b: f64, matrix: YuvMatrix) -> (f64, f64, f64) {
        let (kr, kg, kb) = match matrix {
            YuvMatrix::Bt601 => (0.299, 0.587, 0.114),
            YuvMatrix::Bt709 => (0.2126, 0.7152, 0.0722),
            YuvMatrix::Bt2020 => (0.2627, 0.6780, 0.0593),
        };
        let y = kr * r + kg * g + kb * b;
        let cb = (b - y) / (2.0 * (1.0 - kb));
        let cr = (r - y) / (2.0 * (1.0 - kr));
        (y, cb, cr)
    }

    fn quantize_u8(y: f64, cb: f64, cr: f64, range: NominalRange) -> (u8, u8, u8) {
        match range {
            NominalRange::Limited => (
                (16.0 + 219.0 * y).round().clamp(16.0, 235.0) as u8,
                (128.0 + 224.0 * cb).round().clamp(16.0, 240.0) as u8,
                (128.0 + 224.0 * cr).round().clamp(16.0, 240.0) as u8,
            ),
            NominalRange::Full => (
                (255.0 * y).round().clamp(0.0, 255.0) as u8,
                (128.0 + 255.0 * cb).round().clamp(0.0, 255.0) as u8,
                (128.0 + 255.0 * cr).round().clamp(0.0, 255.0) as u8,
            ),
        }
    }

    fn quantize_u10(y: f64, cb: f64, cr: f64, range: NominalRange) -> (u16, u16, u16) {
        match range {
            NominalRange::Limited => (
                (64.0 + 876.0 * y).round().clamp(64.0, 940.0) as u16,
                (512.0 + 896.0 * cb).round().clamp(64.0, 960.0) as u16,
                (512.0 + 896.0 * cr).round().clamp(64.0, 960.0) as u16,
            ),
            NominalRange::Full => (
                (1023.0 * y).round().clamp(0.0, 1023.0) as u16,
                (512.0 + 1023.0 * cb).round().clamp(0.0, 1023.0) as u16,
                (512.0 + 1023.0 * cr).round().clamp(0.0, 1023.0) as u16,
            ),
        }
    }

    fn quantize_u16(y: f64, cb: f64, cr: f64, range: NominalRange) -> (u16, u16, u16) {
        match range {
            NominalRange::Limited => (
                (4096.0 + 56_064.0 * y).round().clamp(4096.0, 60_160.0) as u16,
                (32_768.0 + 57_344.0 * cb).round().clamp(4096.0, 61_440.0) as u16,
                (32_768.0 + 57_344.0 * cr).round().clamp(4096.0, 61_440.0) as u16,
            ),
            NominalRange::Full => (
                (65_535.0 * y).round().clamp(0.0, 65_535.0) as u16,
                (32_768.0 + 65_535.0 * cb).round().clamp(0.0, 65_535.0) as u16,
                (32_768.0 + 65_535.0 * cr).round().clamp(0.0, 65_535.0) as u16,
            ),
        }
    }

    fn assert_near_u8(actual: u8, expected: u8, tol: u8, label: &str) {
        assert!(
            actual.abs_diff(expected) <= tol,
            "{label}: got {actual}, expected {expected} (tol {tol})"
        );
    }

    const PRIMARY_COLORS: &[(&str, [u8; 3])] = &[
        ("white", [255, 255, 255]),
        ("black", [0, 0, 0]),
        ("red", [255, 0, 0]),
        ("green", [0, 255, 0]),
        ("blue", [0, 0, 255]),
    ];

    fn make_solid_p01x(
        w: usize,
        h: usize,
        y: u16,
        cb: u16,
        cr: u16,
        shift: u32,
        y_pad: usize,
    ) -> Vec<u8> {
        let y_stride = w * 2 + y_pad;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let uv_stride = y_stride.max(cw * 4);
        let mut buf = vec![0xAAu8; y_stride * h + uv_stride * ch];
        for row in 0..h {
            for col in 0..w {
                let off = row * y_stride + col * 2;
                buf[off..off + 2].copy_from_slice(&(y << shift).to_le_bytes());
            }
        }
        let uv_base = y_stride * h;
        for cy in 0..ch {
            for cx in 0..cw {
                let off = uv_base + cy * uv_stride + cx * 4;
                buf[off..off + 2].copy_from_slice(&(cb << shift).to_le_bytes());
                buf[off + 2..off + 4].copy_from_slice(&(cr << shift).to_le_bytes());
            }
        }
        buf
    }

    #[test]
    fn f16_roundtrip_specials_and_precision() {
        for &v in &[
            0.0f32,
            -0.0,
            0.25,
            0.5,
            1.0,
            2.0,
            65504.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let bits = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(bits);
            assert_eq!(back.to_bits(), v.to_bits(), "roundtrip failed for {v}");
        }
        let sub = f32_to_f16_bits(6.103_515_6e-5); // smallest positive normal
        assert_eq!(sub, 0x0400);
        let tiny_sub = f32_to_f16_bits(5.960_464_5e-8); // smallest positive subnormal
        assert_eq!(tiny_sub, 0x0001);
        assert_eq!(f16_bits_to_f32(tiny_sub), 5.960_464_5e-8);
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    }

    #[test]
    fn p010_and_p016_bt2020_limited_and_full_to_rgba8_and_rgba16f() {
        for range in [NominalRange::Limited, NominalRange::Full] {
            let opts = ColorConvertOptions {
                matrix: YuvMatrix::Bt2020,
                range,
                upsample: ChromaUpsample::Bilinear,
                output_linear: false,
            };
            for &(name, [er, eg, eb]) in PRIMARY_COLORS {
                let (yn, cbn, crn) = rgb_to_ycbcr_norm(
                    f64::from(er) / 255.0,
                    f64::from(eg) / 255.0,
                    f64::from(eb) / 255.0,
                    YuvMatrix::Bt2020,
                );
                // P010 (10-bit top-aligned with << 6, low 6 bits zero).
                let (y10, u10, v10) = quantize_u10(yn, cbn, crn, range);
                let p010 = make_solid_p01x(4, 4, y10, u10, v10, 6, 4);
                let rgba8 = convert_video_frame(
                    &p010,
                    4,
                    4,
                    VideoPixelFormat::P010,
                    12,
                    VideoPixelFormat::Abgr32,
                    opts,
                )
                .unwrap();
                assert_eq!(rgba8.len(), 4 * 4 * 4);
                for px in rgba8.chunks_exact(4) {
                    assert_near_u8(px[0], er, 1, &format!("P010 {range:?} {name} R"));
                    assert_near_u8(px[1], eg, 1, &format!("P010 {range:?} {name} G"));
                    assert_near_u8(px[2], eb, 1, &format!("P010 {range:?} {name} B"));
                    assert_eq!(px[3], 255);
                }

                let rgba16f = convert_video_frame(
                    &p010,
                    4,
                    4,
                    VideoPixelFormat::P010,
                    12,
                    VideoPixelFormat::Rgba16F,
                    opts,
                )
                .unwrap();
                assert_eq!(rgba16f.len(), 4 * 4 * 8);
                let r = f16_bits_to_f32(read_u16_le(&rgba16f, 0));
                let g = f16_bits_to_f32(read_u16_le(&rgba16f, 2));
                let b = f16_bits_to_f32(read_u16_le(&rgba16f, 4));
                let a = f16_bits_to_f32(read_u16_le(&rgba16f, 6));
                assert!((r - f32::from(er) / 255.0).abs() <= 1.0 / 255.0);
                assert!((g - f32::from(eg) / 255.0).abs() <= 1.0 / 255.0);
                assert!((b - f32::from(eb) / 255.0).abs() <= 1.0 / 255.0);
                assert!((a - 1.0).abs() < 1e-4);

                // P016 (full 16-bit precision).
                let (y16, u16v, v16v) = quantize_u16(yn, cbn, crn, range);
                let p016 = make_solid_p01x(4, 4, y16, u16v, v16v, 0, 0);
                let rgba8_16 = convert_video_frame(
                    &p016,
                    4,
                    4,
                    VideoPixelFormat::P016,
                    8,
                    VideoPixelFormat::Abgr32,
                    opts,
                )
                .unwrap();
                for px in rgba8_16.chunks_exact(4) {
                    assert_near_u8(px[0], er, 1, &format!("P016 {range:?} {name} R"));
                    assert_near_u8(px[1], eg, 1, &format!("P016 {range:?} {name} G"));
                    assert_near_u8(px[2], eb, 1, &format!("P016 {range:?} {name} B"));
                    assert_eq!(px[3], 255);
                }
            }
        }
    }

    #[test]
    fn p010_bt2020_gradient_ramp_bilinear_upsampling() {
        let w = 16usize;
        let h = 4usize;
        let cw = w / 2;
        let ch = h / 2;
        let mut p010 = vec![0u8; w * 2 * h + cw * 4 * ch];
        for row in 0..h {
            for col in 0..w {
                let t = col as f64 / (w - 1) as f64;
                let (yn, _, _) = rgb_to_ycbcr_norm(t, 0.5 * (1.0 - t), 0.25, YuvMatrix::Bt2020);
                let (y10, _, _) = quantize_u10(yn, 0.0, 0.0, NominalRange::Full);
                let off = (row * w + col) * 2;
                p010[off..off + 2].copy_from_slice(&(y10 << 6).to_le_bytes());
            }
        }
        let uv_base = w * 2 * h;
        for cy in 0..ch {
            for cx in 0..cw {
                let t = cx as f64 / (cw - 1) as f64;
                let (_, cbn, crn) = rgb_to_ycbcr_norm(t, 0.5 * (1.0 - t), 0.25, YuvMatrix::Bt2020);
                let (_, u10, v10) = quantize_u10(0.0, cbn, crn, NominalRange::Full);
                let off = uv_base + (cy * cw + cx) * 4;
                p010[off..off + 2].copy_from_slice(&(u10 << 6).to_le_bytes());
                p010[off + 2..off + 4].copy_from_slice(&(v10 << 6).to_le_bytes());
            }
        }
        let rgba8 = convert_video_frame(
            &p010,
            w as u32,
            h as u32,
            VideoPixelFormat::P010,
            0,
            VideoPixelFormat::Abgr32,
            ColorConvertOptions {
                matrix: YuvMatrix::Bt2020,
                range: NominalRange::Full,
                upsample: ChromaUpsample::Bilinear,
                output_linear: false,
            },
        )
        .unwrap();
        // Red should strictly increase from left to right; green should strictly decrease.
        for x in 1..w {
            let prev = (x - 1) * 4;
            let cur = x * 4;
            assert!(
                rgba8[cur] >= rgba8[prev],
                "red ramp not monotonic at x={x}: {} -> {}",
                rgba8[prev],
                rgba8[cur]
            );
            assert!(
                rgba8[cur + 1] <= rgba8[prev + 1],
                "green ramp not monotonic at x={x}: {} -> {}",
                rgba8[prev + 1],
                rgba8[cur + 1]
            );
        }
        assert_near_u8(rgba8[0], 0, 2, "ramp left R");
        assert_near_u8(rgba8[(w - 1) * 4], 255, 2, "ramp right R");
    }

    #[test]
    fn yuy2_and_uyvy_bt601_bt709_odd_width_and_stride_padding() {
        for matrix in [YuvMatrix::Bt601, YuvMatrix::Bt709] {
            for range in [NominalRange::Limited, NominalRange::Full] {
                let opts = ColorConvertOptions {
                    matrix,
                    range,
                    upsample: ChromaUpsample::Bilinear,
                    output_linear: false,
                };
                for &(name, [er, eg, eb]) in PRIMARY_COLORS {
                    let (yn, cbn, crn) = rgb_to_ycbcr_norm(
                        f64::from(er) / 255.0,
                        f64::from(eg) / 255.0,
                        f64::from(eb) / 255.0,
                        matrix,
                    );
                    let (y8, u8v, v8v) = quantize_u8(yn, cbn, crn, range);
                    // Odd width = 5 (3 macropixels = 12 bytes active), padded stride = 16 bytes.
                    let w = 5usize;
                    let h = 3usize;
                    let stride = 16usize;
                    let mut yuy2 = vec![0xEEu8; stride * h];
                    let mut uyvy = vec![0xEEu8; stride * h];
                    for row in 0..h {
                        for cx in 0..w.div_ceil(2) {
                            let off = row * stride + cx * 4;
                            yuy2[off..off + 4].copy_from_slice(&[y8, u8v, y8, v8v]);
                            uyvy[off..off + 4].copy_from_slice(&[u8v, y8, v8v, y8]);
                        }
                    }
                    // Verify both BGRA8 (Argb32) and RGBA8 (Abgr32).
                    let bgra_yuy2 = convert_video_frame(
                        &yuy2,
                        w as u32,
                        h as u32,
                        VideoPixelFormat::Yuy2,
                        stride as i32,
                        VideoPixelFormat::Argb32,
                        opts,
                    )
                    .unwrap();
                    let rgba_uyvy = convert_video_frame(
                        &uyvy,
                        w as u32,
                        h as u32,
                        VideoPixelFormat::Uyvy,
                        stride as i32,
                        VideoPixelFormat::Abgr32,
                        opts,
                    )
                    .unwrap();
                    assert_eq!(bgra_yuy2.len(), w * h * 4);
                    assert_eq!(rgba_uyvy.len(), w * h * 4);
                    for px in bgra_yuy2.chunks_exact(4) {
                        assert_near_u8(
                            px[0],
                            eb,
                            1,
                            &format!("YUY2 {matrix:?} {range:?} {name} B"),
                        );
                        assert_near_u8(
                            px[1],
                            eg,
                            1,
                            &format!("YUY2 {matrix:?} {range:?} {name} G"),
                        );
                        assert_near_u8(
                            px[2],
                            er,
                            1,
                            &format!("YUY2 {matrix:?} {range:?} {name} R"),
                        );
                        assert_eq!(px[3], 255);
                    }
                    for px in rgba_uyvy.chunks_exact(4) {
                        assert_near_u8(
                            px[0],
                            er,
                            1,
                            &format!("UYVY {matrix:?} {range:?} {name} R"),
                        );
                        assert_near_u8(
                            px[1],
                            eg,
                            1,
                            &format!("UYVY {matrix:?} {range:?} {name} G"),
                        );
                        assert_near_u8(
                            px[2],
                            eb,
                            1,
                            &format!("UYVY {matrix:?} {range:?} {name} B"),
                        );
                        assert_eq!(px[3], 255);
                    }
                }
            }
        }
    }

    #[test]
    fn i420_iyuv_yv12_uv_plane_swap_and_ayuv_alpha() {
        let w = 4usize;
        let h = 4usize;
        let cw = 2usize;
        let ch = 2usize;
        let opts = ColorConvertOptions {
            matrix: YuvMatrix::Bt709,
            range: NominalRange::Limited,
            upsample: ChromaUpsample::Bilinear,
            output_linear: false,
        };
        for &(name, [er, eg, eb]) in PRIMARY_COLORS {
            let (yn, cbn, crn) = rgb_to_ycbcr_norm(
                f64::from(er) / 255.0,
                f64::from(eg) / 255.0,
                f64::from(eb) / 255.0,
                YuvMatrix::Bt709,
            );
            let (y8, u8v, v8v) = quantize_u8(yn, cbn, crn, NominalRange::Limited);
            let mut i420 = Vec::with_capacity(w * h + cw * ch * 2);
            i420.extend(std::iter::repeat_n(y8, w * h));
            i420.extend(std::iter::repeat_n(u8v, cw * ch));
            i420.extend(std::iter::repeat_n(v8v, cw * ch));

            let mut yv12 = Vec::with_capacity(w * h + cw * ch * 2);
            yv12.extend(std::iter::repeat_n(y8, w * h));
            yv12.extend(std::iter::repeat_n(v8v, cw * ch));
            yv12.extend(std::iter::repeat_n(u8v, cw * ch));

            let out_i420 = convert_video_frame(
                &i420,
                4,
                4,
                VideoPixelFormat::I420,
                0,
                VideoPixelFormat::Abgr32,
                opts,
            )
            .unwrap();
            let out_iyuv = convert_video_frame(
                &i420,
                4,
                4,
                VideoPixelFormat::Iyuv,
                0,
                VideoPixelFormat::Abgr32,
                opts,
            )
            .unwrap();
            let out_yv12 = convert_video_frame(
                &yv12,
                4,
                4,
                VideoPixelFormat::Yv12,
                0,
                VideoPixelFormat::Abgr32,
                opts,
            )
            .unwrap();
            assert_eq!(out_i420, out_iyuv);
            assert_eq!(out_i420, out_yv12, "YV12 swap failed for {name}");
            assert_near_u8(out_i420[0], er, 1, &format!("I420 {name} R"));
            assert_near_u8(out_i420[1], eg, 1, &format!("I420 {name} G"));
            assert_near_u8(out_i420[2], eb, 1, &format!("I420 {name} B"));

            // AYUV 4:4:4 with varying alpha bytes preserved verbatim.
            let alphas = [0u8, 64, 128, 255];
            let mut ayuv = Vec::with_capacity(w * h * 4);
            for i in 0..(w * h) {
                ayuv.extend_from_slice(&[v8v, u8v, y8, alphas[i % alphas.len()]]);
            }
            let out_ayuv = convert_video_frame(
                &ayuv,
                4,
                4,
                VideoPixelFormat::Ayuv,
                0,
                VideoPixelFormat::Abgr32,
                opts,
            )
            .unwrap();
            let out_rgb32 = convert_video_frame(
                &ayuv,
                4,
                4,
                VideoPixelFormat::Ayuv,
                0,
                VideoPixelFormat::Rgb32,
                opts,
            )
            .unwrap();
            for i in 0..(w * h) {
                assert_near_u8(out_ayuv[i * 4], er, 1, &format!("AYUV {name} R"));
                assert_near_u8(out_ayuv[i * 4 + 1], eg, 1, &format!("AYUV {name} G"));
                assert_near_u8(out_ayuv[i * 4 + 2], eb, 1, &format!("AYUV {name} B"));
                assert_eq!(out_ayuv[i * 4 + 3], alphas[i % alphas.len()]);
                assert_eq!(out_rgb32[i * 4 + 3], 0xFF, "RGB32 must force opaque alpha");
            }
        }
    }

    #[test]
    fn negative_bottom_up_stride_flips_rows_cleanly() {
        let opts = ColorConvertOptions {
            matrix: YuvMatrix::Bt709,
            range: NominalRange::Full,
            upsample: ChromaUpsample::Nearest,
            output_linear: false,
        };
        let (yr, ur, vr) = {
            let (y, cb, cr) = rgb_to_ycbcr_norm(1.0, 0.0, 0.0, YuvMatrix::Bt709);
            quantize_u8(y, cb, cr, NominalRange::Full)
        };
        let (yb, ub, vb) = {
            let (y, cb, cr) = rgb_to_ycbcr_norm(0.0, 0.0, 1.0, YuvMatrix::Bt709);
            quantize_u8(y, cb, cr, NominalRange::Full)
        };
        // Bottom-up 2x2 AYUV: memory row 0 = blue (bottom), memory row 1 = red (top).
        let buf = vec![
            vb, ub, yb, 100, vb, ub, yb, 100, // bottom row
            vr, ur, yr, 200, vr, ur, yr, 200, // top row
        ];
        let out = convert_video_frame(
            &buf,
            2,
            2,
            VideoPixelFormat::Ayuv,
            -8,
            VideoPixelFormat::Abgr32,
            opts,
        )
        .unwrap();
        // Top row must be red (alpha 200), bottom row must be blue (alpha 100).
        assert_near_u8(out[0], 255, 1, "top-left R");
        assert_near_u8(out[2], 0, 1, "top-left B");
        assert_eq!(out[3], 200);
        assert_near_u8(out[8], 0, 1, "bottom-left R");
        assert_near_u8(out[10], 255, 1, "bottom-left B");
        assert_eq!(out[11], 100);
    }

    #[test]
    fn validation_rejects_short_buffer_and_bad_stride() {
        let opts = ColorConvertOptions::default();
        assert_eq!(
            convert_video_frame(
                &[0u8; 4],
                4,
                2,
                VideoPixelFormat::Yuy2,
                4,
                VideoPixelFormat::Abgr32,
                opts
            ),
            Err(VideoColorError::StrideTooSmall)
        );
        assert_eq!(
            convert_video_frame(
                &[0u8; 4],
                4,
                2,
                VideoPixelFormat::Yuy2,
                0,
                VideoPixelFormat::Abgr32,
                opts
            ),
            Err(VideoColorError::BufferTooSmall)
        );
        assert_eq!(
            convert_video_frame(
                &[0u8; 16],
                0,
                2,
                VideoPixelFormat::Ayuv,
                0,
                VideoPixelFormat::Abgr32,
                opts
            ),
            Err(VideoColorError::InvalidDimensions)
        );
    }

    #[test]
    fn edge_cases_i32_min_stride_0x0_1x1_odd_truncated_and_overflow() {
        let all_yuv = [
            VideoPixelFormat::Nv12,
            VideoPixelFormat::P010,
            VideoPixelFormat::P016,
            VideoPixelFormat::Yuy2,
            VideoPixelFormat::Uyvy,
            VideoPixelFormat::I420,
            VideoPixelFormat::Iyuv,
            VideoPixelFormat::Yv12,
            VideoPixelFormat::Ayuv,
        ];
        let all_rgb = [
            VideoPixelFormat::Rgb32,
            VideoPixelFormat::Argb32,
            VideoPixelFormat::Abgr32,
            VideoPixelFormat::Rgba16F,
        ];
        let opts = ColorConvertOptions::default();

        // 0x0, 0x4, 4x0, and max-dimension overflow rejected without OOM or panic.
        for &src_fmt in &all_yuv {
            for (w, h) in [(0, 0), (0, 4), (4, 0)] {
                assert_eq!(
                    convert_video_frame(
                        &[0u8; 64],
                        w,
                        h,
                        src_fmt,
                        0,
                        VideoPixelFormat::Abgr32,
                        opts
                    ),
                    Err(VideoColorError::InvalidDimensions)
                );
            }
            // Huge dimensions with tiny input must reject before allocating output.
            assert!(convert_video_frame(
                &[0u8; 4],
                100_000,
                100_000,
                src_fmt,
                0,
                VideoPixelFormat::Rgba16F,
                opts
            )
            .is_err());
            assert!(convert_video_frame(
                &[0u8; 4],
                u32::MAX,
                2,
                src_fmt,
                0,
                VideoPixelFormat::Abgr32,
                opts
            )
            .is_err());
            // i32::MIN stride must never panic on negation or overflow.
            assert_eq!(
                convert_video_frame(
                    &[0u8; 64],
                    4,
                    4,
                    src_fmt,
                    i32::MIN,
                    VideoPixelFormat::Abgr32,
                    opts
                ),
                Err(VideoColorError::BufferTooSmall)
            );
            // 1x1 and odd dimensions (3x5, 5x3) succeed across all formats & outputs.
            for (w, h) in [(1u32, 1u32), (3, 5), (5, 3)] {
                let needed = src_fmt.frame_byte_size_with_stride(w, h, 0).unwrap();
                let src = vec![128u8; needed];
                for &dst_fmt in &all_rgb {
                    let bpp = if dst_fmt == VideoPixelFormat::Rgba16F {
                        8
                    } else {
                        4
                    };
                    let out = convert_video_frame(&src, w, h, src_fmt, 0, dst_fmt, opts).unwrap();
                    assert_eq!(out.len(), (w as usize) * (h as usize) * bpp);
                }
                // Truncated by 1 byte must return BufferTooSmall cleanly.
                if needed > 0 {
                    assert_eq!(
                        convert_video_frame(
                            &src[..needed - 1],
                            w,
                            h,
                            src_fmt,
                            0,
                            VideoPixelFormat::Abgr32,
                            opts
                        ),
                        Err(VideoColorError::BufferTooSmall)
                    );
                }
            }
        }

        // Separate planar API with i32::MIN strides must reject cleanly.
        assert_eq!(
            convert_planar_420_planes_to_rgb(
                &[0u8; 16],
                &[0u8; 4],
                &[0u8; 4],
                4,
                4,
                i32::MIN,
                i32::MIN,
                i32::MIN,
                VideoPixelFormat::Abgr32,
                opts,
            ),
            Err(VideoColorError::BufferTooSmall)
        );

        // f16 helper handles NaN/Inf/subnormals/extremes without panics.
        for val in [
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            0.0,
            -0.0,
        ] {
            let bits = f32_to_f16_bits(val);
            let _ = f16_bits_to_f32(bits);
        }
    }

    #[test]
    fn video_color_malformed_fuzz_1000_iterations_no_panic() {
        let all_formats = [
            VideoPixelFormat::Nv12,
            VideoPixelFormat::P010,
            VideoPixelFormat::P016,
            VideoPixelFormat::Yuy2,
            VideoPixelFormat::Uyvy,
            VideoPixelFormat::I420,
            VideoPixelFormat::Iyuv,
            VideoPixelFormat::Yv12,
            VideoPixelFormat::Ayuv,
            VideoPixelFormat::Rgb32,
            VideoPixelFormat::Argb32,
            VideoPixelFormat::Abgr32,
            VideoPixelFormat::Rgba16F,
        ];
        let matrices = [YuvMatrix::Bt601, YuvMatrix::Bt709, YuvMatrix::Bt2020];
        let ranges = [NominalRange::Limited, NominalRange::Full];
        let upsamples = [ChromaUpsample::Bilinear, ChromaUpsample::Nearest];

        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for _ in 0..1_000usize {
            let src_fmt = all_formats[(next_u64() as usize) % all_formats.len()];
            let dst_fmt = all_formats[(next_u64() as usize) % all_formats.len()];
            let opts = ColorConvertOptions {
                matrix: matrices[(next_u64() as usize) % matrices.len()],
                range: ranges[(next_u64() as usize) % ranges.len()],
                upsample: upsamples[(next_u64() as usize) % upsamples.len()],
                output_linear: (next_u64() & 1) != 0,
            };
            let w = match (next_u64() as usize) % 10 {
                0 => 0,
                1 => u32::MAX,
                2 => 65_536,
                _ => ((next_u64() as u32) % 19) + 1,
            };
            let h = match (next_u64() as usize) % 10 {
                0 => 0,
                1 => u32::MAX,
                2 => 65_536,
                _ => ((next_u64() as u32) % 19) + 1,
            };
            let stride = match (next_u64() as usize) % 8 {
                0 => 0,
                1 => i32::MIN,
                2 => i32::MAX,
                3 => -1,
                _ => ((next_u64() as i32) % 128) - 64,
            };
            let buf_len = (next_u64() as usize) % 1024;
            let mut src = vec![0u8; buf_len];
            for b in &mut src {
                *b = next_u64() as u8;
            }
            let _ = src_fmt.frame_byte_size_with_stride(w, h, stride);
            let _ = convert_video_frame(&src, w, h, src_fmt, stride, dst_fmt, opts);
            let _ = convert_planar_420_planes_to_rgb(
                &src, &src, &src, w, h, stride, stride, stride, dst_fmt, opts,
            );
            let fval = f32::from_bits(next_u64() as u32);
            let _ = f32_to_f16_bits(fval);
        }
    }

    #[test]
    fn entry848_video_color_nan_inf_and_default_stride_overflow_hardening() {
        // default_stride must return 0 on u32 overflow instead of silently truncating.
        assert_eq!(VideoPixelFormat::Rgba16F.default_stride(0x4000_0001), 0);
        assert_eq!(VideoPixelFormat::Abgr32.default_stride(u32::MAX), 0);
        assert_eq!(VideoPixelFormat::P010.default_stride(0x8000_0001), 0);

        // ycbcr_norm_to_rgb_norm and srgb_to_linear_f64 must never output NaN or Inf.
        for matrix in [YuvMatrix::Bt601, YuvMatrix::Bt709, YuvMatrix::Bt2020] {
            for (y, cb, cr) in [
                (f64::NAN, 0.0, 0.0),
                (0.5, f64::NAN, 0.0),
                (0.5, 0.0, f64::NAN),
                (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY),
                (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY),
            ] {
                let (r, g, b) = ycbcr_norm_to_rgb_norm(y, cb, cr, matrix);
                assert!(r.is_finite() && (0.0..=1.0).contains(&r));
                assert!(g.is_finite() && (0.0..=1.0).contains(&g));
                assert!(b.is_finite() && (0.0..=1.0).contains(&b));
            }
        }
        assert_eq!(srgb_to_linear_f64(f64::NAN), 0.0);
        assert_eq!(srgb_to_linear_f64(f64::INFINITY), 1.0);
        assert_eq!(srgb_to_linear_f64(f64::NEG_INFINITY), 0.0);
    }
}
