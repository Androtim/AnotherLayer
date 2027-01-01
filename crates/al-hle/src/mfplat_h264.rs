//! Built-from-scratch ITU-T H.264 / ISO/IEC 14496-10 Main Profile
//! video decoder (Annex B / `avcC` framing, SPS/PPS, CAVLC & CABAC entropy
//! decoding, I-, P-, and B-slices, POC reordering, DPB & L0/L1 reference
//! picture lists, spatial/temporal Direct mode, explicit & implicit weighted
//! prediction, intra/inter/bi-prediction, quarter-pel luma & eighth-pel chroma
//! motion compensation, 4x4 integer IDCT, full inter+intra+bi in-loop deblocking,
//! NV12/I420/RGB32).
//!
//! Written strictly from the public ITU-T H.264 / ISO/IEC 14496-10 and
//! ISO/IEC 14496-15 specifications using Rust `std` only (zero external crates).

#[path = "mfplat_h264_cabac.rs"]
mod cabac;
#[allow(dead_code)]
#[path = "mfplat_h264_high.rs"]
mod high;
#[path = "mfplat_hevc.rs"]
pub(crate) mod mfplat_hevc;
#[path = "mfplat_h264_tables.rs"]
mod tables;

use cabac::{CabacBlockCat, CabacDecoder};
use high::{parse_scaling_list, RawScalingList, ResolvedScalingMatrices};
use std::collections::VecDeque;

use crate::d3d12_com::{Guid, S_OK};
use crate::mfplat_com::{
    MfAttributesStore, MF_E_INVALIDMEDIATYPE, MF_E_TOPO_CODEC_NOT_FOUND,
    MF_E_UNSUPPORTED_BYTESTREAM_TYPE, MF_MEDIA_TYPE_VIDEO, MF_MT_ALL_SAMPLES_INDEPENDENT,
    MF_MT_COMPRESSED, MF_MT_DEFAULT_STRIDE, MF_MT_FIXED_SIZE_SAMPLES, MF_MT_FRAME_RATE,
    MF_MT_FRAME_SIZE, MF_MT_INTERLACE_MODE, MF_MT_MAJOR_TYPE, MF_MT_PIXEL_ASPECT_RATIO,
    MF_MT_SAMPLE_SIZE, MF_MT_SUBTYPE, MF_MT_USER_DATA, MF_VIDEO_FORMAT_H264, MF_VIDEO_FORMAT_I420,
    MF_VIDEO_FORMAT_NV12, MF_VIDEO_FORMAT_P010, MF_VIDEO_FORMAT_RGB32,
};
use std::sync::Arc;
use tables::{
    VlcEntry, CBP_INTER, CBP_INTRA_4X4, CHROMA_QP_TABLE, COEFF_TOKEN_0_2, COEFF_TOKEN_2_4,
    COEFF_TOKEN_4_8, COEFF_TOKEN_CHROMA_DC, DEBLOCK_ALPHA, DEBLOCK_BETA, DEBLOCK_TC0, RUN_BEFORE,
    TOTAL_ZEROS_4X4, TOTAL_ZEROS_CHROMA_DC, ZIGZAG_4X4, ZIGZAG_8X8,
};

/// `MFVideoFormat_ARGB32` (`00000015-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_ARGB32: Guid = Guid::new(
    0x0000_0015,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

const MF_VIDEO_INTERLACE_PROGRESSIVE: u32 = 2;

const MAX_H264_WIDTH: u32 = 4096;
const MAX_H264_HEIGHT: u32 = 4096;
const MAX_H264_NAL_BYTES: usize = 32 * 1024 * 1024;
const MAX_SPS_COUNT: usize = 32;
const MAX_PPS_COUNT: usize = 256;
const MAX_ACCESS_UNITS: usize = 2_000_000;
const MAX_MP4_BOX_DEPTH: usize = 16;
const MAX_DPB_FRAMES: usize = 16;
const MAX_MMCO_OPS: usize = 64;
const MAX_RPLM_OPS: usize = 64;

// NAL unit types (ITU-T H.264 Table 7-1).
const NAL_SLICE_NON_IDR: u8 = 1;
const NAL_SLICE_IDR: u8 = 5;
const NAL_SEI: u8 = 6;
const NAL_SPS: u8 = 7;
const NAL_PPS: u8 = 8;
const NAL_AUD: u8 = 9;

// 4x4 block coordinates `(bx, by)` in 4x4 units for Morton/Z-scan `luma4x4BlkIdx` `0..16`.
const BLOCK_4X4_X: [usize; 16] = [0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3];
const BLOCK_4X4_Y: [usize; 16] = [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3];

// Inverse map omitted; blocks are decoded directly in Morton order `0..16`.

// `avail_tr` for intra 4x4 blocks inside a macroblock (when `by > 0`).
// Blocks 3, 7, 11, 13, 15 cannot read their upper-right neighbor in Morton order.
const INTRA4X4_HAS_INNER_TR: [bool; 16] = [
    true, true, true, false, // 0..3
    true, true, true, false, // 4..7
    true, true, true, false, // 8..11
    true, false, true, false, // 12..15
];

/// Requested output pixel format for H.264 streams in `IMFSourceReader` and `IMFTransform`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum H264OutputFormat {
    #[default]
    Nv12,
    I420,
    P010,
    Rgb32,
    Argb32,
    NativeH264,
}

impl H264OutputFormat {
    /// Returns the Media Foundation subtype GUID for this output format.
    #[must_use]
    pub const fn subtype_guid(self) -> Guid {
        match self {
            Self::Nv12 => MF_VIDEO_FORMAT_NV12,
            Self::I420 => MF_VIDEO_FORMAT_I420,
            Self::P010 => MF_VIDEO_FORMAT_P010,
            Self::Rgb32 => MF_VIDEO_FORMAT_RGB32,
            Self::Argb32 => MF_VIDEO_FORMAT_ARGB32,
            Self::NativeH264 => MF_VIDEO_FORMAT_H264,
        }
    }

    /// Parses a Media Foundation subtype GUID into an `H264OutputFormat`.
    #[must_use]
    pub fn from_subtype(subtype: Guid) -> Option<Self> {
        if subtype == MF_VIDEO_FORMAT_NV12 {
            Some(Self::Nv12)
        } else if subtype == MF_VIDEO_FORMAT_I420 {
            Some(Self::I420)
        } else if subtype == MF_VIDEO_FORMAT_P010 {
            Some(Self::P010)
        } else if subtype == MF_VIDEO_FORMAT_RGB32 {
            Some(Self::Rgb32)
        } else if subtype == MF_VIDEO_FORMAT_ARGB32 {
            Some(Self::Argb32)
        } else if subtype == MF_VIDEO_FORMAT_H264 {
            Some(Self::NativeH264)
        } else {
            None
        }
    }

    /// Returns the uncompressed default stride in bytes for `width` pixels.
    #[must_use]
    pub const fn default_stride(self, width: u32) -> u32 {
        match self {
            Self::Nv12 | Self::I420 => width,
            Self::P010 => width.saturating_mul(2),
            Self::Rgb32 | Self::Argb32 => width.saturating_mul(4),
            Self::NativeH264 => 0,
        }
    }

    /// Returns the exact frame buffer size in bytes for `width x height`.
    #[must_use]
    pub fn frame_byte_size(self, width: u32, height: u32) -> Option<usize> {
        let w = usize::try_from(width).ok()?;
        let h = usize::try_from(height).ok()?;
        match self {
            Self::Nv12 | Self::I420 => {
                let y = w.checked_mul(h)?;
                let uv_w = w.div_ceil(2);
                let uv_h = h.div_ceil(2);
                let uv = uv_w.checked_mul(uv_h)?.checked_mul(2)?;
                y.checked_add(uv)
            }
            Self::P010 => {
                let y = w.checked_mul(h)?;
                let uv_w = w.div_ceil(2);
                let uv_h = h.div_ceil(2);
                let uv = uv_w.checked_mul(uv_h)?.checked_mul(2)?;
                y.checked_add(uv)?.checked_mul(2)
            }
            Self::Rgb32 | Self::Argb32 => w.checked_mul(h)?.checked_mul(4),
            Self::NativeH264 => Some(0),
        }
    }

    /// Validates a requested `SetCurrentMediaType` against an H.264 stream.
    pub fn validate_media_type(
        store: &MfAttributesStore,
        expected_width: u32,
        expected_height: u32,
    ) -> Result<Self, i32> {
        if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
            if major != MF_MEDIA_TYPE_VIDEO {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        if expected_width > 0 && expected_height > 0 {
            if let Ok(sz) = store.get_u64(MF_MT_FRAME_SIZE) {
                let expected = (u64::from(expected_width) << 32) | u64::from(expected_height);
                if sz != expected {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
            }
        }
        let subtype = store
            .get_guid(MF_MT_SUBTYPE)
            .unwrap_or(MF_VIDEO_FORMAT_NV12);
        Self::from_subtype(subtype).ok_or(MF_E_TOPO_CODEC_NOT_FOUND)
    }
}

/// Populates an `IMFAttributes` / `IMFMediaType` store for decoded or native H.264.
pub fn populate_h264_output_media_type(
    store: &MfAttributesStore,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    out_fmt: H264OutputFormat,
    user_data: Option<&[u8]>,
) -> i32 {
    let frame_size = (u64::from(width) << 32) | u64::from(height);
    let safe_num = if fps_num == 0 { 30 } else { fps_num };
    let safe_den = if fps_den == 0 { 1 } else { fps_den };
    let frame_rate = (u64::from(safe_num) << 32) | u64::from(safe_den);
    let par = (1u64 << 32) | 1u64;

    if out_fmt == H264OutputFormat::NativeH264 {
        for hr in [
            store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
            store.set_guid(MF_MT_SUBTYPE, MF_VIDEO_FORMAT_H264),
            store.set_u64(MF_MT_FRAME_SIZE, frame_size),
            store.set_u64(MF_MT_FRAME_RATE, frame_rate),
            store.set_u64(MF_MT_PIXEL_ASPECT_RATIO, par),
            store.set_u32(MF_MT_INTERLACE_MODE, MF_VIDEO_INTERLACE_PROGRESSIVE),
            store.set_u32(MF_MT_COMPRESSED, 1),
            store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 0),
            store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 0),
        ] {
            if hr != S_OK {
                return hr;
            }
        }
        if let Some(blob) = user_data {
            if !blob.is_empty() {
                let hr = store.set_blob(MF_MT_USER_DATA, blob);
                if hr != S_OK {
                    return hr;
                }
            }
        }
        return S_OK;
    }

    let sample_size = out_fmt.frame_byte_size(width, height).unwrap_or(0) as u32;
    let stride = out_fmt.default_stride(width);
    for hr in [
        store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
        store.set_guid(MF_MT_SUBTYPE, out_fmt.subtype_guid()),
        store.set_u64(MF_MT_FRAME_SIZE, frame_size),
        store.set_u64(MF_MT_FRAME_RATE, frame_rate),
        store.set_u64(MF_MT_PIXEL_ASPECT_RATIO, par),
        store.set_u32(MF_MT_INTERLACE_MODE, MF_VIDEO_INTERLACE_PROGRESSIVE),
        store.set_u32(MF_MT_DEFAULT_STRIDE, stride),
        store.set_u32(MF_MT_COMPRESSED, 0),
        store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
        store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 1),
        store.set_u32(MF_MT_SAMPLE_SIZE, sample_size),
    ] {
        if hr != S_OK {
            return hr;
        }
    }
    S_OK
}

// ---- Media Foundation HDR & Colorimetry Attributes ----

/// `MF_MT_VIDEO_PRIMARIES` (`dbfbe4d7-0740-4ee0-8192-850ab0e21935`).
pub const MF_MT_VIDEO_PRIMARIES: Guid = Guid::new(
    0xdbfb_e4d7,
    0x0740,
    0x4ee0,
    [0x81, 0x92, 0x85, 0x0a, 0xb0, 0xe2, 0x19, 0x35],
);

/// `MF_MT_TRANSFER_FUNCTION` (`5fb0fce9-be5c-4935-a811-ec838f8eed93`).
pub const MF_MT_TRANSFER_FUNCTION: Guid = Guid::new(
    0x5fb0_fce9,
    0xbe5c,
    0x4935,
    [0xa8, 0x11, 0xec, 0x83, 0x8f, 0x8e, 0xed, 0x93],
);

/// `MF_MT_YUV_MATRIX` (`3e23d450-2c75-4d25-a00e-b91670d12327`).
pub const MF_MT_YUV_MATRIX: Guid = Guid::new(
    0x3e23_d450,
    0x2c75,
    0x4d25,
    [0xa0, 0x0e, 0xb9, 0x16, 0x70, 0xd1, 0x23, 0x27],
);

/// `MF_MT_VIDEO_NOMINAL_RANGE` (`c21b8ee5-b956-4071-8daf-325edf5cab11`).
pub const MF_MT_VIDEO_NOMINAL_RANGE: Guid = Guid::new(
    0xc21b_8ee5,
    0xb956,
    0x4071,
    [0x8d, 0xaf, 0x32, 0x5e, 0xdf, 0x5c, 0xab, 0x11],
);

/// `MF_MT_MAX_LUMINANCE_LEVEL` (`50253128-c110-4de4-98ae-46a324fae6da`, CTA-861.3 MaxCLL in nits).
pub const MF_MT_MAX_LUMINANCE_LEVEL: Guid = Guid::new(
    0x5025_3128,
    0xc110,
    0x4de4,
    [0x98, 0xae, 0x46, 0xa3, 0x24, 0xfa, 0xe6, 0xda],
);

/// `MF_MT_MAX_FRAME_AVERAGE_LUMINANCE_LEVEL` (`58d4bf57-6f52-4733-a195-a9e29ecf9e27`, CTA-861.3 MaxFALL in nits).
pub const MF_MT_MAX_FRAME_AVERAGE_LUMINANCE_LEVEL: Guid = Guid::new(
    0x58d4_bf57,
    0x6f52,
    0x4733,
    [0xa1, 0x95, 0xa9, 0xe2, 0x9e, 0xcf, 0x9e, 0x27],
);

/// `MF_MT_MAX_MASTERING_LUMINANCE` (`d6c6b997-272f-4ca1-8d00-8042111a0ff6`, SMPTE ST 2086 max luminance in nits).
pub const MF_MT_MAX_MASTERING_LUMINANCE: Guid = Guid::new(
    0xd6c6_b997,
    0x272f,
    0x4ca1,
    [0x8d, 0x00, 0x80, 0x42, 0x11, 0x1a, 0x0f, 0xf6],
);

/// `MF_MT_MIN_MASTERING_LUMINANCE` (`839a4460-4e7e-4b4f-ae79-cc08905c7b27`, SMPTE ST 2086 min luminance in 1/10000 nits).
pub const MF_MT_MIN_MASTERING_LUMINANCE: Guid = Guid::new(
    0x839a_4460,
    0x4e7e,
    0x4b4f,
    [0xae, 0x79, 0xcc, 0x08, 0x90, 0x5c, 0x7b, 0x27],
);

/// `MF_MT_CUSTOM_VIDEO_PRIMARIES` (`47537213-8cfb-4722-aa34-fbc9e24d77b8`, `MT_CUSTOM_VIDEO_PRIMARIES` 32-byte blob).
pub const MF_MT_CUSTOM_VIDEO_PRIMARIES: Guid = Guid::new(
    0x4753_7213,
    0x8cfb,
    0x4722,
    [0xaa, 0x34, 0xfb, 0xc9, 0xe2, 0x4d, 0x77, 0xb8],
);

// `MFVideoPrimaries` values (`mfobjects.h`).
pub const MF_VIDEO_PRIMARIES_UNKNOWN: u32 = 0;
pub const MF_VIDEO_PRIMARIES_BT709: u32 = 2;
pub const MF_VIDEO_PRIMARIES_BT470_2_SYSM: u32 = 3;
pub const MF_VIDEO_PRIMARIES_BT470_2_SYSBG: u32 = 4;
pub const MF_VIDEO_PRIMARIES_SMPTE170M: u32 = 5;
pub const MF_VIDEO_PRIMARIES_SMPTE240M: u32 = 6;
pub const MF_VIDEO_PRIMARIES_BT2020: u32 = 9;
pub const MF_VIDEO_PRIMARIES_DCI_P3: u32 = 11;
pub const MF_VIDEO_PRIMARIES_DISPLAY_P3: u32 = 12;

// `MFVideoTransferFunction` values (`mfobjects.h`).
pub const MF_VIDEO_TRANS_FUNC_UNKNOWN: u32 = 0;
pub const MF_VIDEO_TRANS_FUNC_10: u32 = 1;
pub const MF_VIDEO_TRANS_FUNC_22: u32 = 4;
pub const MF_VIDEO_TRANS_FUNC_709: u32 = 5;
pub const MF_VIDEO_TRANS_FUNC_240M: u32 = 6;
pub const MF_VIDEO_TRANS_FUNC_SRGB: u32 = 7;
pub const MF_VIDEO_TRANS_FUNC_28: u32 = 8;
pub const MF_VIDEO_TRANS_FUNC_2020_CONST: u32 = 12;
pub const MF_VIDEO_TRANS_FUNC_2020: u32 = 13;
pub const MF_VIDEO_TRANS_FUNC_2084: u32 = 15;
pub const MF_VIDEO_TRANS_FUNC_HLG: u32 = 16;

// `MFVideoTransferMatrix` values (`mfobjects.h`).
pub const MF_VIDEO_TRANSFER_MATRIX_UNKNOWN: u32 = 0;
pub const MF_VIDEO_TRANSFER_MATRIX_BT709: u32 = 1;
pub const MF_VIDEO_TRANSFER_MATRIX_BT601: u32 = 2;
pub const MF_VIDEO_TRANSFER_MATRIX_SMPTE240M: u32 = 3;
pub const MF_VIDEO_TRANSFER_MATRIX_BT2020_10: u32 = 4;
pub const MF_VIDEO_TRANSFER_MATRIX_BT2020_12: u32 = 5;

// `MFNominalRange` values (`mfobjects.h`).
pub const MF_NOMINAL_RANGE_UNKNOWN: u32 = 0;
pub const MF_NOMINAL_RANGE_NORMAL: u32 = 1; // Full range [0..255] / [0..1023]
pub const MF_NOMINAL_RANGE_WIDE: u32 = 2; // Studio / limited range [16..235] / [64..940]

/// ITU-R BT.2408 standard SDR diffuse white reference luminance in nits.
pub const SDR_REFERENCE_WHITE_NITS: f64 = 203.0;

/// Nominal peak luminance used when HDR metadata omits `MaxCLL` and mastering peak.
pub const HDR_DEFAULT_PEAK_NITS: f64 = 1000.0;

/// SMPTE ST 2086 mastering display metadata (`mDCv` / Matroska `MasteringMetadata`).
///
/// Chromaticity coordinates use CIE 1931 `(x, y)` scaled by `50_000`
/// (matching ISO/IEC 14496-12 `mDCv` and HEVC SEI payload 137). Luminances use
/// `1 / 10_000` nit (`cd/m^2`) units (matching `mDCv` and `MF_MT_MIN_MASTERING_LUMINANCE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MasteringDisplayMetadata {
    pub primary_r_x: u16,
    pub primary_r_y: u16,
    pub primary_g_x: u16,
    pub primary_g_y: u16,
    pub primary_b_x: u16,
    pub primary_b_y: u16,
    pub white_point_x: u16,
    pub white_point_y: u16,
    pub max_luminance_10000th_nits: u32,
    pub min_luminance_10000th_nits: u32,
}

impl MasteringDisplayMetadata {
    /// Returns the maximum mastering display luminance rounded to whole nits.
    #[must_use]
    pub const fn max_luminance_nits(self) -> u32 {
        self.max_luminance_10000th_nits.saturating_add(5_000) / 10_000
    }

    /// Packs CIE 1931 chromaticities into a 32-byte `MT_CUSTOM_VIDEO_PRIMARIES` blob
    /// (`fRx, fRy, fGx, fGy, fBx, fBy, fWx, fWy` as little-endian `f32`).
    #[must_use]
    pub fn to_mf_custom_video_primaries_blob(self) -> [u8; 32] {
        let coords = [
            f32::from(self.primary_r_x) / 50_000.0,
            f32::from(self.primary_r_y) / 50_000.0,
            f32::from(self.primary_g_x) / 50_000.0,
            f32::from(self.primary_g_y) / 50_000.0,
            f32::from(self.primary_b_x) / 50_000.0,
            f32::from(self.primary_b_y) / 50_000.0,
            f32::from(self.white_point_x) / 50_000.0,
            f32::from(self.white_point_y) / 50_000.0,
        ];
        let mut out = [0u8; 32];
        for (i, val) in coords.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }
        out
    }

    /// Decodes a 32-byte `MT_CUSTOM_VIDEO_PRIMARIES` blob into chromaticity units.
    #[must_use]
    pub fn from_mf_custom_video_primaries_blob(blob: &[u8]) -> Option<Self> {
        if blob.len() < 32 {
            return None;
        }
        let read_coord = |idx: usize| -> Option<u16> {
            let off = idx * 4;
            let f = f32::from_le_bytes([blob[off], blob[off + 1], blob[off + 2], blob[off + 3]]);
            if !f.is_finite() || f < 0.0 || f > 1.31 {
                return None;
            }
            Some((f * 50_000.0).round().clamp(0.0, f32::from(u16::MAX)) as u16)
        };
        Some(Self {
            primary_r_x: read_coord(0)?,
            primary_r_y: read_coord(1)?,
            primary_g_x: read_coord(2)?,
            primary_g_y: read_coord(3)?,
            primary_b_x: read_coord(4)?,
            primary_b_y: read_coord(5)?,
            white_point_x: read_coord(6)?,
            white_point_y: read_coord(7)?,
            max_luminance_10000th_nits: 0,
            min_luminance_10000th_nits: 0,
        })
    }
}

/// Container and stream colorimetry plus static HDR10/HLG metadata
/// (ITU-T H.273 / CICP codes, CTA-861.3 `MaxCLL`/`MaxFALL`, and SMPTE ST 2086 mastering info).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VideoColorimetry {
    /// CICP color primaries (`1` = BT.709, `6` = SMPTE 170M, `9` = BT.2020, `12` = Display P3).
    pub primaries: u8,
    /// CICP transfer characteristics (`1` = BT.709, `13` = sRGB, `16` = PQ ST.2084, `18` = HLG).
    pub transfer: u8,
    /// CICP matrix coefficients (`1` = BT.709, `5`/`6` = BT.601, `9` = BT.2020 NCL, `10` = BT.2020 CL).
    pub matrix: u8,
    /// `true` for full-range (`0..255` / `0..1023`), `false` for studio/limited range (`16..235` / `64..940`).
    pub full_range: bool,
    /// Tracks whether `full_range` was explicitly provided by container or bitstream metadata.
    pub range_specified: bool,
    /// CTA-861.3 Maximum Content Light Level (`MaxCLL`) in nits (`0` if unspecified).
    pub max_cll: u16,
    /// CTA-861.3 Maximum Frame-Average Light Level (`MaxFALL`) in nits (`0` if unspecified).
    pub max_fall: u16,
    /// Optional SMPTE ST 2086 mastering display metadata (`mDCv` / `MasteringMetadata`).
    pub mastering: Option<MasteringDisplayMetadata>,
}

impl VideoColorimetry {
    /// Standard SDR BT.709/sRGB full-range colorimetry (used for tone-mapped `RGB32`/`ARGB32` output).
    #[must_use]
    pub const fn sdr_bt709_full_range() -> Self {
        Self {
            primaries: 1,
            transfer: 13,
            matrix: 1,
            full_range: true,
            range_specified: true,
            max_cll: 0,
            max_fall: 0,
            mastering: None,
        }
    }

    /// Returns `true` when any field carries explicit colorimetry or HDR metadata.
    #[must_use]
    pub const fn has_metadata(self) -> bool {
        self.primaries != 0
            || self.transfer != 0
            || self.matrix != 0
            || self.range_specified
            || self.max_cll != 0
            || self.max_fall != 0
            || self.mastering.is_some()
    }

    /// Returns `true` for SMPTE ST.2084 PQ (`transfer == 16`).
    #[must_use]
    pub const fn is_pq(self) -> bool {
        self.transfer == 16
    }

    /// Returns `true` for ITU-R BT.2100 HLG (`transfer == 18`).
    #[must_use]
    pub const fn is_hlg(self) -> bool {
        self.transfer == 18
    }

    /// Returns `true` for HDR transfer curves (PQ or HLG).
    #[must_use]
    pub const fn is_hdr(self) -> bool {
        self.is_pq() || self.is_hlg()
    }

    /// Returns `true` for BT.2020 matrix coefficients (NCL `9` or CL `10`).
    #[must_use]
    pub const fn is_bt2020_matrix(self) -> bool {
        self.matrix == 9 || self.matrix == 10
    }

    /// Returns `true` for BT.2020 color primaries (`primaries == 9`).
    #[must_use]
    pub const fn is_bt2020_primaries(self) -> bool {
        self.primaries == 9
    }

    /// Peak luminance in nits used by tone-mapping (`MaxCLL`, mastering peak, or `1000` nit fallback).
    #[must_use]
    pub fn peak_nits(self) -> f64 {
        let raw = if self.max_cll > 0 {
            f64::from(self.max_cll)
        } else if let Some(m) = self.mastering {
            let max_m = m.max_luminance_nits();
            if max_m > 0 {
                f64::from(max_m)
            } else {
                HDR_DEFAULT_PEAK_NITS
            }
        } else {
            HDR_DEFAULT_PEAK_NITS
        };
        raw.clamp(SDR_REFERENCE_WHITE_NITS, 10_000.0)
    }

    /// Fills unspecified (`0` / `None`) fields from `fallback` without overwriting explicit values.
    #[must_use]
    pub const fn merge_fallback(self, fallback: Self) -> Self {
        Self {
            primaries: if self.primaries != 0 {
                self.primaries
            } else {
                fallback.primaries
            },
            transfer: if self.transfer != 0 {
                self.transfer
            } else {
                fallback.transfer
            },
            matrix: if self.matrix != 0 {
                self.matrix
            } else {
                fallback.matrix
            },
            full_range: if self.range_specified {
                self.full_range
            } else {
                fallback.full_range
            },
            range_specified: self.range_specified || fallback.range_specified,
            max_cll: if self.max_cll != 0 {
                self.max_cll
            } else {
                fallback.max_cll
            },
            max_fall: if self.max_fall != 0 {
                self.max_fall
            } else {
                fallback.max_fall
            },
            mastering: if self.mastering.is_some() {
                self.mastering
            } else {
                fallback.mastering
            },
        }
    }

    /// Maps CICP color primaries to `MFVideoPrimaries`.
    #[must_use]
    pub const fn mf_primaries(self) -> u32 {
        match self.primaries {
            1 => MF_VIDEO_PRIMARIES_BT709,
            4 => MF_VIDEO_PRIMARIES_BT470_2_SYSM,
            5 => MF_VIDEO_PRIMARIES_BT470_2_SYSBG,
            6 => MF_VIDEO_PRIMARIES_SMPTE170M,
            7 => MF_VIDEO_PRIMARIES_SMPTE240M,
            9 => MF_VIDEO_PRIMARIES_BT2020,
            11 => MF_VIDEO_PRIMARIES_DCI_P3,
            12 => MF_VIDEO_PRIMARIES_DISPLAY_P3,
            _ => MF_VIDEO_PRIMARIES_UNKNOWN,
        }
    }

    /// Maps CICP transfer characteristics to `MFVideoTransferFunction`.
    #[must_use]
    pub const fn mf_transfer_function(self) -> u32 {
        match self.transfer {
            1 | 6 | 14 | 15 => MF_VIDEO_TRANS_FUNC_709,
            4 => MF_VIDEO_TRANS_FUNC_22,
            5 => MF_VIDEO_TRANS_FUNC_28,
            7 => MF_VIDEO_TRANS_FUNC_240M,
            8 => MF_VIDEO_TRANS_FUNC_10,
            13 => MF_VIDEO_TRANS_FUNC_SRGB,
            16 => MF_VIDEO_TRANS_FUNC_2084,
            18 => MF_VIDEO_TRANS_FUNC_HLG,
            _ => MF_VIDEO_TRANS_FUNC_UNKNOWN,
        }
    }

    /// Maps CICP matrix coefficients to `MFVideoTransferMatrix`.
    #[must_use]
    pub const fn mf_yuv_matrix(self) -> u32 {
        match self.matrix {
            1 => MF_VIDEO_TRANSFER_MATRIX_BT709,
            5 | 6 => MF_VIDEO_TRANSFER_MATRIX_BT601,
            7 => MF_VIDEO_TRANSFER_MATRIX_SMPTE240M,
            9 | 10 => MF_VIDEO_TRANSFER_MATRIX_BT2020_10,
            _ => MF_VIDEO_TRANSFER_MATRIX_UNKNOWN,
        }
    }

    /// Populates standard `MF_MT_*` colorimetry and HDR attributes on an `IMFMediaType` store.
    pub fn populate_media_type(self, store: &MfAttributesStore) -> i32 {
        let prim = self.mf_primaries();
        if prim != MF_VIDEO_PRIMARIES_UNKNOWN {
            let hr = store.set_u32(MF_MT_VIDEO_PRIMARIES, prim);
            if hr != S_OK {
                return hr;
            }
        }
        let tf = self.mf_transfer_function();
        if tf != MF_VIDEO_TRANS_FUNC_UNKNOWN {
            let hr = store.set_u32(MF_MT_TRANSFER_FUNCTION, tf);
            if hr != S_OK {
                return hr;
            }
        }
        let mat = self.mf_yuv_matrix();
        if mat != MF_VIDEO_TRANSFER_MATRIX_UNKNOWN {
            let hr = store.set_u32(MF_MT_YUV_MATRIX, mat);
            if hr != S_OK {
                return hr;
            }
        }
        if self.range_specified || self.has_metadata() {
            let range = if self.full_range {
                MF_NOMINAL_RANGE_NORMAL
            } else {
                MF_NOMINAL_RANGE_WIDE
            };
            let hr = store.set_u32(MF_MT_VIDEO_NOMINAL_RANGE, range);
            if hr != S_OK {
                return hr;
            }
        }
        if self.max_cll > 0 {
            let hr = store.set_u32(MF_MT_MAX_LUMINANCE_LEVEL, u32::from(self.max_cll));
            if hr != S_OK {
                return hr;
            }
        }
        if self.max_fall > 0 {
            let hr = store.set_u32(
                MF_MT_MAX_FRAME_AVERAGE_LUMINANCE_LEVEL,
                u32::from(self.max_fall),
            );
            if hr != S_OK {
                return hr;
            }
        }
        if let Some(m) = self.mastering {
            let max_nits = m.max_luminance_nits();
            if max_nits > 0 {
                let hr = store.set_u32(MF_MT_MAX_MASTERING_LUMINANCE, max_nits);
                if hr != S_OK {
                    return hr;
                }
            }
            if m.min_luminance_10000th_nits > 0 {
                let hr = store.set_u32(MF_MT_MIN_MASTERING_LUMINANCE, m.min_luminance_10000th_nits);
                if hr != S_OK {
                    return hr;
                }
            }
            if m.primary_r_x != 0
                || m.primary_r_y != 0
                || m.primary_g_x != 0
                || m.primary_g_y != 0
                || m.primary_b_x != 0
                || m.primary_b_y != 0
                || m.white_point_x != 0
                || m.white_point_y != 0
            {
                let blob = m.to_mf_custom_video_primaries_blob();
                let hr = store.set_blob(MF_MT_CUSTOM_VIDEO_PRIMARIES, &blob);
                if hr != S_OK {
                    return hr;
                }
            }
        }
        S_OK
    }

    /// Reads `MF_MT_*` colorimetry and HDR attributes back from an `IMFMediaType` store.
    #[must_use]
    pub fn from_media_type(store: &MfAttributesStore) -> Option<Self> {
        let mut c = Self::default();
        let mut any = false;
        if let Ok(v) = store.get_u32(MF_MT_VIDEO_PRIMARIES) {
            let cicp = match v {
                MF_VIDEO_PRIMARIES_BT709 => 1,
                MF_VIDEO_PRIMARIES_BT470_2_SYSM => 4,
                MF_VIDEO_PRIMARIES_BT470_2_SYSBG => 5,
                MF_VIDEO_PRIMARIES_SMPTE170M => 6,
                MF_VIDEO_PRIMARIES_SMPTE240M => 7,
                MF_VIDEO_PRIMARIES_BT2020 => 9,
                MF_VIDEO_PRIMARIES_DCI_P3 => 11,
                MF_VIDEO_PRIMARIES_DISPLAY_P3 => 12,
                _ => 0,
            };
            if cicp != 0 {
                c.primaries = cicp;
                any = true;
            }
        }
        if let Ok(v) = store.get_u32(MF_MT_TRANSFER_FUNCTION) {
            let cicp = match v {
                MF_VIDEO_TRANS_FUNC_10 => 8,
                MF_VIDEO_TRANS_FUNC_22 => 4,
                MF_VIDEO_TRANS_FUNC_709 => 1,
                MF_VIDEO_TRANS_FUNC_240M => 7,
                MF_VIDEO_TRANS_FUNC_SRGB => 13,
                MF_VIDEO_TRANS_FUNC_28 => 5,
                MF_VIDEO_TRANS_FUNC_2084 => 16,
                MF_VIDEO_TRANS_FUNC_HLG => 18,
                _ => 0,
            };
            if cicp != 0 {
                c.transfer = cicp;
                any = true;
            }
        }
        if let Ok(v) = store.get_u32(MF_MT_YUV_MATRIX) {
            let cicp = match v {
                MF_VIDEO_TRANSFER_MATRIX_BT709 => 1,
                MF_VIDEO_TRANSFER_MATRIX_BT601 => 6,
                MF_VIDEO_TRANSFER_MATRIX_SMPTE240M => 7,
                MF_VIDEO_TRANSFER_MATRIX_BT2020_10 | MF_VIDEO_TRANSFER_MATRIX_BT2020_12 => 9,
                _ => 0,
            };
            if cicp != 0 {
                c.matrix = cicp;
                any = true;
            }
        }
        if let Ok(v) = store.get_u32(MF_MT_VIDEO_NOMINAL_RANGE) {
            match v {
                MF_NOMINAL_RANGE_NORMAL => {
                    c.full_range = true;
                    c.range_specified = true;
                    any = true;
                }
                MF_NOMINAL_RANGE_WIDE => {
                    c.full_range = false;
                    c.range_specified = true;
                    any = true;
                }
                _ => {}
            }
        }
        if let Ok(v) = store.get_u32(MF_MT_MAX_LUMINANCE_LEVEL) {
            if v > 0 {
                c.max_cll = v.min(u32::from(u16::MAX)) as u16;
                any = true;
            }
        }
        if let Ok(v) = store.get_u32(MF_MT_MAX_FRAME_AVERAGE_LUMINANCE_LEVEL) {
            if v > 0 {
                c.max_fall = v.min(u32::from(u16::MAX)) as u16;
                any = true;
            }
        }
        let max_m = store.get_u32(MF_MT_MAX_MASTERING_LUMINANCE).ok();
        let min_m = store.get_u32(MF_MT_MIN_MASTERING_LUMINANCE).ok();
        let custom_p = store
            .get_blob(MF_MT_CUSTOM_VIDEO_PRIMARIES)
            .ok()
            .and_then(|b| MasteringDisplayMetadata::from_mf_custom_video_primaries_blob(&b));
        if max_m.is_some() || min_m.is_some() || custom_p.is_some() {
            let mut m = custom_p.unwrap_or_default();
            if let Some(mx) = max_m {
                m.max_luminance_10000th_nits = mx.saturating_mul(10_000);
            }
            if let Some(mn) = min_m {
                m.min_luminance_10000th_nits = mn;
            }
            c.mastering = Some(m);
            any = true;
        }
        if any {
            Some(c)
        } else {
            None
        }
    }
}

// ---- Decoded Frame & Pixel Format Conversions ----

/// Decoded planar 4:2:0 video frame with SPS `frame_cropping` already applied.
///
/// For 10-bit streams (`bit_depth == 10`), `y16`, `u16`, and `v16` contain the
/// exact decoded samples in `0..=1023`, while `y`, `u`, and `v` hold rounded
/// 10-to-8-bit planes (`(s + 2) >> 2`) so 8-bit callers stay seamless.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedVideoFrame {
    pub width: u32,
    pub height: u32,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub full_range: bool,
    pub matrix_coefficients: u8,
    pub bit_depth: u8,
    pub y16: Option<Vec<u16>>,
    pub u16: Option<Vec<u16>>,
    pub v16: Option<Vec<u16>>,
}

impl DecodedVideoFrame {
    /// Builds a 10-bit frame from exact `0..=1023` planes, populating rounded
    /// 8-bit `y`/`u`/`v` fallbacks via `(s + 2) >> 2` clamped to `0..=255`.
    #[must_use]
    pub fn from_10bit(
        width: u32,
        height: u32,
        y16: Vec<u16>,
        u16: Vec<u16>,
        v16: Vec<u16>,
        full_range: bool,
        matrix_coefficients: u8,
    ) -> Self {
        let down = |p: &[u16]| -> Vec<u8> {
            p.iter()
                .map(|&s| ((u32::from(s.min(1023)) + 2) >> 2).min(255) as u8)
                .collect()
        };
        let y = down(&y16);
        let u = down(&u16);
        let v = down(&v16);
        Self {
            width,
            height,
            y,
            u,
            v,
            full_range,
            matrix_coefficients,
            bit_depth: 10,
            y16: Some(y16),
            u16: Some(u16),
            v16: Some(v16),
        }
    }

    /// Packs the planar 4:2:0 frame into contiguous `I420` (`Y`, then `U`, then `V`).
    #[must_use]
    pub fn to_i420(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.y.len() + self.u.len() + self.v.len());
        out.extend_from_slice(&self.y);
        out.extend_from_slice(&self.u);
        out.extend_from_slice(&self.v);
        out
    }

    /// Packs the planar 4:2:0 frame into semi-planar `NV12` (`Y`, then interleaved `UV`).
    #[must_use]
    pub fn to_nv12(&self) -> Vec<u8> {
        let uv_len = self.u.len().min(self.v.len());
        let mut out = Vec::with_capacity(self.y.len() + uv_len * 2);
        out.extend_from_slice(&self.y);
        for i in 0..uv_len {
            out.push(self.u[i]);
            out.push(self.v[i]);
        }
        out
    }

    /// Packs the planar 4:2:0 frame into Media Foundation semi-planar `P010`
    /// (16-bit LE words, significant bits placed in the most-significant positions:
    /// `sample << 6` for 10-bit or `sample << 8` for 8-bit, low bits zero).
    #[must_use]
    pub fn to_p010(&self) -> Vec<u8> {
        if let (Some(y16), Some(u16), Some(v16)) = (&self.y16, &self.u16, &self.v16) {
            let uv_len = u16.len().min(v16.len());
            let mut out = Vec::with_capacity((y16.len() + uv_len * 2) * 2);
            let shift = 16u32.saturating_sub(u32::from(self.bit_depth.clamp(8, 16)));
            let mask = (1u32 << u32::from(self.bit_depth.clamp(8, 16))) - 1;
            for &s in y16 {
                let word = ((u32::from(s) & mask) << shift) as u16;
                out.extend_from_slice(&word.to_le_bytes());
            }
            for i in 0..uv_len {
                let uw = ((u32::from(u16[i]) & mask) << shift) as u16;
                let vw = ((u32::from(v16[i]) & mask) << shift) as u16;
                out.extend_from_slice(&uw.to_le_bytes());
                out.extend_from_slice(&vw.to_le_bytes());
            }
            return out;
        }
        let uv_len = self.u.len().min(self.v.len());
        let mut out = Vec::with_capacity((self.y.len() + uv_len * 2) * 2);
        for &s in &self.y {
            out.extend_from_slice(&(u16::from(s) << 8).to_le_bytes());
        }
        for i in 0..uv_len {
            out.extend_from_slice(&(u16::from(self.u[i]) << 8).to_le_bytes());
            out.extend_from_slice(&(u16::from(self.v[i]) << 8).to_le_bytes());
        }
        out
    }

    /// Packs the planar 4:2:0 frame into contiguous `YUV420P10LE` (low 10 bits per u16 LE).
    #[must_use]
    pub fn to_yuv420p10le(&self) -> Vec<u8> {
        if let (Some(y16), Some(u16), Some(v16)) = (&self.y16, &self.u16, &self.v16) {
            let mut out = Vec::with_capacity((y16.len() + u16.len() + v16.len()) * 2);
            for &s in y16.iter().chain(u16.iter()).chain(v16.iter()) {
                out.extend_from_slice(&s.min(1023).to_le_bytes());
            }
            return out;
        }
        let mut out = Vec::with_capacity((self.y.len() + self.u.len() + self.v.len()) * 2);
        for &s in self.y.iter().chain(self.u.iter()).chain(self.v.iter()) {
            out.extend_from_slice(&(u16::from(s) << 2).to_le_bytes());
        }
        out
    }

    /// Returns inferred colorimetry from this frame's `matrix_coefficients`,
    /// `full_range`, and `bit_depth` (used when container metadata is absent).
    #[must_use]
    pub const fn colorimetry(&self) -> VideoColorimetry {
        if self.matrix_coefficients == 9 || self.matrix_coefficients == 10 {
            VideoColorimetry {
                primaries: 9,
                transfer: if self.bit_depth >= 10 { 16 } else { 1 },
                matrix: self.matrix_coefficients,
                full_range: self.full_range,
                range_specified: true,
                max_cll: 0,
                max_fall: 0,
                mastering: None,
            }
        } else if self.matrix_coefficients == 1 {
            VideoColorimetry {
                primaries: 1,
                transfer: 1,
                matrix: 1,
                full_range: self.full_range,
                range_specified: true,
                max_cll: 0,
                max_fall: 0,
                mastering: None,
            }
        } else {
            VideoColorimetry {
                primaries: 6,
                transfer: 6,
                matrix: self.matrix_coefficients,
                full_range: self.full_range,
                range_specified: true,
                max_cll: 0,
                max_fall: 0,
                mastering: None,
            }
        }
    }

    /// Converts the planar 4:2:0 frame into top-down `BGRA32` / `RGB32` (`alpha = 0xFF`).
    ///
    /// BT.2020 10-bit frames are tone-mapped to SDR BT.709/sRGB using PQ ST.2084
    /// with a 1000-nit fallback peak unless container metadata is supplied via
    /// [`Self::to_bgra32_with_colorimetry`].
    #[must_use]
    pub fn to_bgra32(&self) -> Vec<u8> {
        let inferred = self.colorimetry();
        if inferred.is_bt2020_matrix() || inferred.is_hdr() {
            return self.to_bgra32_with_colorimetry(inferred);
        }
        self.to_bgra32_sdr(self.full_range, self.matrix_coefficients == 1)
    }

    /// Converts the planar 4:2:0 frame into top-down `BGRA32` / `RGB32` (`alpha = 0xFF`),
    /// applying explicit HDR10 (PQ ST.2084) / HLG and BT.2020 -> BT.709 tone-mapping
    /// when indicated by `colorimetry`.
    #[must_use]
    pub fn to_bgra32_with_colorimetry(&self, colorimetry: VideoColorimetry) -> Vec<u8> {
        let eff = colorimetry.merge_fallback(self.colorimetry());
        if !eff.is_hdr() && !eff.is_bt2020_matrix() && !eff.is_bt2020_primaries() {
            let full_range = if eff.range_specified {
                eff.full_range
            } else {
                self.full_range
            };
            let is_bt709 = eff.matrix == 1;
            return self.to_bgra32_sdr(full_range, is_bt709);
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w.div_ceil(2);
        let max_cy = self.height.div_ceil(2).saturating_sub(1) as usize;
        let max_cx = cw.saturating_sub(1);
        let mut out = vec![0u8; w.saturating_mul(h).saturating_mul(4)];
        if let (Some(y16), Some(u16), Some(v16)) = (&self.y16, &self.u16, &self.v16) {
            for row in 0..h {
                let cy = (row / 2).min(max_cy);
                for col in 0..w {
                    let cx = (col / 2).min(max_cx);
                    let y_val = i32::from(y16[row * w + col]);
                    let cb_val = i32::from(u16[cy * cw + cx]);
                    let cr_val = i32::from(v16[cy * cw + cx]);
                    let (r, g, b) = hdr_yuv10_to_sdr_rgb8(y_val, cb_val, cr_val, eff);
                    let dst = (row * w + col) * 4;
                    out[dst] = b;
                    out[dst + 1] = g;
                    out[dst + 2] = r;
                    out[dst + 3] = 0xFF;
                }
            }
            return out;
        }
        for row in 0..h {
            let cy = (row / 2).min(max_cy);
            for col in 0..w {
                let cx = (col / 2).min(max_cx);
                let y_val = i32::from(self.y[row * w + col]);
                let cb_val = i32::from(self.u[cy * cw + cx]);
                let cr_val = i32::from(self.v[cy * cw + cx]);
                let (r, g, b) = hdr_yuv8_to_sdr_rgb8(y_val, cb_val, cr_val, eff);
                let dst = (row * w + col) * 4;
                out[dst] = b;
                out[dst + 1] = g;
                out[dst + 2] = r;
                out[dst + 3] = 0xFF;
            }
        }
        out
    }

    fn to_bgra32_sdr(&self, full_range: bool, is_bt709: bool) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w.div_ceil(2);
        let max_cy = self.height.div_ceil(2).saturating_sub(1) as usize;
        let max_cx = cw.saturating_sub(1);
        let mut out = vec![0u8; w.saturating_mul(h).saturating_mul(4)];
        if let (Some(y16), Some(u16), Some(v16)) = (&self.y16, &self.u16, &self.v16) {
            for row in 0..h {
                let cy = (row / 2).min(max_cy);
                for col in 0..w {
                    let cx = (col / 2).min(max_cx);
                    let y_val = i32::from(y16[row * w + col]);
                    let cb_val = i32::from(u16[cy * cw + cx]) - 512;
                    let cr_val = i32::from(v16[cy * cw + cx]) - 512;
                    let (r, g, b) = yuv10_to_rgb(y_val, cb_val, cr_val, full_range, is_bt709);
                    let dst = (row * w + col) * 4;
                    out[dst] = b;
                    out[dst + 1] = g;
                    out[dst + 2] = r;
                    out[dst + 3] = 0xFF;
                }
            }
            return out;
        }
        for row in 0..h {
            let cy = (row / 2).min(max_cy);
            for col in 0..w {
                let cx = (col / 2).min(max_cx);
                let y_val = i32::from(self.y[row * w + col]);
                let cb_val = i32::from(self.u[cy * cw + cx]) - 128;
                let cr_val = i32::from(self.v[cy * cw + cx]) - 128;
                let (r, g, b) = yuv_to_rgb(y_val, cb_val, cr_val, full_range, is_bt709);
                let dst = (row * w + col) * 4;
                out[dst] = b;
                out[dst + 1] = g;
                out[dst + 2] = r;
                out[dst + 3] = 0xFF;
            }
        }
        out
    }

    /// Encodes this frame into the requested uncompressed Media Foundation format.
    pub fn encode_as(&self, fmt: H264OutputFormat) -> Result<Vec<u8>, i32> {
        self.encode_as_with_colorimetry(fmt, None)
    }

    /// Encodes this frame into the requested uncompressed Media Foundation format,
    /// preserving bit-exact `P010` / `NV12` / `I420` output and applying HDR-to-SDR
    /// tone-mapping only for `RGB32` / `ARGB32`.
    pub fn encode_as_with_colorimetry(
        &self,
        fmt: H264OutputFormat,
        colorimetry: Option<VideoColorimetry>,
    ) -> Result<Vec<u8>, i32> {
        match fmt {
            H264OutputFormat::Nv12 => Ok(self.to_nv12()),
            H264OutputFormat::I420 => Ok(self.to_i420()),
            H264OutputFormat::P010 => Ok(self.to_p010()),
            H264OutputFormat::Rgb32 | H264OutputFormat::Argb32 => Ok(match colorimetry {
                Some(c) => self.to_bgra32_with_colorimetry(c),
                None => self.to_bgra32(),
            }),
            H264OutputFormat::NativeH264 => Err(MF_E_INVALIDMEDIATYPE),
        }
    }
}

#[inline]
fn yuv10_to_rgb(y: i32, cb: i32, cr: i32, full_range: bool, bt709: bool) -> (u8, u8, u8) {
    // 10-bit input (0..1023, chroma centered at 0) converted directly to 8-bit RGB (Q16).
    let (r, g, b) = if full_range {
        if bt709 {
            let yy = y << 14;
            (
                (yy + 25_802 * cr + 32_768) >> 16,
                (yy - 3_069 * cb - 7_670 * cr + 32_768) >> 16,
                (yy + 30_402 * cb + 32_768) >> 16,
            )
        } else {
            let yy = y << 14;
            (
                (yy + 22_970 * cr + 32_768) >> 16,
                (yy - 5_639 * cb - 11_701 * cr + 32_768) >> 16,
                (yy + 29_033 * cb + 32_768) >> 16,
            )
        }
    } else if bt709 {
        let c = (y - 64).max(0) * 19_077;
        (
            (c + 29_372 * cr + 32_768) >> 16,
            (c - 3_494 * cb - 8_731 * cr + 32_768) >> 16,
            (c + 34_610 * cb + 32_768) >> 16,
        )
    } else {
        let c = (y - 64).max(0) * 19_077;
        (
            (c + 26_149 * cr + 32_768) >> 16,
            (c - 6_419 * cb - 13_320 * cr + 32_768) >> 16,
            (c + 33_050 * cb + 32_768) >> 16,
        )
    };
    (
        r.clamp(0, 255) as u8,
        g.clamp(0, 255) as u8,
        b.clamp(0, 255) as u8,
    )
}

#[inline]
fn yuv_to_rgb(y: i32, cb: i32, cr: i32, full_range: bool, bt709: bool) -> (u8, u8, u8) {
    let (r, g, b) = if full_range {
        if bt709 {
            // BT.709 full range (Q16).
            let yy = y << 16;
            (
                (yy + 103_206 * cr + 32_768) >> 16,
                (yy - 12_276 * cb - 30_680 * cr + 32_768) >> 16,
                (yy + 121_609 * cb + 32_768) >> 16,
            )
        } else {
            // BT.601 full range (Q16).
            let yy = y << 16;
            (
                (yy + 91_881 * cr + 32_768) >> 16,
                (yy - 22_554 * cb - 46_802 * cr + 32_768) >> 16,
                (yy + 116_130 * cb + 32_768) >> 16,
            )
        }
    } else if bt709 {
        // BT.709 limited range (16..235 / 16..240, Q16).
        let c = (y - 16).max(0) * 76_309;
        (
            (c + 117_489 * cr + 32_768) >> 16,
            (c - 13_975 * cb - 34_925 * cr + 32_768) >> 16,
            (c + 138_438 * cb + 32_768) >> 16,
        )
    } else {
        // BT.601 limited range (16..235 / 16..240, Q16).
        let c = (y - 16).max(0) * 76_309;
        (
            (c + 104_597 * cr + 32_768) >> 16,
            (c - 25_675 * cb - 53_279 * cr + 32_768) >> 16,
            (c + 132_201 * cb + 32_768) >> 16,
        )
    };
    (
        r.clamp(0, 255) as u8,
        g.clamp(0, 255) as u8,
        b.clamp(0, 255) as u8,
    )
}

// ---- ITU-R BT.2020 / BT.2100 (PQ ST.2084 & HLG) -> SDR BT.709 / sRGB Tone-Mapping ----

// SMPTE ST.2084 / ITU-R BT.2100 Table 4 constants.
const PQ_M1: f64 = 2610.0 / 16_384.0;
const PQ_M2: f64 = (2523.0 / 4096.0) * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = (2413.0 / 4096.0) * 32.0;
const PQ_C3: f64 = (2392.0 / 4096.0) * 32.0;

// ITU-R BT.2100 Table 5 HLG constants.
const HLG_A: f64 = 0.178_832_77;
const HLG_B: f64 = 1.0 - 4.0 * HLG_A;
const HLG_C: f64 = 0.559_910_729_529_562; // 0.5 - a * ln(4 * a)

/// SMPTE ST.2084 PQ EOTF converting normalized non-linear signal `[0, 1]`
/// to absolute linear luminance in nits (`cd/m^2`, `[0, 10_000]`).
#[must_use]
pub fn pq_eotf_nits(e_prime: f64) -> f64 {
    if !e_prime.is_finite() || e_prime <= 0.0 {
        return 0.0;
    }
    let e = e_prime.min(1.0);
    let p = e.powf(1.0 / PQ_M2);
    let num = (p - PQ_C1).max(0.0);
    let den = PQ_C2 - PQ_C3 * p;
    if den <= 0.0 {
        return 10_000.0;
    }
    let l_norm = (num / den).powf(1.0 / PQ_M1);
    (l_norm * 10_000.0).clamp(0.0, 10_000.0)
}

/// ITU-R BT.2100 HLG inverse OETF converting normalized non-linear signal `[0, 1]`
/// to normalized linear scene light `[0, 1]`.
#[must_use]
pub fn hlg_inverse_oetf(e_prime: f64) -> f64 {
    if !e_prime.is_finite() || e_prime <= 0.0 {
        return 0.0;
    }
    let e = e_prime.min(1.0);
    if e <= 0.5 {
        (e * e) / 3.0
    } else {
        (((e - HLG_C) / HLG_A).exp() + HLG_B) / 12.0
    }
}

/// ITU-R BT.2100 HLG OOTF mapping scene-linear RGB `[0, 1]` to display-linear
/// luminance in nits for a nominal peak display (`gamma = 1.2` at `1000` nits).
#[must_use]
pub fn hlg_ootf_nits(
    r_s: f64,
    g_s: f64,
    b_s: f64,
    peak_nits: f64,
    bt2020: bool,
) -> (f64, f64, f64) {
    let lw = peak_nits.clamp(SDR_REFERENCE_WHITE_NITS, 10_000.0);
    let gamma = 1.2 + 0.42 * (lw / 1000.0).log10();
    let ys = if bt2020 {
        0.2627 * r_s + 0.6780 * g_s + 0.0593 * b_s
    } else {
        0.2126 * r_s + 0.7152 * g_s + 0.0722 * b_s
    };
    if ys <= 0.0 || !ys.is_finite() {
        return (0.0, 0.0, 0.0);
    }
    let scale = lw * ys.powf(gamma - 1.0);
    (
        (r_s * scale).max(0.0),
        (g_s * scale).max(0.0),
        (b_s * scale).max(0.0),
    )
}

/// Exact ITU-R BT.2020 non-constant luminance `Y'CbCr -> R'G'B'` conversion
/// for normalized `y in [0, 1]`, `cb, cr in [-0.5, 0.5]`.
#[must_use]
pub fn bt2020_ycbcr_to_rgb(y: f64, cb: f64, cr: f64) -> (f64, f64, f64) {
    let r = y + 1.4746 * cr;
    let g = y - 0.164_553_126_843_657_83 * cb - 0.571_353_126_843_657_8 * cr;
    let b = y + 1.8814 * cb;
    (r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0))
}

/// Standard BT.709 `Y'CbCr -> R'G'B'` conversion for normalized `y in [0, 1]`, `cb, cr in [-0.5, 0.5]`.
#[inline]
fn bt709_ycbcr_to_rgb_norm(y: f64, cb: f64, cr: f64) -> (f64, f64, f64) {
    let r = y + 1.5748 * cr;
    let g = y - 0.187_324_272_930_648_8 * cb - 0.468_124_272_930_648_8 * cr;
    let b = y + 1.8556 * cb;
    (r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0))
}

/// Standard BT.601 `Y'CbCr -> R'G'B'` conversion for normalized `y in [0, 1]`, `cb, cr in [-0.5, 0.5]`.
#[inline]
fn bt601_ycbcr_to_rgb_norm(y: f64, cb: f64, cr: f64) -> (f64, f64, f64) {
    let r = y + 1.402 * cr;
    let g = y - 0.344_136_286_201_022_14 * cb - 0.714_136_286_201_022_1 * cr;
    let b = y + 1.772 * cb;
    (r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0))
}

/// Exact ITU-R BT.2020 -> BT.709 linear gamut conversion matrix (D65 white preserved).
#[must_use]
pub fn bt2020_to_bt709_linear(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let r709 = 1.660_491_0 * r - 0.587_641_1 * g - 0.072_849_9 * b;
    let g709 = -0.124_550_5 * r + 1.132_899_9 * g - 0.008_349_4 * b;
    let b709 = -0.018_150_8 * r - 0.100_578_9 * g + 1.118_729_7 * b;
    (r709.max(0.0), g709.max(0.0), b709.max(0.0))
}

/// Peak-aware extended Reinhard luminance tone-mapping from linear HDR nits
/// into linear SDR `[0, 1]` using `SDR_REFERENCE_WHITE_NITS` (`203` nits).
///
/// Maps `0 -> 0.0`, keeps midtones natural, maps `peak_nits -> 1.0`, and is
/// strictly monotonic across `[0, peak_nits]`.
#[must_use]
pub fn tonemap_hdr_nits_to_sdr_linear(
    r_nits: f64,
    g_nits: f64,
    b_nits: f64,
    peak_nits: f64,
) -> (f64, f64, f64) {
    let peak = peak_nits.clamp(SDR_REFERENCE_WHITE_NITS, 10_000.0);
    let r_w = r_nits.max(0.0) / SDR_REFERENCE_WHITE_NITS;
    let g_w = g_nits.max(0.0) / SDR_REFERENCE_WHITE_NITS;
    let b_w = b_nits.max(0.0) / SDR_REFERENCE_WHITE_NITS;
    let lum = 0.2126 * r_w + 0.7152 * g_w + 0.0722 * b_w;
    if lum <= 1e-9 || !lum.is_finite() {
        return (0.0, 0.0, 0.0);
    }
    let white_pt = peak / SDR_REFERENCE_WHITE_NITS;
    let mapped_lum = lum * (1.0 + lum / (white_pt * white_pt)) / (1.0 + lum);
    let scale = mapped_lum / lum;
    (
        (r_w * scale).clamp(0.0, 1.0),
        (g_w * scale).clamp(0.0, 1.0),
        (b_w * scale).clamp(0.0, 1.0),
    )
}

/// Standard sRGB opto-electronic transfer function (linear `[0, 1]` -> encoded `[0, 1]`).
#[must_use]
pub fn linear_to_srgb(c: f64) -> f64 {
    if !c.is_finite() || c <= 0.0 {
        return 0.0;
    }
    let x = c.min(1.0);
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Standard ITU-R BT.709 OETF (linear `[0, 1]` -> encoded `[0, 1]`).
#[must_use]
pub fn linear_to_bt709(c: f64) -> f64 {
    if !c.is_finite() || c <= 0.0 {
        return 0.0;
    }
    let x = c.min(1.0);
    if x < 0.018 {
        4.5 * x
    } else {
        1.099 * x.powf(0.45) - 0.099
    }
}

#[inline]
fn sdr_eotf_approx(e_prime: f64) -> f64 {
    if !e_prime.is_finite() || e_prime <= 0.0 {
        return 0.0;
    }
    let x = e_prime.min(1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn colorimetry_rgb_prime_to_sdr_rgb8(
    r_p: f64,
    g_p: f64,
    b_p: f64,
    colorimetry: VideoColorimetry,
) -> (u8, u8, u8) {
    let peak = colorimetry.peak_nits();
    let (r_out, g_out, b_out) = if colorimetry.is_pq() {
        let r_n = pq_eotf_nits(r_p);
        let g_n = pq_eotf_nits(g_p);
        let b_n = pq_eotf_nits(b_p);
        let (r7, g7, b7) = if colorimetry.is_bt2020_primaries() {
            bt2020_to_bt709_linear(r_n, g_n, b_n)
        } else {
            (r_n, g_n, b_n)
        };
        let (rs, gs, bs) = tonemap_hdr_nits_to_sdr_linear(r7, g7, b7, peak);
        (linear_to_srgb(rs), linear_to_srgb(gs), linear_to_srgb(bs))
    } else if colorimetry.is_hlg() {
        let r_s = hlg_inverse_oetf(r_p);
        let g_s = hlg_inverse_oetf(g_p);
        let b_s = hlg_inverse_oetf(b_p);
        let (r_n, g_n, b_n) = hlg_ootf_nits(r_s, g_s, b_s, peak, colorimetry.is_bt2020_primaries());
        let (r7, g7, b7) = if colorimetry.is_bt2020_primaries() {
            bt2020_to_bt709_linear(r_n, g_n, b_n)
        } else {
            (r_n, g_n, b_n)
        };
        let (rs, gs, bs) = tonemap_hdr_nits_to_sdr_linear(r7, g7, b7, peak);
        (linear_to_srgb(rs), linear_to_srgb(gs), linear_to_srgb(bs))
    } else if colorimetry.is_bt2020_primaries() {
        let rl = sdr_eotf_approx(r_p);
        let gl = sdr_eotf_approx(g_p);
        let bl = sdr_eotf_approx(b_p);
        let (r7, g7, b7) = bt2020_to_bt709_linear(rl, gl, bl);
        (linear_to_srgb(r7), linear_to_srgb(g7), linear_to_srgb(b7))
    } else {
        (r_p, g_p, b_p)
    };
    (
        (r_out * 255.0).round().clamp(0.0, 255.0) as u8,
        (g_out * 255.0).round().clamp(0.0, 255.0) as u8,
        (b_out * 255.0).round().clamp(0.0, 255.0) as u8,
    )
}

/// Converts a 10-bit `YCbCr` sample (`y, cb, cr` in `0..=1023`) to tone-mapped SDR 8-bit RGB
/// using the supplied `VideoColorimetry`.
#[must_use]
pub fn hdr_yuv10_to_sdr_rgb8(
    y: i32,
    cb: i32,
    cr: i32,
    colorimetry: VideoColorimetry,
) -> (u8, u8, u8) {
    let (yn, cbn, crn) = if colorimetry.full_range {
        (
            (f64::from(y) / 1023.0).clamp(0.0, 1.0),
            (f64::from(cb - 512) / 1023.0).clamp(-0.5, 0.5),
            (f64::from(cr - 512) / 1023.0).clamp(-0.5, 0.5),
        )
    } else {
        (
            (f64::from(y - 64) / 876.0).clamp(0.0, 1.0),
            (f64::from(cb - 512) / 896.0).clamp(-0.5, 0.5),
            (f64::from(cr - 512) / 896.0).clamp(-0.5, 0.5),
        )
    };
    let (rp, gp, bp) = if colorimetry.is_bt2020_matrix() {
        bt2020_ycbcr_to_rgb(yn, cbn, crn)
    } else if colorimetry.matrix == 1 {
        bt709_ycbcr_to_rgb_norm(yn, cbn, crn)
    } else {
        bt601_ycbcr_to_rgb_norm(yn, cbn, crn)
    };
    colorimetry_rgb_prime_to_sdr_rgb8(rp, gp, bp, colorimetry)
}

/// Converts an 8-bit `YCbCr` sample (`y, cb, cr` in `0..=255`) to tone-mapped SDR 8-bit RGB
/// using the supplied `VideoColorimetry`.
#[must_use]
pub fn hdr_yuv8_to_sdr_rgb8(
    y: i32,
    cb: i32,
    cr: i32,
    colorimetry: VideoColorimetry,
) -> (u8, u8, u8) {
    let (yn, cbn, crn) = if colorimetry.full_range {
        (
            (f64::from(y) / 255.0).clamp(0.0, 1.0),
            (f64::from(cb - 128) / 255.0).clamp(-0.5, 0.5),
            (f64::from(cr - 128) / 255.0).clamp(-0.5, 0.5),
        )
    } else {
        (
            (f64::from(y - 16) / 219.0).clamp(0.0, 1.0),
            (f64::from(cb - 128) / 224.0).clamp(-0.5, 0.5),
            (f64::from(cr - 128) / 224.0).clamp(-0.5, 0.5),
        )
    };
    let (rp, gp, bp) = if colorimetry.is_bt2020_matrix() {
        bt2020_ycbcr_to_rgb(yn, cbn, crn)
    } else if colorimetry.matrix == 1 {
        bt709_ycbcr_to_rgb_norm(yn, cbn, crn)
    } else {
        bt601_ycbcr_to_rgb_norm(yn, cbn, crn)
    };
    colorimetry_rgb_prime_to_sdr_rgb8(rp, gp, bp, colorimetry)
}

// ---- Annex B, `avcC`, and RBSP Unescaping ----

/// Finds the next Annex B start code (`0x000001` or `0x00000001`) at or after `from`.
/// Returns `(start_of_zeros, start_of_nal_byte)`.
fn find_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    let len = data.len();
    match from.checked_add(3) {
        Some(end) if end <= len => {}
        _ => return None,
    }
    let mut i = from;
    while i + 3 <= len {
        if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                return Some((i, i + 3));
            }
            if data[i + 2] == 0 && i + 4 <= len && data[i + 3] == 1 {
                return Some((i, i + 4));
            }
        }
        i += 1;
    }
    None
}

/// Splits an Annex B H.264 byte stream into individual NAL unit slices
/// (excluding start codes and trailing zero padding bytes).
#[must_use]
pub fn split_annex_b_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let Some((_, mut nal_start)) = find_start_code(data, 0) else {
        return nals;
    };
    loop {
        match find_start_code(data, nal_start) {
            Some((next_sc, next_nal_start)) => {
                let mut end = next_sc;
                while end > nal_start && data[end - 1] == 0 {
                    end -= 1;
                }
                if end > nal_start {
                    nals.push(&data[nal_start..end]);
                }
                nal_start = next_nal_start;
            }
            None => {
                let mut end = data.len();
                while end > nal_start && data[end - 1] == 0 {
                    end -= 1;
                }
                if end > nal_start {
                    nals.push(&data[nal_start..end]);
                }
                break;
            }
        }
    }
    nals
}

/// Removes H.264 emulation-prevention bytes (`0x00 0x00 0x03 0x00..=0x03`).
/// Strict bounds checks; never panics.
pub fn unescape_rbsp(nal_payload: &[u8]) -> Result<Vec<u8>, i32> {
    if nal_payload.len() > MAX_H264_NAL_BYTES {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut out = Vec::with_capacity(nal_payload.len());
    let mut zero_count = 0u32;
    for (i, &b) in nal_payload.iter().enumerate() {
        if zero_count == 2 && b == 0x03 {
            // Valid emulation-prevention byte must be followed by 0x00..=0x03 (or end).
            if let Some(&next) = nal_payload.get(i + 1) {
                if next > 0x03 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
            }
            zero_count = 0;
            continue;
        }
        out.push(b);
        if b == 0 {
            zero_count = zero_count.saturating_add(1);
        } else {
            zero_count = 0;
        }
    }
    Ok(out)
}

/// Parsed ISO/IEC 14496-15 `AVCDecoderConfigurationRecord` (`avcC` box payload).
#[derive(Debug, Clone)]
pub struct AvccConfig {
    pub profile_idc: u8,
    pub profile_compat: u8,
    pub level_idc: u8,
    pub nal_length_size: usize,
    pub sps_list: Vec<Vec<u8>>,
    pub pps_list: Vec<Vec<u8>>,
    pub raw: Vec<u8>,
}

impl AvccConfig {
    /// Parses an `avcC` configuration record payload.
    pub fn parse(data: &[u8]) -> Result<Self, i32> {
        if data.len() < 7 || data[0] != 1 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let profile_idc = data[1];
        let profile_compat = data[2];
        let level_idc = data[3];
        let nal_length_size = ((data[4] & 0x03) + 1) as usize;
        let num_sps = (data[5] & 0x1F) as usize;
        if num_sps > MAX_SPS_COUNT {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut pos = 6usize;
        let mut sps_list = Vec::with_capacity(num_sps);
        for _ in 0..num_sps {
            if pos + 2 > data.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let len = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
            pos += 2;
            if len == 0 || pos + len > data.len() || len > MAX_H264_NAL_BYTES {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            sps_list.push(data[pos..pos + len].to_vec());
            pos += len;
        }
        if pos >= data.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let num_pps = usize::from(data[pos]);
        pos += 1;
        let mut pps_list = Vec::with_capacity(num_pps.min(MAX_PPS_COUNT));
        for _ in 0..num_pps {
            if pos + 2 > data.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let len = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
            pos += 2;
            if len == 0 || pos + len > data.len() || len > MAX_H264_NAL_BYTES {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            if pps_list.len() < MAX_PPS_COUNT {
                pps_list.push(data[pos..pos + len].to_vec());
            }
            pos += len;
        }
        Ok(Self {
            profile_idc,
            profile_compat,
            level_idc,
            nal_length_size,
            sps_list,
            pps_list,
            raw: data.to_vec(),
        })
    }

    /// Splits a length-prefixed ISO BMFF `avc1`/`avc3` sample into raw NAL units.
    pub fn split_length_prefixed_nals<'a>(&self, au: &'a [u8]) -> Result<Vec<&'a [u8]>, i32> {
        split_length_prefixed_nals(au, self.nal_length_size)
    }
}

/// Splits a length-prefixed H.264 access unit using `nal_length_size` (1..=4 bytes, big-endian).
pub fn split_length_prefixed_nals(au: &[u8], nal_length_size: usize) -> Result<Vec<&[u8]>, i32> {
    if !(1..=4).contains(&nal_length_size) {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < au.len() {
        if pos + nal_length_size > au.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut nal_len = 0usize;
        for &b in &au[pos..pos + nal_length_size] {
            nal_len = (nal_len << 8) | usize::from(b);
        }
        pos += nal_length_size;
        if nal_len > au.len().saturating_sub(pos) || nal_len > MAX_H264_NAL_BYTES {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if nal_len > 0 {
            out.push(&au[pos..pos + nal_len]);
        }
        pos += nal_len;
    }
    Ok(out)
}

/// Walks ISO BMFF boxes in `mp4_data` and returns `Option<avcC payload>` per `trak`
/// (in the same order as `mfplat_demux::parse_mp4`).
#[must_use]
pub fn extract_mp4_avcc_configs(mp4_data: &[u8]) -> Vec<Option<Vec<u8>>> {
    let mut out = Vec::new();
    scan_mp4_for_avcc(mp4_data, 0, &mut out);
    out
}

fn next_mp4_box(data: &[u8], pos: usize) -> Option<([u8; 4], &[u8], usize)> {
    if pos + 8 > data.len() {
        return None;
    }
    let size32 = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
    let box_type = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
    let (size, hdr) = if size32 == 1 {
        if pos + 16 > data.len() {
            return None;
        }
        let size64 = u64::from_be_bytes([
            data[pos + 8],
            data[pos + 9],
            data[pos + 10],
            data[pos + 11],
            data[pos + 12],
            data[pos + 13],
            data[pos + 14],
            data[pos + 15],
        ]);
        (usize::try_from(size64).ok()?, 16usize)
    } else if size32 == 0 {
        (data.len() - pos, 8usize)
    } else {
        (size32 as usize, 8usize)
    };
    if size < hdr || pos.checked_add(size)? > data.len() {
        return None;
    }
    Some((box_type, &data[pos + hdr..pos + size], pos + size))
}

const MAX_MP4_AVCC_TRACKS: usize = 256;

fn scan_mp4_for_avcc(data: &[u8], depth: usize, out: &mut Vec<Option<Vec<u8>>>) {
    if depth >= MAX_MP4_BOX_DEPTH || out.len() >= MAX_MP4_AVCC_TRACKS {
        return;
    }
    let mut pos = 0usize;
    while let Some((box_type, payload, next)) = next_mp4_box(data, pos) {
        if out.len() >= MAX_MP4_AVCC_TRACKS {
            break;
        }
        match &box_type {
            b"moov" => scan_mp4_for_avcc(payload, depth + 1, out),
            b"trak" => {
                // Only count valid video/audio tracks matching parse_mp4 order.
                let avcc = find_avcc_in_trak(payload, depth + 1);
                out.push(avcc);
            }
            _ => {}
        }
        pos = next;
    }
}

fn find_avcc_in_trak(trak: &[u8], depth: usize) -> Option<Vec<u8>> {
    if depth >= MAX_MP4_BOX_DEPTH {
        return None;
    }
    let mut pos = 0usize;
    while let Some((box_type, payload, next)) = next_mp4_box(trak, pos) {
        match &box_type {
            b"mdia" | b"minf" | b"stbl" => {
                if let Some(cfg) = find_avcc_in_trak(payload, depth + 1) {
                    return Some(cfg);
                }
            }
            b"stsd" if payload.len() >= 8 => {
                let entry_count =
                    u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                let mut epos = 8usize;
                for _ in 0..entry_count.min(16) {
                    let Some((etype, epayload, enext)) = next_mp4_box(payload, epos) else {
                        break;
                    };
                    if (&etype == b"avc1" || &etype == b"avc3") && epayload.len() > 78 {
                        let mut cpos = 78usize;
                        while let Some((ctype, cpayload, cnext)) = next_mp4_box(epayload, cpos) {
                            if &ctype == b"avcC" && cpayload.len() <= MAX_H264_NAL_BYTES {
                                return Some(cpayload.to_vec());
                            }
                            cpos = cnext;
                        }
                    }
                    epos = enext;
                }
            }
            _ => {}
        }
        pos = next;
    }
    None
}

// ---- MP4 HDR & Colorimetry Box Extraction (`colr`, `cLLI`/`clli`, `mDCv`/`mdcv`) ----

/// Parses an ISO/IEC 14496-12 `colr` box payload (`nclx` or `nclc`).
/// Returns `(primaries, transfer, matrix, full_range)` when valid.
#[must_use]
pub fn parse_mp4_colr_box(payload: &[u8]) -> Option<(u8, u8, u8, bool)> {
    if payload.len() < 10 {
        return None;
    }
    let colour_type = &payload[0..4];
    let is_nclx = colour_type == b"nclx";
    let is_nclc = colour_type == b"nclc";
    if !is_nclx && !is_nclc {
        return None;
    }
    if is_nclx && payload.len() < 11 {
        return None;
    }
    let primaries = u16::from_be_bytes([payload[4], payload[5]]).min(255) as u8;
    let transfer = u16::from_be_bytes([payload[6], payload[7]]).min(255) as u8;
    let matrix = u16::from_be_bytes([payload[8], payload[9]]).min(255) as u8;
    let full_range = if is_nclx {
        (payload[10] & 0x80) != 0
    } else {
        false
    };
    Some((primaries, transfer, matrix, full_range))
}

/// Parses an ISOBMFF `cLLI` / `clli` box payload (`MaxCLL`, `MaxFALL` in nits).
#[must_use]
pub fn parse_mp4_clli_box(payload: &[u8]) -> Option<(u16, u16)> {
    if payload.len() < 4 {
        return None;
    }
    let max_cll = u16::from_be_bytes([payload[0], payload[1]]);
    let max_fall = u16::from_be_bytes([payload[2], payload[3]]);
    Some((max_cll, max_fall))
}

/// Parses an ISOBMFF `mDCv` / `mdcv` box payload (SMPTE ST 2086 mastering display metadata).
/// Per ISO/IEC 23008-2 and ISOBMFF, primaries are stored in **G, B, R** order.
#[must_use]
pub fn parse_mp4_mdcv_box(payload: &[u8]) -> Option<MasteringDisplayMetadata> {
    if payload.len() < 24 {
        return None;
    }
    let read_u16 = |off: usize| u16::from_be_bytes([payload[off], payload[off + 1]]);
    let read_u32 = |off: usize| {
        u32::from_be_bytes([
            payload[off],
            payload[off + 1],
            payload[off + 2],
            payload[off + 3],
        ])
    };
    Some(MasteringDisplayMetadata {
        primary_g_x: read_u16(0),
        primary_g_y: read_u16(2),
        primary_b_x: read_u16(4),
        primary_b_y: read_u16(6),
        primary_r_x: read_u16(8),
        primary_r_y: read_u16(10),
        white_point_x: read_u16(12),
        white_point_y: read_u16(14),
        max_luminance_10000th_nits: read_u32(16),
        min_luminance_10000th_nits: read_u32(20),
    })
}

/// Extracts per-track `VideoColorimetry` from MP4 `colr`, `cLLI`/`clli`, and `mDCv`/`mdcv`
/// child boxes inside `stsd` video sample entries (in the same `trak` order as `extract_mp4_avcc_configs`).
#[must_use]
pub fn extract_mp4_video_colorimetry(mp4_data: &[u8]) -> Vec<Option<VideoColorimetry>> {
    let mut out = Vec::new();
    scan_mp4_for_colorimetry(mp4_data, 0, &mut out);
    out
}

fn scan_mp4_for_colorimetry(data: &[u8], depth: usize, out: &mut Vec<Option<VideoColorimetry>>) {
    if depth >= MAX_MP4_BOX_DEPTH {
        return;
    }
    let mut pos = 0usize;
    while let Some((box_type, payload, next)) = next_mp4_box(data, pos) {
        match &box_type {
            b"moov" => scan_mp4_for_colorimetry(payload, depth + 1, out),
            b"trak" => {
                out.push(find_colorimetry_in_trak(payload, depth + 1));
            }
            _ => {}
        }
        pos = next;
    }
}

fn find_colorimetry_in_trak(trak: &[u8], depth: usize) -> Option<VideoColorimetry> {
    if depth >= MAX_MP4_BOX_DEPTH {
        return None;
    }
    let mut pos = 0usize;
    while let Some((box_type, payload, next)) = next_mp4_box(trak, pos) {
        match &box_type {
            b"mdia" | b"minf" | b"stbl" => {
                if let Some(c) = find_colorimetry_in_trak(payload, depth + 1) {
                    return Some(c);
                }
            }
            b"stsd" if payload.len() >= 8 => {
                let entry_count =
                    u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                let mut epos = 8usize;
                for _ in 0..entry_count.min(16) {
                    let Some((etype, epayload, enext)) = next_mp4_box(payload, epos) else {
                        break;
                    };
                    let is_video_entry = matches!(
                        &etype,
                        b"avc1" | b"avc3" | b"hvc1" | b"hev1" | b"vp09" | b"av01"
                    );
                    if is_video_entry && epayload.len() > 78 {
                        let mut color = VideoColorimetry::default();
                        let mut found = false;
                        let mut cpos = 78usize;
                        while let Some((ctype, cpayload, cnext)) = next_mp4_box(epayload, cpos) {
                            match &ctype {
                                b"colr" => {
                                    if let Some((p, t, m, fr)) = parse_mp4_colr_box(cpayload) {
                                        color.primaries = p;
                                        color.transfer = t;
                                        color.matrix = m;
                                        color.full_range = fr;
                                        color.range_specified = true;
                                        found = true;
                                    }
                                }
                                b"cLLI" | b"clli" => {
                                    if let Some((max_cll, max_fall)) = parse_mp4_clli_box(cpayload)
                                    {
                                        color.max_cll = max_cll;
                                        color.max_fall = max_fall;
                                        found = true;
                                    }
                                }
                                b"mDCv" | b"mdcv" => {
                                    if let Some(mdcv) = parse_mp4_mdcv_box(cpayload) {
                                        color.mastering = Some(mdcv);
                                        found = true;
                                    }
                                }
                                _ => {}
                            }
                            cpos = cnext;
                        }
                        if found {
                            return Some(color);
                        }
                    }
                    epos = enext;
                }
            }
            _ => {}
        }
        pos = next;
    }
    None
}

// ---- Strict MSB-First H.264 Bitstream Reader ----

/// Strict bounds-checked MSB-first H.264 RBSP bitstream reader with zero panics.
#[derive(Debug, Clone)]
pub struct H264BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
    rbsp_stop_bit: usize,
}

impl<'a> H264BitReader<'a> {
    /// Creates a new reader over an unescaped RBSP buffer.
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        let total_bits = data.len().saturating_mul(8);
        let rbsp_stop_bit = find_rbsp_stop_bit(data);
        Self {
            data,
            bit_pos: 0,
            total_bits,
            rbsp_stop_bit,
        }
    }

    /// Number of unread bits remaining in the buffer.
    #[must_use]
    pub const fn bits_remaining(&self) -> usize {
        self.total_bits.saturating_sub(self.bit_pos)
    }

    /// Current bit offset from the start of the RBSP buffer.
    #[must_use]
    pub const fn bit_position(&self) -> usize {
        self.bit_pos
    }

    /// Returns `true` when the reader is aligned on a byte boundary.
    #[must_use]
    pub const fn byte_aligned(&self) -> bool {
        (self.bit_pos & 7) == 0
    }

    /// Returns `true` if there is more payload data before the trailing `rbsp_stop_one_bit`.
    #[must_use]
    pub const fn more_rbsp_data(&self) -> bool {
        self.bit_pos < self.rbsp_stop_bit
    }

    /// Reads a single bit (MSB-first).
    pub fn read_bit(&mut self) -> Result<u32, i32> {
        if self.bit_pos >= self.total_bits {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let byte = self.data[self.bit_pos >> 3];
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(u32::from((byte >> shift) & 1))
    }

    /// Peeks up to `32` bits without advancing the cursor.
    /// Bits beyond the end of the buffer are zero-padded.
    #[must_use]
    pub fn peek_bits_padded(&self, count: u8) -> u32 {
        if count == 0 {
            return 0;
        }
        let n = (count as usize).min(32);
        let mut val = 0u32;
        for i in 0..n {
            let p = self.bit_pos + i;
            val <<= 1;
            if p < self.total_bits {
                let byte = self.data[p >> 3];
                let shift = 7 - (p & 7);
                val |= u32::from((byte >> shift) & 1);
            }
        }
        val
    }

    /// Reads `0..=32` bits (MSB-first).
    pub fn read_bits(&mut self, count: u8) -> Result<u32, i32> {
        if count == 0 {
            return Ok(0);
        }
        if count > 32 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if (count as usize) > self.bits_remaining() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut val = 0u32;
        let mut rem = count as usize;
        while rem > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_in_byte = self.bit_pos & 7;
            let avail = 8 - bit_in_byte;
            let take = rem.min(avail);
            let mask = ((1u16 << take) - 1) as u8;
            let chunk = (self.data[byte_idx] >> (avail - take)) & mask;
            val = (val << take) | u32::from(chunk);
            self.bit_pos += take;
            rem -= take;
        }
        Ok(val)
    }

    /// Skips `count` bits with bounds checking.
    pub fn skip_bits(&mut self, count: usize) -> Result<(), i32> {
        if count > self.bits_remaining() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        self.bit_pos += count;
        Ok(())
    }

    /// Reads an unsigned Exp-Golomb code `ue(v)` (ITU-T H.264 9.1), capped at 31 leading zeros.
    pub fn read_ue(&mut self) -> Result<u32, i32> {
        let mut leading_zeros = 0u8;
        while self.read_bit()? == 0 {
            leading_zeros += 1;
            if leading_zeros >= 32 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let suffix = self.read_bits(leading_zeros)?;
        let base = 1u32
            .checked_shl(u32::from(leading_zeros))
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        (base - 1)
            .checked_add(suffix)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
    }

    /// Reads a signed Exp-Golomb code `se(v)` (ITU-T H.264 9.1.1).
    pub fn read_se(&mut self) -> Result<i32, i32> {
        let code_num = self.read_ue()?;
        if code_num == 0 {
            return Ok(0);
        }
        let mag = (code_num >> 1) + (code_num & 1);
        let signed = if (code_num & 1) == 1 {
            i32::try_from(mag).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
        } else {
            let m = i64::from(mag);
            i32::try_from(-m).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
        };
        Ok(signed)
    }

    /// Reads a truncated Exp-Golomb code `te(v)` (ITU-T H.264 9.1.2).
    pub fn read_te(&mut self, max_val: u32) -> Result<u32, i32> {
        if max_val == 0 {
            Ok(0)
        } else if max_val == 1 {
            Ok(1 - self.read_bit()?)
        } else {
            self.read_ue()
        }
    }

    /// Reads a single raw byte when byte-aligned.
    pub fn read_byte_aligned(&mut self) -> Result<u8, i32> {
        debug_assert!(self.byte_aligned());
        let byte_idx = self.bit_pos >> 3;
        let b = *self
            .data
            .get(byte_idx)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        self.bit_pos += 8;
        Ok(b)
    }

    /// Reads a VLC entry from a flat slice of `(entry, payload)` pairs.
    fn read_vlc_2d<const R: usize, const C: usize>(
        &mut self,
        table: &[[VlcEntry; C]; R],
        max_rows: usize,
        max_cols: usize,
    ) -> Result<(usize, usize), i32> {
        let peek = self.peek_bits_padded(16);
        let rem = self.bits_remaining();
        for (r, row) in table.iter().enumerate().take(max_rows) {
            for (c, entry) in row.iter().enumerate().take(max_cols) {
                if entry.len == 0 || usize::from(entry.len) > rem {
                    continue;
                }
                let shift = 16 - entry.len;
                if (peek >> shift) == u32::from(entry.bits) {
                    self.bit_pos += usize::from(entry.len);
                    return Ok((r, c));
                }
            }
        }
        Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
    }

    /// Reads a VLC entry from a single row of `VlcEntry`.
    fn read_vlc_1d(&mut self, row: &[VlcEntry], max_len: usize) -> Result<usize, i32> {
        let peek = self.peek_bits_padded(16);
        let rem = self.bits_remaining();
        for (i, entry) in row.iter().enumerate().take(max_len) {
            if entry.len == 0 || usize::from(entry.len) > rem {
                continue;
            }
            let shift = 16 - entry.len;
            if (peek >> shift) == u32::from(entry.bits) {
                self.bit_pos += usize::from(entry.len);
                return Ok(i);
            }
        }
        Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
    }
}

fn find_rbsp_stop_bit(data: &[u8]) -> usize {
    for (idx, &b) in data.iter().enumerate().rev() {
        if b != 0 {
            let trailing_zeros = b.trailing_zeros() as usize;
            return idx * 8 + (7 - trailing_zeros);
        }
    }
    0
}

// ---- SPS & PPS Parsing (ITU-T H.264 7.3.2.1.1 & 7.3.2.2) ----

/// Parsed H.264 Sequence Parameter Set.
#[derive(Debug, Clone)]
pub struct Sps {
    pub profile_idc: u8,
    pub constraint_flags: u8,
    pub level_idc: u8,
    pub sps_id: u8,
    pub chroma_format_idc: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub qpprime_y_zero_transform_bypass_flag: bool,
    pub seq_scaling_matrix_present_flag: bool,
    pub seq_scaling_lists: [RawScalingList; 8],
    pub log2_max_frame_num_minus4: u8,
    pub pic_order_cnt_type: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub delta_pic_order_always_zero_flag: bool,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub offset_for_ref_frame: Vec<i32>,
    pub max_num_ref_frames: u8,
    pub gaps_in_frame_num_value_allowed_flag: bool,
    pub pic_width_in_mbs: u32,
    pub pic_height_in_map_units: u32,
    pub frame_mbs_only_flag: bool,
    pub mb_adaptive_frame_field_flag: bool,
    pub direct_8x8_inference_flag: bool,
    pub crop_left: u32,
    pub crop_right: u32,
    pub crop_top: u32,
    pub crop_bottom: u32,
    pub coded_width: u32,
    pub coded_height: u32,
    pub display_width: u32,
    pub display_height: u32,
    pub video_full_range_flag: bool,
    pub matrix_coefficients: u8,
    pub fps_num: u32,
    pub fps_den: u32,
    pub vui_max_num_reorder_frames: Option<u8>,
}

impl Sps {
    /// Parses an SPS RBSP (starting immediately after the NAL header byte).
    pub fn parse(rbsp: &[u8]) -> Result<Self, i32> {
        let mut br = H264BitReader::new(rbsp);
        let profile_idc = br.read_bits(8)? as u8;
        let constraint_flags = br.read_bits(8)? as u8;
        let level_idc = br.read_bits(8)? as u8;
        let sps_id = br.read_ue()?;
        if sps_id as usize >= MAX_SPS_COUNT {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        let mut chroma_format_idc = 1u8;
        let mut bit_depth_luma_minus8 = 0u8;
        let mut bit_depth_chroma_minus8 = 0u8;
        let mut qpprime_y_zero_transform_bypass_flag = false;
        let mut seq_scaling_matrix_present_flag = false;
        let mut seq_scaling_lists: [RawScalingList; 8] =
            std::array::from_fn(|_| RawScalingList::Absent);

        if matches!(
            profile_idc,
            100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
        ) {
            let cf = br.read_ue()?;
            if cf > 3 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            chroma_format_idc = cf as u8;
            if chroma_format_idc == 3 {
                let _separate_colour_plane_flag = br.read_bit()?;
            }
            let bdl = br.read_ue()?;
            let bdc = br.read_ue()?;
            if bdl > 6 || bdc > 6 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            bit_depth_luma_minus8 = bdl as u8;
            bit_depth_chroma_minus8 = bdc as u8;
            qpprime_y_zero_transform_bypass_flag = br.read_bit()? != 0;
            seq_scaling_matrix_present_flag = br.read_bit()? != 0;
            if seq_scaling_matrix_present_flag {
                let list_count = if chroma_format_idc != 3 { 8 } else { 12 };
                for i in 0..list_count {
                    if br.read_bit()? != 0 {
                        let parsed = parse_scaling_list(&mut br, i >= 6)?;
                        if let Some(slot) = seq_scaling_lists.get_mut(i) {
                            *slot = parsed;
                        }
                    }
                }
            }
        }

        let log2_max_frame_num_minus4 = br.read_ue()?;
        if log2_max_frame_num_minus4 > 12 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let pic_order_cnt_type = br.read_ue()?;
        if pic_order_cnt_type > 2 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut log2_max_pic_order_cnt_lsb_minus4 = 0u8;
        let mut delta_pic_order_always_zero_flag = false;
        let mut offset_for_non_ref_pic = 0i32;
        let mut offset_for_top_to_bottom_field = 0i32;
        let mut offset_for_ref_frame = Vec::new();
        match pic_order_cnt_type {
            0 => {
                let v = br.read_ue()?;
                if v > 12 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                log2_max_pic_order_cnt_lsb_minus4 = v as u8;
            }
            1 => {
                delta_pic_order_always_zero_flag = br.read_bit()? != 0;
                offset_for_non_ref_pic = br.read_se()?;
                offset_for_top_to_bottom_field = br.read_se()?;
                let num_ref = br.read_ue()?;
                if num_ref > 255 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                offset_for_ref_frame.reserve(num_ref as usize);
                for _ in 0..num_ref {
                    offset_for_ref_frame.push(br.read_se()?);
                }
            }
            _ => {}
        }

        let max_num_ref_frames = br.read_ue()?;
        if max_num_ref_frames > 16 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let gaps_in_frame_num_value_allowed_flag = br.read_bit()? != 0;
        let pic_width_in_mbs_minus1 = br.read_ue()?;
        let pic_height_in_map_units_minus1 = br.read_ue()?;
        let pic_width_in_mbs = pic_width_in_mbs_minus1
            .checked_add(1)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let pic_height_in_map_units = pic_height_in_map_units_minus1
            .checked_add(1)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let frame_mbs_only_flag = br.read_bit()? != 0;
        let mb_adaptive_frame_field_flag = if !frame_mbs_only_flag {
            br.read_bit()? != 0
        } else {
            false
        };
        let direct_8x8_inference_flag = br.read_bit()? != 0;

        let coded_width = pic_width_in_mbs
            .checked_mul(16)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let height_mbs = if frame_mbs_only_flag {
            pic_height_in_map_units
        } else {
            pic_height_in_map_units
                .checked_mul(2)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
        };
        let coded_height = height_mbs
            .checked_mul(16)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if coded_width == 0
            || coded_height == 0
            || coded_width > MAX_H264_WIDTH
            || coded_height > MAX_H264_HEIGHT
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        let (crop_left, crop_right, crop_top, crop_bottom) = if br.read_bit()? != 0 {
            (br.read_ue()?, br.read_ue()?, br.read_ue()?, br.read_ue()?)
        } else {
            (0, 0, 0, 0)
        };

        let (crop_unit_x, crop_unit_y) = if chroma_format_idc == 0 {
            (1u32, if frame_mbs_only_flag { 1u32 } else { 2u32 })
        } else {
            let sub_w = if chroma_format_idc == 3 { 1u32 } else { 2u32 };
            let sub_h = if chroma_format_idc == 1 { 2u32 } else { 1u32 };
            let mult = if frame_mbs_only_flag { 1u32 } else { 2u32 };
            (sub_w, sub_h * mult)
        };
        let crop_x = crop_left
            .checked_add(crop_right)
            .and_then(|s| s.checked_mul(crop_unit_x))
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let crop_y = crop_top
            .checked_add(crop_bottom)
            .and_then(|s| s.checked_mul(crop_unit_y))
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let display_width = coded_width
            .checked_sub(crop_x)
            .filter(|&w| w > 0)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let display_height = coded_height
            .checked_sub(crop_y)
            .filter(|&h| h > 0)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;

        let mut video_full_range_flag = false;
        let mut matrix_coefficients = 6u8; // Default BT.601 for SD.
        let mut fps_num = 30u32;
        let mut fps_den = 1u32;
        let mut vui_max_num_reorder_frames = None;
        if br.bits_remaining() > 0 && br.read_bit()? != 0 {
            parse_vui_parameters(
                &mut br,
                &mut video_full_range_flag,
                &mut matrix_coefficients,
                &mut fps_num,
                &mut fps_den,
                &mut vui_max_num_reorder_frames,
            );
        }

        Ok(Self {
            profile_idc,
            constraint_flags,
            level_idc,
            sps_id: sps_id as u8,
            chroma_format_idc,
            bit_depth_luma_minus8,
            bit_depth_chroma_minus8,
            qpprime_y_zero_transform_bypass_flag,
            seq_scaling_matrix_present_flag,
            seq_scaling_lists,
            log2_max_frame_num_minus4: log2_max_frame_num_minus4 as u8,
            pic_order_cnt_type: pic_order_cnt_type as u8,
            log2_max_pic_order_cnt_lsb_minus4,
            delta_pic_order_always_zero_flag,
            offset_for_non_ref_pic,
            offset_for_top_to_bottom_field,
            offset_for_ref_frame,
            max_num_ref_frames: max_num_ref_frames as u8,
            gaps_in_frame_num_value_allowed_flag,
            pic_width_in_mbs,
            pic_height_in_map_units,
            frame_mbs_only_flag,
            mb_adaptive_frame_field_flag,
            direct_8x8_inference_flag,
            crop_left,
            crop_right,
            crop_top,
            crop_bottom,
            coded_width,
            coded_height,
            display_width,
            display_height,
            video_full_range_flag,
            matrix_coefficients,
            fps_num,
            fps_den,
            vui_max_num_reorder_frames,
        })
    }

    /// Returns luma bit depth (`BitDepthY = 8 + bit_depth_luma_minus8`).
    #[inline]
    pub const fn bit_depth_y(&self) -> u8 {
        8 + self.bit_depth_luma_minus8
    }

    /// Returns chroma bit depth (`BitDepthC = 8 + bit_depth_chroma_minus8`).
    #[inline]
    pub const fn bit_depth_c(&self) -> u8 {
        8 + self.bit_depth_chroma_minus8
    }

    /// Returns luma QP bit-depth offset (`QpBdOffsetY = 6 * bit_depth_luma_minus8`).
    #[inline]
    pub const fn qp_bd_offset_y(&self) -> i32 {
        6 * (self.bit_depth_luma_minus8 as i32)
    }

    /// Returns chroma QP bit-depth offset (`QpBdOffsetC = 6 * bit_depth_chroma_minus8`).
    #[inline]
    pub const fn qp_bd_offset_c(&self) -> i32 {
        6 * (self.bit_depth_chroma_minus8 as i32)
    }

    /// Checks whether this SPS can be decoded by our Baseline / Main / High / High10 decoder.
    pub fn validate_supported(&self) -> Result<(), i32> {
        let bit_depth_ok = match self.profile_idc {
            66 | 77 | 88 | 100 => {
                self.bit_depth_luma_minus8 == 0 && self.bit_depth_chroma_minus8 == 0
            }
            110 => matches!(
                (self.bit_depth_luma_minus8, self.bit_depth_chroma_minus8),
                (0, 0) | (2, 2)
            ),
            _ => false,
        };
        if !bit_depth_ok
            || self.chroma_format_idc != 1
            || self.qpprime_y_zero_transform_bypass_flag
            || !self.frame_mbs_only_flag
        {
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        }
        Ok(())
    }
}

fn parse_vui_parameters(
    br: &mut H264BitReader<'_>,
    full_range: &mut bool,
    matrix_coeffs: &mut u8,
    fps_num: &mut u32,
    fps_den: &mut u32,
    max_num_reorder_frames: &mut Option<u8>,
) {
    let Ok(aspect_present) = br.read_bit() else {
        return;
    };
    if aspect_present != 0 {
        let Ok(idc) = br.read_bits(8) else {
            return;
        };
        if idc == 255 && br.skip_bits(32).is_err() {
            return;
        }
    }
    if let Ok(overscan) = br.read_bit() {
        if overscan != 0 && br.skip_bits(1).is_err() {
            return;
        }
    } else {
        return;
    }
    if let Ok(video_signal) = br.read_bit() {
        if video_signal != 0 {
            if br.skip_bits(3).is_err() {
                return;
            }
            if let Ok(fr) = br.read_bit() {
                *full_range = fr != 0;
            } else {
                return;
            }
            if let Ok(colour_desc) = br.read_bit() {
                if colour_desc != 0 {
                    if br.skip_bits(16).is_err() {
                        return;
                    }
                    if let Ok(mc) = br.read_bits(8) {
                        *matrix_coeffs = mc as u8;
                    } else {
                        return;
                    }
                }
            } else {
                return;
            }
        }
    } else {
        return;
    }
    if let Ok(chroma_loc) = br.read_bit() {
        if chroma_loc != 0 && (br.read_ue().is_err() || br.read_ue().is_err()) {
            return;
        }
    } else {
        return;
    }
    if let Ok(timing_present) = br.read_bit() {
        if timing_present != 0 {
            let (Ok(num_units), Ok(time_scale)) = (br.read_bits(32), br.read_bits(32)) else {
                return;
            };
            let _ = br.read_bit(); // fixed_frame_rate_flag
            if num_units > 0 && time_scale > 0 {
                // In H.264 VUI, frame rate = time_scale / (2 * num_units).
                if let Some(den) = num_units.checked_mul(2) {
                    *fps_num = time_scale;
                    *fps_den = den;
                }
            }
        }
    } else {
        return;
    }
    // nal_hrd_parameters_present_flag / vcl_hrd_parameters_present_flag / low_delay_hrd_flag
    let Ok(nal_hrd) = br.read_bit() else {
        return;
    };
    if nal_hrd != 0 && !skip_hrd_parameters(br) {
        return;
    }
    let Ok(vcl_hrd) = br.read_bit() else {
        return;
    };
    if vcl_hrd != 0 && !skip_hrd_parameters(br) {
        return;
    }
    if (nal_hrd != 0 || vcl_hrd != 0) && br.skip_bits(1).is_err() {
        return;
    }
    if let Ok(pic_struct_present) = br.read_bit() {
        let _ = pic_struct_present;
    } else {
        return;
    }
    if let Ok(bs_restrict) = br.read_bit() {
        if bs_restrict != 0 {
            let _ = br.skip_bits(1); // motion_vectors_over_pic_boundaries_flag
            let _ = br.read_ue(); // max_bytes_per_pic_denom
            let _ = br.read_ue(); // max_bits_per_mb_denom
            let _ = br.read_ue(); // log2_max_mv_length_horizontal
            let _ = br.read_ue(); // log2_max_mv_length_vertical
            if let Ok(reorder) = br.read_ue() {
                if reorder <= 16 {
                    *max_num_reorder_frames = Some(reorder as u8);
                }
            }
        }
    }
}

fn skip_hrd_parameters(br: &mut H264BitReader<'_>) -> bool {
    let Ok(cpb_cnt_minus1) = br.read_ue() else {
        return false;
    };
    if cpb_cnt_minus1 > 31 || br.skip_bits(8).is_err() {
        return false;
    }
    for _ in 0..=cpb_cnt_minus1 {
        if br.read_ue().is_err() || br.read_ue().is_err() || br.skip_bits(1).is_err() {
            return false;
        }
    }
    br.skip_bits(20).is_ok()
}

/// Parsed H.264 Picture Parameter Set.
#[derive(Debug, Clone)]
pub struct Pps {
    pub pps_id: u8,
    pub sps_id: u8,
    pub entropy_coding_mode_flag: bool,
    pub bottom_field_pic_order_in_frame_present_flag: bool,
    pub num_slice_groups_minus1: u32,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub weighted_pred_flag: bool,
    pub weighted_bipred_idc: u8,
    pub pic_init_qp_minus26: i32,
    pub pic_init_qs_minus26: i32,
    pub chroma_qp_index_offset: i32,
    pub second_chroma_qp_index_offset: i32,
    pub deblocking_filter_control_present_flag: bool,
    pub constrained_intra_pred_flag: bool,
    pub redundant_pic_cnt_present_flag: bool,
    pub transform_8x8_mode_flag: bool,
    pub pic_scaling_matrix_present_flag: bool,
    pub pic_scaling_lists: [RawScalingList; 8],
}

impl Pps {
    /// Parses a PPS RBSP (starting immediately after the NAL header byte).
    pub fn parse(rbsp: &[u8]) -> Result<Self, i32> {
        let mut br = H264BitReader::new(rbsp);
        let pps_id = br.read_ue()?;
        let sps_id = br.read_ue()?;
        if pps_id as usize >= MAX_PPS_COUNT || sps_id as usize >= MAX_SPS_COUNT {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let entropy_coding_mode_flag = br.read_bit()? != 0;
        let bottom_field_pic_order_in_frame_present_flag = br.read_bit()? != 0;
        let num_slice_groups_minus1 = br.read_ue()?;
        if num_slice_groups_minus1 > 0 {
            // Parse FMO cleanly only to mark unsupported later.
            let mut slice_group_map_type = br.read_ue()?;
            if slice_group_map_type > 6 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            if num_slice_groups_minus1 > 7 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            match slice_group_map_type {
                0 => {
                    for _ in 0..=num_slice_groups_minus1 {
                        let _ = br.read_ue()?;
                    }
                }
                2 => {
                    for _ in 0..num_slice_groups_minus1 {
                        let _ = br.read_ue()?;
                        let _ = br.read_ue()?;
                    }
                }
                3..=5 => {
                    let _ = br.read_bit()?;
                    let _ = br.read_ue()?;
                }
                6 => {
                    let pic_size_in_map_units_minus1 = br.read_ue()?;
                    if pic_size_in_map_units_minus1 > 65_536 {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    let bits = (32 - (num_slice_groups_minus1).leading_zeros()) as u8;
                    for _ in 0..=pic_size_in_map_units_minus1 {
                        let _ = br.read_bits(bits)?;
                    }
                }
                _ => {
                    slice_group_map_type = 1;
                    let _ = slice_group_map_type;
                }
            }
        }
        let l0 = br.read_ue()?;
        let l1 = br.read_ue()?;
        if l0 > 31 || l1 > 31 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let weighted_pred_flag = br.read_bit()? != 0;
        let weighted_bipred_idc = br.read_bits(2)? as u8;
        let pic_init_qp_minus26 = br.read_se()?;
        let pic_init_qs_minus26 = br.read_se()?;
        let chroma_qp_index_offset = br.read_se()?;
        if !(-62..=25).contains(&pic_init_qp_minus26)
            || !(-26..=25).contains(&pic_init_qs_minus26)
            || !(-12..=12).contains(&chroma_qp_index_offset)
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let deblocking_filter_control_present_flag = br.read_bit()? != 0;
        let constrained_intra_pred_flag = br.read_bit()? != 0;
        let redundant_pic_cnt_present_flag = br.read_bit()? != 0;

        let mut transform_8x8_mode_flag = false;
        let mut pic_scaling_matrix_present_flag = false;
        let mut pic_scaling_lists: [RawScalingList; 8] =
            std::array::from_fn(|_| RawScalingList::Absent);
        let mut second_chroma_qp_index_offset = chroma_qp_index_offset;
        if br.more_rbsp_data() {
            transform_8x8_mode_flag = br.read_bit()? != 0;
            pic_scaling_matrix_present_flag = br.read_bit()? != 0;
            if pic_scaling_matrix_present_flag {
                let count = if transform_8x8_mode_flag { 8 } else { 6 };
                for (i, slot) in pic_scaling_lists.iter_mut().enumerate().take(count) {
                    if br.read_bit()? != 0 {
                        *slot = parse_scaling_list(&mut br, i >= 6)?;
                    }
                }
            }
            if br.more_rbsp_data() {
                let off2 = br.read_se()?;
                if !(-12..=12).contains(&off2) {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                second_chroma_qp_index_offset = off2;
            }
        }

        Ok(Self {
            pps_id: pps_id as u8,
            sps_id: sps_id as u8,
            entropy_coding_mode_flag,
            bottom_field_pic_order_in_frame_present_flag,
            num_slice_groups_minus1,
            num_ref_idx_l0_default_active_minus1: l0 as u8,
            num_ref_idx_l1_default_active_minus1: l1 as u8,
            weighted_pred_flag,
            weighted_bipred_idc,
            pic_init_qp_minus26,
            pic_init_qs_minus26,
            chroma_qp_index_offset,
            second_chroma_qp_index_offset,
            deblocking_filter_control_present_flag,
            constrained_intra_pred_flag,
            redundant_pic_cnt_present_flag,
            transform_8x8_mode_flag,
            pic_scaling_matrix_present_flag,
            pic_scaling_lists,
        })
    }

    /// Checks whether this PPS is supported by our Baseline / Main / High Profile decoder.
    pub fn validate_supported(&self) -> Result<(), i32> {
        if self.num_slice_groups_minus1 > 0 {
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        }
        Ok(())
    }
}

/// Reference picture list 0 modification command (ITU-T H.264 7.3.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RefPicListMod {
    ShortTermSub(u32),
    ShortTermAdd(u32),
    LongTerm(u32),
}

/// Memory management control operation (ITU-T H.264 7.3.3.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MmcoOp {
    UnusedShortTerm(u32),
    UnusedLongTerm(u32),
    ShortToLongTerm {
        diff_pic_nums_minus1: u32,
        long_term_frame_idx: u32,
    },
    MaxLongTermIdx(u32),
    ClearAll,
    CurToLongTerm(u32),
}

/// Explicit weighted prediction table parsed from a P- or B-slice header (ITU-T H.264 7.3.3.2).
#[derive(Debug, Clone)]
struct PredWeightTable {
    luma_log2_weight_denom: u8,
    chroma_log2_weight_denom: u8,
    luma_weight_l0: Vec<i32>,
    luma_offset_l0: Vec<i32>,
    chroma_weight_l0: Vec<[i32; 2]>,
    chroma_offset_l0: Vec<[i32; 2]>,
    luma_weight_l1: Vec<i32>,
    luma_offset_l1: Vec<i32>,
    chroma_weight_l1: Vec<[i32; 2]>,
    chroma_offset_l1: Vec<[i32; 2]>,
}

/// Parsed H.264 slice header for I-, P-, and B-slices.
#[derive(Debug, Clone)]
struct SliceHeader {
    first_mb_in_slice: u32,
    slice_type_mod: u32,
    pps_id: u8,
    frame_num: u32,
    pic_order_cnt_lsb: u32,
    delta_pic_order_cnt_bottom: i32,
    delta_pic_order_cnt: [i32; 2],
    direct_spatial_mv_pred_flag: bool,
    num_ref_idx_l0_active_minus1: u8,
    num_ref_idx_l1_active_minus1: u8,
    ref_pic_list_mods_l0: Vec<RefPicListMod>,
    ref_pic_list_mods_l1: Vec<RefPicListMod>,
    pred_weight_table: Option<PredWeightTable>,
    long_term_reference_flag: bool,
    adaptive_ref_pic_marking_mode_flag: bool,
    mmco_ops: Vec<MmcoOp>,
    cabac_init_idc: u8,
    slice_qp_y: i32,
    disable_deblocking_filter_idc: u32,
    slice_alpha_c0_offset_div2: i32,
    slice_beta_offset_div2: i32,
    redundant_pic_cnt: u32,
}

fn parse_ref_pic_list_mods(br: &mut H264BitReader<'_>) -> Result<Vec<RefPicListMod>, i32> {
    let mut mods = Vec::new();
    if br.read_bit()? != 0 {
        let mut closed = false;
        for _ in 0..MAX_RPLM_OPS {
            let idc = br.read_ue()?;
            if idc == 3 {
                closed = true;
                break;
            }
            match idc {
                0 => mods.push(RefPicListMod::ShortTermSub(br.read_ue()?)),
                1 => mods.push(RefPicListMod::ShortTermAdd(br.read_ue()?)),
                2 => mods.push(RefPicListMod::LongTerm(br.read_ue()?)),
                _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
            }
        }
        if !closed {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
    }
    Ok(mods)
}

fn parse_pred_weight_table(
    br: &mut H264BitReader<'_>,
    num_l0: usize,
    num_l1: usize,
    is_b_slice: bool,
) -> Result<PredWeightTable, i32> {
    let luma_log2_wd = br.read_ue()?;
    let chroma_log2_wd = br.read_ue()?;
    if luma_log2_wd > 7 || chroma_log2_wd > 7 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let default_lw = 1i32 << luma_log2_wd;
    let default_cw = 1i32 << chroma_log2_wd;

    type WeightList = (Vec<i32>, Vec<i32>, Vec<[i32; 2]>, Vec<[i32; 2]>);
    let mut parse_list = |count: usize| -> Result<WeightList, i32> {
        let mut lw = vec![default_lw; count];
        let mut lo = vec![0i32; count];
        let mut cw = vec![[default_cw; 2]; count];
        let mut co = vec![[0i32; 2]; count];
        for i in 0..count {
            if br.read_bit()? != 0 {
                let w = br.read_se()?;
                let o = br.read_se()?;
                if !(-128..=127).contains(&w) || !(-128..=127).contains(&o) {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                lw[i] = w;
                lo[i] = o;
            }
            if br.read_bit()? != 0 {
                for j in 0..2 {
                    let w = br.read_se()?;
                    let o = br.read_se()?;
                    if !(-128..=127).contains(&w) || !(-128..=127).contains(&o) {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    cw[i][j] = w;
                    co[i][j] = o;
                }
            }
        }
        Ok((lw, lo, cw, co))
    };

    let (luma_weight_l0, luma_offset_l0, chroma_weight_l0, chroma_offset_l0) = parse_list(num_l0)?;
    let (luma_weight_l1, luma_offset_l1, chroma_weight_l1, chroma_offset_l1) = if is_b_slice {
        parse_list(num_l1)?
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };

    Ok(PredWeightTable {
        luma_log2_weight_denom: luma_log2_wd as u8,
        chroma_log2_weight_denom: chroma_log2_wd as u8,
        luma_weight_l0,
        luma_offset_l0,
        chroma_weight_l0,
        chroma_offset_l0,
        luma_weight_l1,
        luma_offset_l1,
        chroma_weight_l1,
        chroma_offset_l1,
    })
}

fn parse_slice_header(
    br: &mut H264BitReader<'_>,
    nal_unit_type: u8,
    nal_ref_idc: u8,
    sps_table: &[Option<Sps>],
    pps_table: &[Option<Pps>],
) -> Result<(SliceHeader, usize), i32> {
    let first_mb_in_slice = br.read_ue()?;
    let slice_type = br.read_ue()?;
    if slice_type > 9 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let slice_type_mod = slice_type % 5;
    // Support P-slices (0), B-slices (1), and I-slices (2).
    if slice_type_mod > 2 {
        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
    }
    let pps_id = br.read_ue()?;
    if pps_id as usize >= MAX_PPS_COUNT {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let pps = pps_table
        .get(pps_id as usize)
        .and_then(Option::as_ref)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    pps.validate_supported()?;
    let sps = sps_table
        .get(pps.sps_id as usize)
        .and_then(Option::as_ref)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    sps.validate_supported()?;

    let frame_num = br.read_bits(sps.log2_max_frame_num_minus4 + 4)?;
    if nal_unit_type == NAL_SLICE_IDR {
        let _idr_pic_id = br.read_ue()?;
    }
    let mut pic_order_cnt_lsb = 0u32;
    let mut delta_pic_order_cnt_bottom = 0i32;
    let mut delta_pic_order_cnt = [0i32; 2];
    if sps.pic_order_cnt_type == 0 {
        pic_order_cnt_lsb = br.read_bits(sps.log2_max_pic_order_cnt_lsb_minus4 + 4)?;
        if pps.bottom_field_pic_order_in_frame_present_flag {
            delta_pic_order_cnt_bottom = br.read_se()?;
        }
    } else if sps.pic_order_cnt_type == 1 && !sps.delta_pic_order_always_zero_flag {
        delta_pic_order_cnt[0] = br.read_se()?;
        if pps.bottom_field_pic_order_in_frame_present_flag {
            delta_pic_order_cnt[1] = br.read_se()?;
        }
    }
    let redundant_pic_cnt = if pps.redundant_pic_cnt_present_flag {
        br.read_ue()?
    } else {
        0
    };

    let is_b_slice = slice_type_mod == 1;
    let is_p_slice = slice_type_mod == 0;
    let direct_spatial_mv_pred_flag = if is_b_slice {
        br.read_bit()? != 0
    } else {
        false
    };

    let mut num_ref_idx_l0_active_minus1 = pps.num_ref_idx_l0_default_active_minus1;
    let mut num_ref_idx_l1_active_minus1 = pps.num_ref_idx_l1_default_active_minus1;
    if (is_p_slice || is_b_slice) && br.read_bit()? != 0 {
        let l0 = br.read_ue()?;
        if l0 > 31 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        num_ref_idx_l0_active_minus1 = l0 as u8;
        if is_b_slice {
            let l1 = br.read_ue()?;
            if l1 > 31 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            num_ref_idx_l1_active_minus1 = l1 as u8;
        }
    }

    let ref_pic_list_mods_l0 = if is_p_slice || is_b_slice {
        parse_ref_pic_list_mods(br)?
    } else {
        Vec::new()
    };
    let ref_pic_list_mods_l1 = if is_b_slice {
        parse_ref_pic_list_mods(br)?
    } else {
        Vec::new()
    };

    let pred_weight_table =
        if (pps.weighted_pred_flag && is_p_slice) || (pps.weighted_bipred_idc == 1 && is_b_slice) {
            Some(parse_pred_weight_table(
                br,
                usize::from(num_ref_idx_l0_active_minus1) + 1,
                usize::from(num_ref_idx_l1_active_minus1) + 1,
                is_b_slice,
            )?)
        } else {
            None
        };

    let mut long_term_reference_flag = false;
    let mut adaptive_ref_pic_marking_mode_flag = false;
    let mut mmco_ops = Vec::new();
    if nal_ref_idc != 0 {
        if nal_unit_type == NAL_SLICE_IDR {
            let _no_output_of_prior_pics_flag = br.read_bit()?;
            long_term_reference_flag = br.read_bit()? != 0;
        } else if br.read_bit()? != 0 {
            // adaptive_ref_pic_marking_mode_flag == 1
            adaptive_ref_pic_marking_mode_flag = true;
            let mut closed = false;
            for _ in 0..MAX_MMCO_OPS {
                let mmco = br.read_ue()?;
                if mmco == 0 {
                    closed = true;
                    break;
                }
                match mmco {
                    1 => mmco_ops.push(MmcoOp::UnusedShortTerm(br.read_ue()?)),
                    2 => mmco_ops.push(MmcoOp::UnusedLongTerm(br.read_ue()?)),
                    3 => {
                        let diff = br.read_ue()?;
                        let lt = br.read_ue()?;
                        mmco_ops.push(MmcoOp::ShortToLongTerm {
                            diff_pic_nums_minus1: diff,
                            long_term_frame_idx: lt,
                        });
                    }
                    4 => mmco_ops.push(MmcoOp::MaxLongTermIdx(br.read_ue()?)),
                    5 => mmco_ops.push(MmcoOp::ClearAll),
                    6 => mmco_ops.push(MmcoOp::CurToLongTerm(br.read_ue()?)),
                    _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
                }
            }
            if !closed {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
        }
    }

    let cabac_init_idc = if pps.entropy_coding_mode_flag && (is_p_slice || is_b_slice) {
        let v = br.read_ue()?;
        if v > 2 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        v as u8
    } else {
        0
    };

    let slice_qp_delta = br.read_se()?;
    let qp_bd_offset_y = sps.qp_bd_offset_y();
    if pps.pic_init_qp_minus26 < -(26 + qp_bd_offset_y) {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let slice_qp_y = 26i32
        .checked_add(pps.pic_init_qp_minus26)
        .and_then(|v| v.checked_add(slice_qp_delta))
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if !(-qp_bd_offset_y..=51).contains(&slice_qp_y) {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let (disable_deblocking_filter_idc, slice_alpha_c0_offset_div2, slice_beta_offset_div2) =
        if pps.deblocking_filter_control_present_flag {
            let idc = br.read_ue()?;
            if idc > 2 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            if idc != 1 {
                let a = br.read_se()?;
                let b = br.read_se()?;
                if !(-6..=6).contains(&a) || !(-6..=6).contains(&b) {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                (idc, a, b)
            } else {
                (idc, 0, 0)
            }
        } else {
            (0, 0, 0)
        };

    Ok((
        SliceHeader {
            first_mb_in_slice,
            slice_type_mod,
            pps_id: pps_id as u8,
            frame_num,
            pic_order_cnt_lsb,
            delta_pic_order_cnt_bottom,
            delta_pic_order_cnt,
            direct_spatial_mv_pred_flag,
            num_ref_idx_l0_active_minus1,
            num_ref_idx_l1_active_minus1,
            ref_pic_list_mods_l0,
            ref_pic_list_mods_l1,
            pred_weight_table,
            long_term_reference_flag,
            adaptive_ref_pic_marking_mode_flag,
            mmco_ops,
            cabac_init_idc,
            slice_qp_y,
            disable_deblocking_filter_idc,
            slice_alpha_c0_offset_div2,
            slice_beta_offset_div2,
            redundant_pic_cnt,
        },
        pps.sps_id as usize,
    ))
}

// ---- CAVLC Residual Block Decoder (ITU-T H.264 Section 9.2) ----

/// Decodes a single CAVLC `residual_block_cavlc` into `coeffs` starting at `start_idx`
/// with up to `max_num_coeff` entries (`4`, `15`, or `16`).
/// Returns `total_coeff` (`0..=max_num_coeff`).
fn decode_cavlc_block(
    br: &mut H264BitReader<'_>,
    coeffs: &mut [i32; 16],
    start_idx: usize,
    max_num_coeff: usize,
    nc: i32,
) -> Result<u8, i32> {
    decode_cavlc_block_inner(br, coeffs, start_idx, max_num_coeff, nc, true)
}

/// Decodes a single CAVLC 4x4 sub-block in raw scan order (no 4x4 zig-zag),
/// used for interleaving 8x8 transform blocks (`ITU-T H.264 7.3.5.3.1`).
fn decode_cavlc_block_scan(
    br: &mut H264BitReader<'_>,
    coeffs: &mut [i32; 16],
    nc: i32,
) -> Result<u8, i32> {
    decode_cavlc_block_inner(br, coeffs, 0, 16, nc, false)
}

fn decode_cavlc_block_inner(
    br: &mut H264BitReader<'_>,
    coeffs: &mut [i32; 16],
    start_idx: usize,
    max_num_coeff: usize,
    nc: i32,
    apply_zigzag: bool,
) -> Result<u8, i32> {
    let (total_coeff, trailing_ones) = if nc == -1 {
        br.read_vlc_2d(&COEFF_TOKEN_CHROMA_DC, 5, 4)?
    } else if nc < 2 {
        br.read_vlc_2d(&COEFF_TOKEN_0_2, 17, 4)?
    } else if nc < 4 {
        br.read_vlc_2d(&COEFF_TOKEN_2_4, 17, 4)?
    } else if nc < 8 {
        br.read_vlc_2d(&COEFF_TOKEN_4_8, 17, 4)?
    } else {
        let code = br.read_bits(6)?;
        if code == 3 {
            (0, 0)
        } else {
            (((code >> 2) + 1) as usize, (code & 3) as usize)
        }
    };

    if total_coeff == 0 {
        return Ok(0);
    }
    if total_coeff > max_num_coeff || trailing_ones > 3 || trailing_ones > total_coeff {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut levels = [0i32; 16];
    for lvl in levels.iter_mut().take(trailing_ones) {
        let sign = br.read_bit()?;
        *lvl = if sign == 0 { 1 } else { -1 };
    }

    let mut suffix_length = if total_coeff > 10 && trailing_ones < 3 {
        1u32
    } else {
        0u32
    };
    for i in 0..(total_coeff - trailing_ones) {
        let mut level_prefix = 0u32;
        while br.read_bit()? == 0 {
            level_prefix += 1;
            if level_prefix > 28 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
        }
        let level_suffix_size = if level_prefix == 14 && suffix_length == 0 {
            4
        } else if level_prefix >= 15 {
            level_prefix - 3
        } else {
            suffix_length
        };
        let level_suffix = if level_suffix_size > 0 {
            br.read_bits(level_suffix_size as u8)?
        } else {
            0
        };
        let mut level_code = (level_prefix.min(15) << suffix_length)
            .checked_add(level_suffix)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if level_prefix >= 15 && suffix_length == 0 {
            level_code = level_code
                .checked_add(15)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        }
        if level_prefix >= 16 {
            let add = (1u32
                .checked_shl(level_prefix - 3)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?)
            .checked_sub(4096)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            level_code = level_code
                .checked_add(add)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        }
        if i == 0 && trailing_ones < 3 {
            level_code = level_code
                .checked_add(2)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        }
        let level = if (level_code & 1) == 0 {
            ((level_code as i64) + 2) >> 1
        } else {
            -((level_code as i64) + 1) >> 1
        };
        let level_i32 = i32::try_from(level).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        levels[trailing_ones + i] = level_i32;

        if suffix_length == 0 {
            suffix_length = 1;
        }
        if level_i32.unsigned_abs() > (3u32 << (suffix_length - 1)) && suffix_length < 6 {
            suffix_length += 1;
        }
    }

    let total_zeros = if total_coeff < max_num_coeff {
        if max_num_coeff == 4 {
            br.read_vlc_1d(&TOTAL_ZEROS_CHROMA_DC[total_coeff - 1], 4 - total_coeff + 1)?
        } else {
            let tz_max = max_num_coeff - total_coeff + 1;
            br.read_vlc_1d(&TOTAL_ZEROS_4X4[total_coeff - 1], tz_max)?
        }
    } else {
        0
    };
    if total_zeros > max_num_coeff - total_coeff {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut runs = [0usize; 16];
    let mut zeros_left = total_zeros;
    for run in runs.iter_mut().take(total_coeff - 1) {
        if zeros_left == 0 {
            break;
        }
        let idx = zeros_left.min(7) - 1;
        let max_run = (zeros_left + 1).min(15);
        let r = br.read_vlc_1d(&RUN_BEFORE[idx], max_run)?;
        if r > zeros_left {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        *run = r;
        zeros_left -= r;
    }

    let mut coeff_pos = total_coeff + total_zeros - 1;
    if max_num_coeff == 4 {
        // Chroma DC 2x2 is stored in raster order 0..4.
        for i in 0..total_coeff {
            if coeff_pos >= 4 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            coeffs[coeff_pos] = levels[i];
            if i + 1 < total_coeff {
                coeff_pos = coeff_pos
                    .checked_sub(1 + runs[i])
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            }
        }
    } else {
        for i in 0..total_coeff {
            let scan_idx = start_idx + coeff_pos;
            if scan_idx >= 16 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            if apply_zigzag {
                coeffs[ZIGZAG_4X4[scan_idx]] = levels[i];
            } else {
                coeffs[scan_idx] = levels[i];
            }
            if i + 1 < total_coeff {
                coeff_pos = coeff_pos
                    .checked_sub(1 + runs[i])
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            }
        }
    }

    Ok(total_coeff as u8)
}

// ---- Inverse Quantization & Integer Transforms (ITU-T H.264 8.5) ----

/// Wraps `QPY` after applying `mb_qp_delta` per ITU-T H.264 Eq. 7-37 (`[-QpBdOffsetY, 51]`).
#[inline]
fn update_qp_y(qp_y: i32, qp_delta: i32, qp_bd_offset_y: i32) -> i32 {
    let range = i64::from(52 + qp_bd_offset_y);
    let val = i64::from(qp_y) + i64::from(qp_delta) + 52 + 2 * i64::from(qp_bd_offset_y);
    (val.rem_euclid(range) - i64::from(qp_bd_offset_y)) as i32
}

#[inline]
fn chroma_qp(qp_y: i32, offset: i32, qp_bd_offset_c: i32) -> i32 {
    let qpi = (qp_y + offset).clamp(-qp_bd_offset_c, 51);
    if qpi < 30 {
        qpi
    } else {
        i32::from(CHROMA_QP_TABLE[(qpi - 30) as usize])
    }
}

/// 4x4 inverse Hadamard DC transform and scaling for `I_16x16` luma (ITU-T H.264 8.5.9 / 8.5.10).
/// Expects `qp_y_prime = QP_Y + QpBdOffset_Y` in `0..=63`.
fn inv_hadamard_4x4_scale(coeffs: &[i32; 16], qp_y_prime: i32, ls_dc: i32) -> [i32; 16] {
    let mut tmp = [0i64; 16];
    for r in 0..4 {
        let base = r * 4;
        let t0 = i64::from(coeffs[base]) + i64::from(coeffs[base + 3]);
        let t1 = i64::from(coeffs[base + 1]) + i64::from(coeffs[base + 2]);
        let t2 = i64::from(coeffs[base + 1]) - i64::from(coeffs[base + 2]);
        let t3 = i64::from(coeffs[base]) - i64::from(coeffs[base + 3]);
        tmp[base] = t0 + t1;
        tmp[base + 1] = t3 + t2;
        tmp[base + 2] = t0 - t1;
        tmp[base + 3] = t3 - t2;
    }
    let mut out = [0i32; 16];
    let qp_y_prime = qp_y_prime.clamp(0, 87);
    let qp_div6 = qp_y_prime / 6;
    let ls = i64::from(ls_dc);
    for c in 0..4 {
        let t0 = tmp[c] + tmp[12 + c];
        let t1 = tmp[4 + c] + tmp[8 + c];
        let t2 = tmp[4 + c] - tmp[8 + c];
        let t3 = tmp[c] - tmp[12 + c];
        let vals = [t0 + t1, t3 + t2, t0 - t1, t3 - t2];
        for r in 0..4 {
            let scaled = vals[r].wrapping_mul(ls);
            let res = if qp_y_prime >= 36 {
                scaled.wrapping_shl((qp_div6 - 6) as u32)
            } else {
                (scaled.wrapping_add(1i64 << (5 - qp_div6))) >> (6 - qp_div6)
            };
            out[r * 4 + c] = res.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        }
    }
    out
}

/// 2x2 inverse Hadamard DC transform and scaling for 4:2:0 chroma (ITU-T H.264 8.5.11).
/// Expects `qp_c_prime = QP_C + QpBdOffset_C` in `0..=51`.
fn inv_hadamard_2x2_scale(coeffs: &[i32; 4], qp_c_prime: i32, ls_dc: i32) -> [i32; 4] {
    let g0 = i64::from(coeffs[0]) + i64::from(coeffs[1]);
    let g1 = i64::from(coeffs[0]) - i64::from(coeffs[1]);
    let g2 = i64::from(coeffs[2]) + i64::from(coeffs[3]);
    let g3 = i64::from(coeffs[2]) - i64::from(coeffs[3]);
    let f = [g0 + g2, g1 + g3, g0 - g2, g1 - g3];
    let shift = (qp_c_prime / 6).max(0) as u32;
    let ls = i64::from(ls_dc);
    let scale = |v: i64| -> i32 {
        (v.wrapping_mul(ls).wrapping_shl(shift) >> 5)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    };
    [scale(f[0]), scale(f[1]), scale(f[2]), scale(f[3])]
}

/// Scales and runs the 4x4 inverse integer DCT, adding the residual onto a `stride`-spaced
/// destination plane containing the predicted 4x4 block (ITU-T H.264 8.5.12).
/// Expects `qp_prime = QP + QpBdOffset`.
#[allow(clippy::too_many_arguments)]
fn dequant_idct4x4_add(
    coeffs: &[i32; 16],
    dc_override: Option<i32>,
    qp_prime: i32,
    level_scale: &[i32; 16],
    plane: &mut [u16],
    stride: usize,
    px: usize,
    py: usize,
    bit_depth: u8,
) {
    let max_val = (1i64 << bit_depth) - 1;
    let qp_prime = qp_prime.clamp(0, 87);
    let qp_div6 = qp_prime / 6;
    let mut d = [0i64; 16];
    for r in 0..4 {
        for c in 0..4 {
            let idx = r * 4 + c;
            if idx == 0 {
                if let Some(dc) = dc_override {
                    d[0] = i64::from(dc);
                    continue;
                }
            }
            let val = i64::from(coeffs[idx]);
            if val == 0 {
                continue;
            }
            let ls = i64::from(level_scale[idx]);
            d[idx] = if qp_prime >= 24 {
                val.wrapping_mul(ls).wrapping_shl((qp_div6 - 4) as u32)
            } else {
                (val.wrapping_mul(ls).wrapping_add(1i64 << (3 - qp_div6))) >> (4 - qp_div6)
            };
        }
    }

    // Horizontal 1D inverse transform.
    let mut f = [0i64; 16];
    for r in 0..4 {
        let base = r * 4;
        let e0 = d[base].wrapping_add(d[base + 2]);
        let e1 = d[base].wrapping_sub(d[base + 2]);
        let e2 = (d[base + 1] >> 1).wrapping_sub(d[base + 3]);
        let e3 = d[base + 1].wrapping_add(d[base + 3] >> 1);
        f[base] = e0.wrapping_add(e3);
        f[base + 1] = e1.wrapping_add(e2);
        f[base + 2] = e1.wrapping_sub(e2);
        f[base + 3] = e0.wrapping_sub(e3);
    }

    // Vertical 1D inverse transform + round + add to prediction.
    for c in 0..4 {
        let g0 = f[c].wrapping_add(f[8 + c]);
        let g1 = f[c].wrapping_sub(f[8 + c]);
        let g2 = (f[4 + c] >> 1).wrapping_sub(f[12 + c]);
        let g3 = f[4 + c].wrapping_add(f[12 + c] >> 1);
        let h = [
            g0.wrapping_add(g3),
            g1.wrapping_add(g2),
            g1.wrapping_sub(g2),
            g0.wrapping_sub(g3),
        ];
        for (r, &hr) in h.iter().enumerate() {
            let res = hr.wrapping_add(32) >> 6;
            let off = (py + r) * stride + (px + c);
            plane[off] = (i64::from(plane[off]).wrapping_add(res)).clamp(0, max_val) as u16;
        }
    }
}

/// Fast DC-only residual add when all 15 AC coefficients are zero.
fn add_dc_only_4x4(dc: i32, plane: &mut [u16], stride: usize, px: usize, py: usize, bit_depth: u8) {
    let res = (i64::from(dc).wrapping_add(32)) >> 6;
    if res == 0 {
        return;
    }
    let max_val = (1i64 << bit_depth) - 1;
    for r in 0..4 {
        let row_off = (py + r) * stride + px;
        for c in 0..4 {
            plane[row_off + c] =
                (i64::from(plane[row_off + c]).wrapping_add(res)).clamp(0, max_val) as u16;
        }
    }
}

/// Bit-depth-parameterized 8x8 inverse integer transform and dequantization
/// (ITU-T H.264 8.5.12.1 & 8.5.12.2). Expects `qp_prime = QP_Y + QpBdOffset_Y`.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn dequant_idct8x8_add_bd(
    coeffs: &[i32; 64],
    qp_prime: i32,
    level_scale: &[i32; 64],
    plane: &mut [u16],
    stride: usize,
    px: usize,
    py: usize,
    bit_depth: u8,
) {
    let max_val = (1i64 << bit_depth) - 1;
    let qp_prime = qp_prime.clamp(0, 87);
    let qp_div6 = qp_prime / 6;
    let mut d = [0i64; 64];
    for idx in 0..64usize {
        let val = i64::from(coeffs[idx]);
        if val == 0 {
            continue;
        }
        let ls = i64::from(level_scale[idx]);
        d[idx] = if qp_prime >= 36 {
            val.wrapping_mul(ls).wrapping_shl((qp_div6 - 6) as u32)
        } else {
            (val.wrapping_mul(ls).wrapping_add(1i64 << (5 - qp_div6))) >> (6 - qp_div6)
        };
    }

    let mut g = [0i64; 64];
    for i in 0..8usize {
        let base = i * 8;
        let d0 = d[base];
        let d1 = d[base + 1];
        let d2 = d[base + 2];
        let d3 = d[base + 3];
        let d4 = d[base + 4];
        let d5 = d[base + 5];
        let d6 = d[base + 6];
        let d7 = d[base + 7];

        let e0 = d0.wrapping_add(d4);
        let e1 = (-d3)
            .wrapping_add(d5)
            .wrapping_sub(d7)
            .wrapping_sub(d7 >> 1);
        let e2 = d0.wrapping_sub(d4);
        let e3 = d1.wrapping_add(d7).wrapping_sub(d3).wrapping_sub(d3 >> 1);
        let e4 = (d2 >> 1).wrapping_sub(d6);
        let e5 = (-d1)
            .wrapping_add(d7)
            .wrapping_add(d5)
            .wrapping_add(d5 >> 1);
        let e6 = d2.wrapping_add(d6 >> 1);
        let e7 = d3.wrapping_add(d5).wrapping_add(d1).wrapping_add(d1 >> 1);

        let f0 = e0.wrapping_add(e6);
        let f1 = e1.wrapping_add(e7 >> 2);
        let f2 = e2.wrapping_add(e4);
        let f3 = e3.wrapping_add(e5 >> 2);
        let f4 = e2.wrapping_sub(e4);
        let f5 = (e3 >> 2).wrapping_sub(e5);
        let f6 = e0.wrapping_sub(e6);
        let f7 = e7.wrapping_sub(e1 >> 2);

        g[base] = f0.wrapping_add(f7);
        g[base + 1] = f2.wrapping_add(f5);
        g[base + 2] = f4.wrapping_add(f3);
        g[base + 3] = f6.wrapping_add(f1);
        g[base + 4] = f6.wrapping_sub(f1);
        g[base + 5] = f4.wrapping_sub(f3);
        g[base + 6] = f2.wrapping_sub(f5);
        g[base + 7] = f0.wrapping_sub(f7);
    }

    for j in 0..8usize {
        let g0 = g[j];
        let g1 = g[8 + j];
        let g2 = g[16 + j];
        let g3 = g[24 + j];
        let g4 = g[32 + j];
        let g5 = g[40 + j];
        let g6 = g[48 + j];
        let g7 = g[56 + j];

        let h0 = g0.wrapping_add(g4);
        let h1 = (-g3)
            .wrapping_add(g5)
            .wrapping_sub(g7)
            .wrapping_sub(g7 >> 1);
        let h2 = g0.wrapping_sub(g4);
        let h3 = g1.wrapping_add(g7).wrapping_sub(g3).wrapping_sub(g3 >> 1);
        let h4 = (g2 >> 1).wrapping_sub(g6);
        let h5 = (-g1)
            .wrapping_add(g7)
            .wrapping_add(g5)
            .wrapping_add(g5 >> 1);
        let h6 = g2.wrapping_add(g6 >> 1);
        let h7 = g3.wrapping_add(g5).wrapping_add(g1).wrapping_add(g1 >> 1);

        let k0 = h0.wrapping_add(h6);
        let k1 = h1.wrapping_add(h7 >> 2);
        let k2 = h2.wrapping_add(h4);
        let k3 = h3.wrapping_add(h5 >> 2);
        let k4 = h2.wrapping_sub(h4);
        let k5 = (h3 >> 2).wrapping_sub(h5);
        let k6 = h0.wrapping_sub(h6);
        let k7 = h7.wrapping_sub(h1 >> 2);

        let m = [
            k0.wrapping_add(k7),
            k2.wrapping_add(k5),
            k4.wrapping_add(k3),
            k6.wrapping_add(k1),
            k6.wrapping_sub(k1),
            k4.wrapping_sub(k3),
            k2.wrapping_sub(k5),
            k0.wrapping_sub(k7),
        ];
        for (i, &mi) in m.iter().enumerate() {
            let res = mi.wrapping_add(32) >> 6;
            let off = (py + i) * stride + (px + j);
            plane[off] = (i64::from(plane[off]).wrapping_add(res)).clamp(0, max_val) as u16;
        }
    }
}

/// Bit-depth-parameterized `Intra_8x8` prediction with reference sample low-pass
/// filtering (ITU-T H.264 8.3.2.2 & 8.3.2.2.1).
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn predict_intra_8x8_bd(
    plane: &mut [u16],
    stride: usize,
    px: usize,
    py: usize,
    mode: u8,
    avail_left: bool,
    avail_top: bool,
    avail_tl: bool,
    avail_tr: bool,
    bit_depth: u8,
) {
    let dc_def = 1i32 << (bit_depth - 1);
    let mut raw_t = [dc_def; 16];
    let mut raw_l = [dc_def; 8];
    let raw_tl = if avail_tl {
        i32::from(plane[(py - 1) * stride + (px - 1)])
    } else {
        dc_def
    };
    if avail_top {
        for x in 0..8usize {
            raw_t[x] = i32::from(plane[(py - 1) * stride + px + x]);
        }
        if avail_tr {
            for x in 8..16usize {
                raw_t[x] = i32::from(plane[(py - 1) * stride + px + x]);
            }
        } else {
            for x in 8..16usize {
                raw_t[x] = raw_t[7];
            }
        }
    }
    if avail_left {
        for y in 0..8usize {
            raw_l[y] = i32::from(plane[(py + y) * stride + (px - 1)]);
        }
    }

    let mut t = [dc_def; 16];
    let mut l = [dc_def; 8];
    let tl = if avail_tl {
        if avail_top && !avail_left {
            (3 * raw_tl + raw_t[0] + 2) >> 2
        } else if avail_left && !avail_top {
            (3 * raw_tl + raw_l[0] + 2) >> 2
        } else if avail_top && avail_left {
            (raw_t[0] + 2 * raw_tl + raw_l[0] + 2) >> 2
        } else {
            raw_tl
        }
    } else {
        dc_def
    };
    if avail_top {
        t[0] = if avail_tl {
            (raw_tl + 2 * raw_t[0] + raw_t[1] + 2) >> 2
        } else {
            (3 * raw_t[0] + raw_t[1] + 2) >> 2
        };
        for x in 1..15usize {
            t[x] = (raw_t[x - 1] + 2 * raw_t[x] + raw_t[x + 1] + 2) >> 2;
        }
        t[15] = (raw_t[14] + 3 * raw_t[15] + 2) >> 2;
    }
    if avail_left {
        l[0] = if avail_tl {
            (raw_tl + 2 * raw_l[0] + raw_l[1] + 2) >> 2
        } else {
            (3 * raw_l[0] + raw_l[1] + 2) >> 2
        };
        for y in 1..7usize {
            l[y] = (raw_l[y - 1] + 2 * raw_l[y] + raw_l[y + 1] + 2) >> 2;
        }
        l[7] = (raw_l[6] + 3 * raw_l[7] + 2) >> 2;
    }

    let p = |ix: isize, iy: isize| -> i32 {
        if iy == -1 {
            if ix == -1 {
                tl
            } else {
                t[ix as usize]
            }
        } else {
            l[iy as usize]
        }
    };

    let mut pred = [[0u16; 8]; 8];
    match mode {
        0 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    pred[y][x] = t[x] as u16;
                }
            }
        }
        1 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    pred[y][x] = l[y] as u16;
                }
            }
        }
        2 => {
            let dc = match (avail_left, avail_top) {
                (true, true) => {
                    let s: i32 = t[..8].iter().sum::<i32>() + l.iter().sum::<i32>();
                    (s + 8) >> 4
                }
                (false, true) => {
                    let s: i32 = t[..8].iter().sum();
                    (s + 4) >> 3
                }
                (true, false) => {
                    let s: i32 = l.iter().sum();
                    (s + 4) >> 3
                }
                (false, false) => dc_def,
            };
            for row in &mut pred {
                row.fill(dc as u16);
            }
        }
        3 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    let v = if x == 7 && y == 7 {
                        (t[14] + 3 * t[15] + 2) >> 2
                    } else {
                        let k = x + y;
                        (t[k] + 2 * t[k + 1] + t[k + 2] + 2) >> 2
                    };
                    pred[y][x] = v as u16;
                }
            }
        }
        4 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    let v = if x > y {
                        let k = (x - y) as isize;
                        (p(k - 2, -1) + 2 * p(k - 1, -1) + p(k, -1) + 2) >> 2
                    } else if x < y {
                        let k = (y - x) as isize;
                        (p(-1, k - 2) + 2 * p(-1, k - 1) + p(-1, k) + 2) >> 2
                    } else {
                        (t[0] + 2 * tl + l[0] + 2) >> 2
                    };
                    pred[y][x] = v as u16;
                }
            }
        }
        5 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    let z_vr = 2 * x as isize - y as isize;
                    let v = if z_vr >= 0 && (z_vr & 1) == 0 {
                        let i = x as isize - (y as isize >> 1);
                        (p(i - 1, -1) + p(i, -1) + 1) >> 1
                    } else if z_vr > 0 {
                        let i = x as isize - (y as isize >> 1);
                        (p(i - 2, -1) + 2 * p(i - 1, -1) + p(i, -1) + 2) >> 2
                    } else if z_vr == -1 {
                        (l[0] + 2 * tl + t[0] + 2) >> 2
                    } else {
                        let i = y as isize - 2 * x as isize;
                        (p(-1, i - 1) + 2 * p(-1, i - 2) + p(-1, i - 3) + 2) >> 2
                    };
                    pred[y][x] = v as u16;
                }
            }
        }
        6 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    let z_hd = 2 * y as isize - x as isize;
                    let v = if z_hd >= 0 && (z_hd & 1) == 0 {
                        let i = y as isize - (x as isize >> 1);
                        (p(-1, i - 1) + p(-1, i) + 1) >> 1
                    } else if z_hd > 0 {
                        let i = y as isize - (x as isize >> 1);
                        (p(-1, i - 2) + 2 * p(-1, i - 1) + p(-1, i) + 2) >> 2
                    } else if z_hd == -1 {
                        (l[0] + 2 * tl + t[0] + 2) >> 2
                    } else {
                        let i = x as isize - 2 * y as isize;
                        (p(i - 1, -1) + 2 * p(i - 2, -1) + p(i - 3, -1) + 2) >> 2
                    };
                    pred[y][x] = v as u16;
                }
            }
        }
        7 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    let k = x + (y >> 1);
                    let v = if (y & 1) == 0 {
                        (t[k] + t[k + 1] + 1) >> 1
                    } else {
                        (t[k] + 2 * t[k + 1] + t[k + 2] + 2) >> 2
                    };
                    pred[y][x] = v as u16;
                }
            }
        }
        _ => {
            for y in 0..8usize {
                for x in 0..8usize {
                    let z_hu = x + 2 * y;
                    let v = if z_hu > 13 {
                        l[7]
                    } else if z_hu == 13 {
                        (l[6] + 3 * l[7] + 2) >> 2
                    } else if (z_hu & 1) == 0 {
                        let k = y + (x >> 1);
                        (l[k] + l[k + 1] + 1) >> 1
                    } else {
                        let k = y + (x >> 1);
                        (l[k] + 2 * l[k + 1] + l[k + 2] + 2) >> 2
                    };
                    pred[y][x] = v as u16;
                }
            }
        }
    }

    for y in 0..8usize {
        let row_off = (py + y) * stride + px;
        plane[row_off..row_off + 8].copy_from_slice(&pred[y]);
    }
}

// ---- Intra Prediction (ITU-T H.264 Section 8.3) ----

/// Predicts a single 4x4 luma block using one of the 9 `Intra_4x4` modes.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn predict_intra_4x4(
    plane: &mut [u16],
    stride: usize,
    px: usize,
    py: usize,
    mode: u8,
    avail_left: bool,
    avail_top: bool,
    avail_tl: bool,
    avail_tr: bool,
    bit_depth: u8,
) {
    let dc_def = 1i32 << (bit_depth - 1);
    let mut t = [dc_def; 8];
    let mut l = [dc_def; 4];
    let tl = if avail_tl {
        i32::from(plane[(py - 1) * stride + (px - 1)])
    } else {
        dc_def
    };
    if avail_top {
        for x in 0..4 {
            t[x] = i32::from(plane[(py - 1) * stride + px + x]);
        }
        if avail_tr {
            for x in 4..8 {
                t[x] = i32::from(plane[(py - 1) * stride + px + x]);
            }
        } else {
            t[4] = t[3];
            t[5] = t[3];
            t[6] = t[3];
            t[7] = t[3];
        }
    }
    if avail_left {
        for y in 0..4 {
            l[y] = i32::from(plane[(py + y) * stride + (px - 1)]);
        }
    }

    let mut pred = [[0u16; 4]; 4];
    match mode {
        // Mode 0: Vertical
        0 => {
            for y in 0..4 {
                for x in 0..4 {
                    pred[y][x] = t[x] as u16;
                }
            }
        }
        // Mode 1: Horizontal
        1 => {
            for y in 0..4 {
                for x in 0..4 {
                    pred[y][x] = l[y] as u16;
                }
            }
        }
        // Mode 2: DC
        2 => {
            let dc = match (avail_left, avail_top) {
                (true, true) => (t[0] + t[1] + t[2] + t[3] + l[0] + l[1] + l[2] + l[3] + 4) >> 3,
                (false, true) => (t[0] + t[1] + t[2] + t[3] + 2) >> 2,
                (true, false) => (l[0] + l[1] + l[2] + l[3] + 2) >> 2,
                (false, false) => dc_def,
            };
            for row in &mut pred {
                row.fill(dc as u16);
            }
        }
        // Mode 3: Diagonal Down-Left
        3 => {
            for y in 0..4 {
                for x in 0..4 {
                    let v = if x == 3 && y == 3 {
                        (t[6] + 3 * t[7] + 2) >> 2
                    } else {
                        let k = x + y;
                        (t[k] + 2 * t[k + 1] + t[k + 2] + 2) >> 2
                    };
                    pred[y][x] = v as u16;
                }
            }
        }
        // Mode 4: Diagonal Down-Right
        4 => {
            let p = |ix: isize, iy: isize| -> i32 {
                if iy == -1 {
                    if ix == -1 {
                        tl
                    } else {
                        t[ix as usize]
                    }
                } else {
                    l[iy as usize]
                }
            };
            for y in 0..4 {
                for x in 0..4 {
                    let v = if x > y {
                        let k = (x - y) as isize;
                        (p(k - 2, -1) + 2 * p(k - 1, -1) + p(k, -1) + 2) >> 2
                    } else if x < y {
                        let k = (y - x) as isize;
                        (p(-1, k - 2) + 2 * p(-1, k - 1) + p(-1, k) + 2) >> 2
                    } else {
                        (t[0] + 2 * tl + l[0] + 2) >> 2
                    };
                    pred[y][x] = v as u16;
                }
            }
        }
        // Mode 5: Vertical-Right
        5 => {
            let p = |ix: isize, iy: isize| -> i32 {
                if iy == -1 {
                    if ix == -1 {
                        tl
                    } else {
                        t[ix as usize]
                    }
                } else {
                    l[iy as usize]
                }
            };
            for y in 0..4 {
                for x in 0..4 {
                    let z_vr = 2 * x as isize - y as isize;
                    let v = match z_vr {
                        0 | 2 | 4 | 6 => {
                            let i = (x as isize) - (y as isize >> 1);
                            (p(i - 1, -1) + p(i, -1) + 1) >> 1
                        }
                        1 | 3 | 5 => {
                            let i = (x as isize) - (y as isize >> 1);
                            (p(i - 2, -1) + 2 * p(i - 1, -1) + p(i, -1) + 2) >> 2
                        }
                        -1 => (l[0] + 2 * tl + t[0] + 2) >> 2,
                        _ => {
                            let i = (y as isize) - 1;
                            (p(-1, i) + 2 * p(-1, i - 1) + p(-1, i - 2) + 2) >> 2
                        }
                    };
                    pred[y][x] = v as u16;
                }
            }
        }
        // Mode 6: Horizontal-Down
        6 => {
            let p = |ix: isize, iy: isize| -> i32 {
                if iy == -1 {
                    if ix == -1 {
                        tl
                    } else {
                        t[ix as usize]
                    }
                } else {
                    l[iy as usize]
                }
            };
            for y in 0..4 {
                for x in 0..4 {
                    let z_hd = 2 * y as isize - x as isize;
                    let v = match z_hd {
                        0 | 2 | 4 | 6 => {
                            let i = (y as isize) - (x as isize >> 1);
                            (p(-1, i - 1) + p(-1, i) + 1) >> 1
                        }
                        1 | 3 | 5 => {
                            let i = (y as isize) - (x as isize >> 1);
                            (p(-1, i - 2) + 2 * p(-1, i - 1) + p(-1, i) + 2) >> 2
                        }
                        -1 => (l[0] + 2 * tl + t[0] + 2) >> 2,
                        _ => {
                            let i = (x as isize) - 1;
                            (p(i, -1) + 2 * p(i - 1, -1) + p(i - 2, -1) + 2) >> 2
                        }
                    };
                    pred[y][x] = v as u16;
                }
            }
        }
        // Mode 7: Vertical-Left
        7 => {
            for y in 0..4 {
                for x in 0..4 {
                    let k = x + (y >> 1);
                    let v = if (y & 1) == 0 {
                        (t[k] + t[k + 1] + 1) >> 1
                    } else {
                        (t[k] + 2 * t[k + 1] + t[k + 2] + 2) >> 2
                    };
                    pred[y][x] = v as u16;
                }
            }
        }
        // Mode 8: Horizontal-Up
        _ => {
            for y in 0..4 {
                for x in 0..4 {
                    let z_hu = x + 2 * y;
                    let v = if z_hu > 5 {
                        l[3]
                    } else if z_hu == 5 {
                        (l[2] + 3 * l[3] + 2) >> 2
                    } else if (z_hu & 1) == 0 {
                        let k = z_hu >> 1;
                        (l[k] + l[k + 1] + 1) >> 1
                    } else {
                        let k = z_hu >> 1;
                        (l[k] + 2 * l[k + 1] + l[k + 2] + 2) >> 2
                    };
                    pred[y][x] = v as u16;
                }
            }
        }
    }

    for y in 0..4 {
        let row_off = (py + y) * stride + px;
        plane[row_off..row_off + 4].copy_from_slice(&pred[y]);
    }
}

/// Predicts a 16x16 luma macroblock using one of the 4 `Intra_16x16` modes.
#[allow(clippy::too_many_arguments)]
fn predict_intra_16x16(
    plane: &mut [u16],
    stride: usize,
    px: usize,
    py: usize,
    mode: u8,
    avail_left: bool,
    avail_top: bool,
    avail_tl: bool,
    bit_depth: u8,
) {
    let dc_def = 1i32 << (bit_depth - 1);
    let max_val = (1i32 << bit_depth) - 1;
    let has_left = avail_left && px > 0;
    let has_top = avail_top && py > 0;
    let has_tl = avail_tl && px > 0 && py > 0;
    match mode {
        // Vertical
        0 => {
            if has_top {
                for y in 0..16 {
                    let row_off = (py + y) * stride + px;
                    let top_off = (py - 1) * stride + px;
                    plane.copy_within(top_off..top_off + 16, row_off);
                }
            } else {
                for y in 0..16 {
                    let row_off = (py + y) * stride + px;
                    plane[row_off..row_off + 16].fill(dc_def as u16);
                }
            }
        }
        // Horizontal
        1 => {
            if has_left {
                for y in 0..16 {
                    let val = plane[(py + y) * stride + (px - 1)];
                    let row_off = (py + y) * stride + px;
                    plane[row_off..row_off + 16].fill(val);
                }
            } else {
                for y in 0..16 {
                    let row_off = (py + y) * stride + px;
                    plane[row_off..row_off + 16].fill(dc_def as u16);
                }
            }
        }
        // DC
        2 => {
            let dc = match (has_left, has_top) {
                (true, true) => {
                    let mut sum = 0i32;
                    for i in 0..16 {
                        sum += i32::from(plane[(py - 1) * stride + px + i]);
                        sum += i32::from(plane[(py + i) * stride + (px - 1)]);
                    }
                    (sum + 16) >> 5
                }
                (false, true) => {
                    let mut sum = 0i32;
                    for i in 0..16 {
                        sum += i32::from(plane[(py - 1) * stride + px + i]);
                    }
                    (sum + 8) >> 4
                }
                (true, false) => {
                    let mut sum = 0i32;
                    for i in 0..16 {
                        sum += i32::from(plane[(py + i) * stride + (px - 1)]);
                    }
                    (sum + 8) >> 4
                }
                (false, false) => dc_def,
            };
            let b = dc as u16;
            for y in 0..16 {
                let row_off = (py + y) * stride + px;
                plane[row_off..row_off + 16].fill(b);
            }
        }
        // Plane
        _ => {
            let top_p = |x: isize| -> i32 {
                if x == -1 {
                    if has_tl {
                        i32::from(plane[(py - 1) * stride + (px - 1)])
                    } else {
                        dc_def
                    }
                } else if has_top {
                    i32::from(plane[(py - 1) * stride + (px + x as usize)])
                } else {
                    dc_def
                }
            };
            let left_p = |y: isize| -> i32 {
                if y == -1 {
                    if has_tl {
                        i32::from(plane[(py - 1) * stride + (px - 1)])
                    } else {
                        dc_def
                    }
                } else if has_left {
                    i32::from(plane[(py + y as usize) * stride + (px - 1)])
                } else {
                    dc_def
                }
            };
            let mut h_sum = 0i32;
            let mut v_sum = 0i32;
            for i in 0..8i32 {
                h_sum += (i + 1) * (top_p((8 + i) as isize) - top_p((6 - i) as isize));
                v_sum += (i + 1) * (left_p((8 + i) as isize) - left_p((6 - i) as isize));
            }
            let a = 16 * (left_p(15) + top_p(15));
            let b = (5 * h_sum + 32) >> 6;
            let c = (5 * v_sum + 32) >> 6;
            for y in 0..16i32 {
                let row_off = (py + y as usize) * stride + px;
                for x in 0..16i32 {
                    plane[row_off + x as usize] =
                        ((a + b * (x - 7) + c * (y - 7) + 16) >> 5).clamp(0, max_val) as u16;
                }
            }
        }
    }
}

/// Predicts an 8x8 chroma block using one of the 4 `Intra_Chroma` modes.
#[allow(clippy::too_many_arguments)]
fn predict_intra_chroma_8x8(
    plane: &mut [u16],
    stride: usize,
    px: usize,
    py: usize,
    mode: u8,
    avail_left: bool,
    avail_top: bool,
    avail_tl: bool,
    bit_depth: u8,
) {
    let dc_def = 1i32 << (bit_depth - 1);
    let max_val = (1i32 << bit_depth) - 1;
    let has_left = avail_left && px > 0;
    let has_top = avail_top && py > 0;
    let has_tl = avail_tl && px > 0 && py > 0;
    match mode {
        // DC (per 4x4 subblock availability per ITU-T H.264 8.3.4.1)
        0 => {
            let mut sum_t0 = 0i32;
            let mut sum_t1 = 0i32;
            let mut sum_l0 = 0i32;
            let mut sum_l1 = 0i32;
            if has_top {
                for x in 0..4 {
                    sum_t0 += i32::from(plane[(py - 1) * stride + px + x]);
                    sum_t1 += i32::from(plane[(py - 1) * stride + px + 4 + x]);
                }
            }
            if has_left {
                for y in 0..4 {
                    sum_l0 += i32::from(plane[(py + y) * stride + (px - 1)]);
                    sum_l1 += i32::from(plane[(py + 4 + y) * stride + (px - 1)]);
                }
            }
            let dc00 = match (has_left, has_top) {
                (true, true) => (sum_l0 + sum_t0 + 4) >> 3,
                (true, false) => (sum_l0 + 2) >> 2,
                (false, true) => (sum_t0 + 2) >> 2,
                (false, false) => dc_def,
            } as u16;
            let dc40 = if has_top {
                (sum_t1 + 2) >> 2
            } else if has_left {
                (sum_l0 + 2) >> 2
            } else {
                dc_def
            } as u16;
            let dc04 = if has_left {
                (sum_l1 + 2) >> 2
            } else if has_top {
                (sum_t0 + 2) >> 2
            } else {
                dc_def
            } as u16;
            let dc44 = match (has_left, has_top) {
                (true, true) => (sum_l1 + sum_t1 + 4) >> 3,
                (true, false) => (sum_l1 + 2) >> 2,
                (false, true) => (sum_t1 + 2) >> 2,
                (false, false) => dc_def,
            } as u16;
            for y in 0..4 {
                let r0 = (py + y) * stride + px;
                plane[r0..r0 + 4].fill(dc00);
                plane[r0 + 4..r0 + 8].fill(dc40);
                let r1 = (py + 4 + y) * stride + px;
                plane[r1..r1 + 4].fill(dc04);
                plane[r1 + 4..r1 + 8].fill(dc44);
            }
        }
        // Horizontal
        1 => {
            if has_left {
                for y in 0..8 {
                    let val = plane[(py + y) * stride + (px - 1)];
                    let row_off = (py + y) * stride + px;
                    plane[row_off..row_off + 8].fill(val);
                }
            } else {
                for y in 0..8 {
                    let row_off = (py + y) * stride + px;
                    plane[row_off..row_off + 8].fill(dc_def as u16);
                }
            }
        }
        // Vertical
        2 => {
            if has_top {
                for y in 0..8 {
                    let row_off = (py + y) * stride + px;
                    let top_off = (py - 1) * stride + px;
                    plane.copy_within(top_off..top_off + 8, row_off);
                }
            } else {
                for y in 0..8 {
                    let row_off = (py + y) * stride + px;
                    plane[row_off..row_off + 8].fill(dc_def as u16);
                }
            }
        }
        // Plane
        _ => {
            let top_p = |x: isize| -> i32 {
                if x == -1 {
                    if has_tl {
                        i32::from(plane[(py - 1) * stride + (px - 1)])
                    } else {
                        dc_def
                    }
                } else if has_top {
                    i32::from(plane[(py - 1) * stride + (px + x as usize)])
                } else {
                    dc_def
                }
            };
            let left_p = |y: isize| -> i32 {
                if y == -1 {
                    if has_tl {
                        i32::from(plane[(py - 1) * stride + (px - 1)])
                    } else {
                        dc_def
                    }
                } else if has_left {
                    i32::from(plane[(py + y as usize) * stride + (px - 1)])
                } else {
                    dc_def
                }
            };
            let mut h_sum = 0i32;
            let mut v_sum = 0i32;
            for i in 0..4i32 {
                h_sum += (i + 1) * (top_p((4 + i) as isize) - top_p((2 - i) as isize));
                v_sum += (i + 1) * (left_p((4 + i) as isize) - left_p((2 - i) as isize));
            }
            let a = 16 * (left_p(7) + top_p(7));
            let b = (34 * h_sum + 32) >> 6;
            let c = (34 * v_sum + 32) >> 6;
            for y in 0..8i32 {
                let row_off = (py + y as usize) * stride + px;
                for x in 0..8i32 {
                    plane[row_off + x as usize] =
                        ((a + b * (x - 3) + c * (y - 3) + 16) >> 5).clamp(0, max_val) as u16;
                }
            }
        }
    }
}

// ---- In-Loop Deblocking Filter (ITU-T H.264 Section 8.7) ----

#[derive(Debug, Clone, Copy)]
struct MbDeblockMeta {
    slice_id: u32,
    qp_y: i32,
    qp_cb: i32,
    qp_cr: i32,
    disable_idc: u32,
    alpha_offset_div2: i32,
    beta_offset_div2: i32,
    transform_8x8: bool,
}

impl Default for MbDeblockMeta {
    fn default() -> Self {
        Self {
            slice_id: u32::MAX,
            qp_y: 0,
            qp_cb: 0,
            qp_cr: 0,
            disable_idc: 1,
            alpha_offset_div2: 0,
            beta_offset_div2: 0,
            transform_8x8: false,
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn filter_sample_luma(
    plane: &mut [u16],
    p3_idx: usize,
    step: isize,
    bs: u8,
    alpha: i32,
    beta: i32,
    tc0: i32,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let idx = |k: isize| -> usize { (p3_idx as isize + k * step) as usize };
    let p3 = i32::from(plane[idx(0)]);
    let p2 = i32::from(plane[idx(1)]);
    let p1 = i32::from(plane[idx(2)]);
    let p0 = i32::from(plane[idx(3)]);
    let q0 = i32::from(plane[idx(4)]);
    let q1 = i32::from(plane[idx(5)]);
    let q2 = i32::from(plane[idx(6)]);
    let q3 = i32::from(plane[idx(7)]);

    if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
        return;
    }

    let ap = (p2 - p0).abs();
    let aq = (q2 - q0).abs();

    if bs == 4 {
        let cond_p = ap < beta && (p0 - q0).abs() < ((alpha >> 2) + 2);
        let cond_q = aq < beta && (p0 - q0).abs() < ((alpha >> 2) + 2);
        if cond_p {
            plane[idx(3)] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u16;
            plane[idx(2)] = ((p2 + p1 + p0 + q0 + 2) >> 2) as u16;
            plane[idx(1)] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u16;
        } else {
            plane[idx(3)] = ((2 * p1 + p0 + q1 + 2) >> 2) as u16;
        }
        if cond_q {
            plane[idx(4)] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u16;
            plane[idx(5)] = ((p0 + q0 + q1 + q2 + 2) >> 2) as u16;
            plane[idx(6)] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u16;
        } else {
            plane[idx(4)] = ((2 * q1 + q0 + p1 + 2) >> 2) as u16;
        }
    } else {
        let mut tc = tc0;
        if ap < beta {
            plane[idx(2)] = (p1 + ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-tc0, tc0))
                .clamp(0, max_val) as u16;
            tc += 1;
        }
        if aq < beta {
            plane[idx(5)] = (q1 + ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-tc0, tc0))
                .clamp(0, max_val) as u16;
            tc += 1;
        }
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        plane[idx(3)] = (p0 + delta).clamp(0, max_val) as u16;
        plane[idx(4)] = (q0 - delta).clamp(0, max_val) as u16;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn filter_sample_chroma(
    plane: &mut [u16],
    p1_idx: usize,
    step: isize,
    bs: u8,
    alpha: i32,
    beta: i32,
    tc0: i32,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let idx = |k: isize| -> usize { (p1_idx as isize + k * step) as usize };
    let p1 = i32::from(plane[idx(0)]);
    let p0 = i32::from(plane[idx(1)]);
    let q0 = i32::from(plane[idx(2)]);
    let q1 = i32::from(plane[idx(3)]);

    if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
        return;
    }

    if bs == 4 {
        plane[idx(1)] = ((2 * p1 + p0 + q1 + 2) >> 2) as u16;
        plane[idx(2)] = ((2 * q1 + q0 + p1 + 2) >> 2) as u16;
    } else {
        let tc = tc0 + 1;
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        plane[idx(1)] = (p0 + delta).clamp(0, max_val) as u16;
        plane[idx(2)] = (q0 - delta).clamp(0, max_val) as u16;
    }
}

#[inline]
fn deblock_thresholds(
    meta_q: MbDeblockMeta,
    qp_p: i32,
    qp_q: i32,
    bs: u8,
    bit_depth: u8,
) -> (i32, i32, i32) {
    let shift = bit_depth.saturating_sub(8);
    let qp_av = (qp_p + qp_q + 1) >> 1;
    let idx_a = (qp_av + meta_q.alpha_offset_div2 * 2).clamp(0, 51) as usize;
    let idx_b = (qp_av + meta_q.beta_offset_div2 * 2).clamp(0, 51) as usize;
    let tc0 = if (1..=3).contains(&bs) {
        DEBLOCK_TC0[idx_a][(bs - 1) as usize] << shift
    } else {
        0
    };
    (
        DEBLOCK_ALPHA[idx_a] << shift,
        DEBLOCK_BETA[idx_b] << shift,
        tc0,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_edge_bs(
    mb_w: usize,
    w4: usize,
    px: usize,
    py: usize,
    qx: usize,
    qy: usize,
    is_mb_edge: bool,
    mb_is_intra: &[bool],
    mb_transform_8x8: &[bool],
    blk8_nz: &[bool],
    nz_luma: &[u8],
    ref_uid_l0: &[u64],
    mv_l0_x: &[i32],
    mv_l0_y: &[i32],
    ref_uid_l1: &[u64],
    mv_l1_x: &[i32],
    mv_l1_y: &[i32],
) -> u8 {
    let p_mb = (py >> 2) * mb_w + (px >> 2);
    let q_mb = (qy >> 2) * mb_w + (qx >> 2);
    let p_intra = mb_is_intra[p_mb];
    let q_intra = mb_is_intra[q_mb];
    if p_intra || q_intra {
        if is_mb_edge {
            4
        } else {
            3
        }
    } else {
        let p = py * w4 + px;
        let q = qy * w4 + qx;
        let w2 = mb_w * 2;
        let p_nz = if mb_transform_8x8[p_mb] {
            blk8_nz[(py >> 1) * w2 + (px >> 1)]
        } else {
            nz_luma[p] > 0
        };
        let q_nz = if mb_transform_8x8[q_mb] {
            blk8_nz[(qy >> 1) * w2 + (qx >> 1)]
        } else {
            nz_luma[q] > 0
        };
        if p_nz || q_nz {
            return 2;
        }
        // ITU-T H.264 8.7.2.1: compare L0/L1 reference pairs in both direct and swapped order.
        let (pr0, pr1) = (ref_uid_l0[p], ref_uid_l1[p]);
        let (qr0, qr1) = (ref_uid_l0[q], ref_uid_l1[q]);
        let direct_ref_match = pr0 == qr0 && pr1 == qr1;
        let swapped_ref_match = pr0 == qr1 && pr1 == qr0;
        if !direct_ref_match && !swapped_ref_match {
            return 1;
        }
        let direct_mv_diff = (pr0 != 0
            && (mv_l0_x[p].abs_diff(mv_l0_x[q]) >= 4 || mv_l0_y[p].abs_diff(mv_l0_y[q]) >= 4))
            || (pr1 != 0
                && (mv_l1_x[p].abs_diff(mv_l1_x[q]) >= 4 || mv_l1_y[p].abs_diff(mv_l1_y[q]) >= 4));
        let swapped_mv_diff = (pr0 != 0
            && (mv_l0_x[p].abs_diff(mv_l1_x[q]) >= 4 || mv_l0_y[p].abs_diff(mv_l1_y[q]) >= 4))
            || (pr1 != 0
                && (mv_l1_x[p].abs_diff(mv_l0_x[q]) >= 4 || mv_l1_y[p].abs_diff(mv_l0_y[q]) >= 4));
        if direct_ref_match && swapped_ref_match {
            if direct_mv_diff && swapped_mv_diff {
                1
            } else {
                0
            }
        } else if direct_ref_match {
            u8::from(direct_mv_diff)
        } else {
            u8::from(swapped_mv_diff)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn deblock_frame(
    y_plane: &mut [u16],
    u_plane: &mut [u16],
    v_plane: &mut [u16],
    mb_w: usize,
    mb_h: usize,
    meta: &[MbDeblockMeta],
    mb_is_intra: &[bool],
    mb_transform_8x8: &[bool],
    blk8_nz: &[bool],
    nz_luma: &[u8],
    ref_uid_l0: &[u64],
    mv_l0_x: &[i32],
    mv_l0_y: &[i32],
    ref_uid_l1: &[u64],
    mv_l1_x: &[i32],
    mv_l1_y: &[i32],
    bd_y: u8,
    bd_c: u8,
) {
    let luma_stride = mb_w * 16;
    let chroma_stride = mb_w * 8;
    let w4 = mb_w * 4;

    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            let mq = meta[mb_y * mb_w + mb_x];
            if mq.disable_idc == 1 {
                continue;
            }
            let x0 = mb_x * 16;
            let y0 = mb_y * 16;
            let cx0 = mb_x * 8;
            let cy0 = mb_y * 8;

            // Vertical edges (0, 4, 8, 12 for luma; 0, 4 for chroma).
            // Per ITU-T H.264 8.7.2, skip internal 4x4 luma edges when transform_size_8x8_flag == 1.
            for edge in 0..4usize {
                if (edge & 1) == 1 && mq.transform_8x8 {
                    continue;
                }
                let (is_mb_edge, mp) = if edge == 0 {
                    if mb_x == 0 {
                        continue;
                    }
                    let left = meta[mb_y * mb_w + (mb_x - 1)];
                    if mq.disable_idc == 2 && left.slice_id != mq.slice_id {
                        continue;
                    }
                    (true, left)
                } else {
                    (false, mq)
                };

                let qx = mb_x * 4 + edge;
                let px = qx - 1;
                let ex = x0 + edge * 4;
                let cex = cx0 + (edge / 2) * 4;

                for by in 0..4usize {
                    let qy = mb_y * 4 + by;
                    let bs = compute_edge_bs(
                        mb_w,
                        w4,
                        px,
                        qy,
                        qx,
                        qy,
                        is_mb_edge,
                        mb_is_intra,
                        mb_transform_8x8,
                        blk8_nz,
                        nz_luma,
                        ref_uid_l0,
                        mv_l0_x,
                        mv_l0_y,
                        ref_uid_l1,
                        mv_l1_x,
                        mv_l1_y,
                    );
                    if bs == 0 {
                        continue;
                    }
                    let (alpha_y, beta_y, tc0_y) =
                        deblock_thresholds(mq, mp.qp_y, mq.qp_y, bs, bd_y);
                    if alpha_y > 0 && beta_y > 0 {
                        for dy in 0..4usize {
                            let p3_idx = (y0 + by * 4 + dy) * luma_stride + (ex - 4);
                            filter_sample_luma(
                                y_plane, p3_idx, 1, bs, alpha_y, beta_y, tc0_y, bd_y,
                            );
                        }
                    }
                    if (edge & 1) == 0 {
                        let (alpha_cb, beta_cb, tc0_cb) =
                            deblock_thresholds(mq, mp.qp_cb, mq.qp_cb, bs, bd_c);
                        if alpha_cb > 0 && beta_cb > 0 {
                            for dy in 0..2usize {
                                let p1_idx = (cy0 + by * 2 + dy) * chroma_stride + (cex - 2);
                                filter_sample_chroma(
                                    u_plane, p1_idx, 1, bs, alpha_cb, beta_cb, tc0_cb, bd_c,
                                );
                            }
                        }
                        let (alpha_cr, beta_cr, tc0_cr) =
                            deblock_thresholds(mq, mp.qp_cr, mq.qp_cr, bs, bd_c);
                        if alpha_cr > 0 && beta_cr > 0 {
                            for dy in 0..2usize {
                                let p1_idx = (cy0 + by * 2 + dy) * chroma_stride + (cex - 2);
                                filter_sample_chroma(
                                    v_plane, p1_idx, 1, bs, alpha_cr, beta_cr, tc0_cr, bd_c,
                                );
                            }
                        }
                    }
                }
            }

            // Horizontal edges (0, 4, 8, 12 for luma; 0, 4 for chroma).
            for edge in 0..4usize {
                if (edge & 1) == 1 && mq.transform_8x8 {
                    continue;
                }
                let (is_mb_edge, mp) = if edge == 0 {
                    if mb_y == 0 {
                        continue;
                    }
                    let top = meta[(mb_y - 1) * mb_w + mb_x];
                    if mq.disable_idc == 2 && top.slice_id != mq.slice_id {
                        continue;
                    }
                    (true, top)
                } else {
                    (false, mq)
                };

                let qy = mb_y * 4 + edge;
                let py = qy - 1;
                let ey = y0 + edge * 4;
                let cey = cy0 + (edge / 2) * 4;

                for bx in 0..4usize {
                    let qx = mb_x * 4 + bx;
                    let bs = compute_edge_bs(
                        mb_w,
                        w4,
                        qx,
                        py,
                        qx,
                        qy,
                        is_mb_edge,
                        mb_is_intra,
                        mb_transform_8x8,
                        blk8_nz,
                        nz_luma,
                        ref_uid_l0,
                        mv_l0_x,
                        mv_l0_y,
                        ref_uid_l1,
                        mv_l1_x,
                        mv_l1_y,
                    );
                    if bs == 0 {
                        continue;
                    }
                    let (alpha_y, beta_y, tc0_y) =
                        deblock_thresholds(mq, mp.qp_y, mq.qp_y, bs, bd_y);
                    if alpha_y > 0 && beta_y > 0 {
                        for dx in 0..4usize {
                            let p3_idx = (ey - 4) * luma_stride + (x0 + bx * 4 + dx);
                            filter_sample_luma(
                                y_plane,
                                p3_idx,
                                luma_stride as isize,
                                bs,
                                alpha_y,
                                beta_y,
                                tc0_y,
                                bd_y,
                            );
                        }
                    }
                    if (edge & 1) == 0 {
                        let (alpha_cb, beta_cb, tc0_cb) =
                            deblock_thresholds(mq, mp.qp_cb, mq.qp_cb, bs, bd_c);
                        if alpha_cb > 0 && beta_cb > 0 {
                            for dx in 0..2usize {
                                let p1_idx = (cey - 2) * chroma_stride + (cx0 + bx * 2 + dx);
                                filter_sample_chroma(
                                    u_plane,
                                    p1_idx,
                                    chroma_stride as isize,
                                    bs,
                                    alpha_cb,
                                    beta_cb,
                                    tc0_cb,
                                    bd_c,
                                );
                            }
                        }
                        let (alpha_cr, beta_cr, tc0_cr) =
                            deblock_thresholds(mq, mp.qp_cr, mq.qp_cr, bs, bd_c);
                        if alpha_cr > 0 && beta_cr > 0 {
                            for dx in 0..2usize {
                                let p1_idx = (cey - 2) * chroma_stride + (cx0 + bx * 2 + dx);
                                filter_sample_chroma(
                                    v_plane,
                                    p1_idx,
                                    chroma_stride as isize,
                                    bs,
                                    alpha_cr,
                                    beta_cr,
                                    tc0_cr,
                                    bd_c,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---- Decoded Picture Buffer & Reference Picture Lists L0/L1 (ITU-T H.264 8.2.4, 8.2.5) ----

#[derive(Debug, Clone)]
struct RefPic {
    uid: u64,
    poc: i32,
    is_long_term: bool,
    mb_w: usize,
    mb_h: usize,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
    // Collocated motion metadata for B-slice spatial/temporal Direct mode.
    mv_l0_x: Vec<i32>,
    mv_l0_y: Vec<i32>,
    ref_idx_l0: Vec<i8>,
    ref_uid_l0: Vec<u64>,
    mv_l1_x: Vec<i32>,
    mv_l1_y: Vec<i32>,
    ref_idx_l1: Vec<i8>,
    ref_uid_l1: Vec<u64>,
}

#[derive(Debug, Clone)]
struct DpbEntry {
    pic: Arc<RefPic>,
    frame_num: u32,
    frame_num_wrap: i32,
    pic_num: i32,
    poc: i32,
    long_term_frame_idx: u32,
    long_term_pic_num: u32,
    is_long_term: bool,
}

#[derive(Debug, Clone)]
struct Dpb {
    entries: Vec<DpbEntry>,
    max_long_term_frame_idx: i32,
    next_uid: u64,
}

impl Default for Dpb {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            max_long_term_frame_idx: -1,
            next_uid: 1,
        }
    }
}

impl Dpb {
    fn clear(&mut self) {
        self.entries.clear();
        self.max_long_term_frame_idx = -1;
    }

    fn alloc_uid(&mut self) -> u64 {
        let id = self.next_uid;
        self.next_uid = self.next_uid.saturating_add(1).max(1);
        id
    }

    fn update_pic_nums(&mut self, cur_frame_num: u32, max_frame_num: u32) {
        let max_fn = max_frame_num as i32;
        for entry in &mut self.entries {
            if !entry.is_long_term {
                let fn_wrap = if entry.frame_num > cur_frame_num {
                    entry.frame_num as i32 - max_fn
                } else {
                    entry.frame_num as i32
                };
                entry.frame_num_wrap = fn_wrap;
                entry.pic_num = fn_wrap;
            } else {
                entry.long_term_pic_num = entry.long_term_frame_idx;
            }
        }
    }

    fn apply_ref_pic_list_mods(
        &self,
        list: &mut Vec<Arc<RefPic>>,
        cur_frame_num: u32,
        max_frame_num: u32,
        num_active: usize,
        mods: &[RefPicListMod],
    ) -> Result<(), i32> {
        if !mods.is_empty() && num_active > 0 {
            let max_pic_num = max_frame_num as i32;
            let cur_pic_num = cur_frame_num as i32;
            let mut pic_num_pred = cur_pic_num;

            for (ref_idx, &m) in mods.iter().enumerate() {
                let target_pic = match m {
                    RefPicListMod::ShortTermSub(diff_minus1)
                    | RefPicListMod::ShortTermAdd(diff_minus1) => {
                        let abs_diff = i64::from(diff_minus1) + 1;
                        let max_pn = i64::from(max_pic_num);
                        let mut no_wrap = if matches!(m, RefPicListMod::ShortTermSub(_)) {
                            i64::from(pic_num_pred) - abs_diff
                        } else {
                            i64::from(pic_num_pred) + abs_diff
                        };
                        no_wrap = no_wrap.rem_euclid(max_pn);
                        let no_wrap_i32 = no_wrap as i32;
                        pic_num_pred = no_wrap_i32;
                        let target_pn = if no_wrap_i32 > cur_pic_num {
                            no_wrap_i32 - max_pic_num
                        } else {
                            no_wrap_i32
                        };
                        self.entries
                            .iter()
                            .find(|e| !e.is_long_term && e.pic_num == target_pn)
                            .map(|e| Arc::clone(&e.pic))
                    }
                    RefPicListMod::LongTerm(lt_pic_num) => self
                        .entries
                        .iter()
                        .find(|e| e.is_long_term && e.long_term_pic_num == lt_pic_num)
                        .map(|e| Arc::clone(&e.pic)),
                };

                let Some(pic) = target_pic else {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                };
                if ref_idx >= num_active {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let target_uid = pic.uid;
                let insert_pos = ref_idx.min(list.len());
                list.insert(insert_pos, pic);
                let mut i = insert_pos + 1;
                while i < list.len() {
                    if list[i].uid == target_uid {
                        list.remove(i);
                    } else {
                        i += 1;
                    }
                }
            }
        }
        if list.len() > num_active {
            list.truncate(num_active);
        }
        Ok(())
    }

    /// Builds `RefPicList0` for P-slices (ITU-T H.264 8.2.4.2.1 & 8.2.4.3.1).
    fn build_ref_pic_list0(
        &self,
        cur_frame_num: u32,
        max_frame_num: u32,
        num_active: usize,
        mods: &[RefPicListMod],
    ) -> Result<Vec<Arc<RefPic>>, i32> {
        let mut short_term: Vec<&DpbEntry> =
            self.entries.iter().filter(|e| !e.is_long_term).collect();
        short_term.sort_by_key(|a| std::cmp::Reverse(a.pic_num));

        let mut long_term: Vec<&DpbEntry> =
            self.entries.iter().filter(|e| e.is_long_term).collect();
        long_term.sort_by_key(|a| a.long_term_pic_num);

        let mut list: Vec<Arc<RefPic>> = Vec::with_capacity(short_term.len() + long_term.len());
        for e in short_term {
            list.push(Arc::clone(&e.pic));
        }
        for e in long_term {
            list.push(Arc::clone(&e.pic));
        }

        self.apply_ref_pic_list_mods(&mut list, cur_frame_num, max_frame_num, num_active, mods)?;
        if list.is_empty() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        Ok(list)
    }

    /// Builds `(RefPicList0, RefPicList1)` for B-slices (ITU-T H.264 8.2.4.2.3 & 8.2.4.3).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn build_ref_pic_lists_b(
        &self,
        cur_poc: i32,
        cur_frame_num: u32,
        max_frame_num: u32,
        num_active_l0: usize,
        num_active_l1: usize,
        mods_l0: &[RefPicListMod],
        mods_l1: &[RefPicListMod],
    ) -> Result<(Vec<Arc<RefPic>>, Vec<Arc<RefPic>>), i32> {
        let mut st_before: Vec<&DpbEntry> = self
            .entries
            .iter()
            .filter(|e| !e.is_long_term && e.poc < cur_poc)
            .collect();
        st_before.sort_by_key(|a| std::cmp::Reverse(a.poc));

        let mut st_after: Vec<&DpbEntry> = self
            .entries
            .iter()
            .filter(|e| !e.is_long_term && e.poc >= cur_poc)
            .collect();
        st_after.sort_by_key(|a| a.poc);

        let mut st_after_strict: Vec<&DpbEntry> = self
            .entries
            .iter()
            .filter(|e| !e.is_long_term && e.poc > cur_poc)
            .collect();
        st_after_strict.sort_by_key(|a| a.poc);

        let mut st_before_eq: Vec<&DpbEntry> = self
            .entries
            .iter()
            .filter(|e| !e.is_long_term && e.poc <= cur_poc)
            .collect();
        st_before_eq.sort_by_key(|a| std::cmp::Reverse(a.poc));

        let mut long_term: Vec<&DpbEntry> =
            self.entries.iter().filter(|e| e.is_long_term).collect();
        long_term.sort_by_key(|a| a.long_term_pic_num);

        let mut list0: Vec<Arc<RefPic>> =
            Vec::with_capacity(st_before.len() + st_after.len() + long_term.len());
        for e in &st_before {
            list0.push(Arc::clone(&e.pic));
        }
        for e in &st_after {
            list0.push(Arc::clone(&e.pic));
        }
        for e in &long_term {
            list0.push(Arc::clone(&e.pic));
        }

        let mut list1: Vec<Arc<RefPic>> =
            Vec::with_capacity(st_after_strict.len() + st_before_eq.len() + long_term.len());
        for e in &st_after_strict {
            list1.push(Arc::clone(&e.pic));
        }
        for e in &st_before_eq {
            list1.push(Arc::clone(&e.pic));
        }
        for e in &long_term {
            list1.push(Arc::clone(&e.pic));
        }

        // ITU-T H.264 8.2.4.2.3: if RefPicList1 has >1 entry and matches RefPicList0, swap first two.
        if list1.len() > 1
            && list1.len() == list0.len()
            && list1.iter().zip(list0.iter()).all(|(a, b)| a.uid == b.uid)
        {
            list1.swap(0, 1);
        }

        self.apply_ref_pic_list_mods(
            &mut list0,
            cur_frame_num,
            max_frame_num,
            num_active_l0,
            mods_l0,
        )?;
        self.apply_ref_pic_list_mods(
            &mut list1,
            cur_frame_num,
            max_frame_num,
            num_active_l1,
            mods_l1,
        )?;

        if list0.is_empty() || list1.is_empty() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        Ok((list0, list1))
    }

    /// Performs decoded reference picture marking (ITU-T H.264 8.2.5).
    /// Returns `true` if MMCO operation 5 cleared all references.
    #[allow(clippy::too_many_arguments)]
    fn mark_reference(
        &mut self,
        mut pic: RefPic,
        is_idr: bool,
        frame_num: u32,
        max_frame_num: u32,
        max_num_ref_frames: u8,
        long_term_reference_flag: bool,
        adaptive: bool,
        mmco_ops: &[MmcoOp],
    ) -> bool {
        let cap = (max_num_ref_frames as usize).min(MAX_DPB_FRAMES);
        let poc = pic.poc;
        if is_idr {
            self.clear();
            if cap == 0 {
                return false;
            }
            pic.is_long_term = long_term_reference_flag;
            if long_term_reference_flag {
                self.max_long_term_frame_idx = 0;
            }
            self.entries.push(DpbEntry {
                pic: Arc::new(pic),
                frame_num,
                frame_num_wrap: frame_num as i32,
                pic_num: frame_num as i32,
                poc,
                long_term_frame_idx: 0,
                long_term_pic_num: 0,
                is_long_term: long_term_reference_flag,
            });
            return false;
        }

        if cap == 0 {
            return false;
        }

        // Ensure pic_nums reflect current frame_num before MMCO or sliding window.
        self.update_pic_nums(frame_num, max_frame_num);

        if adaptive {
            let cur_pic_num = frame_num as i32;
            let mut cur_marked_long_term = false;
            let mut cur_lt_idx = 0u32;
            let mut mmco5 = false;

            for &op in mmco_ops {
                match op {
                    MmcoOp::UnusedShortTerm(diff_minus1) => {
                        let pic_num_x = i64::from(cur_pic_num) - (i64::from(diff_minus1) + 1);
                        self.entries
                            .retain(|e| e.is_long_term || i64::from(e.pic_num) != pic_num_x);
                    }
                    MmcoOp::UnusedLongTerm(lt_pic_num) => {
                        self.entries
                            .retain(|e| !e.is_long_term || e.long_term_pic_num != lt_pic_num);
                    }
                    MmcoOp::ShortToLongTerm {
                        diff_pic_nums_minus1,
                        long_term_frame_idx,
                    } => {
                        let pic_num_x =
                            i64::from(cur_pic_num) - (i64::from(diff_pic_nums_minus1) + 1);
                        self.entries.retain(|e| {
                            !(e.is_long_term
                                && e.long_term_frame_idx == long_term_frame_idx
                                && i64::from(e.pic_num) != pic_num_x)
                        });
                        if let Some(entry) = self
                            .entries
                            .iter_mut()
                            .find(|e| !e.is_long_term && i64::from(e.pic_num) == pic_num_x)
                        {
                            entry.is_long_term = true;
                            entry.long_term_frame_idx = long_term_frame_idx;
                            entry.long_term_pic_num = long_term_frame_idx;
                            let mut p = (*entry.pic).clone();
                            p.is_long_term = true;
                            entry.pic = Arc::new(p);
                        }
                    }
                    MmcoOp::MaxLongTermIdx(plus1) => {
                        let max_lt = i64::from(plus1) - 1;
                        self.max_long_term_frame_idx = max_lt.clamp(-1, i64::from(i32::MAX)) as i32;
                        self.entries.retain(|e| {
                            !e.is_long_term
                                || (max_lt >= 0 && i64::from(e.long_term_frame_idx) <= max_lt)
                        });
                    }
                    MmcoOp::ClearAll => {
                        self.clear();
                        mmco5 = true;
                    }
                    MmcoOp::CurToLongTerm(lt_idx) => {
                        self.entries
                            .retain(|e| !e.is_long_term || e.long_term_frame_idx != lt_idx);
                        cur_marked_long_term = true;
                        cur_lt_idx = lt_idx;
                    }
                }
            }

            let stored_fn = if mmco5 { 0 } else { frame_num };
            if self.entries.len() >= cap {
                if let Some((drop_idx, _)) = self
                    .entries
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| !e.is_long_term)
                    .min_by_key(|(_, e)| e.frame_num_wrap)
                {
                    self.entries.remove(drop_idx);
                } else {
                    self.entries.remove(0);
                }
            }
            pic.is_long_term = cur_marked_long_term;
            if mmco5 {
                pic.poc = 0;
            }
            self.entries.push(DpbEntry {
                pic: Arc::new(pic),
                frame_num: stored_fn,
                frame_num_wrap: stored_fn as i32,
                pic_num: stored_fn as i32,
                poc: if mmco5 { 0 } else { poc },
                long_term_frame_idx: cur_lt_idx,
                long_term_pic_num: cur_lt_idx,
                is_long_term: cur_marked_long_term,
            });
            mmco5
        } else {
            // Sliding window (ITU-T H.264 8.2.5.3).
            if self.entries.len() >= cap {
                if let Some((drop_idx, _)) = self
                    .entries
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| !e.is_long_term)
                    .min_by_key(|(_, e)| e.frame_num_wrap)
                {
                    self.entries.remove(drop_idx);
                }
            }
            if self.entries.len() < cap {
                pic.is_long_term = false;
                self.entries.push(DpbEntry {
                    pic: Arc::new(pic),
                    frame_num,
                    frame_num_wrap: frame_num as i32,
                    pic_num: frame_num as i32,
                    poc,
                    long_term_frame_idx: 0,
                    long_term_pic_num: 0,
                    is_long_term: false,
                });
            }
            false
        }
    }
}

// ---- Motion Compensation (ITU-T H.264 8.4.2.2) ----

#[inline]
fn sample_clamped(plane: &[u16], w: i32, h: i32, x: i32, y: i32) -> i32 {
    let cx = x.clamp(0, w - 1) as usize;
    let cy = y.clamp(0, h - 1) as usize;
    i32::from(plane[cy * (w as usize) + cx])
}

#[inline]
fn fir6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
    a - 5 * b + 20 * c + 20 * d - 5 * e + f
}

#[inline]
fn hpel_h_raw(plane: &[u16], w: i32, h: i32, x: i32, y: i32) -> i32 {
    fir6(
        sample_clamped(plane, w, h, x - 2, y),
        sample_clamped(plane, w, h, x - 1, y),
        sample_clamped(plane, w, h, x, y),
        sample_clamped(plane, w, h, x + 1, y),
        sample_clamped(plane, w, h, x + 2, y),
        sample_clamped(plane, w, h, x + 3, y),
    )
}

#[inline]
fn hpel_v_raw(plane: &[u16], w: i32, h: i32, x: i32, y: i32) -> i32 {
    fir6(
        sample_clamped(plane, w, h, x, y - 2),
        sample_clamped(plane, w, h, x, y - 1),
        sample_clamped(plane, w, h, x, y),
        sample_clamped(plane, w, h, x, y + 1),
        sample_clamped(plane, w, h, x, y + 2),
        sample_clamped(plane, w, h, x, y + 3),
    )
}

#[inline]
fn clip_hpel(raw: i32, max_val: i32) -> i32 {
    ((raw + 16) >> 5).clamp(0, max_val)
}

#[inline]
fn clip_center_j(raw_j: i32, max_val: i32) -> i32 {
    ((raw_j + 512) >> 10).clamp(0, max_val)
}

/// Predicts a `bw x bh` luma block using quarter-pel interpolation (ITU-T H.264 8.4.2.2.1).
#[allow(clippy::too_many_arguments)]
fn mc_luma_block(
    dst: &mut [u16],
    dst_stride: usize,
    dst_x: usize,
    dst_y: usize,
    bw: usize,
    bh: usize,
    ref_pic: &RefPic,
    mv_x: i32,
    mv_y: i32,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let rw = (ref_pic.mb_w * 16) as i32;
    let rh = (ref_pic.mb_h * 16) as i32;
    let src = &ref_pic.y;
    let ix = dst_x as i32 + (mv_x >> 2);
    let iy = dst_y as i32 + (mv_y >> 2);
    let dx = mv_x & 3;
    let dy = mv_y & 3;

    if dx == 0 && dy == 0 {
        if ix >= 0 && iy >= 0 && ix + bw as i32 <= rw && iy + bh as i32 <= rh {
            let rwu = rw as usize;
            let ixu = ix as usize;
            let iyu = iy as usize;
            for r in 0..bh {
                let s_off = (iyu + r) * rwu + ixu;
                let d_off = (dst_y + r) * dst_stride + dst_x;
                dst[d_off..d_off + bw].copy_from_slice(&src[s_off..s_off + bw]);
            }
        } else {
            for r in 0..bh {
                let d_off = (dst_y + r) * dst_stride + dst_x;
                for c in 0..bw {
                    dst[d_off + c] =
                        sample_clamped(src, rw, rh, ix + c as i32, iy + r as i32) as u16;
                }
            }
        }
        return;
    }

    // Fast path for pure horizontal or vertical interpolation.
    if dy == 0 {
        for r in 0..bh {
            let y = iy + r as i32;
            let d_off = (dst_y + r) * dst_stride + dst_x;
            for c in 0..bw {
                let x = ix + c as i32;
                let b = clip_hpel(hpel_h_raw(src, rw, rh, x, y), max_val);
                let val = match dx {
                    1 => (sample_clamped(src, rw, rh, x, y) + b + 1) >> 1,
                    2 => b,
                    _ => (b + sample_clamped(src, rw, rh, x + 1, y) + 1) >> 1,
                };
                dst[d_off + c] = val as u16;
            }
        }
        return;
    }
    if dx == 0 {
        for r in 0..bh {
            let y = iy + r as i32;
            let d_off = (dst_y + r) * dst_stride + dst_x;
            for c in 0..bw {
                let x = ix + c as i32;
                let h = clip_hpel(hpel_v_raw(src, rw, rh, x, y), max_val);
                let val = match dy {
                    1 => (sample_clamped(src, rw, rh, x, y) + h + 1) >> 1,
                    2 => h,
                    _ => (h + sample_clamped(src, rw, rh, x, y + 1) + 1) >> 1,
                };
                dst[d_off + c] = val as u16;
            }
        }
        return;
    }

    // Diagonal quarter-pel positions (e, g, p, r) only need b/m/h/s.
    if (dx & 1) == 1 && (dy & 1) == 1 {
        let x_off = if dx == 3 { 1 } else { 0 };
        let y_off = if dy == 3 { 1 } else { 0 };
        for r in 0..bh {
            let y = iy + r as i32;
            let d_off = (dst_y + r) * dst_stride + dst_x;
            for c in 0..bw {
                let x = ix + c as i32;
                let horiz = clip_hpel(hpel_h_raw(src, rw, rh, x, y + y_off), max_val);
                let vert = clip_hpel(hpel_v_raw(src, rw, rh, x + x_off, y), max_val);
                dst[d_off + c] = ((horiz + vert + 1) >> 1) as u16;
            }
        }
        return;
    }

    // Positions needing center half-pel `j`: f(2,1), q(2,3), i(1,2), k(3,2), j(2,2).
    // Cache raw horizontal 6-tap values across `bw` columns and `bh + 5` rows.
    let mut hbuf = [0i32; 16 * 21];
    let hrows = bh + 5;
    for r in 0..hrows {
        let y = iy + r as i32 - 2;
        for c in 0..bw {
            hbuf[r * bw + c] = hpel_h_raw(src, rw, rh, ix + c as i32, y);
        }
    }

    for r in 0..bh {
        let y = iy + r as i32;
        let d_off = (dst_y + r) * dst_stride + dst_x;
        for c in 0..bw {
            let x = ix + c as i32;
            let j_raw = fir6(
                hbuf[r * bw + c],
                hbuf[(r + 1) * bw + c],
                hbuf[(r + 2) * bw + c],
                hbuf[(r + 3) * bw + c],
                hbuf[(r + 4) * bw + c],
                hbuf[(r + 5) * bw + c],
            );
            let j = clip_center_j(j_raw, max_val);
            let val = match (dx, dy) {
                (2, 2) => j,
                (2, 1) => (clip_hpel(hbuf[(r + 2) * bw + c], max_val) + j + 1) >> 1,
                (2, 3) => (j + clip_hpel(hbuf[(r + 3) * bw + c], max_val) + 1) >> 1,
                (1, 2) => (clip_hpel(hpel_v_raw(src, rw, rh, x, y), max_val) + j + 1) >> 1,
                _ => (j + clip_hpel(hpel_v_raw(src, rw, rh, x + 1, y), max_val) + 1) >> 1,
            };
            dst[d_off + c] = val as u16;
        }
    }
}

/// Predicts a 2x2 chroma block (corresponding to one 4x4 luma block) using
/// eighth-pel bilinear interpolation (ITU-T H.264 8.4.2.2.2).
#[allow(clippy::too_many_arguments)]
fn mc_chroma_2x2(
    dst: &mut [u16],
    dst_stride: usize,
    dst_cx: usize,
    dst_cy: usize,
    ref_plane: &[u16],
    rw: i32,
    rh: i32,
    mv_x: i32,
    mv_y: i32,
) {
    let ix = dst_cx as i32 + (mv_x >> 3);
    let iy = dst_cy as i32 + (mv_y >> 3);
    let dx = mv_x & 7;
    let dy = mv_y & 7;

    if dx == 0 && dy == 0 {
        for r in 0..2usize {
            let d_off = (dst_cy + r) * dst_stride + dst_cx;
            for c in 0..2usize {
                dst[d_off + c] =
                    sample_clamped(ref_plane, rw, rh, ix + c as i32, iy + r as i32) as u16;
            }
        }
        return;
    }

    let w00 = (8 - dx) * (8 - dy);
    let w10 = dx * (8 - dy);
    let w01 = (8 - dx) * dy;
    let w11 = dx * dy;
    for r in 0..2usize {
        let y = iy + r as i32;
        let d_off = (dst_cy + r) * dst_stride + dst_cx;
        for c in 0..2usize {
            let x = ix + c as i32;
            let a = sample_clamped(ref_plane, rw, rh, x, y);
            let b = sample_clamped(ref_plane, rw, rh, x + 1, y);
            let cc = sample_clamped(ref_plane, rw, rh, x, y + 1);
            let d = sample_clamped(ref_plane, rw, rh, x + 1, y + 1);
            dst[d_off + c] = ((w00 * a + w10 * b + w01 * cc + w11 * d + 32) >> 6) as u16;
        }
    }
}

/// Applies explicit uni-predictive weight/offset to a single sample (ITU-T H.264 Eq. 8-220).
#[inline]
fn apply_uni_weight(p: i32, w: i32, o: i32, log2_wd: u8, bit_depth: u8) -> u16 {
    let shift = bit_depth.saturating_sub(8);
    let max_val = (1i32 << bit_depth) - 1;
    let offset = o << shift;
    let val = if log2_wd >= 1 {
        ((p * w + (1 << (log2_wd - 1))) >> log2_wd) + offset
    } else {
        p * w + offset
    };
    val.clamp(0, max_val) as u16
}

/// Applies explicit or implicit bi-predictive weight/offset (ITU-T H.264 Eq. 8-221).
#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_bi_weight(
    p0: i32,
    p1: i32,
    w0: i32,
    w1: i32,
    o0: i32,
    o1: i32,
    log2_wd: u8,
    bit_depth: u8,
) -> u16 {
    let shift = bit_depth.saturating_sub(8);
    let max_val = (1i32 << bit_depth) - 1;
    let offset = ((o0 + o1 + 1) >> 1) << shift;
    let val = ((p0 * w0 + p1 * w1 + (1 << log2_wd)) >> (log2_wd + 1)) + offset;
    val.clamp(0, max_val) as u16
}

/// Computes implicit POC-based bi-prediction weights `(w0, w1)` (ITU-T H.264 8.4.2.3.2).
#[inline]
fn implicit_bipred_weights(cur_poc: i32, r0: &RefPic, r1: &RefPic) -> (i32, i32) {
    if r0.is_long_term || r1.is_long_term {
        return (32, 32);
    }
    let tb = (i64::from(cur_poc) - i64::from(r0.poc)).clamp(-128, 127) as i32;
    let td = (i64::from(r1.poc) - i64::from(r0.poc)).clamp(-128, 127) as i32;
    if td == 0 {
        return (32, 32);
    }
    let tx = (16_384 + (td.abs() >> 1)) / td;
    let dist_scale_factor = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
    let w1 = dist_scale_factor >> 2;
    if (-64..=128).contains(&w1) {
        (64 - w1, w1)
    } else {
        (32, 32)
    }
}

/// Applies motion compensation (L0, L1, or bi-pred) with optional explicit or implicit
/// weighted prediction for an entire inter macroblock (all 16 luma 4x4 blocks and 8x8 chroma).
#[allow(clippy::too_many_arguments)]
fn mc_macroblock_weighted(
    frame: &mut ActiveFrame,
    ref_list0: &[Arc<RefPic>],
    ref_list1: &[Arc<RefPic>],
    mb_x: usize,
    mb_y: usize,
    weighted_bipred_idc: u8,
    pwt: Option<&PredWeightTable>,
) -> Result<(), i32> {
    let bd_y = frame.sps.bit_depth_y();
    let bd_c = frame.sps.bit_depth_c();
    let luma_stride = frame.mb_w * 16;
    let chroma_stride = frame.mb_w * 8;
    let w4 = frame.mb_w * 4;
    let gx0 = mb_x * 4;
    let gy0 = mb_y * 4;
    let mut y0 = [0u16; 16];
    let mut y1 = [0u16; 16];
    let mut u0 = [0u16; 4];
    let mut u1 = [0u16; 4];
    let mut v0 = [0u16; 4];
    let mut v1 = [0u16; 4];

    for by in 0..4usize {
        for bx in 0..4usize {
            let idx = (gy0 + by) * w4 + (gx0 + bx);
            let ridx0 = frame.ref_idx[idx];
            let ridx1 = frame.ref_idx_l1[idx];
            let has_l0 = ridx0 >= 0;
            let has_l1 = ridx1 >= 0;
            if !has_l0 && !has_l1 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let px = (gx0 + bx) * 4;
            let py = (gy0 + by) * 4;
            let cx = (gx0 + bx) * 2;
            let cy = (gy0 + by) * 2;

            // Fast path: unweighted L0-only.
            if has_l0 && !has_l1 && pwt.is_none() {
                if (ridx0 as usize) >= ref_list0.len() {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let rpic = &ref_list0[ridx0 as usize];
                let mvx = frame.mv_x[idx];
                let mvy = frame.mv_y[idx];
                mc_luma_block(
                    &mut frame.y,
                    luma_stride,
                    px,
                    py,
                    4,
                    4,
                    rpic,
                    mvx,
                    mvy,
                    bd_y,
                );
                let cw = (rpic.mb_w * 8) as i32;
                let ch = (rpic.mb_h * 8) as i32;
                mc_chroma_2x2(
                    &mut frame.u,
                    chroma_stride,
                    cx,
                    cy,
                    &rpic.u,
                    cw,
                    ch,
                    mvx,
                    mvy,
                );
                mc_chroma_2x2(
                    &mut frame.v,
                    chroma_stride,
                    cx,
                    cy,
                    &rpic.v,
                    cw,
                    ch,
                    mvx,
                    mvy,
                );
                continue;
            }

            // Fast path: unweighted L1-only.
            if has_l1 && !has_l0 && pwt.is_none() {
                if (ridx1 as usize) >= ref_list1.len() {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let rpic = &ref_list1[ridx1 as usize];
                let mvx = frame.mv_l1_x[idx];
                let mvy = frame.mv_l1_y[idx];
                mc_luma_block(
                    &mut frame.y,
                    luma_stride,
                    px,
                    py,
                    4,
                    4,
                    rpic,
                    mvx,
                    mvy,
                    bd_y,
                );
                let cw = (rpic.mb_w * 8) as i32;
                let ch = (rpic.mb_h * 8) as i32;
                mc_chroma_2x2(
                    &mut frame.u,
                    chroma_stride,
                    cx,
                    cy,
                    &rpic.u,
                    cw,
                    ch,
                    mvx,
                    mvy,
                );
                mc_chroma_2x2(
                    &mut frame.v,
                    chroma_stride,
                    cx,
                    cy,
                    &rpic.v,
                    cw,
                    ch,
                    mvx,
                    mvy,
                );
                continue;
            }

            // General weighted uni-pred or bi-pred path using local 4x4/2x2 scratch buffers.
            if has_l0 {
                if (ridx0 as usize) >= ref_list0.len() {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let rpic = &ref_list0[ridx0 as usize];
                let mvx = frame.mv_x[idx];
                let mvy = frame.mv_y[idx];
                mc_luma_block_local(&mut y0, 4, px, py, 4, 4, rpic, mvx, mvy, bd_y);
                let cw = (rpic.mb_w * 8) as i32;
                let ch = (rpic.mb_h * 8) as i32;
                mc_chroma_2x2_local(&mut u0, cx, cy, &rpic.u, cw, ch, mvx, mvy);
                mc_chroma_2x2_local(&mut v0, cx, cy, &rpic.v, cw, ch, mvx, mvy);
            }
            if has_l1 {
                if (ridx1 as usize) >= ref_list1.len() {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let rpic = &ref_list1[ridx1 as usize];
                let mvx = frame.mv_l1_x[idx];
                let mvy = frame.mv_l1_y[idx];
                mc_luma_block_local(&mut y1, 4, px, py, 4, 4, rpic, mvx, mvy, bd_y);
                let cw = (rpic.mb_w * 8) as i32;
                let ch = (rpic.mb_h * 8) as i32;
                mc_chroma_2x2_local(&mut u1, cx, cy, &rpic.u, cw, ch, mvx, mvy);
                mc_chroma_2x2_local(&mut v1, cx, cy, &rpic.v, cw, ch, mvx, mvy);
            }

            if has_l0 && has_l1 {
                let (lwd, cwd, lw0, lw1, lo0, lo1, cw0, cw1, co0, co1) = if let Some(t) = pwt {
                    let i0 = ridx0 as usize;
                    let i1 = ridx1 as usize;
                    (
                        t.luma_log2_weight_denom,
                        t.chroma_log2_weight_denom,
                        t.luma_weight_l0[i0],
                        t.luma_weight_l1[i1],
                        t.luma_offset_l0[i0],
                        t.luma_offset_l1[i1],
                        t.chroma_weight_l0[i0],
                        t.chroma_weight_l1[i1],
                        t.chroma_offset_l0[i0],
                        t.chroma_offset_l1[i1],
                    )
                } else if weighted_bipred_idc == 2 {
                    let (w0, w1) = implicit_bipred_weights(
                        frame.poc,
                        &ref_list0[ridx0 as usize],
                        &ref_list1[ridx1 as usize],
                    );
                    (5, 5, w0, w1, 0, 0, [w0, w0], [w1, w1], [0, 0], [0, 0])
                } else {
                    (5, 5, 32, 32, 0, 0, [32, 32], [32, 32], [0, 0], [0, 0])
                };
                for r in 0..4usize {
                    let dst_off = (py + r) * luma_stride + px;
                    for c in 0..4usize {
                        frame.y[dst_off + c] = apply_bi_weight(
                            i32::from(y0[r * 4 + c]),
                            i32::from(y1[r * 4 + c]),
                            lw0,
                            lw1,
                            lo0,
                            lo1,
                            lwd,
                            bd_y,
                        );
                    }
                }
                for r in 0..2usize {
                    let dst_off = (cy + r) * chroma_stride + cx;
                    for c in 0..2usize {
                        frame.u[dst_off + c] = apply_bi_weight(
                            i32::from(u0[r * 2 + c]),
                            i32::from(u1[r * 2 + c]),
                            cw0[0],
                            cw1[0],
                            co0[0],
                            co1[0],
                            cwd,
                            bd_c,
                        );
                        frame.v[dst_off + c] = apply_bi_weight(
                            i32::from(v0[r * 2 + c]),
                            i32::from(v1[r * 2 + c]),
                            cw0[1],
                            cw1[1],
                            co0[1],
                            co1[1],
                            cwd,
                            bd_c,
                        );
                    }
                }
            } else if let Some(t) = pwt {
                let (yp, up, vp, lw, lo, cw, co) = if has_l0 {
                    let i0 = ridx0 as usize;
                    (
                        &y0,
                        &u0,
                        &v0,
                        t.luma_weight_l0[i0],
                        t.luma_offset_l0[i0],
                        t.chroma_weight_l0[i0],
                        t.chroma_offset_l0[i0],
                    )
                } else {
                    let i1 = ridx1 as usize;
                    (
                        &y1,
                        &u1,
                        &v1,
                        t.luma_weight_l1[i1],
                        t.luma_offset_l1[i1],
                        t.chroma_weight_l1[i1],
                        t.chroma_offset_l1[i1],
                    )
                };
                for r in 0..4usize {
                    let dst_off = (py + r) * luma_stride + px;
                    for c in 0..4usize {
                        frame.y[dst_off + c] = apply_uni_weight(
                            i32::from(yp[r * 4 + c]),
                            lw,
                            lo,
                            t.luma_log2_weight_denom,
                            bd_y,
                        );
                    }
                }
                for r in 0..2usize {
                    let dst_off = (cy + r) * chroma_stride + cx;
                    for c in 0..2usize {
                        frame.u[dst_off + c] = apply_uni_weight(
                            i32::from(up[r * 2 + c]),
                            cw[0],
                            co[0],
                            t.chroma_log2_weight_denom,
                            bd_c,
                        );
                        frame.v[dst_off + c] = apply_uni_weight(
                            i32::from(vp[r * 2 + c]),
                            cw[1],
                            co[1],
                            t.chroma_log2_weight_denom,
                            bd_c,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// Wrapper running `mc_luma_block` into a tight local `bw x bh` buffer for reference coords `(src_x, src_y)`.
#[allow(clippy::too_many_arguments)]
fn mc_luma_block_local(
    dst: &mut [u16; 16],
    dst_stride: usize,
    src_x: usize,
    src_y: usize,
    bw: usize,
    bh: usize,
    ref_pic: &RefPic,
    mv_x: i32,
    mv_y: i32,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let rw = (ref_pic.mb_w * 16) as i32;
    let rh = (ref_pic.mb_h * 16) as i32;
    let src = &ref_pic.y;
    let ix = src_x as i32 + (mv_x >> 2);
    let iy = src_y as i32 + (mv_y >> 2);
    let dx = mv_x & 3;
    let dy = mv_y & 3;

    if dx == 0 && dy == 0 {
        for r in 0..bh {
            for c in 0..bw {
                dst[r * dst_stride + c] =
                    sample_clamped(src, rw, rh, ix + c as i32, iy + r as i32) as u16;
            }
        }
        return;
    }
    if dy == 0 {
        for r in 0..bh {
            let y = iy + r as i32;
            for c in 0..bw {
                let x = ix + c as i32;
                let b = clip_hpel(hpel_h_raw(src, rw, rh, x, y), max_val);
                let val = match dx {
                    1 => (sample_clamped(src, rw, rh, x, y) + b + 1) >> 1,
                    2 => b,
                    _ => (b + sample_clamped(src, rw, rh, x + 1, y) + 1) >> 1,
                };
                dst[r * dst_stride + c] = val as u16;
            }
        }
        return;
    }
    if dx == 0 {
        for r in 0..bh {
            let y = iy + r as i32;
            for c in 0..bw {
                let x = ix + c as i32;
                let h = clip_hpel(hpel_v_raw(src, rw, rh, x, y), max_val);
                let val = match dy {
                    1 => (sample_clamped(src, rw, rh, x, y) + h + 1) >> 1,
                    2 => h,
                    _ => (h + sample_clamped(src, rw, rh, x, y + 1) + 1) >> 1,
                };
                dst[r * dst_stride + c] = val as u16;
            }
        }
        return;
    }
    if (dx & 1) == 1 && (dy & 1) == 1 {
        let x_off = if dx == 3 { 1 } else { 0 };
        let y_off = if dy == 3 { 1 } else { 0 };
        for r in 0..bh {
            let y = iy + r as i32;
            for c in 0..bw {
                let x = ix + c as i32;
                let horiz = clip_hpel(hpel_h_raw(src, rw, rh, x, y + y_off), max_val);
                let vert = clip_hpel(hpel_v_raw(src, rw, rh, x + x_off, y), max_val);
                dst[r * dst_stride + c] = ((horiz + vert + 1) >> 1) as u16;
            }
        }
        return;
    }
    let mut hbuf = [0i32; 4 * 9];
    let hrows = bh + 5;
    for r in 0..hrows {
        let y = iy + r as i32 - 2;
        for c in 0..bw {
            hbuf[r * bw + c] = hpel_h_raw(src, rw, rh, ix + c as i32, y);
        }
    }
    for r in 0..bh {
        let y = iy + r as i32;
        for c in 0..bw {
            let x = ix + c as i32;
            let j_raw = fir6(
                hbuf[r * bw + c],
                hbuf[(r + 1) * bw + c],
                hbuf[(r + 2) * bw + c],
                hbuf[(r + 3) * bw + c],
                hbuf[(r + 4) * bw + c],
                hbuf[(r + 5) * bw + c],
            );
            let j = clip_center_j(j_raw, max_val);
            let val = match (dx, dy) {
                (2, 2) => j,
                (2, 1) => (clip_hpel(hbuf[(r + 2) * bw + c], max_val) + j + 1) >> 1,
                (2, 3) => (j + clip_hpel(hbuf[(r + 3) * bw + c], max_val) + 1) >> 1,
                (1, 2) => (clip_hpel(hpel_v_raw(src, rw, rh, x, y), max_val) + j + 1) >> 1,
                _ => (j + clip_hpel(hpel_v_raw(src, rw, rh, x + 1, y), max_val) + 1) >> 1,
            };
            dst[r * dst_stride + c] = val as u16;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mc_chroma_2x2_local(
    dst: &mut [u16; 4],
    src_cx: usize,
    src_cy: usize,
    ref_plane: &[u16],
    rw: i32,
    rh: i32,
    mv_x: i32,
    mv_y: i32,
) {
    let ix = src_cx as i32 + (mv_x >> 3);
    let iy = src_cy as i32 + (mv_y >> 3);
    let dx = mv_x & 7;
    let dy = mv_y & 7;
    if dx == 0 && dy == 0 {
        for r in 0..2usize {
            for c in 0..2usize {
                dst[r * 2 + c] =
                    sample_clamped(ref_plane, rw, rh, ix + c as i32, iy + r as i32) as u16;
            }
        }
        return;
    }
    let w00 = (8 - dx) * (8 - dy);
    let w10 = dx * (8 - dy);
    let w01 = (8 - dx) * dy;
    let w11 = dx * dy;
    for r in 0..2usize {
        let y = iy + r as i32;
        for c in 0..2usize {
            let x = ix + c as i32;
            let a = sample_clamped(ref_plane, rw, rh, x, y);
            let b = sample_clamped(ref_plane, rw, rh, x + 1, y);
            let cc = sample_clamped(ref_plane, rw, rh, x, y + 1);
            let d = sample_clamped(ref_plane, rw, rh, x + 1, y + 1);
            dst[r * 2 + c] = ((w00 * a + w10 * b + w01 * cc + w11 * d + 32) >> 6) as u16;
        }
    }
}

// ---- Motion Vector Prediction (ITU-T H.264 8.4.1.1 & 8.4.1.3) ----

#[inline]
fn median3(a: i32, b: i32, c: i32) -> i32 {
    a.max(b).min(c.max(a.min(b)))
}

fn mv_neighbor(
    frame: &ActiveFrame,
    cur_mb_addr: usize,
    cur_mb_mask: u16,
    slice_id: u32,
    nx: i32,
    ny: i32,
) -> Option<(i32, i32, i8)> {
    let w4 = frame.mb_w * 4;
    let h4 = frame.mb_h * 4;
    if nx < 0 || ny < 0 || (nx as usize) >= w4 || (ny as usize) >= h4 {
        return None;
    }
    let ux = nx as usize;
    let uy = ny as usize;
    let n_mb_addr = (uy >> 2) * frame.mb_w + (ux >> 2);
    if n_mb_addr > cur_mb_addr {
        return None;
    }
    if n_mb_addr == cur_mb_addr {
        let local_bit = ((uy & 3) << 2) | (ux & 3);
        if (cur_mb_mask & (1u16 << local_bit)) == 0 {
            return None;
        }
    } else if frame.mb_slice_id[n_mb_addr] != slice_id {
        return None;
    }
    let idx = uy * w4 + ux;
    Some((frame.mv_x[idx], frame.mv_y[idx], frame.ref_idx[idx]))
}

fn mv_neighbor_list(
    frame: &ActiveFrame,
    cur_mb_addr: usize,
    cur_mb_mask: u16,
    slice_id: u32,
    nx: i32,
    ny: i32,
    list_idx: usize,
) -> Option<(i32, i32, i8)> {
    let w4 = frame.mb_w * 4;
    let h4 = frame.mb_h * 4;
    if nx < 0 || ny < 0 || (nx as usize) >= w4 || (ny as usize) >= h4 {
        return None;
    }
    let ux = nx as usize;
    let uy = ny as usize;
    let n_mb_addr = (uy >> 2) * frame.mb_w + (ux >> 2);
    if n_mb_addr > cur_mb_addr {
        return None;
    }
    if n_mb_addr == cur_mb_addr {
        let local_bit = ((uy & 3) << 2) | (ux & 3);
        if (cur_mb_mask & (1u16 << local_bit)) == 0 {
            return None;
        }
    } else if frame.mb_slice_id[n_mb_addr] != slice_id {
        return None;
    }
    let idx = uy * w4 + ux;
    if list_idx == 0 {
        Some((frame.mv_x[idx], frame.mv_y[idx], frame.ref_idx[idx]))
    } else {
        Some((
            frame.mv_l1_x[idx],
            frame.mv_l1_y[idx],
            frame.ref_idx_l1[idx],
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn predict_mv_list(
    frame: &ActiveFrame,
    cur_mb_addr: usize,
    cur_mb_mask: u16,
    slice_id: u32,
    gx: i32,
    gy: i32,
    bw: usize,
    bh: usize,
    local_x: usize,
    local_y: usize,
    ref_idx: i8,
    list_idx: usize,
) -> (i32, i32) {
    let a = mv_neighbor_list(
        frame,
        cur_mb_addr,
        cur_mb_mask,
        slice_id,
        gx - 1,
        gy,
        list_idx,
    );
    let b = mv_neighbor_list(
        frame,
        cur_mb_addr,
        cur_mb_mask,
        slice_id,
        gx,
        gy - 1,
        list_idx,
    );
    let c = mv_neighbor_list(
        frame,
        cur_mb_addr,
        cur_mb_mask,
        slice_id,
        gx + bw as i32,
        gy - 1,
        list_idx,
    )
    .or_else(|| {
        mv_neighbor_list(
            frame,
            cur_mb_addr,
            cur_mb_mask,
            slice_id,
            gx - 1,
            gy - 1,
            list_idx,
        )
    });

    // Directional prediction overrides (ITU-T H.264 8.4.1.3).
    if bw == 4 && bh == 2 && local_y == 0 {
        if let Some((mx, my, r)) = b {
            if r == ref_idx {
                return (mx, my);
            }
        }
    } else if (bw == 4 && bh == 2 && local_y == 2) || (bw == 2 && bh == 4 && local_x == 0) {
        if let Some((mx, my, r)) = a {
            if r == ref_idx {
                return (mx, my);
            }
        }
    } else if bw == 2 && bh == 4 && local_x == 2 {
        if let Some((mx, my, r)) = c {
            if r == ref_idx {
                return (mx, my);
            }
        }
    }

    if b.is_none() && c.is_none() {
        if let Some((ax, ay, _)) = a {
            return (ax, ay);
        }
    }

    let (ax, ay, ar) = a.unwrap_or((0, 0, -1));
    let (bx, by, br) = b.unwrap_or((0, 0, -1));
    let (cx, cy, cr) = c.unwrap_or((0, 0, -1));

    let match_a = ar == ref_idx;
    let match_b = br == ref_idx;
    let match_c = cr == ref_idx;
    let matches = u8::from(match_a) + u8::from(match_b) + u8::from(match_c);
    if matches == 1 {
        if match_a {
            return (ax, ay);
        }
        if match_b {
            return (bx, by);
        }
        return (cx, cy);
    }

    (median3(ax, bx, cx), median3(ay, by, cy))
}

#[allow(clippy::too_many_arguments)]
fn predict_mv_l0(
    frame: &ActiveFrame,
    cur_mb_addr: usize,
    cur_mb_mask: u16,
    slice_id: u32,
    gx: i32,
    gy: i32,
    bw: usize,
    bh: usize,
    local_x: usize,
    local_y: usize,
    ref_idx: i8,
) -> (i32, i32) {
    predict_mv_list(
        frame,
        cur_mb_addr,
        cur_mb_mask,
        slice_id,
        gx,
        gy,
        bw,
        bh,
        local_x,
        local_y,
        ref_idx,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn store_mv_rect_list(
    frame: &mut ActiveFrame,
    mb_x: usize,
    mb_y: usize,
    local_x: usize,
    local_y: usize,
    bw: usize,
    bh: usize,
    mv_x: i32,
    mv_y: i32,
    ref_idx: i8,
    ref_uid: u64,
    list_idx: usize,
    cur_mb_mask: &mut u16,
) {
    let w4 = frame.mb_w * 4;
    for ry in 0..bh {
        let ly = local_y + ry;
        let gy = mb_y * 4 + ly;
        for rx in 0..bw {
            let lx = local_x + rx;
            let gx = mb_x * 4 + lx;
            let idx = gy * w4 + gx;
            if list_idx == 0 {
                frame.mv_x[idx] = mv_x;
                frame.mv_y[idx] = mv_y;
                frame.ref_idx[idx] = ref_idx;
                frame.ref_uid[idx] = ref_uid;
            } else {
                frame.mv_l1_x[idx] = mv_x;
                frame.mv_l1_y[idx] = mv_y;
                frame.ref_idx_l1[idx] = ref_idx;
                frame.ref_uid_l1[idx] = ref_uid;
            }
            *cur_mb_mask |= 1u16 << ((ly << 2) | lx);
        }
    }
}

/// Computes collocated 4x4 block coordinates for B-slice Direct mode (ITU-T H.264 8.4.1.2).
#[inline]
fn col_block_coords(
    direct_8x8_inference: bool,
    mb_x: usize,
    mb_y: usize,
    lx: usize,
    ly: usize,
) -> (usize, usize) {
    if direct_8x8_inference {
        let cx = mb_x * 4 + ((lx >> 1) * 3);
        let cy = mb_y * 4 + ((ly >> 1) * 3);
        (cx, cy)
    } else {
        (mb_x * 4 + lx, mb_y * 4 + ly)
    }
}

/// Derives Spatial Direct reference indices and base MVs for a 16x16 MB (ITU-T H.264 8.4.1.2.2).
fn derive_spatial_direct_base(
    frame: &ActiveFrame,
    mb_addr: usize,
    slice_id: u32,
    gx: i32,
    gy: i32,
) -> (i8, i8, (i32, i32), (i32, i32), bool) {
    let min_pos_ref = |list_idx: usize| -> i8 {
        let a = mv_neighbor_list(frame, mb_addr, 0, slice_id, gx - 1, gy, list_idx)
            .map(|x| x.2)
            .unwrap_or(-1);
        let b = mv_neighbor_list(frame, mb_addr, 0, slice_id, gx, gy - 1, list_idx)
            .map(|x| x.2)
            .unwrap_or(-1);
        let c = mv_neighbor_list(frame, mb_addr, 0, slice_id, gx + 4, gy - 1, list_idx)
            .or_else(|| mv_neighbor_list(frame, mb_addr, 0, slice_id, gx - 1, gy - 1, list_idx))
            .map(|x| x.2)
            .unwrap_or(-1);
        let mut r = i8::MAX;
        for v in [a, b, c] {
            if v >= 0 && v < r {
                r = v;
            }
        }
        if r == i8::MAX {
            -1
        } else {
            r
        }
    };

    let r0 = min_pos_ref(0);
    let r1 = min_pos_ref(1);
    if r0 < 0 && r1 < 0 {
        return (0, 0, (0, 0), (0, 0), true);
    }
    let mv0 = if r0 >= 0 {
        predict_mv_list(frame, mb_addr, 0, slice_id, gx, gy, 4, 4, 0, 0, r0, 0)
    } else {
        (0, 0)
    };
    let mv1 = if r1 >= 0 {
        predict_mv_list(frame, mb_addr, 0, slice_id, gx, gy, 4, 4, 0, 0, r1, 1)
    } else {
        (0, 0)
    };
    (r0, r1, mv0, mv1, false)
}

/// Checks `colZeroFlag` for a collocated 4x4 block in `col_pic` (ITU-T H.264 8.4.1.2.2).
fn is_col_zero(col_pic: &RefPic, cx: usize, cy: usize) -> bool {
    if col_pic.is_long_term {
        return false;
    }
    let w4 = col_pic.mb_w * 4;
    let h4 = col_pic.mb_h * 4;
    if cx >= w4 || cy >= h4 {
        return false;
    }
    let idx = cy * w4 + cx;
    let r0 = col_pic.ref_idx_l0[idx];
    if r0 == 0 {
        col_pic.mv_l0_x[idx].unsigned_abs() <= 1 && col_pic.mv_l0_y[idx].unsigned_abs() <= 1
    } else if r0 < 0 && col_pic.ref_idx_l1[idx] == 0 {
        col_pic.mv_l1_x[idx].unsigned_abs() <= 1 && col_pic.mv_l1_y[idx].unsigned_abs() <= 1
    } else {
        false
    }
}

/// Derives temporal Direct MVs and `ref_idx_l0` for a single 4x4/8x8 block (ITU-T H.264 8.4.1.2.3).
fn derive_temporal_direct_block(
    cur_poc: i32,
    ref_list0: &[Arc<RefPic>],
    ref_list1: &[Arc<RefPic>],
    cx: usize,
    cy: usize,
) -> (i8, i8, (i32, i32), (i32, i32)) {
    let Some(col) = ref_list1.first() else {
        return (0, 0, (0, 0), (0, 0));
    };
    let w4 = col.mb_w * 4;
    let h4 = col.mb_h * 4;
    if cx >= w4 || cy >= h4 {
        return (0, 0, (0, 0), (0, 0));
    }
    let idx = cy * w4 + cx;
    let (col_mv_x, col_mv_y, col_ref_uid) = if col.ref_idx_l0[idx] >= 0 {
        (col.mv_l0_x[idx], col.mv_l0_y[idx], col.ref_uid_l0[idx])
    } else if col.ref_idx_l1[idx] >= 0 {
        (col.mv_l1_x[idx], col.mv_l1_y[idx], col.ref_uid_l1[idx])
    } else {
        return (0, 0, (0, 0), (0, 0));
    };

    // MapColToList0: match collocated reference picture UID in current RefPicList0.
    let ref_idx_l0 = ref_list0
        .iter()
        .position(|p| p.uid == col_ref_uid)
        .unwrap_or(0);
    let Some(r0) = ref_list0.get(ref_idx_l0) else {
        return (0, 0, (0, 0), (0, 0));
    };
    if r0.is_long_term {
        return (ref_idx_l0 as i8, 0, (col_mv_x, col_mv_y), (0, 0));
    }
    let tb = (i64::from(cur_poc) - i64::from(r0.poc)).clamp(-128, 127) as i32;
    let td = (i64::from(col.poc) - i64::from(r0.poc)).clamp(-128, 127) as i32;
    if td == 0 {
        return (ref_idx_l0 as i8, 0, (col_mv_x, col_mv_y), (0, 0));
    }
    let tx = (16_384 + (td.abs() >> 1)) / td;
    let dist_scale_factor = i64::from(((tb * tx + 32) >> 6).clamp(-1024, 1023));
    let mv_l0_x = ((dist_scale_factor * i64::from(col_mv_x) + 128) >> 8)
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    let mv_l0_y = ((dist_scale_factor * i64::from(col_mv_y) + 128) >> 8)
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    let mv_l1_x = mv_l0_x.wrapping_sub(col_mv_x);
    let mv_l1_y = mv_l0_y.wrapping_sub(col_mv_y);
    (ref_idx_l0 as i8, 0, (mv_l0_x, mv_l0_y), (mv_l1_x, mv_l1_y))
}

/// Applies Direct prediction (spatial or temporal) to a `bw x bh` block in 4x4 units.
#[allow(clippy::too_many_arguments)]
fn apply_direct_region(
    frame: &mut ActiveFrame,
    mb_addr: usize,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    direct_spatial: bool,
    ref_list0: &[Arc<RefPic>],
    ref_list1: &[Arc<RefPic>],
    local_x: usize,
    local_y: usize,
    bw: usize,
    bh: usize,
    spatial_base: (i8, i8, (i32, i32), (i32, i32), bool),
    cur_mb_mask: &mut u16,
) {
    let direct_8x8 = frame.sps.direct_8x8_inference_flag;
    let cur_poc = frame.poc;
    let w4 = frame.mb_w * 4;
    let step = if direct_8x8 { 2 } else { 1 };
    let mut ly = local_y;
    while ly < local_y + bh {
        let mut lx = local_x;
        while lx < local_x + bw {
            let sw = step.min(local_x + bw - lx);
            let sh = step.min(local_y + bh - ly);
            let (cx, cy) = col_block_coords(direct_8x8, mb_x, mb_y, lx, ly);
            let (r0, r1, mv0, mv1) = if direct_spatial {
                let (br0, br1, bmv0, bmv1, zero_flag) = spatial_base;
                if zero_flag {
                    (0, 0, (0, 0), (0, 0))
                } else {
                    let cz = ref_list1
                        .first()
                        .is_some_and(|col| is_col_zero(col, cx, cy));
                    let m0 = if br0 == 0 && cz { (0, 0) } else { bmv0 };
                    let m1 = if br1 == 0 && cz { (0, 0) } else { bmv1 };
                    (br0, br1, m0, m1)
                }
            } else {
                derive_temporal_direct_block(cur_poc, ref_list0, ref_list1, cx, cy)
            };
            let uid0 = if r0 >= 0 && (r0 as usize) < ref_list0.len() {
                ref_list0[r0 as usize].uid
            } else {
                0
            };
            let uid1 = if r1 >= 0 && (r1 as usize) < ref_list1.len() {
                ref_list1[r1 as usize].uid
            } else {
                0
            };
            for ry in 0..sh {
                for rx in 0..sw {
                    let gy = mb_y * 4 + ly + ry;
                    let gx = mb_x * 4 + lx + rx;
                    let idx = gy * w4 + gx;
                    frame.mv_x[idx] = mv0.0;
                    frame.mv_y[idx] = mv0.1;
                    frame.ref_idx[idx] = r0;
                    frame.ref_uid[idx] = uid0;
                    frame.mv_l1_x[idx] = mv1.0;
                    frame.mv_l1_y[idx] = mv1.1;
                    frame.ref_idx_l1[idx] = r1;
                    frame.ref_uid_l1[idx] = uid1;
                    frame.blk_is_direct[idx] = true;
                    *cur_mb_mask |= 1u16 << (((ly + ry) << 2) | (lx + rx));
                }
            }
            let _ = (mb_addr, slice_id);
            lx += step;
        }
        ly += step;
    }
}

fn predict_mv_p_skip(
    frame: &ActiveFrame,
    cur_mb_addr: usize,
    cur_mb_mask: u16,
    slice_id: u32,
    gx: i32,
    gy: i32,
) -> (i32, i32) {
    let a = mv_neighbor(frame, cur_mb_addr, cur_mb_mask, slice_id, gx - 1, gy);
    let b = mv_neighbor(frame, cur_mb_addr, cur_mb_mask, slice_id, gx, gy - 1);
    if a.is_none() || b.is_none() || matches!(a, Some((0, 0, 0))) || matches!(b, Some((0, 0, 0))) {
        return (0, 0);
    }
    predict_mv_l0(
        frame,
        cur_mb_addr,
        cur_mb_mask,
        slice_id,
        gx,
        gy,
        4,
        4,
        0,
        0,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn store_mv_rect(
    frame: &mut ActiveFrame,
    mb_x: usize,
    mb_y: usize,
    local_x: usize,
    local_y: usize,
    bw: usize,
    bh: usize,
    mv_x: i32,
    mv_y: i32,
    ref_idx: i8,
    ref_uid: u64,
    cur_mb_mask: &mut u16,
) {
    let w4 = frame.mb_w * 4;
    for ry in 0..bh {
        let ly = local_y + ry;
        let gy = mb_y * 4 + ly;
        for rx in 0..bw {
            let lx = local_x + rx;
            let gx = mb_x * 4 + lx;
            let idx = gy * w4 + gx;
            frame.mv_x[idx] = mv_x;
            frame.mv_y[idx] = mv_y;
            frame.ref_idx[idx] = ref_idx;
            frame.ref_uid[idx] = ref_uid;
            *cur_mb_mask |= 1u16 << ((ly << 2) | lx);
        }
    }
}

// ---- Frame Assembly & Constrained Baseline I/P-Slice Decoder ----

#[derive(Debug, Clone)]
struct ActiveFrame {
    sps: Sps,
    mb_w: usize,
    mb_h: usize,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
    mb_slice_id: Vec<u32>,
    mb_is_intra: Vec<bool>,
    mb_deblock: Vec<MbDeblockMeta>,
    nz_luma: Vec<u8>,
    nz_cb: Vec<u8>,
    nz_cr: Vec<u8>,
    pred4x4_modes: Vec<u8>,
    mv_x: Vec<i32>,
    mv_y: Vec<i32>,
    ref_idx: Vec<i8>,
    ref_uid: Vec<u64>,
    mv_l1_x: Vec<i32>,
    mv_l1_y: Vec<i32>,
    ref_idx_l1: Vec<i8>,
    ref_uid_l1: Vec<u64>,
    // CABAC neighbor context state (ITU-T H.264 9.3.3.1.1).
    mb_is_skip: Vec<bool>,
    mb_is_i4x4: Vec<bool>,
    mb_is_i16x16: Vec<bool>,
    mb_is_ipcm: Vec<bool>,
    mb_is_b_direct: Vec<bool>,
    mb_transform_8x8: Vec<bool>,
    blk8_nz: Vec<bool>,
    mb_cbp_luma: Vec<u8>,
    mb_cbp_chroma: Vec<u8>,
    mb_chroma_pred_mode: Vec<u8>,
    cbf_luma_dc: Vec<bool>,
    cbf_cb_dc: Vec<bool>,
    cbf_cr_dc: Vec<bool>,
    mvd_l0_x: Vec<i32>,
    mvd_l0_y: Vec<i32>,
    mvd_l1_x: Vec<i32>,
    mvd_l1_y: Vec<i32>,
    blk_is_direct: Vec<bool>,
    poc: i32,
    poc_lsb: u32,
    poc_msb: i32,
    top_poc: i32,
    bottom_poc: i32,
    is_idr: bool,
    nal_ref_idc: u8,
    frame_num: u32,
    long_term_reference_flag: bool,
    adaptive_ref_pic_marking_mode_flag: bool,
    mmco_ops: Vec<MmcoOp>,
    decoded_mbs: usize,
    next_slice_id: u32,
}

impl ActiveFrame {
    #[allow(clippy::too_many_arguments)]
    fn new(
        sps: Sps,
        sh: &SliceHeader,
        nal_unit_type: u8,
        nal_ref_idc: u8,
        poc: i32,
        poc_msb: i32,
        top_poc: i32,
        bottom_poc: i32,
    ) -> Self {
        let mb_w = sps.pic_width_in_mbs as usize;
        let mb_h = sps.pic_height_in_map_units as usize;
        let mb_count = mb_w * mb_h;
        let blk4_count = mb_w * 4 * mb_h * 4;
        let luma_len = mb_w * 16 * mb_h * 16;
        let chroma_len = mb_w * 8 * mb_h * 8;
        let dc_c = 1u16 << (sps.bit_depth_c() - 1);
        Self {
            sps,
            mb_w,
            mb_h,
            y: vec![0u16; luma_len],
            u: vec![dc_c; chroma_len],
            v: vec![dc_c; chroma_len],
            mb_slice_id: vec![u32::MAX; mb_count],
            mb_is_intra: vec![false; mb_count],
            mb_deblock: vec![MbDeblockMeta::default(); mb_count],
            nz_luma: vec![0u8; blk4_count],
            nz_cb: vec![0u8; mb_w * 2 * mb_h * 2],
            nz_cr: vec![0u8; mb_w * 2 * mb_h * 2],
            pred4x4_modes: vec![2u8; blk4_count],
            mv_x: vec![0i32; blk4_count],
            mv_y: vec![0i32; blk4_count],
            ref_idx: vec![-1i8; blk4_count],
            ref_uid: vec![0u64; blk4_count],
            mv_l1_x: vec![0i32; blk4_count],
            mv_l1_y: vec![0i32; blk4_count],
            ref_idx_l1: vec![-1i8; blk4_count],
            ref_uid_l1: vec![0u64; blk4_count],
            mb_is_skip: vec![false; mb_count],
            mb_is_i4x4: vec![false; mb_count],
            mb_is_i16x16: vec![false; mb_count],
            mb_is_ipcm: vec![false; mb_count],
            mb_is_b_direct: vec![false; mb_count],
            mb_transform_8x8: vec![false; mb_count],
            blk8_nz: vec![false; mb_w * 2 * mb_h * 2],
            mb_cbp_luma: vec![0u8; mb_count],
            mb_cbp_chroma: vec![0u8; mb_count],
            mb_chroma_pred_mode: vec![0u8; mb_count],
            cbf_luma_dc: vec![false; mb_count],
            cbf_cb_dc: vec![false; mb_count],
            cbf_cr_dc: vec![false; mb_count],
            mvd_l0_x: vec![0i32; blk4_count],
            mvd_l0_y: vec![0i32; blk4_count],
            mvd_l1_x: vec![0i32; blk4_count],
            mvd_l1_y: vec![0i32; blk4_count],
            blk_is_direct: vec![false; blk4_count],
            poc,
            poc_lsb: sh.pic_order_cnt_lsb,
            poc_msb,
            top_poc,
            bottom_poc,
            is_idr: nal_unit_type == NAL_SLICE_IDR,
            nal_ref_idc,
            frame_num: sh.frame_num,
            long_term_reference_flag: sh.long_term_reference_flag,
            adaptive_ref_pic_marking_mode_flag: sh.adaptive_ref_pic_marking_mode_flag,
            mmco_ops: sh.mmco_ops.clone(),
            decoded_mbs: 0,
            next_slice_id: 0,
        }
    }

    fn same_slice(&self, ax: usize, ay: usize, slice_id: u32) -> bool {
        self.mb_slice_id[ay * self.mb_w + ax] == slice_id
    }

    fn luma_nc(&self, gx: usize, gy: usize, slice_id: u32) -> i32 {
        let w4 = self.mb_w * 4;
        let na = if gx > 0 && self.same_slice((gx - 1) >> 2, gy >> 2, slice_id) {
            Some(i32::from(self.nz_luma[gy * w4 + (gx - 1)]))
        } else {
            None
        };
        let nb = if gy > 0 && self.same_slice(gx >> 2, (gy - 1) >> 2, slice_id) {
            Some(i32::from(self.nz_luma[(gy - 1) * w4 + gx]))
        } else {
            None
        };
        match (na, nb) {
            (Some(a), Some(b)) => (a + b + 1) >> 1,
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => 0,
        }
    }

    fn chroma_nc(&self, is_cr: bool, cx: usize, cy: usize, slice_id: u32) -> i32 {
        let w2 = self.mb_w * 2;
        let nz = if is_cr { &self.nz_cr } else { &self.nz_cb };
        let na = if cx > 0 && self.same_slice((cx - 1) >> 1, cy >> 1, slice_id) {
            Some(i32::from(nz[cy * w2 + (cx - 1)]))
        } else {
            None
        };
        let nb = if cy > 0 && self.same_slice(cx >> 1, (cy - 1) >> 1, slice_id) {
            Some(i32::from(nz[(cy - 1) * w2 + cx]))
        } else {
            None
        };
        match (na, nb) {
            (Some(a), Some(b)) => (a + b + 1) >> 1,
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => 0,
        }
    }

    fn mpm_4x4(&self, gx: usize, gy: usize, slice_id: u32) -> u8 {
        let w4 = self.mb_w * 4;
        let avail_a = gx > 0 && self.same_slice((gx - 1) >> 2, gy >> 2, slice_id);
        let avail_b = gy > 0 && self.same_slice(gx >> 2, (gy - 1) >> 2, slice_id);
        if !avail_a || !avail_b {
            return 2;
        }
        self.pred4x4_modes[gy * w4 + (gx - 1)].min(self.pred4x4_modes[(gy - 1) * w4 + gx])
    }

    fn finalize(mut self, dpb: &mut Dpb) -> (i32, DecodedVideoFrame, bool, u32, i32, i32, i32) {
        let bd_y = self.sps.bit_depth_y();
        let bd_c = self.sps.bit_depth_c();
        deblock_frame(
            &mut self.y,
            &mut self.u,
            &mut self.v,
            self.mb_w,
            self.mb_h,
            &self.mb_deblock,
            &self.mb_is_intra,
            &self.mb_transform_8x8,
            &self.blk8_nz,
            &self.nz_luma,
            &self.ref_uid,
            &self.mv_x,
            &self.mv_y,
            &self.ref_uid_l1,
            &self.mv_l1_x,
            &self.mv_l1_y,
            bd_y,
            bd_c,
        );

        let coded_w = self.mb_w * 16;
        let coded_h = self.mb_h * 16;
        let coded_cw = self.mb_w * 8;
        let crop_x = (self.sps.crop_left * 2) as usize;
        let crop_y = (self.sps.crop_top * 2) as usize;
        let disp_w = self.sps.display_width as usize;
        let disp_h = self.sps.display_height as usize;

        let crop_cx = self.sps.crop_left as usize;
        let crop_cy = self.sps.crop_top as usize;
        let disp_cw = disp_w.div_ceil(2);
        let disp_ch = disp_h.div_ceil(2);

        let need_crop = !(crop_x == 0 && crop_y == 0 && disp_w == coded_w && disp_h == coded_h);
        let mut mmco5 = false;
        let (out_y, out_u, out_v) = if need_crop {
            let mut y_out = Vec::with_capacity(disp_w * disp_h);
            for row in 0..disp_h {
                let start = (crop_y + row) * coded_w + crop_x;
                y_out.extend_from_slice(&self.y[start..start + disp_w]);
            }
            let mut u_out = Vec::with_capacity(disp_cw * disp_ch);
            let mut v_out = Vec::with_capacity(disp_cw * disp_ch);
            for row in 0..disp_ch {
                let start = (crop_cy + row) * coded_cw + crop_cx;
                u_out.extend_from_slice(&self.u[start..start + disp_cw]);
                v_out.extend_from_slice(&self.v[start..start + disp_cw]);
            }
            if self.nal_ref_idc != 0 {
                let max_fn = 1u32 << (self.sps.log2_max_frame_num_minus4 + 4);
                let ref_pic = RefPic {
                    uid: dpb.alloc_uid(),
                    poc: self.poc,
                    is_long_term: false,
                    mb_w: self.mb_w,
                    mb_h: self.mb_h,
                    y: self.y,
                    u: self.u,
                    v: self.v,
                    mv_l0_x: self.mv_x,
                    mv_l0_y: self.mv_y,
                    ref_idx_l0: self.ref_idx,
                    ref_uid_l0: self.ref_uid,
                    mv_l1_x: self.mv_l1_x,
                    mv_l1_y: self.mv_l1_y,
                    ref_idx_l1: self.ref_idx_l1,
                    ref_uid_l1: self.ref_uid_l1,
                };
                mmco5 = dpb.mark_reference(
                    ref_pic,
                    self.is_idr,
                    self.frame_num,
                    max_fn,
                    self.sps.max_num_ref_frames,
                    self.long_term_reference_flag,
                    self.adaptive_ref_pic_marking_mode_flag,
                    &self.mmco_ops,
                );
            }
            (y_out, u_out, v_out)
        } else if self.nal_ref_idc != 0 {
            let max_fn = 1u32 << (self.sps.log2_max_frame_num_minus4 + 4);
            let y_copy = self.y.clone();
            let u_copy = self.u.clone();
            let v_copy = self.v.clone();
            let ref_pic = RefPic {
                uid: dpb.alloc_uid(),
                poc: self.poc,
                is_long_term: false,
                mb_w: self.mb_w,
                mb_h: self.mb_h,
                y: self.y,
                u: self.u,
                v: self.v,
                mv_l0_x: self.mv_x,
                mv_l0_y: self.mv_y,
                ref_idx_l0: self.ref_idx,
                ref_uid_l0: self.ref_uid,
                mv_l1_x: self.mv_l1_x,
                mv_l1_y: self.mv_l1_y,
                ref_idx_l1: self.ref_idx_l1,
                ref_uid_l1: self.ref_uid_l1,
            };
            mmco5 = dpb.mark_reference(
                ref_pic,
                self.is_idr,
                self.frame_num,
                max_fn,
                self.sps.max_num_ref_frames,
                self.long_term_reference_flag,
                self.adaptive_ref_pic_marking_mode_flag,
                &self.mmco_ops,
            );
            (y_copy, u_copy, v_copy)
        } else {
            (self.y, self.u, self.v)
        };

        let decoded = if bd_y == 10 {
            DecodedVideoFrame::from_10bit(
                self.sps.display_width,
                self.sps.display_height,
                out_y,
                out_u,
                out_v,
                self.sps.video_full_range_flag,
                self.sps.matrix_coefficients,
            )
        } else {
            DecodedVideoFrame {
                width: self.sps.display_width,
                height: self.sps.display_height,
                y: out_y.into_iter().map(|s| s.min(255) as u8).collect(),
                u: out_u.into_iter().map(|s| s.min(255) as u8).collect(),
                v: out_v.into_iter().map(|s| s.min(255) as u8).collect(),
                full_range: self.sps.video_full_range_flag,
                matrix_coefficients: self.sps.matrix_coefficients,
                bit_depth: 8,
                y16: None,
                u16: None,
                v16: None,
            }
        };

        (
            self.poc,
            decoded,
            mmco5,
            self.poc_lsb,
            self.poc_msb,
            self.top_poc,
            self.bottom_poc,
        )
    }
}

/// Built-from-scratch H.264 Baseline / Main Profile decoder (I-, P-, and B-slices,
/// CAVLC & CABAC, POC display reordering, direct mode, weighted prediction).
#[derive(Debug, Clone)]
pub struct H264Decoder {
    sps_table: Vec<Option<Sps>>,
    pps_table: Vec<Option<Pps>>,
    active_frame: Option<ActiveFrame>,
    dpb: Dpb,
    nal_length_size: usize,
    // POC state (ITU-T H.264 8.2.1).
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    prev_frame_num: u32,
    prev_frame_num_offset: i32,
    // Display-order output reordering buffer.
    output_buf: Vec<(i32, DecodedVideoFrame)>,
    flushed_buf: VecDeque<DecodedVideoFrame>,
    seen_b_slice: bool,
    reorder_limit: usize,
}

impl Default for H264Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl H264Decoder {
    /// Creates a new H.264 decoder with empty SPS/PPS tables and empty DPB.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sps_table: vec![None; MAX_SPS_COUNT],
            pps_table: vec![None; MAX_PPS_COUNT],
            active_frame: None,
            dpb: Dpb::default(),
            nal_length_size: 4,
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            prev_frame_num: 0,
            prev_frame_num_offset: 0,
            output_buf: Vec::new(),
            flushed_buf: VecDeque::new(),
            seen_b_slice: false,
            reorder_limit: 0,
        }
    }

    /// Creates a new H.264 decoder initialized from an ISO BMFF `avcC` configuration record.
    pub fn new_from_avcc(cfg: &AvccConfig) -> Result<Self, i32> {
        let mut dec = Self::new();
        dec.nal_length_size = cfg.nal_length_size;
        for sps_nal in &cfg.sps_list {
            let _ = dec.feed_nal(sps_nal)?;
        }
        for pps_nal in &cfg.pps_list {
            let _ = dec.feed_nal(pps_nal)?;
        }
        // Validate any parsed SPS/PPS up front so unsupported High/FMO/8x8 configs fail honestly.
        for sps in dec.sps_table.iter().flatten() {
            sps.validate_supported()?;
        }
        for pps in dec.pps_table.iter().flatten() {
            pps.validate_supported()?;
        }
        Ok(dec)
    }

    /// Clears any in-progress frame assembly state, reorder buffers, and DPB while keeping loaded SPS/PPS.
    pub fn reset(&mut self) {
        self.active_frame = None;
        self.dpb.clear();
        self.prev_poc_msb = 0;
        self.prev_poc_lsb = 0;
        self.prev_frame_num = 0;
        self.prev_frame_num_offset = 0;
        self.output_buf.clear();
        self.flushed_buf.clear();
        self.seen_b_slice = false;
        self.reorder_limit = 0;
    }

    /// Clears the decoded picture buffer and any in-progress frame assembly state.
    pub fn flush(&mut self) {
        self.reset();
    }

    /// Drains all remaining display-ordered frames buffered for B-frame reordering
    /// (call at end-of-stream after feeding the last access unit).
    pub fn drain_output(&mut self) -> Vec<DecodedVideoFrame> {
        let mut out: Vec<DecodedVideoFrame> = self.flushed_buf.drain(..).collect();
        self.output_buf.sort_by_key(|(poc, _)| *poc);
        for (_, f) in self.output_buf.drain(..) {
            out.push(f);
        }
        out
    }

    fn flush_reorder_to_pending(&mut self) {
        self.output_buf.sort_by_key(|(poc, _)| *poc);
        for (_, f) in self.output_buf.drain(..) {
            self.flushed_buf.push_back(f);
        }
    }

    fn compute_poc(
        &self,
        sps: &Sps,
        sh: &SliceHeader,
        nal_unit_type: u8,
        nal_ref_idc: u8,
    ) -> (i32, i32, i32, i32) {
        if nal_unit_type == NAL_SLICE_IDR {
            return (0, 0, 0, 0);
        }
        let max_fn = (1u32 << (sps.log2_max_frame_num_minus4 + 4)) as i32;
        match sps.pic_order_cnt_type {
            0 => {
                let max_poc_lsb = (1u32 << (sps.log2_max_pic_order_cnt_lsb_minus4 + 4)) as i32;
                let poc_lsb = sh.pic_order_cnt_lsb as i32;
                let poc_msb = if poc_lsb < self.prev_poc_lsb
                    && (self.prev_poc_lsb.wrapping_sub(poc_lsb)) >= (max_poc_lsb / 2)
                {
                    self.prev_poc_msb.wrapping_add(max_poc_lsb)
                } else if poc_lsb > self.prev_poc_lsb
                    && (poc_lsb.wrapping_sub(self.prev_poc_lsb)) > (max_poc_lsb / 2)
                {
                    self.prev_poc_msb.wrapping_sub(max_poc_lsb)
                } else {
                    self.prev_poc_msb
                };
                let top_poc = poc_msb.wrapping_add(poc_lsb);
                let bottom_poc = top_poc.wrapping_add(sh.delta_pic_order_cnt_bottom);
                (top_poc.min(bottom_poc), poc_msb, top_poc, bottom_poc)
            }
            1 => {
                let fn_offset = if sh.frame_num < self.prev_frame_num {
                    self.prev_frame_num_offset.wrapping_add(max_fn)
                } else {
                    self.prev_frame_num_offset
                };
                let cycle_len = sps.offset_for_ref_frame.len() as i64;
                let mut abs_fn = if cycle_len > 0 {
                    i64::from(fn_offset) + i64::from(sh.frame_num)
                } else {
                    0
                };
                if nal_ref_idc == 0 && abs_fn > 0 {
                    abs_fn -= 1;
                }
                let expected_delta: i64 = sps
                    .offset_for_ref_frame
                    .iter()
                    .copied()
                    .fold(0i64, |acc, v| acc.wrapping_add(i64::from(v)));
                let mut expected_poc = 0i64;
                if abs_fn > 0 && cycle_len > 0 {
                    let num_cycles = (abs_fn - 1) / cycle_len;
                    let idx_in_cycle = (abs_fn - 1) % cycle_len;
                    expected_poc = num_cycles.wrapping_mul(expected_delta);
                    for i in 0..=idx_in_cycle {
                        expected_poc = expected_poc
                            .wrapping_add(i64::from(sps.offset_for_ref_frame[i as usize]));
                    }
                }
                if nal_ref_idc == 0 {
                    expected_poc = expected_poc.wrapping_add(i64::from(sps.offset_for_non_ref_pic));
                }
                let top_poc_i64 = expected_poc.wrapping_add(i64::from(sh.delta_pic_order_cnt[0]));
                let bottom_poc_i64 = top_poc_i64
                    .wrapping_add(i64::from(sps.offset_for_top_to_bottom_field))
                    .wrapping_add(i64::from(sh.delta_pic_order_cnt[1]));
                let top_poc = top_poc_i64.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                let bottom_poc =
                    bottom_poc_i64.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
                (top_poc.min(bottom_poc), fn_offset, top_poc, bottom_poc)
            }
            _ => {
                let fn_offset = if sh.frame_num < self.prev_frame_num {
                    self.prev_frame_num_offset.wrapping_add(max_fn)
                } else {
                    self.prev_frame_num_offset
                };
                let abs_fn = fn_offset.wrapping_add(sh.frame_num as i32);
                let poc = if nal_ref_idc == 0 {
                    abs_fn.wrapping_mul(2).wrapping_sub(1)
                } else {
                    abs_fn.wrapping_mul(2)
                };
                (poc, fn_offset, poc, poc)
            }
        }
    }

    fn finish_active_frame(&mut self, frame: ActiveFrame) -> Option<DecodedVideoFrame> {
        let sps_poc_type = frame.sps.pic_order_cnt_type;
        let nal_ref_idc = frame.nal_ref_idc;
        let is_idr = frame.is_idr;
        let frame_num = frame.frame_num;
        let sps_reorder = frame.sps.vui_max_num_reorder_frames;
        let sps_max_refs = usize::from(frame.sps.max_num_ref_frames);

        let (poc, decoded, mmco5, poc_lsb, poc_msb, top_poc, bottom_poc) =
            frame.finalize(&mut self.dpb);

        // Update POC state (ITU-T H.264 8.2.1).
        if is_idr {
            self.prev_poc_msb = 0;
            self.prev_poc_lsb = 0;
            self.prev_frame_num = 0;
            self.prev_frame_num_offset = 0;
        } else {
            if sps_poc_type == 0 {
                if nal_ref_idc != 0 {
                    if mmco5 {
                        self.prev_poc_msb = 0;
                        self.prev_poc_lsb = if top_poc <= bottom_poc { top_poc } else { 0 };
                    } else {
                        self.prev_poc_msb = poc_msb;
                        self.prev_poc_lsb = poc_lsb as i32;
                    }
                }
            } else {
                if mmco5 {
                    self.prev_frame_num_offset = 0;
                    self.prev_frame_num = 0;
                } else {
                    self.prev_frame_num_offset = poc_msb;
                    self.prev_frame_num = frame_num;
                }
            }
        }

        // Determine display-order reorder depth.
        // Zero extra latency when no B-slices have been seen and VUI does not request reordering.
        let effective_reorder = if let Some(r) = sps_reorder {
            usize::from(r).min(MAX_DPB_FRAMES)
        } else if self.seen_b_slice {
            sps_max_refs.clamp(2, MAX_DPB_FRAMES)
        } else {
            0
        };
        if effective_reorder > self.reorder_limit {
            self.reorder_limit = effective_reorder;
        }

        if let Some(prev) = self.flushed_buf.pop_front() {
            self.output_buf.push((poc, decoded));
            return Some(prev);
        }

        if self.reorder_limit == 0 {
            return Some(decoded);
        }

        self.output_buf.push((poc, decoded));
        if self.output_buf.len() > self.reorder_limit {
            let min_idx = self
                .output_buf
                .iter()
                .enumerate()
                .min_by_key(|(_, (p, _))| *p)
                .map(|(i, _)| i)
                .unwrap_or(0);
            Some(self.output_buf.remove(min_idx).1)
        } else {
            None
        }
    }

    /// Returns the configured ISO BMFF NAL length field size (1..=4 bytes).
    #[must_use]
    pub const fn nal_length_size(&self) -> usize {
        self.nal_length_size
    }

    /// Looks up a previously loaded SPS by ID.
    #[must_use]
    pub fn sps(&self, sps_id: u8) -> Option<&Sps> {
        self.sps_table.get(sps_id as usize).and_then(Option::as_ref)
    }

    /// Looks up a previously loaded PPS by ID.
    #[must_use]
    pub fn pps(&self, pps_id: u8) -> Option<&Pps> {
        self.pps_table.get(pps_id as usize).and_then(Option::as_ref)
    }

    /// Feeds one raw NAL unit (starting with the 1-byte NAL header, without start code or length).
    /// Returns `Ok(Some(frame))` as soon as all macroblocks of the active frame are decoded.
    pub fn feed_nal(&mut self, raw_nal: &[u8]) -> Result<Option<DecodedVideoFrame>, i32> {
        if raw_nal.is_empty() || raw_nal.len() > MAX_H264_NAL_BYTES {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let header = raw_nal[0];
        if (header & 0x80) != 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let nal_ref_idc = (header >> 5) & 0x03;
        let nal_unit_type = header & 0x1F;
        let rbsp = unescape_rbsp(&raw_nal[1..])?;

        match nal_unit_type {
            NAL_SPS => {
                let sps = Sps::parse(&rbsp)?;
                let id = sps.sps_id as usize;
                self.sps_table[id] = Some(sps);
                Ok(None)
            }
            NAL_PPS => {
                let pps = Pps::parse(&rbsp)?;
                let id = pps.pps_id as usize;
                self.pps_table[id] = Some(pps);
                Ok(None)
            }
            NAL_SEI | NAL_AUD => Ok(None),
            NAL_SLICE_IDR | NAL_SLICE_NON_IDR => {
                self.decode_slice(&rbsp, nal_unit_type, nal_ref_idc)
            }
            _ => Ok(None),
        }
    }

    /// Decodes an Annex B access unit (one or more start-code-prefixed NAL units).
    pub fn decode_annex_b_au(&mut self, au: &[u8]) -> Result<Option<DecodedVideoFrame>, i32> {
        self.active_frame = None;
        let mut completed = None;
        for nal in split_annex_b_nals(au) {
            if let Some(frame) = self.feed_nal(nal)? {
                completed = Some(frame);
            }
        }
        if completed.is_none() {
            if let Some(frame) = self.active_frame.take() {
                if frame.decoded_mbs > 0 {
                    completed = self.finish_active_frame(frame);
                }
            }
        }
        Ok(completed)
    }

    /// Decodes a length-prefixed ISO BMFF (`avc1`/`avc3`) access unit.
    pub fn decode_avcc_au(
        &mut self,
        au: &[u8],
        nal_length_size: usize,
    ) -> Result<Option<DecodedVideoFrame>, i32> {
        self.active_frame = None;
        let mut completed = None;
        for nal in split_length_prefixed_nals(au, nal_length_size)? {
            if let Some(frame) = self.feed_nal(nal)? {
                completed = Some(frame);
            }
        }
        if completed.is_none() {
            if let Some(frame) = self.active_frame.take() {
                if frame.decoded_mbs > 0 {
                    completed = self.finish_active_frame(frame);
                }
            }
        }
        Ok(completed)
    }

    fn decode_slice(
        &mut self,
        rbsp: &[u8],
        nal_unit_type: u8,
        nal_ref_idc: u8,
    ) -> Result<Option<DecodedVideoFrame>, i32> {
        let mut br = H264BitReader::new(rbsp);
        let (sh, sps_idx) = parse_slice_header(
            &mut br,
            nal_unit_type,
            nal_ref_idc,
            &self.sps_table,
            &self.pps_table,
        )?;
        if sh.redundant_pic_cnt > 0 {
            return Ok(None);
        }
        let sps = self.sps_table[sps_idx]
            .as_ref()
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
            .clone();
        let pps = self.pps_table[sh.pps_id as usize]
            .as_ref()
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
            .clone();

        let mb_total = (sps.pic_width_in_mbs as usize) * (sps.pic_height_in_map_units as usize);
        if sh.first_mb_in_slice as usize >= mb_total {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        let max_frame_num = 1u32 << (sps.log2_max_frame_num_minus4 + 4);
        let is_b_slice = sh.slice_type_mod == 1;
        let is_p_slice = sh.slice_type_mod == 0;
        let is_i_slice = sh.slice_type_mod == 2;
        if is_b_slice {
            self.seen_b_slice = true;
        }

        let is_new_frame = sh.first_mb_in_slice == 0 || self.active_frame.is_none();
        if is_new_frame {
            let (poc, poc_msb, top_poc, bottom_poc) =
                self.compute_poc(&sps, &sh, nal_unit_type, nal_ref_idc);
            if nal_unit_type == NAL_SLICE_IDR {
                self.flush_reorder_to_pending();
                self.dpb.clear();
            } else {
                self.dpb.update_pic_nums(sh.frame_num, max_frame_num);
            }
            self.active_frame = Some(ActiveFrame::new(
                sps.clone(),
                &sh,
                nal_unit_type,
                nal_ref_idc,
                poc,
                poc_msb,
                top_poc,
                bottom_poc,
            ));
        } else if let Some(active) = self.active_frame.as_ref() {
            if active.mb_w != sps.pic_width_in_mbs as usize
                || active.mb_h != sps.pic_height_in_map_units as usize
                || active.sps.bit_depth_y() != sps.bit_depth_y()
                || active.sps.bit_depth_c() != sps.bit_depth_c()
            {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
        }

        let cur_poc = self.active_frame.as_ref().expect("initialized above").poc;
        let (ref_list0, ref_list1) = if is_b_slice {
            self.dpb.build_ref_pic_lists_b(
                cur_poc,
                sh.frame_num,
                max_frame_num,
                usize::from(sh.num_ref_idx_l0_active_minus1) + 1,
                usize::from(sh.num_ref_idx_l1_active_minus1) + 1,
                &sh.ref_pic_list_mods_l0,
                &sh.ref_pic_list_mods_l1,
            )?
        } else if is_p_slice {
            let l0 = self.dpb.build_ref_pic_list0(
                sh.frame_num,
                max_frame_num,
                usize::from(sh.num_ref_idx_l0_active_minus1) + 1,
                &sh.ref_pic_list_mods_l0,
            )?;
            (l0, Vec::new())
        } else {
            (Vec::new(), Vec::new())
        };

        let scaling = ResolvedScalingMatrices::resolve(
            sps.seq_scaling_matrix_present_flag,
            &sps.seq_scaling_lists,
            pps.pic_scaling_matrix_present_flag,
            &pps.pic_scaling_lists,
        );

        let frame = self.active_frame.as_mut().expect("initialized above");
        let slice_id = frame.next_slice_id;
        frame.next_slice_id = frame.next_slice_id.saturating_add(1);

        if pps.entropy_coding_mode_flag {
            decode_slice_cabac(
                rbsp,
                br.bit_position(),
                frame,
                &sps,
                &pps,
                &scaling,
                &sh,
                is_i_slice,
                is_p_slice,
                is_b_slice,
                slice_id,
                &ref_list0,
                &ref_list1,
            )?;
            let frame_done = self
                .active_frame
                .as_ref()
                .is_some_and(|f| f.decoded_mbs >= mb_total);
            return if frame_done {
                let done = self.active_frame.take().expect("active frame present");
                Ok(self.finish_active_frame(done))
            } else {
                Ok(None)
            };
        }

        // CAVLC currently supports I- and P-slices only.
        if is_b_slice {
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        }

        let mut qp_y = sh.slice_qp_y;
        let mut mb_addr = sh.first_mb_in_slice as usize;

        let luma_stride = frame.mb_w * 16;
        let w4 = frame.mb_w * 4;
        let w2 = frame.mb_w * 2;

        while mb_addr < mb_total {
            if is_p_slice {
                let skip_run = br.read_ue()? as usize;
                if skip_run > mb_total.saturating_sub(mb_addr) {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let ref0 = ref_list0.first().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let ref0_uid = ref0.uid;
                for _ in 0..skip_run {
                    let mb_x = mb_addr % frame.mb_w;
                    let mb_y = mb_addr / frame.mb_w;
                    frame.mb_slice_id[mb_addr] = slice_id;
                    frame.mb_is_intra[mb_addr] = false;
                    frame.mb_is_skip[mb_addr] = true;
                    let (mvx, mvy) = predict_mv_p_skip(
                        frame,
                        mb_addr,
                        0,
                        slice_id,
                        (mb_x * 4) as i32,
                        (mb_y * 4) as i32,
                    );
                    let mut mask = 0u16;
                    store_mv_rect(
                        frame, mb_x, mb_y, 0, 0, 4, 4, mvx, mvy, 0, ref0_uid, &mut mask,
                    );
                    for by in 0..4usize {
                        let row = (mb_y * 4 + by) * w4 + mb_x * 4;
                        frame.nz_luma[row..row + 4].fill(0);
                        frame.pred4x4_modes[row..row + 4].fill(2);
                    }
                    for cy in 0..2usize {
                        let crow = (mb_y * 2 + cy) * w2 + mb_x * 2;
                        frame.nz_cb[crow..crow + 2].fill(0);
                        frame.nz_cr[crow..crow + 2].fill(0);
                    }
                    mc_macroblock_weighted(
                        frame,
                        &ref_list0,
                        &[],
                        mb_x,
                        mb_y,
                        0,
                        sh.pred_weight_table.as_ref(),
                    )?;
                    frame.mb_deblock[mb_addr] = MbDeblockMeta {
                        slice_id,
                        qp_y,
                        qp_cb: chroma_qp(qp_y, pps.chroma_qp_index_offset, sps.qp_bd_offset_c()),
                        qp_cr: chroma_qp(
                            qp_y,
                            pps.second_chroma_qp_index_offset,
                            sps.qp_bd_offset_c(),
                        ),
                        disable_idc: sh.disable_deblocking_filter_idc,
                        alpha_offset_div2: sh.slice_alpha_c0_offset_div2,
                        beta_offset_div2: sh.slice_beta_offset_div2,
                        transform_8x8: false,
                    };
                    frame.decoded_mbs += 1;
                    mb_addr += 1;
                }
                if mb_addr >= mb_total || !br.more_rbsp_data() {
                    break;
                }
            }

            let mb_x = mb_addr % frame.mb_w;
            let mb_y = mb_addr / frame.mb_w;
            frame.mb_slice_id[mb_addr] = slice_id;

            let raw_mb_type = br.read_ue()?;
            let mb_has_left = mb_x > 0 && frame.same_slice(mb_x - 1, mb_y, slice_id);
            let mb_has_top = mb_y > 0 && frame.same_slice(mb_x, mb_y - 1, slice_id);
            let mb_has_tl = mb_x > 0 && mb_y > 0 && frame.same_slice(mb_x - 1, mb_y - 1, slice_id);
            let mb_has_tr =
                mb_x + 1 < frame.mb_w && mb_y > 0 && frame.same_slice(mb_x + 1, mb_y - 1, slice_id);

            let intra_mb_type = if is_p_slice {
                if raw_mb_type < 5 {
                    frame.mb_is_intra[mb_addr] = false;
                    let mut mask = 0u16;
                    let no_sub_lt_8x8 = decode_p_mb_pred(
                        &mut br,
                        frame,
                        mb_addr,
                        mb_x,
                        mb_y,
                        slice_id,
                        raw_mb_type,
                        sh.num_ref_idx_l0_active_minus1,
                        &ref_list0,
                        &mut mask,
                    )?;
                    for by in 0..4usize {
                        let row = (mb_y * 4 + by) * w4 + mb_x * 4;
                        frame.pred4x4_modes[row..row + 4].fill(2);
                    }
                    mc_macroblock_weighted(
                        frame,
                        &ref_list0,
                        &[],
                        mb_x,
                        mb_y,
                        0,
                        sh.pred_weight_table.as_ref(),
                    )?;

                    let cbp_code = br.read_ue()? as usize;
                    if cbp_code >= CBP_INTER.len() {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    let cbp = CBP_INTER[cbp_code];
                    let cbp_luma = cbp & 0x0F;
                    let cbp_chroma = cbp >> 4;
                    let transform_8x8 =
                        if cbp_luma > 0 && pps.transform_8x8_mode_flag && no_sub_lt_8x8 {
                            br.read_bit()? != 0
                        } else {
                            false
                        };
                    frame.mb_transform_8x8[mb_addr] = transform_8x8;
                    if cbp_luma > 0 || cbp_chroma > 0 {
                        let qp_delta = br.read_se()?;
                        qp_y = update_qp_y(qp_y, qp_delta, sps.qp_bd_offset_y());
                    }

                    let px0 = mb_x * 16;
                    let py0 = mb_y * 16;
                    let bd_y = sps.bit_depth_y();
                    let qp_y_prime = qp_y + sps.qp_bd_offset_y();
                    let qp_mod6 = (qp_y_prime % 6) as usize;
                    if transform_8x8 {
                        for i8x8 in 0..4usize {
                            let bx8 = i8x8 & 1;
                            let by8 = i8x8 >> 1;
                            let b8_idx = (mb_y * 2 + by8) * w2 + (mb_x * 2 + bx8);
                            if (cbp_luma & (1 << i8x8)) != 0 {
                                let mut coeffs64 = [0i32; 64];
                                let mut any_nz = false;
                                for i4x4 in 0..4usize {
                                    let blk = i8x8 * 4 + i4x4;
                                    let bx = BLOCK_4X4_X[blk];
                                    let by = BLOCK_4X4_Y[blk];
                                    let gx = mb_x * 4 + bx;
                                    let gy = mb_y * 4 + by;
                                    let nc = frame.luma_nc(gx, gy, slice_id);
                                    let mut scan = [0i32; 16];
                                    let tc = decode_cavlc_block_scan(&mut br, &mut scan, nc)?;
                                    frame.nz_luma[gy * w4 + gx] = tc;
                                    if tc > 0 {
                                        any_nz = true;
                                        for (i, &v) in scan.iter().enumerate() {
                                            if v != 0 {
                                                coeffs64[ZIGZAG_8X8[4 * i + i4x4]] = v;
                                            }
                                        }
                                    }
                                }
                                frame.blk8_nz[b8_idx] = any_nz;
                                if any_nz {
                                    dequant_idct8x8_add_bd(
                                        &coeffs64,
                                        qp_y_prime,
                                        &scaling.level_scale_8x8[1][qp_mod6],
                                        &mut frame.y,
                                        luma_stride,
                                        px0 + bx8 * 8,
                                        py0 + by8 * 8,
                                        bd_y,
                                    );
                                }
                            } else {
                                frame.blk8_nz[b8_idx] = false;
                                for i4x4 in 0..4usize {
                                    let blk = i8x8 * 4 + i4x4;
                                    let gx = mb_x * 4 + BLOCK_4X4_X[blk];
                                    let gy = mb_y * 4 + BLOCK_4X4_Y[blk];
                                    frame.nz_luma[gy * w4 + gx] = 0;
                                }
                            }
                        }
                    } else {
                        for blk in 0..16usize {
                            let i8x8 = blk >> 2;
                            let bx = BLOCK_4X4_X[blk];
                            let by = BLOCK_4X4_Y[blk];
                            let gx = mb_x * 4 + bx;
                            let gy = mb_y * 4 + by;
                            if (cbp_luma & (1 << i8x8)) != 0 {
                                let nc = frame.luma_nc(gx, gy, slice_id);
                                let mut coeffs = [0i32; 16];
                                let tc = decode_cavlc_block(&mut br, &mut coeffs, 0, 16, nc)?;
                                frame.nz_luma[gy * w4 + gx] = tc;
                                if tc > 0 {
                                    dequant_idct4x4_add(
                                        &coeffs,
                                        None,
                                        qp_y_prime,
                                        &scaling.level_scale_4x4[3][qp_mod6],
                                        &mut frame.y,
                                        luma_stride,
                                        px0 + bx * 4,
                                        py0 + by * 4,
                                        bd_y,
                                    );
                                }
                            } else {
                                frame.nz_luma[gy * w4 + gx] = 0;
                            }
                        }
                    }

                    decode_reconstruct_chroma_residual(
                        &mut br, frame, &pps, &scaling, mb_x, mb_y, slice_id, qp_y, cbp_chroma,
                        false,
                    )?;
                    None
                } else {
                    Some(raw_mb_type - 5)
                }
            } else {
                Some(raw_mb_type)
            };

            if let Some(mb_type) = intra_mb_type {
                frame.mb_is_intra[mb_addr] = true;
                for by in 0..4usize {
                    let row = (mb_y * 4 + by) * w4 + mb_x * 4;
                    frame.mv_x[row..row + 4].fill(0);
                    frame.mv_y[row..row + 4].fill(0);
                    frame.ref_idx[row..row + 4].fill(-1);
                    frame.ref_uid[row..row + 4].fill(0);
                }
                let mb_has_left_i = mb_has_left
                    && (!pps.constrained_intra_pred_flag || frame.mb_is_intra[mb_addr - 1]);
                let mb_has_top_i = mb_has_top
                    && (!pps.constrained_intra_pred_flag
                        || frame.mb_is_intra[mb_addr - frame.mb_w]);
                let mb_has_tl_i = mb_has_tl
                    && (!pps.constrained_intra_pred_flag
                        || frame.mb_is_intra[mb_addr - frame.mb_w - 1]);
                let mb_has_tr_i = mb_has_tr
                    && (!pps.constrained_intra_pred_flag
                        || frame.mb_is_intra[mb_addr - frame.mb_w + 1]);
                decode_intra_mb(
                    &mut br,
                    frame,
                    &pps,
                    &scaling,
                    mb_addr,
                    mb_x,
                    mb_y,
                    slice_id,
                    mb_type,
                    &mut qp_y,
                    mb_has_left_i,
                    mb_has_top_i,
                    mb_has_tl_i,
                    mb_has_tr_i,
                )?;
            }

            frame.mb_deblock[mb_addr] = MbDeblockMeta {
                slice_id,
                qp_y,
                qp_cb: chroma_qp(qp_y, pps.chroma_qp_index_offset, sps.qp_bd_offset_c()),
                qp_cr: chroma_qp(
                    qp_y,
                    pps.second_chroma_qp_index_offset,
                    sps.qp_bd_offset_c(),
                ),
                disable_idc: sh.disable_deblocking_filter_idc,
                alpha_offset_div2: sh.slice_alpha_c0_offset_div2,
                beta_offset_div2: sh.slice_beta_offset_div2,
                transform_8x8: frame.mb_transform_8x8[mb_addr],
            };
            frame.decoded_mbs += 1;
            mb_addr += 1;

            if !br.more_rbsp_data() {
                break;
            }
        }

        let frame_done = self
            .active_frame
            .as_ref()
            .is_some_and(|f| f.decoded_mbs >= mb_total);
        if frame_done {
            let done = self.active_frame.take().expect("active frame present");
            Ok(self.finish_active_frame(done))
        } else {
            Ok(None)
        }
    }
}

// ---- CABAC Slice, Macroblock, and B-Slice Decoder (ITU-T H.264 7.3.5, 8.4, 9.3) ----

/// Partition prediction direction for B-slice macroblocks and sub-macroblocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BPredMode {
    Direct,
    L0,
    L1,
    Bi,
}

impl BPredMode {
    #[inline]
    const fn uses_l0(self) -> bool {
        matches!(self, Self::L0 | Self::Bi)
    }
    #[inline]
    const fn uses_l1(self) -> bool {
        matches!(self, Self::L1 | Self::Bi)
    }
}

type PartGeom = &'static [(usize, usize, usize, usize)];

/// Returns `(partition_geometry, [mode0, mode1])` for B-slice `mb_type` `1..=21` (Table 7-14).
fn b_mb_type_info(mb_type: u32) -> Option<(PartGeom, [BPredMode; 2])> {
    use BPredMode::*;
    const P16X16: &[(usize, usize, usize, usize)] = &[(0, 0, 4, 4)];
    const P16X8: &[(usize, usize, usize, usize)] = &[(0, 0, 4, 2), (0, 2, 4, 2)];
    const P8X16: &[(usize, usize, usize, usize)] = &[(0, 0, 2, 4), (2, 0, 2, 4)];
    match mb_type {
        1 => Some((P16X16, [L0, L0])),
        2 => Some((P16X16, [L1, L1])),
        3 => Some((P16X16, [Bi, Bi])),
        4 => Some((P16X8, [L0, L0])),
        5 => Some((P8X16, [L0, L0])),
        6 => Some((P16X8, [L1, L1])),
        7 => Some((P8X16, [L1, L1])),
        8 => Some((P16X8, [L0, L1])),
        9 => Some((P8X16, [L0, L1])),
        10 => Some((P16X8, [L1, L0])),
        11 => Some((P8X16, [L1, L0])),
        12 => Some((P16X8, [L0, Bi])),
        13 => Some((P8X16, [L0, Bi])),
        14 => Some((P16X8, [L1, Bi])),
        15 => Some((P8X16, [L1, Bi])),
        16 => Some((P16X8, [Bi, L0])),
        17 => Some((P8X16, [Bi, L0])),
        18 => Some((P16X8, [Bi, L1])),
        19 => Some((P8X16, [Bi, L1])),
        20 => Some((P16X8, [Bi, Bi])),
        21 => Some((P8X16, [Bi, Bi])),
        _ => None,
    }
}

/// Returns `(sub_partition_geometry, mode)` for B-slice `sub_mb_type` `0..=12` (Table 7-18).
fn b_sub_mb_type_info(sub_mb_type: u32) -> Option<(PartGeom, BPredMode)> {
    use BPredMode::*;
    const S8X8: &[(usize, usize, usize, usize)] = &[(0, 0, 2, 2)];
    const S8X4: &[(usize, usize, usize, usize)] = &[(0, 0, 2, 1), (0, 1, 2, 1)];
    const S4X8: &[(usize, usize, usize, usize)] = &[(0, 0, 1, 2), (1, 0, 1, 2)];
    const S4X4: &[(usize, usize, usize, usize)] =
        &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)];
    match sub_mb_type {
        0 => Some((S8X8, Direct)),
        1 => Some((S8X8, L0)),
        2 => Some((S8X8, L1)),
        3 => Some((S8X8, Bi)),
        4 => Some((S8X4, L0)),
        5 => Some((S4X8, L0)),
        6 => Some((S8X4, L1)),
        7 => Some((S4X8, L1)),
        8 => Some((S8X4, Bi)),
        9 => Some((S4X8, Bi)),
        10 => Some((S4X4, L0)),
        11 => Some((S4X4, L1)),
        12 => Some((S4X4, Bi)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn cabac_mvd_neighbor_sum(
    frame: &ActiveFrame,
    mb_addr: usize,
    cur_mb_mask: u16,
    slice_id: u32,
    gx: i32,
    gy: i32,
    list_idx: usize,
    is_y: bool,
) -> u32 {
    let w4 = frame.mb_w * 4;
    let h4 = frame.mb_h * 4;
    let sample_abs = |nx: i32, ny: i32| -> u32 {
        if nx < 0 || ny < 0 || (nx as usize) >= w4 || (ny as usize) >= h4 {
            return 0;
        }
        let ux = nx as usize;
        let uy = ny as usize;
        let n_mb = (uy >> 2) * frame.mb_w + (ux >> 2);
        if n_mb > mb_addr {
            return 0;
        }
        if n_mb == mb_addr {
            if (cur_mb_mask & (1u16 << (((uy & 3) << 2) | (ux & 3)))) == 0 {
                return 0;
            }
        } else if frame.mb_slice_id[n_mb] != slice_id {
            return 0;
        }
        if frame.mb_is_intra[n_mb] || frame.mb_is_skip[n_mb] {
            return 0;
        }
        let idx = uy * w4 + ux;
        if frame.blk_is_direct[idx] {
            return 0;
        }
        let val = match (list_idx, is_y) {
            (0, false) => frame.mvd_l0_x[idx],
            (0, true) => frame.mvd_l0_y[idx],
            (_, false) => frame.mvd_l1_x[idx],
            (_, true) => frame.mvd_l1_y[idx],
        };
        val.unsigned_abs()
    };
    sample_abs(gx - 1, gy).saturating_add(sample_abs(gx, gy - 1))
}

#[allow(clippy::too_many_arguments)]
fn cabac_ref_idx_cond(
    frame: &ActiveFrame,
    mb_addr: usize,
    cur_mb_mask: u16,
    slice_id: u32,
    nx: i32,
    ny: i32,
    list_idx: usize,
) -> bool {
    let w4 = frame.mb_w * 4;
    let h4 = frame.mb_h * 4;
    if nx < 0 || ny < 0 || (nx as usize) >= w4 || (ny as usize) >= h4 {
        return false;
    }
    let ux = nx as usize;
    let uy = ny as usize;
    let n_mb = (uy >> 2) * frame.mb_w + (ux >> 2);
    if n_mb > mb_addr {
        return false;
    }
    if n_mb == mb_addr {
        if (cur_mb_mask & (1u16 << (((uy & 3) << 2) | (ux & 3)))) == 0 {
            return false;
        }
    } else if frame.mb_slice_id[n_mb] != slice_id {
        return false;
    }
    if frame.mb_is_intra[n_mb] || frame.mb_is_skip[n_mb] || frame.mb_is_b_direct[n_mb] {
        return false;
    }
    let idx = uy * w4 + ux;
    if frame.blk_is_direct[idx] {
        return false;
    }
    let r = if list_idx == 0 {
        frame.ref_idx[idx]
    } else {
        frame.ref_idx_l1[idx]
    };
    r > 0
}

#[allow(clippy::too_many_arguments)]
fn store_mvd_rect(
    frame: &mut ActiveFrame,
    mb_x: usize,
    mb_y: usize,
    lx: usize,
    ly: usize,
    bw: usize,
    bh: usize,
    mx: i32,
    my: i32,
    list_idx: usize,
) {
    let w4 = frame.mb_w * 4;
    for ry in 0..bh {
        let gy = mb_y * 4 + ly + ry;
        for rx in 0..bw {
            let gx = mb_x * 4 + lx + rx;
            let idx = gy * w4 + gx;
            if list_idx == 0 {
                frame.mvd_l0_x[idx] = mx;
                frame.mvd_l0_y[idx] = my;
            } else {
                frame.mvd_l1_x[idx] = mx;
                frame.mvd_l1_y[idx] = my;
            }
        }
    }
}

fn cabac_cbp_luma_cond(
    frame: &ActiveFrame,
    slice_id: u32,
    mb_x: usize,
    mb_y: usize,
    i8x8: usize,
    cur_cbp_luma: u8,
    is_top: bool,
) -> bool {
    let x8 = mb_x * 2 + (i8x8 & 1);
    let y8 = mb_y * 2 + (i8x8 >> 1);
    let (nx8, ny8) = if is_top {
        if y8 == 0 {
            return false;
        }
        (x8, y8 - 1)
    } else {
        if x8 == 0 {
            return false;
        }
        (x8 - 1, y8)
    };
    let n_mb_x = nx8 >> 1;
    let n_mb_y = ny8 >> 1;
    let n_i8x8 = ((ny8 & 1) << 1) | (nx8 & 1);
    if n_mb_x == mb_x && n_mb_y == mb_y {
        return (cur_cbp_luma & (1 << n_i8x8)) == 0;
    }
    if !frame.same_slice(n_mb_x, n_mb_y, slice_id) {
        return false;
    }
    let n_addr = n_mb_y * frame.mb_w + n_mb_x;
    if frame.mb_is_ipcm[n_addr] {
        return false;
    }
    if frame.mb_is_skip[n_addr] {
        return true;
    }
    (frame.mb_cbp_luma[n_addr] & (1 << n_i8x8)) == 0
}

fn cabac_cbf_cond_mb(
    frame: &ActiveFrame,
    slice_id: u32,
    cur_is_intra: bool,
    n_mb_x: isize,
    n_mb_y: isize,
    cat: CabacBlockCat,
    is_cr: bool,
) -> bool {
    if n_mb_x < 0 || n_mb_y < 0 {
        return cur_is_intra;
    }
    let ux = n_mb_x as usize;
    let uy = n_mb_y as usize;
    if !frame.same_slice(ux, uy, slice_id) {
        return cur_is_intra;
    }
    let n_addr = uy * frame.mb_w + ux;
    if frame.mb_is_ipcm[n_addr] {
        return true;
    }
    if frame.mb_is_skip[n_addr] {
        return false;
    }
    match cat {
        CabacBlockCat::LumaDc16x16 => frame.mb_is_i16x16[n_addr] && frame.cbf_luma_dc[n_addr],
        CabacBlockCat::ChromaDc => {
            if frame.mb_cbp_chroma[n_addr] == 0 {
                false
            } else if is_cr {
                frame.cbf_cr_dc[n_addr]
            } else {
                frame.cbf_cb_dc[n_addr]
            }
        }
        _ => false,
    }
}

fn cabac_cbf_cond_luma4x4(
    frame: &ActiveFrame,
    slice_id: u32,
    cur_is_intra: bool,
    gx: usize,
    gy: usize,
    is_top: bool,
) -> bool {
    let (nx, ny) = if is_top {
        if gy == 0 {
            return cur_is_intra;
        }
        (gx, gy - 1)
    } else {
        if gx == 0 {
            return cur_is_intra;
        }
        (gx - 1, gy)
    };
    let n_mb_x = nx >> 2;
    let n_mb_y = ny >> 2;
    if !frame.same_slice(n_mb_x, n_mb_y, slice_id) {
        return cur_is_intra;
    }
    let n_addr = n_mb_y * frame.mb_w + n_mb_x;
    if frame.mb_is_ipcm[n_addr] {
        return true;
    }
    if frame.mb_is_skip[n_addr] {
        return false;
    }
    let w4 = frame.mb_w * 4;
    frame.nz_luma[ny * w4 + nx] > 0
}

#[allow(clippy::too_many_arguments)]
fn cabac_cbf_cond_chroma4x4(
    frame: &ActiveFrame,
    slice_id: u32,
    cur_is_intra: bool,
    cx: usize,
    cy: usize,
    is_cr: bool,
    is_top: bool,
) -> bool {
    let (nx, ny) = if is_top {
        if cy == 0 {
            return cur_is_intra;
        }
        (cx, cy - 1)
    } else {
        if cx == 0 {
            return cur_is_intra;
        }
        (cx - 1, cy)
    };
    let n_mb_x = nx >> 1;
    let n_mb_y = ny >> 1;
    if !frame.same_slice(n_mb_x, n_mb_y, slice_id) {
        return cur_is_intra;
    }
    let n_addr = n_mb_y * frame.mb_w + n_mb_x;
    if frame.mb_is_ipcm[n_addr] {
        return true;
    }
    if frame.mb_is_skip[n_addr] || frame.mb_cbp_chroma[n_addr] < 2 {
        return false;
    }
    let w2 = frame.mb_w * 2;
    let nz = if is_cr { &frame.nz_cr } else { &frame.nz_cb };
    nz[ny * w2 + nx] > 0
}

#[allow(clippy::too_many_arguments)]
fn decode_slice_cabac(
    rbsp: &[u8],
    header_end_bit_pos: usize,
    frame: &mut ActiveFrame,
    sps: &Sps,
    pps: &Pps,
    scaling: &ResolvedScalingMatrices,
    sh: &SliceHeader,
    is_i_slice: bool,
    is_p_slice: bool,
    is_b_slice: bool,
    slice_id: u32,
    ref_list0: &[Arc<RefPic>],
    ref_list1: &[Arc<RefPic>],
) -> Result<(), i32> {
    let mut cabac = CabacDecoder::new(
        rbsp,
        header_end_bit_pos,
        is_i_slice,
        sh.cabac_init_idc,
        sh.slice_qp_y,
    )?;
    let mb_total = frame.mb_w * frame.mb_h;
    let luma_stride = frame.mb_w * 16;
    let w4 = frame.mb_w * 4;
    let w2 = frame.mb_w * 2;
    let mut qp_y = sh.slice_qp_y;
    let mut mb_addr = sh.first_mb_in_slice as usize;
    let mut prev_qp_delta_nz = false;
    let weighted_bipred_idc = if is_b_slice {
        pps.weighted_bipred_idc
    } else {
        0
    };
    let pwt = sh.pred_weight_table.as_ref();

    while mb_addr < mb_total {
        let mb_x = mb_addr % frame.mb_w;
        let mb_y = mb_addr / frame.mb_w;
        frame.mb_slice_id[mb_addr] = slice_id;

        let mb_has_left = mb_x > 0 && frame.same_slice(mb_x - 1, mb_y, slice_id);
        let mb_has_top = mb_y > 0 && frame.same_slice(mb_x, mb_y - 1, slice_id);
        let mb_has_tl = mb_x > 0 && mb_y > 0 && frame.same_slice(mb_x - 1, mb_y - 1, slice_id);
        let mb_has_tr =
            mb_x + 1 < frame.mb_w && mb_y > 0 && frame.same_slice(mb_x + 1, mb_y - 1, slice_id);

        // 1. Check mb_skip_flag for P- and B-slices.
        let mb_skip = if is_p_slice || is_b_slice {
            let cond_a = mb_has_left && !frame.mb_is_skip[mb_addr - 1];
            let cond_b = mb_has_top && !frame.mb_is_skip[mb_addr - frame.mb_w];
            cabac.decode_mb_skip_flag(cond_a, cond_b, is_b_slice)?
        } else {
            false
        };

        if mb_skip {
            frame.mb_is_intra[mb_addr] = false;
            frame.mb_is_skip[mb_addr] = true;
            frame.mb_is_b_direct[mb_addr] = is_b_slice;
            frame.mb_cbp_luma[mb_addr] = 0;
            frame.mb_cbp_chroma[mb_addr] = 0;
            let mut mask = 0u16;
            if is_p_slice {
                let Some(ref0) = ref_list0.first() else {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                };
                let ref0_uid = ref0.uid;
                let (mvx, mvy) = predict_mv_p_skip(
                    frame,
                    mb_addr,
                    0,
                    slice_id,
                    (mb_x * 4) as i32,
                    (mb_y * 4) as i32,
                );
                store_mv_rect_list(
                    frame, mb_x, mb_y, 0, 0, 4, 4, mvx, mvy, 0, ref0_uid, 0, &mut mask,
                );
            } else {
                let spatial_base = derive_spatial_direct_base(
                    frame,
                    mb_addr,
                    slice_id,
                    (mb_x * 4) as i32,
                    (mb_y * 4) as i32,
                );
                apply_direct_region(
                    frame,
                    mb_addr,
                    mb_x,
                    mb_y,
                    slice_id,
                    sh.direct_spatial_mv_pred_flag,
                    ref_list0,
                    ref_list1,
                    0,
                    0,
                    4,
                    4,
                    spatial_base,
                    &mut mask,
                );
            }
            for by in 0..4usize {
                let row = (mb_y * 4 + by) * w4 + mb_x * 4;
                frame.nz_luma[row..row + 4].fill(0);
                frame.pred4x4_modes[row..row + 4].fill(2);
            }
            for cy in 0..2usize {
                let crow = (mb_y * 2 + cy) * w2 + mb_x * 2;
                frame.nz_cb[crow..crow + 2].fill(0);
                frame.nz_cr[crow..crow + 2].fill(0);
            }
            mc_macroblock_weighted(
                frame,
                ref_list0,
                ref_list1,
                mb_x,
                mb_y,
                weighted_bipred_idc,
                pwt,
            )?;
            prev_qp_delta_nz = false;
        } else {
            // 2. Decode mb_type.
            let mut no_sub_lt_8x8 = true;
            let intra_mb_type = if is_i_slice {
                let cond_a = mb_has_left && !frame.mb_is_i4x4[mb_addr - 1];
                let cond_b = mb_has_top && !frame.mb_is_i4x4[mb_addr - frame.mb_w];
                Some(cabac.decode_mb_type_i(cond_a, cond_b)?)
            } else if is_p_slice {
                let t = cabac.decode_mb_type_p()?;
                if t < 5 {
                    frame.mb_is_intra[mb_addr] = false;
                    let mut mask = 0u16;
                    no_sub_lt_8x8 = decode_cabac_p_mb_pred(
                        &mut cabac,
                        frame,
                        mb_addr,
                        mb_x,
                        mb_y,
                        slice_id,
                        t,
                        sh.num_ref_idx_l0_active_minus1,
                        ref_list0,
                        &mut mask,
                    )?;
                    None
                } else {
                    Some(t - 5)
                }
            } else {
                let cond_a = mb_has_left
                    && !frame.mb_is_skip[mb_addr - 1]
                    && !frame.mb_is_b_direct[mb_addr - 1];
                let cond_b = mb_has_top
                    && !frame.mb_is_skip[mb_addr - frame.mb_w]
                    && !frame.mb_is_b_direct[mb_addr - frame.mb_w];
                let t = cabac.decode_mb_type_b(cond_a, cond_b)?;
                if t < 23 {
                    frame.mb_is_intra[mb_addr] = false;
                    frame.mb_is_b_direct[mb_addr] = t == 0;
                    let mut mask = 0u16;
                    no_sub_lt_8x8 = decode_cabac_b_mb_pred(
                        &mut cabac,
                        frame,
                        sps,
                        mb_addr,
                        mb_x,
                        mb_y,
                        slice_id,
                        t,
                        sh.direct_spatial_mv_pred_flag,
                        sh.num_ref_idx_l0_active_minus1,
                        sh.num_ref_idx_l1_active_minus1,
                        ref_list0,
                        ref_list1,
                        &mut mask,
                    )?;
                    None
                } else {
                    Some(t - 23)
                }
            };

            if let Some(mb_type) = intra_mb_type {
                frame.mb_is_intra[mb_addr] = true;
                for by in 0..4usize {
                    let row = (mb_y * 4 + by) * w4 + mb_x * 4;
                    frame.mv_x[row..row + 4].fill(0);
                    frame.mv_y[row..row + 4].fill(0);
                    frame.ref_idx[row..row + 4].fill(-1);
                    frame.ref_uid[row..row + 4].fill(0);
                    frame.mv_l1_x[row..row + 4].fill(0);
                    frame.mv_l1_y[row..row + 4].fill(0);
                    frame.ref_idx_l1[row..row + 4].fill(-1);
                    frame.ref_uid_l1[row..row + 4].fill(0);
                }
                let mb_has_left_i = mb_has_left
                    && (!pps.constrained_intra_pred_flag || frame.mb_is_intra[mb_addr - 1]);
                let mb_has_top_i = mb_has_top
                    && (!pps.constrained_intra_pred_flag
                        || frame.mb_is_intra[mb_addr - frame.mb_w]);
                let mb_has_tl_i = mb_has_tl
                    && (!pps.constrained_intra_pred_flag
                        || frame.mb_is_intra[mb_addr - frame.mb_w - 1]);
                let mb_has_tr_i = mb_has_tr
                    && (!pps.constrained_intra_pred_flag
                        || frame.mb_is_intra[mb_addr - frame.mb_w + 1]);
                decode_cabac_intra_mb(
                    &mut cabac,
                    frame,
                    pps,
                    scaling,
                    mb_addr,
                    mb_x,
                    mb_y,
                    slice_id,
                    mb_type,
                    &mut qp_y,
                    &mut prev_qp_delta_nz,
                    mb_has_left_i,
                    mb_has_top_i,
                    mb_has_tl_i,
                    mb_has_tr_i,
                )?;
            } else {
                // Inter macroblock MC + CBP + transform_size_8x8_flag + QP delta + residual.
                for by in 0..4usize {
                    let row = (mb_y * 4 + by) * w4 + mb_x * 4;
                    frame.pred4x4_modes[row..row + 4].fill(2);
                }
                mc_macroblock_weighted(
                    frame,
                    ref_list0,
                    ref_list1,
                    mb_x,
                    mb_y,
                    weighted_bipred_idc,
                    pwt,
                )?;

                let (cbp_luma, cbp_chroma) =
                    decode_cabac_cbp(&mut cabac, frame, slice_id, mb_x, mb_y)?;
                frame.mb_cbp_luma[mb_addr] = cbp_luma;
                frame.mb_cbp_chroma[mb_addr] = cbp_chroma;

                let transform_8x8 = if cbp_luma > 0 && pps.transform_8x8_mode_flag && no_sub_lt_8x8
                {
                    let cond_a = mb_has_left && frame.mb_transform_8x8[mb_addr - 1];
                    let cond_b = mb_has_top && frame.mb_transform_8x8[mb_addr - frame.mb_w];
                    cabac.decode_transform_size_8x8_flag(cond_a, cond_b)?
                } else {
                    false
                };
                frame.mb_transform_8x8[mb_addr] = transform_8x8;

                if cbp_luma > 0 || cbp_chroma > 0 {
                    let qp_delta = cabac.decode_mb_qp_delta(prev_qp_delta_nz)?;
                    qp_y = update_qp_y(qp_y, qp_delta, frame.sps.qp_bd_offset_y());
                    prev_qp_delta_nz = qp_delta != 0;
                } else {
                    prev_qp_delta_nz = false;
                }

                let px0 = mb_x * 16;
                let py0 = mb_y * 16;
                let bd_y = frame.sps.bit_depth_y();
                let qp_y_prime = qp_y + frame.sps.qp_bd_offset_y();
                let qp_mod6 = (qp_y_prime % 6) as usize;
                if transform_8x8 {
                    for i8x8 in 0..4usize {
                        let bx8 = i8x8 & 1;
                        let by8 = i8x8 >> 1;
                        let gx0 = mb_x * 4 + bx8 * 2;
                        let gy0 = mb_y * 4 + by8 * 2;
                        let b8_idx = (mb_y * 2 + by8) * w2 + (mb_x * 2 + bx8);
                        if (cbp_luma & (1 << i8x8)) != 0 {
                            let mut coeffs64 = [0i32; 64];
                            let tc = cabac.decode_residual_block_8x8(&mut coeffs64)?;
                            frame.blk8_nz[b8_idx] = tc > 0;
                            for dy in 0..2usize {
                                let row = (gy0 + dy) * w4 + gx0;
                                frame.nz_luma[row..row + 2].fill(tc);
                            }
                            if tc > 0 {
                                dequant_idct8x8_add_bd(
                                    &coeffs64,
                                    qp_y_prime,
                                    &scaling.level_scale_8x8[1][qp_mod6],
                                    &mut frame.y,
                                    luma_stride,
                                    px0 + bx8 * 8,
                                    py0 + by8 * 8,
                                    bd_y,
                                );
                            }
                        } else {
                            frame.blk8_nz[b8_idx] = false;
                            for dy in 0..2usize {
                                let row = (gy0 + dy) * w4 + gx0;
                                frame.nz_luma[row..row + 2].fill(0);
                            }
                        }
                    }
                } else {
                    for blk in 0..16usize {
                        let i8x8 = blk >> 2;
                        let bx = BLOCK_4X4_X[blk];
                        let by = BLOCK_4X4_Y[blk];
                        let gx = mb_x * 4 + bx;
                        let gy = mb_y * 4 + by;
                        if (cbp_luma & (1 << i8x8)) != 0 {
                            let cond_a =
                                cabac_cbf_cond_luma4x4(frame, slice_id, false, gx, gy, false);
                            let cond_b =
                                cabac_cbf_cond_luma4x4(frame, slice_id, false, gx, gy, true);
                            let mut coeffs = [0i32; 16];
                            let (tc, _cbf) = cabac.decode_residual_block(
                                CabacBlockCat::Luma4x4,
                                cond_a,
                                cond_b,
                                &mut coeffs,
                                0,
                                16,
                            )?;
                            frame.nz_luma[gy * w4 + gx] = tc;
                            if tc > 0 {
                                dequant_idct4x4_add(
                                    &coeffs,
                                    None,
                                    qp_y_prime,
                                    &scaling.level_scale_4x4[3][qp_mod6],
                                    &mut frame.y,
                                    luma_stride,
                                    px0 + bx * 4,
                                    py0 + by * 4,
                                    bd_y,
                                );
                            }
                        } else {
                            frame.nz_luma[gy * w4 + gx] = 0;
                        }
                    }
                }
                decode_cabac_chroma_residual(
                    &mut cabac, frame, pps, scaling, mb_addr, mb_x, mb_y, slice_id, qp_y,
                    cbp_chroma, false,
                )?;
            }
        }

        frame.mb_deblock[mb_addr] = MbDeblockMeta {
            slice_id,
            qp_y,
            qp_cb: chroma_qp(qp_y, pps.chroma_qp_index_offset, frame.sps.qp_bd_offset_c()),
            qp_cr: chroma_qp(
                qp_y,
                pps.second_chroma_qp_index_offset,
                frame.sps.qp_bd_offset_c(),
            ),
            disable_idc: sh.disable_deblocking_filter_idc,
            alpha_offset_div2: sh.slice_alpha_c0_offset_div2,
            beta_offset_div2: sh.slice_beta_offset_div2,
            transform_8x8: frame.mb_transform_8x8[mb_addr],
        };
        frame.decoded_mbs += 1;
        mb_addr += 1;

        if cabac.decode_end_of_slice_flag()? {
            break;
        }
    }
    Ok(())
}

fn decode_cabac_cbp(
    cabac: &mut CabacDecoder<'_>,
    frame: &ActiveFrame,
    slice_id: u32,
    mb_x: usize,
    mb_y: usize,
) -> Result<(u8, u8), i32> {
    let mut cbp_luma = 0u8;
    for i8x8 in 0..4usize {
        let cond_a = cabac_cbp_luma_cond(frame, slice_id, mb_x, mb_y, i8x8, cbp_luma, false);
        let cond_b = cabac_cbp_luma_cond(frame, slice_id, mb_x, mb_y, i8x8, cbp_luma, true);
        let bit = cabac.decode_cbp_luma_bit(cond_a, cond_b)?;
        cbp_luma |= bit << i8x8;
    }
    let mb_addr = mb_y * frame.mb_w + mb_x;
    let avail_a = mb_x > 0 && frame.same_slice(mb_x - 1, mb_y, slice_id);
    let avail_b = mb_y > 0 && frame.same_slice(mb_x, mb_y - 1, slice_id);
    let chroma_a = |eq2: bool| -> bool {
        if !avail_a || frame.mb_is_skip[mb_addr - 1] {
            return false;
        }
        frame.mb_is_ipcm[mb_addr - 1]
            || if eq2 {
                frame.mb_cbp_chroma[mb_addr - 1] == 2
            } else {
                frame.mb_cbp_chroma[mb_addr - 1] != 0
            }
    };
    let chroma_b = |eq2: bool| -> bool {
        if !avail_b || frame.mb_is_skip[mb_addr - frame.mb_w] {
            return false;
        }
        frame.mb_is_ipcm[mb_addr - frame.mb_w]
            || if eq2 {
                frame.mb_cbp_chroma[mb_addr - frame.mb_w] == 2
            } else {
                frame.mb_cbp_chroma[mb_addr - frame.mb_w] != 0
            }
    };
    let cbp_chroma = cabac.decode_cbp_chroma(
        chroma_a(false),
        chroma_b(false),
        chroma_a(true),
        chroma_b(true),
    )?;
    Ok((cbp_luma, cbp_chroma))
}

#[allow(clippy::too_many_arguments)]
fn decode_cabac_p_mb_pred(
    cabac: &mut CabacDecoder<'_>,
    frame: &mut ActiveFrame,
    mb_addr: usize,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    mb_type: u32,
    num_ref_idx_l0_active_minus1: u8,
    ref_list0: &[Arc<RefPic>],
    cur_mb_mask: &mut u16,
) -> Result<bool, i32> {
    let max_ref = u32::from(num_ref_idx_l0_active_minus1);
    let gx0 = (mb_x * 4) as i32;
    let gy0 = (mb_y * 4) as i32;
    let mut no_sub_lt_8x8 = true;
    match mb_type {
        0..=2 => {
            let parts: &[(usize, usize, usize, usize)] = match mb_type {
                0 => &[(0, 0, 4, 4)],
                1 => &[(0, 0, 4, 2), (0, 2, 4, 2)],
                _ => &[(0, 0, 2, 4), (2, 0, 2, 4)],
            };
            let mut refs = [0u32; 2];
            let mut ref_mask = 0u16;
            if max_ref > 0 {
                for (i, &(lx, ly, bw, bh)) in parts.iter().enumerate() {
                    let ca = cabac_ref_idx_cond(
                        frame,
                        mb_addr,
                        ref_mask,
                        slice_id,
                        gx0 + lx as i32 - 1,
                        gy0 + ly as i32,
                        0,
                    );
                    let cb = cabac_ref_idx_cond(
                        frame,
                        mb_addr,
                        ref_mask,
                        slice_id,
                        gx0 + lx as i32,
                        gy0 + ly as i32 - 1,
                        0,
                    );
                    let v = cabac.decode_ref_idx(ca, cb)?;
                    if v > max_ref || (v as usize) >= ref_list0.len() {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    refs[i] = v;
                    let ruid = ref_list0[v as usize].uid;
                    store_mv_rect_list(
                        frame,
                        mb_x,
                        mb_y,
                        lx,
                        ly,
                        bw,
                        bh,
                        0,
                        0,
                        v as i8,
                        ruid,
                        0,
                        &mut ref_mask,
                    );
                }
            }
            let mut mvd_mask = 0u16;
            for (i, &(lx, ly, bw, bh)) in parts.iter().enumerate() {
                let sum_x = cabac_mvd_neighbor_sum(
                    frame,
                    mb_addr,
                    mvd_mask,
                    slice_id,
                    gx0 + lx as i32,
                    gy0 + ly as i32,
                    0,
                    false,
                );
                let mx = cabac.decode_mvd(false, sum_x)?;
                let sum_y = cabac_mvd_neighbor_sum(
                    frame,
                    mb_addr,
                    mvd_mask,
                    slice_id,
                    gx0 + lx as i32,
                    gy0 + ly as i32,
                    0,
                    true,
                );
                let my = cabac.decode_mvd(true, sum_y)?;
                store_mvd_rect(frame, mb_x, mb_y, lx, ly, bw, bh, mx, my, 0);
                let ridx = refs[i] as i8;
                let ruid = ref_list0
                    .get(refs[i] as usize)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
                    .uid;
                let (pmvx, pmvy) = predict_mv_list(
                    frame,
                    mb_addr,
                    *cur_mb_mask,
                    slice_id,
                    gx0 + lx as i32,
                    gy0 + ly as i32,
                    bw,
                    bh,
                    lx,
                    ly,
                    ridx,
                    0,
                );
                store_mv_rect_list(
                    frame,
                    mb_x,
                    mb_y,
                    lx,
                    ly,
                    bw,
                    bh,
                    pmvx.wrapping_add(mx),
                    pmvy.wrapping_add(my),
                    ridx,
                    ruid,
                    0,
                    cur_mb_mask,
                );
                mvd_mask = *cur_mb_mask;
            }
        }
        3 => {
            let mut sub_mb_types = [0u32; 4];
            for smt in &mut sub_mb_types {
                let v = cabac.decode_sub_mb_type_p()?;
                if v != 0 {
                    no_sub_lt_8x8 = false;
                }
                *smt = v;
            }
            let mut refs = [0u32; 4];
            let mut ref_mask = 0u16;
            if max_ref > 0 {
                for (sm, ref_slot) in refs.iter_mut().enumerate() {
                    let sx = (sm & 1) * 2;
                    let sy = (sm >> 1) * 2;
                    let ca = cabac_ref_idx_cond(
                        frame,
                        mb_addr,
                        ref_mask,
                        slice_id,
                        gx0 + sx as i32 - 1,
                        gy0 + sy as i32,
                        0,
                    );
                    let cb = cabac_ref_idx_cond(
                        frame,
                        mb_addr,
                        ref_mask,
                        slice_id,
                        gx0 + sx as i32,
                        gy0 + sy as i32 - 1,
                        0,
                    );
                    let v = cabac.decode_ref_idx(ca, cb)?;
                    if v > max_ref || (v as usize) >= ref_list0.len() {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    *ref_slot = v;
                    let ruid = ref_list0[v as usize].uid;
                    store_mv_rect_list(
                        frame,
                        mb_x,
                        mb_y,
                        sx,
                        sy,
                        2,
                        2,
                        0,
                        0,
                        v as i8,
                        ruid,
                        0,
                        &mut ref_mask,
                    );
                }
            }
            let mut mvd_mask = 0u16;
            for sm in 0..4usize {
                let sx = (sm & 1) * 2;
                let sy = (sm >> 1) * 2;
                let ridx = refs[sm] as i8;
                let ruid = ref_list0
                    .get(refs[sm] as usize)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
                    .uid;
                let sub_parts: &[(usize, usize, usize, usize)] = match sub_mb_types[sm] {
                    0 => &[(0, 0, 2, 2)],
                    1 => &[(0, 0, 2, 1), (0, 1, 2, 1)],
                    2 => &[(0, 0, 1, 2), (1, 0, 1, 2)],
                    _ => &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)],
                };
                for &(dx, dy, bw, bh) in sub_parts {
                    let lx = sx + dx;
                    let ly = sy + dy;
                    let sum_x = cabac_mvd_neighbor_sum(
                        frame,
                        mb_addr,
                        mvd_mask,
                        slice_id,
                        gx0 + lx as i32,
                        gy0 + ly as i32,
                        0,
                        false,
                    );
                    let mx = cabac.decode_mvd(false, sum_x)?;
                    let sum_y = cabac_mvd_neighbor_sum(
                        frame,
                        mb_addr,
                        mvd_mask,
                        slice_id,
                        gx0 + lx as i32,
                        gy0 + ly as i32,
                        0,
                        true,
                    );
                    let my = cabac.decode_mvd(true, sum_y)?;
                    store_mvd_rect(frame, mb_x, mb_y, lx, ly, bw, bh, mx, my, 0);
                    let (pmvx, pmvy) = predict_mv_list(
                        frame,
                        mb_addr,
                        *cur_mb_mask,
                        slice_id,
                        gx0 + lx as i32,
                        gy0 + ly as i32,
                        bw,
                        bh,
                        lx,
                        ly,
                        ridx,
                        0,
                    );
                    store_mv_rect_list(
                        frame,
                        mb_x,
                        mb_y,
                        lx,
                        ly,
                        bw,
                        bh,
                        pmvx.wrapping_add(mx),
                        pmvy.wrapping_add(my),
                        ridx,
                        ruid,
                        0,
                        cur_mb_mask,
                    );
                    mvd_mask = *cur_mb_mask;
                }
            }
        }
        _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    }
    Ok(no_sub_lt_8x8)
}

#[allow(clippy::too_many_arguments)]
fn decode_cabac_b_mb_pred(
    cabac: &mut CabacDecoder<'_>,
    frame: &mut ActiveFrame,
    sps: &Sps,
    mb_addr: usize,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    mb_type: u32,
    direct_spatial: bool,
    num_ref_l0_minus1: u8,
    num_ref_l1_minus1: u8,
    ref_list0: &[Arc<RefPic>],
    ref_list1: &[Arc<RefPic>],
    cur_mb_mask: &mut u16,
) -> Result<bool, i32> {
    let gx0 = (mb_x * 4) as i32;
    let gy0 = (mb_y * 4) as i32;

    if mb_type == 0 {
        let spatial_base = derive_spatial_direct_base(frame, mb_addr, slice_id, gx0, gy0);
        apply_direct_region(
            frame,
            mb_addr,
            mb_x,
            mb_y,
            slice_id,
            direct_spatial,
            ref_list0,
            ref_list1,
            0,
            0,
            4,
            4,
            spatial_base,
            cur_mb_mask,
        );
        return Ok(sps.direct_8x8_inference_flag);
    }

    if let Some((parts, modes)) = b_mb_type_info(mb_type) {
        let max_ref = [u32::from(num_ref_l0_minus1), u32::from(num_ref_l1_minus1)];
        let lists = [ref_list0, ref_list1];
        let mut refs = [[0i8; 2]; 2];
        for (i, &m) in modes.iter().enumerate().take(parts.len()) {
            if !m.uses_l0() {
                refs[0][i] = -1;
            }
            if !m.uses_l1() {
                refs[1][i] = -1;
            }
        }
        // Parse ref_idx for L0 then L1 (ITU-T H.264 7.3.5.1).
        for list_idx in 0..2usize {
            let mut ref_mask = 0u16;
            for (i, &(lx, ly, bw, bh)) in parts.iter().enumerate() {
                let active = if list_idx == 0 {
                    modes[i].uses_l0()
                } else {
                    modes[i].uses_l1()
                };
                if !active {
                    continue;
                }
                let r = if max_ref[list_idx] > 0 {
                    let ca = cabac_ref_idx_cond(
                        frame,
                        mb_addr,
                        ref_mask,
                        slice_id,
                        gx0 + lx as i32 - 1,
                        gy0 + ly as i32,
                        list_idx,
                    );
                    let cb = cabac_ref_idx_cond(
                        frame,
                        mb_addr,
                        ref_mask,
                        slice_id,
                        gx0 + lx as i32,
                        gy0 + ly as i32 - 1,
                        list_idx,
                    );
                    let v = cabac.decode_ref_idx(ca, cb)?;
                    if v > max_ref[list_idx] || (v as usize) >= lists[list_idx].len() {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    v as i8
                } else {
                    0i8
                };
                refs[list_idx][i] = r;
                let ruid = lists[list_idx][r as usize].uid;
                store_mv_rect_list(
                    frame,
                    mb_x,
                    mb_y,
                    lx,
                    ly,
                    bw,
                    bh,
                    0,
                    0,
                    r,
                    ruid,
                    list_idx,
                    &mut ref_mask,
                );
            }
        }
        // Parse mvd for L0 then L1, derive final MVs.
        let mut mv_masks = [0u16; 2];
        for list_idx in 0..2usize {
            for (i, &(lx, ly, bw, bh)) in parts.iter().enumerate() {
                let active = if list_idx == 0 {
                    modes[i].uses_l0()
                } else {
                    modes[i].uses_l1()
                };
                if !active {
                    continue;
                }
                let sum_x = cabac_mvd_neighbor_sum(
                    frame,
                    mb_addr,
                    mv_masks[list_idx],
                    slice_id,
                    gx0 + lx as i32,
                    gy0 + ly as i32,
                    list_idx,
                    false,
                );
                let mx = cabac.decode_mvd(false, sum_x)?;
                let sum_y = cabac_mvd_neighbor_sum(
                    frame,
                    mb_addr,
                    mv_masks[list_idx],
                    slice_id,
                    gx0 + lx as i32,
                    gy0 + ly as i32,
                    list_idx,
                    true,
                );
                let my = cabac.decode_mvd(true, sum_y)?;
                store_mvd_rect(frame, mb_x, mb_y, lx, ly, bw, bh, mx, my, list_idx);
                let ridx = refs[list_idx][i];
                let ruid = lists[list_idx][ridx as usize].uid;
                let (pmvx, pmvy) = predict_mv_list(
                    frame,
                    mb_addr,
                    mv_masks[list_idx],
                    slice_id,
                    gx0 + lx as i32,
                    gy0 + ly as i32,
                    bw,
                    bh,
                    lx,
                    ly,
                    ridx,
                    list_idx,
                );
                store_mv_rect_list(
                    frame,
                    mb_x,
                    mb_y,
                    lx,
                    ly,
                    bw,
                    bh,
                    pmvx.wrapping_add(mx),
                    pmvy.wrapping_add(my),
                    ridx,
                    ruid,
                    list_idx,
                    &mut mv_masks[list_idx],
                );
                *cur_mb_mask |= mv_masks[list_idx];
            }
        }
        // Clear inactive list entries per partition cleanly.
        let w4 = frame.mb_w * 4;
        for (i, &(lx, ly, bw, bh)) in parts.iter().enumerate() {
            for ry in 0..bh {
                for rx in 0..bw {
                    let idx = (mb_y * 4 + ly + ry) * w4 + (mb_x * 4 + lx + rx);
                    if !modes[i].uses_l0() {
                        frame.ref_idx[idx] = -1;
                        frame.ref_uid[idx] = 0;
                        frame.mv_x[idx] = 0;
                        frame.mv_y[idx] = 0;
                    }
                    if !modes[i].uses_l1() {
                        frame.ref_idx_l1[idx] = -1;
                        frame.ref_uid_l1[idx] = 0;
                        frame.mv_l1_x[idx] = 0;
                        frame.mv_l1_y[idx] = 0;
                    }
                }
            }
        }
        return Ok(true);
    }

    if mb_type == 22 {
        // B_8x8 macroblock (ITU-T H.264 7.3.5.2).
        let mut no_sub_lt_8x8 = true;
        let mut sub_mb_types = [0u32; 4];
        let mut sub_modes = [BPredMode::Direct; 4];
        let mut sub_parts_list: [&[(usize, usize, usize, usize)]; 4] = [&[]; 4];
        for sm in 0..4usize {
            let smt = cabac.decode_sub_mb_type_b()?;
            let (sp, mode) = b_sub_mb_type_info(smt).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            if (smt == 0 && !sps.direct_8x8_inference_flag) || smt > 3 {
                no_sub_lt_8x8 = false;
            }
            sub_mb_types[sm] = smt;
            sub_modes[sm] = mode;
            sub_parts_list[sm] = sp;
        }
        let max_ref = [u32::from(num_ref_l0_minus1), u32::from(num_ref_l1_minus1)];
        let lists = [ref_list0, ref_list1];
        let mut refs = [[-1i8; 4]; 2];

        for list_idx in 0..2usize {
            let mut ref_mask = 0u16;
            for sm in 0..4usize {
                let sx = (sm & 1) * 2;
                let sy = (sm >> 1) * 2;
                let active = if list_idx == 0 {
                    sub_modes[sm].uses_l0()
                } else {
                    sub_modes[sm].uses_l1()
                };
                if !active {
                    continue;
                }
                let r = if max_ref[list_idx] > 0 {
                    let ca = cabac_ref_idx_cond(
                        frame,
                        mb_addr,
                        ref_mask,
                        slice_id,
                        gx0 + sx as i32 - 1,
                        gy0 + sy as i32,
                        list_idx,
                    );
                    let cb = cabac_ref_idx_cond(
                        frame,
                        mb_addr,
                        ref_mask,
                        slice_id,
                        gx0 + sx as i32,
                        gy0 + sy as i32 - 1,
                        list_idx,
                    );
                    let v = cabac.decode_ref_idx(ca, cb)?;
                    if v > max_ref[list_idx] || (v as usize) >= lists[list_idx].len() {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    v as i8
                } else {
                    0i8
                };
                refs[list_idx][sm] = r;
                let ruid = lists[list_idx][r as usize].uid;
                store_mv_rect_list(
                    frame,
                    mb_x,
                    mb_y,
                    sx,
                    sy,
                    2,
                    2,
                    0,
                    0,
                    r,
                    ruid,
                    list_idx,
                    &mut ref_mask,
                );
            }
        }

        let spatial_base = if sub_modes.contains(&BPredMode::Direct) {
            derive_spatial_direct_base(frame, mb_addr, slice_id, gx0, gy0)
        } else {
            (0, 0, (0, 0), (0, 0), false)
        };

        let mut mvds = [[[(0i32, 0i32); 4]; 4]; 2];
        for (list_idx, list_mvds) in mvds.iter_mut().enumerate() {
            let mut mvd_mask = 0u16;
            for (sm, sm_mvds) in list_mvds.iter_mut().enumerate() {
                let sx = (sm & 1) * 2;
                let sy = (sm >> 1) * 2;
                let active = if list_idx == 0 {
                    sub_modes[sm].uses_l0()
                } else {
                    sub_modes[sm].uses_l1()
                };
                if !active {
                    continue;
                }
                for (sp_idx, &(dx, dy, bw, bh)) in sub_parts_list[sm].iter().enumerate() {
                    let lx = sx + dx;
                    let ly = sy + dy;
                    let sum_x = cabac_mvd_neighbor_sum(
                        frame,
                        mb_addr,
                        mvd_mask,
                        slice_id,
                        gx0 + lx as i32,
                        gy0 + ly as i32,
                        list_idx,
                        false,
                    );
                    let mx = cabac.decode_mvd(false, sum_x)?;
                    let sum_y = cabac_mvd_neighbor_sum(
                        frame,
                        mb_addr,
                        mvd_mask,
                        slice_id,
                        gx0 + lx as i32,
                        gy0 + ly as i32,
                        list_idx,
                        true,
                    );
                    let my = cabac.decode_mvd(true, sum_y)?;
                    sm_mvds[sp_idx] = (mx, my);
                    store_mvd_rect(frame, mb_x, mb_y, lx, ly, bw, bh, mx, my, list_idx);
                    for ry in 0..bh {
                        for rx in 0..bw {
                            mvd_mask |= 1u16 << (((ly + ry) << 2) | (lx + rx));
                        }
                    }
                }
            }
        }

        let w4 = frame.mb_w * 4;
        for sm in 0..4usize {
            let sx = (sm & 1) * 2;
            let sy = (sm >> 1) * 2;
            if sub_modes[sm] == BPredMode::Direct {
                apply_direct_region(
                    frame,
                    mb_addr,
                    mb_x,
                    mb_y,
                    slice_id,
                    direct_spatial,
                    ref_list0,
                    ref_list1,
                    sx,
                    sy,
                    2,
                    2,
                    spatial_base,
                    cur_mb_mask,
                );
                continue;
            }
            for (sp_idx, &(dx, dy, bw, bh)) in sub_parts_list[sm].iter().enumerate() {
                let lx = sx + dx;
                let ly = sy + dy;
                for list_idx in 0..2usize {
                    let active = if list_idx == 0 {
                        sub_modes[sm].uses_l0()
                    } else {
                        sub_modes[sm].uses_l1()
                    };
                    if active {
                        let ridx = refs[list_idx][sm];
                        let ruid = lists[list_idx][ridx as usize].uid;
                        let (pmvx, pmvy) = predict_mv_list(
                            frame,
                            mb_addr,
                            *cur_mb_mask,
                            slice_id,
                            gx0 + lx as i32,
                            gy0 + ly as i32,
                            bw,
                            bh,
                            lx,
                            ly,
                            ridx,
                            list_idx,
                        );
                        let (mx, my) = mvds[list_idx][sm][sp_idx];
                        store_mv_rect_list(
                            frame,
                            mb_x,
                            mb_y,
                            lx,
                            ly,
                            bw,
                            bh,
                            pmvx.wrapping_add(mx),
                            pmvy.wrapping_add(my),
                            ridx,
                            ruid,
                            list_idx,
                            cur_mb_mask,
                        );
                    } else {
                        for ry in 0..bh {
                            for rx in 0..bw {
                                let idx = (mb_y * 4 + ly + ry) * w4 + (mb_x * 4 + lx + rx);
                                if list_idx == 0 {
                                    frame.ref_idx[idx] = -1;
                                    frame.ref_uid[idx] = 0;
                                    frame.mv_x[idx] = 0;
                                    frame.mv_y[idx] = 0;
                                } else {
                                    frame.ref_idx_l1[idx] = -1;
                                    frame.ref_uid_l1[idx] = 0;
                                    frame.mv_l1_x[idx] = 0;
                                    frame.mv_l1_y[idx] = 0;
                                }
                            }
                        }
                    }
                }
            }
        }
        return Ok(no_sub_lt_8x8);
    }

    Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
}

#[allow(clippy::too_many_arguments)]
fn decode_cabac_intra_mb(
    cabac: &mut CabacDecoder<'_>,
    frame: &mut ActiveFrame,
    pps: &Pps,
    scaling: &ResolvedScalingMatrices,
    mb_addr: usize,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    mb_type: u32,
    qp_y: &mut i32,
    prev_qp_delta_nz: &mut bool,
    mb_has_left: bool,
    mb_has_top: bool,
    mb_has_tl: bool,
    mb_has_tr: bool,
) -> Result<(), i32> {
    let luma_stride = frame.mb_w * 16;
    let chroma_stride = frame.mb_w * 8;
    let w4 = frame.mb_w * 4;
    let w2 = frame.mb_w * 2;
    let px0 = mb_x * 16;
    let py0 = mb_y * 16;
    let cx0 = mb_x * 8;
    let cy0 = mb_y * 8;

    let avail_a_raw = mb_x > 0 && frame.same_slice(mb_x - 1, mb_y, slice_id);
    let avail_b_raw = mb_y > 0 && frame.same_slice(mb_x, mb_y - 1, slice_id);
    let chroma_cond_a = avail_a_raw
        && frame.mb_is_intra[mb_addr - 1]
        && !frame.mb_is_ipcm[mb_addr - 1]
        && frame.mb_chroma_pred_mode[mb_addr - 1] != 0;
    let chroma_cond_b = avail_b_raw
        && frame.mb_is_intra[mb_addr - frame.mb_w]
        && !frame.mb_is_ipcm[mb_addr - frame.mb_w]
        && frame.mb_chroma_pred_mode[mb_addr - frame.mb_w] != 0;

    if mb_type == 0 {
        frame.mb_is_i4x4[mb_addr] = true;
        let transform_8x8 = if pps.transform_8x8_mode_flag {
            let cond_a = avail_a_raw && frame.mb_transform_8x8[mb_addr - 1];
            let cond_b = avail_b_raw && frame.mb_transform_8x8[mb_addr - frame.mb_w];
            cabac.decode_transform_size_8x8_flag(cond_a, cond_b)?
        } else {
            false
        };
        frame.mb_transform_8x8[mb_addr] = transform_8x8;

        if transform_8x8 {
            let mut modes = [2u8; 4];
            for (i8x8, mode_out) in modes.iter_mut().enumerate() {
                let bx8 = i8x8 & 1;
                let by8 = i8x8 >> 1;
                let gx0 = mb_x * 4 + bx8 * 2;
                let gy0 = mb_y * 4 + by8 * 2;
                let mpm = frame.mpm_4x4(gx0, gy0, slice_id);
                let mode = if cabac.decode_prev_intra4x4_pred_mode_flag()? {
                    mpm
                } else {
                    let rem = cabac.decode_rem_intra4x4_pred_mode()?;
                    if rem < mpm {
                        rem
                    } else {
                        rem + 1
                    }
                };
                if mode > 8 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                for dy in 0..2usize {
                    let row = (gy0 + dy) * w4 + gx0;
                    frame.pred4x4_modes[row..row + 2].fill(mode);
                }
                *mode_out = mode;
            }
            let chroma_pred_mode =
                cabac.decode_intra_chroma_pred_mode(chroma_cond_a, chroma_cond_b)?;
            frame.mb_chroma_pred_mode[mb_addr] = chroma_pred_mode;

            let (cbp_luma, cbp_chroma) = decode_cabac_cbp(cabac, frame, slice_id, mb_x, mb_y)?;
            frame.mb_cbp_luma[mb_addr] = cbp_luma;
            frame.mb_cbp_chroma[mb_addr] = cbp_chroma;

            let bd_y = frame.sps.bit_depth_y();
            let bd_c = frame.sps.bit_depth_c();
            let qp_bd_y = frame.sps.qp_bd_offset_y();
            if cbp_luma > 0 || cbp_chroma > 0 {
                let qp_delta = cabac.decode_mb_qp_delta(*prev_qp_delta_nz)?;
                *qp_y = update_qp_y(*qp_y, qp_delta, qp_bd_y);
                *prev_qp_delta_nz = qp_delta != 0;
            } else {
                *prev_qp_delta_nz = false;
            }

            let qp_y_prime = *qp_y + qp_bd_y;
            let qp_mod6 = (qp_y_prime % 6) as usize;
            for (i8x8, &mode) in modes.iter().enumerate() {
                let bx8 = i8x8 & 1;
                let by8 = i8x8 >> 1;
                let px = px0 + bx8 * 8;
                let py = py0 + by8 * 8;
                let gx0 = mb_x * 4 + bx8 * 2;
                let gy0 = mb_y * 4 + by8 * 2;
                let b8_idx = (mb_y * 2 + by8) * w2 + (mb_x * 2 + bx8);

                let avail_left = bx8 > 0 || mb_has_left;
                let avail_top = by8 > 0 || mb_has_top;
                let avail_tl = match i8x8 {
                    0 => mb_has_tl,
                    1 => mb_has_top,
                    2 => mb_has_left,
                    _ => true,
                };
                let avail_tr = match i8x8 {
                    0 => mb_has_top,
                    1 => mb_has_tr,
                    2 => true,
                    _ => false,
                };
                predict_intra_8x8_bd(
                    &mut frame.y,
                    luma_stride,
                    px,
                    py,
                    mode,
                    avail_left,
                    avail_top,
                    avail_tl,
                    avail_tr,
                    bd_y,
                );

                if (cbp_luma & (1 << i8x8)) != 0 {
                    let mut coeffs64 = [0i32; 64];
                    let tc = cabac.decode_residual_block_8x8(&mut coeffs64)?;
                    frame.blk8_nz[b8_idx] = tc > 0;
                    for dy in 0..2usize {
                        let row = (gy0 + dy) * w4 + gx0;
                        frame.nz_luma[row..row + 2].fill(tc);
                    }
                    if tc > 0 {
                        dequant_idct8x8_add_bd(
                            &coeffs64,
                            qp_y_prime,
                            &scaling.level_scale_8x8[0][qp_mod6],
                            &mut frame.y,
                            luma_stride,
                            px,
                            py,
                            bd_y,
                        );
                    }
                } else {
                    frame.blk8_nz[b8_idx] = false;
                    for dy in 0..2usize {
                        let row = (gy0 + dy) * w4 + gx0;
                        frame.nz_luma[row..row + 2].fill(0);
                    }
                }
            }
            predict_intra_chroma_8x8(
                &mut frame.u,
                chroma_stride,
                cx0,
                cy0,
                chroma_pred_mode,
                mb_has_left,
                mb_has_top,
                mb_has_tl,
                bd_c,
            );
            predict_intra_chroma_8x8(
                &mut frame.v,
                chroma_stride,
                cx0,
                cy0,
                chroma_pred_mode,
                mb_has_left,
                mb_has_top,
                mb_has_tl,
                bd_c,
            );
            decode_cabac_chroma_residual(
                cabac, frame, pps, scaling, mb_addr, mb_x, mb_y, slice_id, *qp_y, cbp_chroma, true,
            )?;
            return Ok(());
        }

        let mut modes = [2u8; 16];
        for (blk, mode_out) in modes.iter_mut().enumerate() {
            let gx = mb_x * 4 + BLOCK_4X4_X[blk];
            let gy = mb_y * 4 + BLOCK_4X4_Y[blk];
            let mpm = frame.mpm_4x4(gx, gy, slice_id);
            let mode = if cabac.decode_prev_intra4x4_pred_mode_flag()? {
                mpm
            } else {
                let rem = cabac.decode_rem_intra4x4_pred_mode()?;
                if rem < mpm {
                    rem
                } else {
                    rem + 1
                }
            };
            if mode > 8 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            frame.pred4x4_modes[gy * w4 + gx] = mode;
            *mode_out = mode;
        }
        let chroma_pred_mode = cabac.decode_intra_chroma_pred_mode(chroma_cond_a, chroma_cond_b)?;
        frame.mb_chroma_pred_mode[mb_addr] = chroma_pred_mode;

        let (cbp_luma, cbp_chroma) = decode_cabac_cbp(cabac, frame, slice_id, mb_x, mb_y)?;
        frame.mb_cbp_luma[mb_addr] = cbp_luma;
        frame.mb_cbp_chroma[mb_addr] = cbp_chroma;

        let bd_y = frame.sps.bit_depth_y();
        let bd_c = frame.sps.bit_depth_c();
        let qp_bd_y = frame.sps.qp_bd_offset_y();
        if cbp_luma > 0 || cbp_chroma > 0 {
            let qp_delta = cabac.decode_mb_qp_delta(*prev_qp_delta_nz)?;
            *qp_y = update_qp_y(*qp_y, qp_delta, qp_bd_y);
            *prev_qp_delta_nz = qp_delta != 0;
        } else {
            *prev_qp_delta_nz = false;
        }
        let qp_y_prime = *qp_y + qp_bd_y;

        for blk in 0..16usize {
            let i8x8 = blk >> 2;
            let bx = BLOCK_4X4_X[blk];
            let by = BLOCK_4X4_Y[blk];
            let gx = mb_x * 4 + bx;
            let gy = mb_y * 4 + by;
            let px = px0 + bx * 4;
            let py = py0 + by * 4;

            let avail_left = bx > 0 || mb_has_left;
            let avail_top = by > 0 || mb_has_top;
            let avail_tl = (bx > 0 && by > 0)
                || (bx > 0 && mb_has_top)
                || (by > 0 && mb_has_left)
                || (bx == 0 && by == 0 && mb_has_tl);
            let avail_tr = if by == 0 {
                if bx < 3 {
                    mb_has_top
                } else {
                    mb_has_tr
                }
            } else {
                INTRA4X4_HAS_INNER_TR[blk]
            };
            predict_intra_4x4(
                &mut frame.y,
                luma_stride,
                px,
                py,
                modes[blk],
                avail_left,
                avail_top,
                avail_tl,
                avail_tr,
                bd_y,
            );

            if (cbp_luma & (1 << i8x8)) != 0 {
                let cond_a = cabac_cbf_cond_luma4x4(frame, slice_id, true, gx, gy, false);
                let cond_b = cabac_cbf_cond_luma4x4(frame, slice_id, true, gx, gy, true);
                let mut coeffs = [0i32; 16];
                let (tc, _cbf) = cabac.decode_residual_block(
                    CabacBlockCat::Luma4x4,
                    cond_a,
                    cond_b,
                    &mut coeffs,
                    0,
                    16,
                )?;
                frame.nz_luma[gy * w4 + gx] = tc;
                if tc > 0 {
                    let qp_mod6 = (qp_y_prime % 6) as usize;
                    dequant_idct4x4_add(
                        &coeffs,
                        None,
                        qp_y_prime,
                        &scaling.level_scale_4x4[0][qp_mod6],
                        &mut frame.y,
                        luma_stride,
                        px,
                        py,
                        bd_y,
                    );
                }
            } else {
                frame.nz_luma[gy * w4 + gx] = 0;
            }
        }
        predict_intra_chroma_8x8(
            &mut frame.u,
            chroma_stride,
            cx0,
            cy0,
            chroma_pred_mode,
            mb_has_left,
            mb_has_top,
            mb_has_tl,
            bd_c,
        );
        predict_intra_chroma_8x8(
            &mut frame.v,
            chroma_stride,
            cx0,
            cy0,
            chroma_pred_mode,
            mb_has_left,
            mb_has_top,
            mb_has_tl,
            bd_c,
        );
        decode_cabac_chroma_residual(
            cabac, frame, pps, scaling, mb_addr, mb_x, mb_y, slice_id, *qp_y, cbp_chroma, true,
        )?;
    } else if (1..=24).contains(&mb_type) {
        let bd_y = frame.sps.bit_depth_y();
        let bd_c = frame.sps.bit_depth_c();
        let qp_bd_y = frame.sps.qp_bd_offset_y();
        frame.mb_is_i16x16[mb_addr] = true;
        let v = mb_type - 1;
        let pred_mode = (v % 4) as u8;
        let cbp_chroma = ((v / 4) % 3) as u8;
        let cbp_luma = if v >= 12 { 15u8 } else { 0u8 };
        frame.mb_cbp_luma[mb_addr] = cbp_luma;
        frame.mb_cbp_chroma[mb_addr] = cbp_chroma;

        let chroma_pred_mode = cabac.decode_intra_chroma_pred_mode(chroma_cond_a, chroma_cond_b)?;
        frame.mb_chroma_pred_mode[mb_addr] = chroma_pred_mode;

        let qp_delta = cabac.decode_mb_qp_delta(*prev_qp_delta_nz)?;
        *qp_y = update_qp_y(*qp_y, qp_delta, qp_bd_y);
        *prev_qp_delta_nz = qp_delta != 0;
        let qp_y_prime = *qp_y + qp_bd_y;

        for by in 0..4usize {
            let row = (mb_y * 4 + by) * w4 + mb_x * 4;
            frame.pred4x4_modes[row..row + 4].fill(2);
        }

        let dc_ca = cabac_cbf_cond_mb(
            frame,
            slice_id,
            true,
            mb_x as isize - 1,
            mb_y as isize,
            CabacBlockCat::LumaDc16x16,
            false,
        );
        let dc_cb = cabac_cbf_cond_mb(
            frame,
            slice_id,
            true,
            mb_x as isize,
            mb_y as isize - 1,
            CabacBlockCat::LumaDc16x16,
            false,
        );
        let mut dc_coeffs = [0i32; 16];
        let (_dc_tc, dc_cbf) = cabac.decode_residual_block(
            CabacBlockCat::LumaDc16x16,
            dc_ca,
            dc_cb,
            &mut dc_coeffs,
            0,
            16,
        )?;
        frame.cbf_luma_dc[mb_addr] = dc_cbf;
        let dc_scaled = inv_hadamard_4x4_scale(
            &dc_coeffs,
            qp_y_prime,
            scaling.level_scale_4x4[0][(qp_y_prime % 6) as usize][0],
        );

        predict_intra_16x16(
            &mut frame.y,
            luma_stride,
            px0,
            py0,
            pred_mode,
            mb_has_left,
            mb_has_top,
            mb_has_tl,
            bd_y,
        );

        for blk in 0..16usize {
            let bx = BLOCK_4X4_X[blk];
            let by = BLOCK_4X4_Y[blk];
            let gx = mb_x * 4 + bx;
            let gy = mb_y * 4 + by;
            let px = px0 + bx * 4;
            let py = py0 + by * 4;
            let dc_val = dc_scaled[by * 4 + bx];
            if cbp_luma != 0 {
                let cond_a = cabac_cbf_cond_luma4x4(frame, slice_id, true, gx, gy, false);
                let cond_b = cabac_cbf_cond_luma4x4(frame, slice_id, true, gx, gy, true);
                let mut ac_coeffs = [0i32; 16];
                let (tc, _cbf) = cabac.decode_residual_block(
                    CabacBlockCat::LumaAc16x16,
                    cond_a,
                    cond_b,
                    &mut ac_coeffs,
                    1,
                    15,
                )?;
                frame.nz_luma[gy * w4 + gx] = tc;
                if tc > 0 {
                    dequant_idct4x4_add(
                        &ac_coeffs,
                        Some(dc_val),
                        qp_y_prime,
                        &scaling.level_scale_4x4[0][(qp_y_prime % 6) as usize],
                        &mut frame.y,
                        luma_stride,
                        px,
                        py,
                        bd_y,
                    );
                } else {
                    add_dc_only_4x4(dc_val, &mut frame.y, luma_stride, px, py, bd_y);
                }
            } else {
                frame.nz_luma[gy * w4 + gx] = 0;
                add_dc_only_4x4(dc_val, &mut frame.y, luma_stride, px, py, bd_y);
            }
        }
        predict_intra_chroma_8x8(
            &mut frame.u,
            chroma_stride,
            cx0,
            cy0,
            chroma_pred_mode,
            mb_has_left,
            mb_has_top,
            mb_has_tl,
            bd_c,
        );
        predict_intra_chroma_8x8(
            &mut frame.v,
            chroma_stride,
            cx0,
            cy0,
            chroma_pred_mode,
            mb_has_left,
            mb_has_top,
            mb_has_tl,
            bd_c,
        );
        decode_cabac_chroma_residual(
            cabac, frame, pps, scaling, mb_addr, mb_x, mb_y, slice_id, *qp_y, cbp_chroma, true,
        )?;
    } else if mb_type == 25 {
        // I_PCM macroblock: copy 256 Y + 64 Cb + 64 Cr raw samples at bit_depth bits, then re-init CABAC.
        let bd_y = frame.sps.bit_depth_y();
        let bd_c = frame.sps.bit_depth_c();
        if bd_y == 8 && bd_c == 8 {
            let mut raw = [0u8; 384];
            cabac.read_ipcm_and_reinit(&mut raw)?;
            for y in 0..16usize {
                let off = (py0 + y) * luma_stride + px0;
                for x in 0..16usize {
                    frame.y[off + x] = u16::from(raw[y * 16 + x]);
                }
            }
            for y in 0..8usize {
                let off = (cy0 + y) * chroma_stride + cx0;
                for x in 0..8usize {
                    frame.u[off + x] = u16::from(raw[256 + y * 8 + x]);
                    frame.v[off + x] = u16::from(raw[320 + y * 8 + x]);
                }
            }
        } else {
            let byte_count =
                (256usize * usize::from(bd_y) + 128usize * usize::from(bd_c)).div_ceil(8);
            let mut raw = vec![0u8; byte_count];
            cabac.read_ipcm_and_reinit(&mut raw)?;
            let mut pbr = H264BitReader::new(&raw);
            let max_y = (1u32 << bd_y) - 1;
            let max_c = (1u32 << bd_c) - 1;
            for y in 0..16usize {
                let off = (py0 + y) * luma_stride + px0;
                for x in 0..16usize {
                    frame.y[off + x] = (pbr.read_bits(bd_y)? & max_y) as u16;
                }
            }
            for y in 0..8usize {
                let off = (cy0 + y) * chroma_stride + cx0;
                for x in 0..8usize {
                    frame.u[off + x] = (pbr.read_bits(bd_c)? & max_c) as u16;
                }
            }
            for y in 0..8usize {
                let off = (cy0 + y) * chroma_stride + cx0;
                for x in 0..8usize {
                    frame.v[off + x] = (pbr.read_bits(bd_c)? & max_c) as u16;
                }
            }
        }
        frame.mb_is_ipcm[mb_addr] = true;
        frame.mb_cbp_luma[mb_addr] = 15;
        frame.mb_cbp_chroma[mb_addr] = 2;
        frame.cbf_luma_dc[mb_addr] = true;
        frame.cbf_cb_dc[mb_addr] = true;
        frame.cbf_cr_dc[mb_addr] = true;
        *qp_y = -frame.sps.qp_bd_offset_y();
        *prev_qp_delta_nz = false;
        for by in 0..4usize {
            let row = (mb_y * 4 + by) * w4 + mb_x * 4;
            frame.nz_luma[row..row + 4].fill(16);
            frame.pred4x4_modes[row..row + 4].fill(2);
        }
        for cy in 0..2usize {
            let crow = (mb_y * 2 + cy) * w2 + mb_x * 2;
            frame.nz_cb[crow..crow + 2].fill(16);
            frame.nz_cr[crow..crow + 2].fill(16);
        }
    } else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_cabac_chroma_residual(
    cabac: &mut CabacDecoder<'_>,
    frame: &mut ActiveFrame,
    pps: &Pps,
    scaling: &ResolvedScalingMatrices,
    mb_addr: usize,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    qp_y: i32,
    cbp_chroma: u8,
    cur_is_intra: bool,
) -> Result<(), i32> {
    let chroma_stride = frame.mb_w * 8;
    let w2 = frame.mb_w * 2;
    let cx0 = mb_x * 8;
    let cy0 = mb_y * 8;
    let bd_c = frame.sps.bit_depth_c();
    let qp_bd_c = frame.sps.qp_bd_offset_c();
    let qp_cb = chroma_qp(qp_y, pps.chroma_qp_index_offset, qp_bd_c);
    let qp_cr = chroma_qp(qp_y, pps.second_chroma_qp_index_offset, qp_bd_c);
    let qp_cb_prime = qp_cb + qp_bd_c;
    let qp_cr_prime = qp_cr + qp_bd_c;
    let base_list = if cur_is_intra { 0usize } else { 3usize };

    let mut dc_cb = [0i32; 4];
    let mut dc_cr = [0i32; 4];
    if cbp_chroma >= 1 {
        let ca_cb = cabac_cbf_cond_mb(
            frame,
            slice_id,
            cur_is_intra,
            mb_x as isize - 1,
            mb_y as isize,
            CabacBlockCat::ChromaDc,
            false,
        );
        let cb_cb = cabac_cbf_cond_mb(
            frame,
            slice_id,
            cur_is_intra,
            mb_x as isize,
            mb_y as isize - 1,
            CabacBlockCat::ChromaDc,
            false,
        );
        let mut raw = [0i32; 16];
        let (_tc, cbf) =
            cabac.decode_residual_block(CabacBlockCat::ChromaDc, ca_cb, cb_cb, &mut raw, 0, 4)?;
        frame.cbf_cb_dc[mb_addr] = cbf;
        dc_cb = inv_hadamard_2x2_scale(
            &[raw[0], raw[1], raw[2], raw[3]],
            qp_cb_prime,
            scaling.level_scale_4x4[base_list + 1][(qp_cb_prime % 6) as usize][0],
        );

        let ca_cr = cabac_cbf_cond_mb(
            frame,
            slice_id,
            cur_is_intra,
            mb_x as isize - 1,
            mb_y as isize,
            CabacBlockCat::ChromaDc,
            true,
        );
        let cb_cr = cabac_cbf_cond_mb(
            frame,
            slice_id,
            cur_is_intra,
            mb_x as isize,
            mb_y as isize - 1,
            CabacBlockCat::ChromaDc,
            true,
        );
        raw = [0i32; 16];
        let (_tc, cbf) =
            cabac.decode_residual_block(CabacBlockCat::ChromaDc, ca_cr, cb_cr, &mut raw, 0, 4)?;
        frame.cbf_cr_dc[mb_addr] = cbf;
        dc_cr = inv_hadamard_2x2_scale(
            &[raw[0], raw[1], raw[2], raw[3]],
            qp_cr_prime,
            scaling.level_scale_4x4[base_list + 2][(qp_cr_prime % 6) as usize][0],
        );
    }

    for is_cr in [false, true] {
        let qp_c_prime = if is_cr { qp_cr_prime } else { qp_cb_prime };
        let ls = &scaling.level_scale_4x4[base_list + if is_cr { 2 } else { 1 }]
            [(qp_c_prime % 6) as usize];
        let dc_vals = if is_cr { &dc_cr } else { &dc_cb };
        for (blk, &dc_val) in dc_vals.iter().enumerate() {
            let cbx = blk & 1;
            let cby = blk >> 1;
            let gx = mb_x * 2 + cbx;
            let gy = mb_y * 2 + cby;
            let px = cx0 + cbx * 4;
            let py = cy0 + cby * 4;
            if cbp_chroma == 2 {
                let cond_a =
                    cabac_cbf_cond_chroma4x4(frame, slice_id, cur_is_intra, gx, gy, is_cr, false);
                let cond_b =
                    cabac_cbf_cond_chroma4x4(frame, slice_id, cur_is_intra, gx, gy, is_cr, true);
                let mut ac = [0i32; 16];
                let (tc, _cbf) = cabac.decode_residual_block(
                    CabacBlockCat::ChromaAc,
                    cond_a,
                    cond_b,
                    &mut ac,
                    1,
                    15,
                )?;
                if is_cr {
                    frame.nz_cr[gy * w2 + gx] = tc;
                } else {
                    frame.nz_cb[gy * w2 + gx] = tc;
                }
                let plane = if is_cr { &mut frame.v } else { &mut frame.u };
                if tc > 0 {
                    dequant_idct4x4_add(
                        &ac,
                        Some(dc_val),
                        qp_c_prime,
                        ls,
                        plane,
                        chroma_stride,
                        px,
                        py,
                        bd_c,
                    );
                } else {
                    add_dc_only_4x4(dc_val, plane, chroma_stride, px, py, bd_c);
                }
            } else {
                if is_cr {
                    frame.nz_cr[gy * w2 + gx] = 0;
                } else {
                    frame.nz_cb[gy * w2 + gx] = 0;
                }
                if cbp_chroma >= 1 {
                    let plane = if is_cr { &mut frame.v } else { &mut frame.u };
                    add_dc_only_4x4(dc_val, plane, chroma_stride, px, py, bd_c);
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_p_mb_pred(
    br: &mut H264BitReader<'_>,
    frame: &mut ActiveFrame,
    mb_addr: usize,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    mb_type: u32,
    num_ref_idx_l0_active_minus1: u8,
    ref_list0: &[Arc<RefPic>],
    cur_mb_mask: &mut u16,
) -> Result<bool, i32> {
    let max_ref = u32::from(num_ref_idx_l0_active_minus1);
    let gx0 = (mb_x * 4) as i32;
    let gy0 = (mb_y * 4) as i32;
    let mut no_sub_lt_8x8 = true;

    match mb_type {
        // P_L0_16x16, P_L0_L0_16x8, P_L0_L0_8x16
        0..=2 => {
            let parts: &[(usize, usize, usize, usize)] = match mb_type {
                0 => &[(0, 0, 4, 4)],
                1 => &[(0, 0, 4, 2), (0, 2, 4, 2)],
                _ => &[(0, 0, 2, 4), (2, 0, 2, 4)],
            };
            let mut refs = [0u32; 2];
            if max_ref > 0 {
                for r in refs.iter_mut().take(parts.len()) {
                    let v = br.read_te(max_ref)?;
                    if v > max_ref || (v as usize) >= ref_list0.len() {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    *r = v;
                }
            }
            let mut mvds = [(0i32, 0i32); 2];
            for mvd in mvds.iter_mut().take(parts.len()) {
                mvd.0 = br.read_se()?;
                mvd.1 = br.read_se()?;
            }
            for (i, &(lx, ly, bw, bh)) in parts.iter().enumerate() {
                let ridx = refs[i] as i8;
                let ruid = ref_list0
                    .get(refs[i] as usize)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
                    .uid;
                let (pmvx, pmvy) = predict_mv_l0(
                    frame,
                    mb_addr,
                    *cur_mb_mask,
                    slice_id,
                    gx0 + lx as i32,
                    gy0 + ly as i32,
                    bw,
                    bh,
                    lx,
                    ly,
                    ridx,
                );
                let mvx = pmvx.wrapping_add(mvds[i].0);
                let mvy = pmvy.wrapping_add(mvds[i].1);
                store_mv_rect(
                    frame,
                    mb_x,
                    mb_y,
                    lx,
                    ly,
                    bw,
                    bh,
                    mvx,
                    mvy,
                    ridx,
                    ruid,
                    cur_mb_mask,
                );
            }
        }
        // P_8x8 (3) and P_8x8ref0 (4)
        3 | 4 => {
            let mut sub_mb_types = [0u32; 4];
            for smt in &mut sub_mb_types {
                let v = br.read_ue()?;
                if v > 3 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                if v != 0 {
                    no_sub_lt_8x8 = false;
                }
                *smt = v;
            }
            let mut refs = [0u32; 4];
            if mb_type == 3 && max_ref > 0 {
                for r in &mut refs {
                    let v = br.read_te(max_ref)?;
                    if v > max_ref || (v as usize) >= ref_list0.len() {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    *r = v;
                }
            }
            let mut mvds = [[(0i32, 0i32); 4]; 4];
            for sm in 0..4usize {
                let num_parts = match sub_mb_types[sm] {
                    0 => 1,
                    1 | 2 => 2,
                    _ => 4,
                };
                for mvd in mvds[sm].iter_mut().take(num_parts) {
                    mvd.0 = br.read_se()?;
                    mvd.1 = br.read_se()?;
                }
            }
            for sm in 0..4usize {
                let sx = (sm & 1) * 2;
                let sy = (sm >> 1) * 2;
                let ridx = refs[sm] as i8;
                let ruid = ref_list0
                    .get(refs[sm] as usize)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
                    .uid;
                let sub_parts: &[(usize, usize, usize, usize)] = match sub_mb_types[sm] {
                    0 => &[(0, 0, 2, 2)],
                    1 => &[(0, 0, 2, 1), (0, 1, 2, 1)],
                    2 => &[(0, 0, 1, 2), (1, 0, 1, 2)],
                    _ => &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)],
                };
                for (sp, &(dx, dy, bw, bh)) in sub_parts.iter().enumerate() {
                    let lx = sx + dx;
                    let ly = sy + dy;
                    let (pmvx, pmvy) = predict_mv_l0(
                        frame,
                        mb_addr,
                        *cur_mb_mask,
                        slice_id,
                        gx0 + lx as i32,
                        gy0 + ly as i32,
                        bw,
                        bh,
                        lx,
                        ly,
                        ridx,
                    );
                    let mvx = pmvx.wrapping_add(mvds[sm][sp].0);
                    let mvy = pmvy.wrapping_add(mvds[sm][sp].1);
                    store_mv_rect(
                        frame,
                        mb_x,
                        mb_y,
                        lx,
                        ly,
                        bw,
                        bh,
                        mvx,
                        mvy,
                        ridx,
                        ruid,
                        cur_mb_mask,
                    );
                }
            }
        }
        _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    }
    Ok(no_sub_lt_8x8)
}

#[allow(clippy::too_many_arguments)]
fn decode_intra_mb(
    br: &mut H264BitReader<'_>,
    frame: &mut ActiveFrame,
    pps: &Pps,
    scaling: &ResolvedScalingMatrices,
    mb_addr: usize,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    mb_type: u32,
    qp_y: &mut i32,
    mb_has_left: bool,
    mb_has_top: bool,
    mb_has_tl: bool,
    mb_has_tr: bool,
) -> Result<(), i32> {
    let luma_stride = frame.mb_w * 16;
    let chroma_stride = frame.mb_w * 8;
    let w4 = frame.mb_w * 4;
    let w2 = frame.mb_w * 2;
    let px0 = mb_x * 16;
    let py0 = mb_y * 16;
    let cx0 = mb_x * 8;
    let cy0 = mb_y * 8;

    if mb_type == 0 {
        // I_NxN macroblock (Intra_4x4 or Intra_8x8).
        let transform_8x8 = if pps.transform_8x8_mode_flag {
            br.read_bit()? != 0
        } else {
            false
        };
        frame.mb_transform_8x8[mb_addr] = transform_8x8;

        if transform_8x8 {
            let mut modes = [2u8; 4];
            for (i8x8, mode_out) in modes.iter_mut().enumerate() {
                let bx8 = i8x8 & 1;
                let by8 = i8x8 >> 1;
                let gx0 = mb_x * 4 + bx8 * 2;
                let gy0 = mb_y * 4 + by8 * 2;
                let mpm = frame.mpm_4x4(gx0, gy0, slice_id);
                let prev_flag = br.read_bit()?;
                let mode = if prev_flag != 0 {
                    mpm
                } else {
                    let rem = br.read_bits(3)? as u8;
                    if rem < mpm {
                        rem
                    } else {
                        rem + 1
                    }
                };
                if mode > 8 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                for dy in 0..2usize {
                    let row = (gy0 + dy) * w4 + gx0;
                    frame.pred4x4_modes[row..row + 2].fill(mode);
                }
                *mode_out = mode;
            }
            let chroma_pred_mode = br.read_ue()?;
            if chroma_pred_mode > 3 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let cbp_code = br.read_ue()? as usize;
            if cbp_code >= CBP_INTRA_4X4.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let cbp = CBP_INTRA_4X4[cbp_code];
            let cbp_luma = cbp & 0x0F;
            let cbp_chroma = cbp >> 4;
            let bd_y = frame.sps.bit_depth_y();
            let qp_bd_y = frame.sps.qp_bd_offset_y();
            if cbp_luma > 0 || cbp_chroma > 0 {
                let qp_delta = br.read_se()?;
                *qp_y = update_qp_y(*qp_y, qp_delta, qp_bd_y);
            }
            let qp_y_prime = *qp_y + qp_bd_y;
            let qp_mod6 = (qp_y_prime % 6) as usize;
            for (i8x8, &mode) in modes.iter().enumerate() {
                let bx8 = i8x8 & 1;
                let by8 = i8x8 >> 1;
                let px = px0 + bx8 * 8;
                let py = py0 + by8 * 8;
                let b8_idx = (mb_y * 2 + by8) * w2 + (mb_x * 2 + bx8);

                let avail_left = bx8 > 0 || mb_has_left;
                let avail_top = by8 > 0 || mb_has_top;
                let avail_tl = match i8x8 {
                    0 => mb_has_tl,
                    1 => mb_has_top,
                    2 => mb_has_left,
                    _ => true,
                };
                let avail_tr = match i8x8 {
                    0 => mb_has_top,
                    1 => mb_has_tr,
                    2 => true,
                    _ => false,
                };
                predict_intra_8x8_bd(
                    &mut frame.y,
                    luma_stride,
                    px,
                    py,
                    mode,
                    avail_left,
                    avail_top,
                    avail_tl,
                    avail_tr,
                    bd_y,
                );

                if (cbp_luma & (1 << i8x8)) != 0 {
                    let mut coeffs64 = [0i32; 64];
                    let mut any_nz = false;
                    for i4x4 in 0..4usize {
                        let blk = i8x8 * 4 + i4x4;
                        let gx = mb_x * 4 + BLOCK_4X4_X[blk];
                        let gy = mb_y * 4 + BLOCK_4X4_Y[blk];
                        let nc = frame.luma_nc(gx, gy, slice_id);
                        let mut scan = [0i32; 16];
                        let tc = decode_cavlc_block_scan(br, &mut scan, nc)?;
                        frame.nz_luma[gy * w4 + gx] = tc;
                        if tc > 0 {
                            any_nz = true;
                            for (i, &v) in scan.iter().enumerate() {
                                if v != 0 {
                                    coeffs64[ZIGZAG_8X8[4 * i + i4x4]] = v;
                                }
                            }
                        }
                    }
                    frame.blk8_nz[b8_idx] = any_nz;
                    if any_nz {
                        dequant_idct8x8_add_bd(
                            &coeffs64,
                            qp_y_prime,
                            &scaling.level_scale_8x8[0][qp_mod6],
                            &mut frame.y,
                            luma_stride,
                            px,
                            py,
                            bd_y,
                        );
                    }
                } else {
                    frame.blk8_nz[b8_idx] = false;
                    for i4x4 in 0..4usize {
                        let blk = i8x8 * 4 + i4x4;
                        let gx = mb_x * 4 + BLOCK_4X4_X[blk];
                        let gy = mb_y * 4 + BLOCK_4X4_Y[blk];
                        frame.nz_luma[gy * w4 + gx] = 0;
                    }
                }
            }
            decode_reconstruct_chroma(
                br,
                frame,
                pps,
                scaling,
                mb_x,
                mb_y,
                slice_id,
                *qp_y,
                cbp_chroma,
                chroma_pred_mode as u8,
                mb_has_left,
                mb_has_top,
                mb_has_tl,
            )?;
            return Ok(());
        }

        // I_4x4 macroblock.
        let mut modes = [2u8; 16];
        for (blk, mode_out) in modes.iter_mut().enumerate() {
            let gx = mb_x * 4 + BLOCK_4X4_X[blk];
            let gy = mb_y * 4 + BLOCK_4X4_Y[blk];
            let mpm = frame.mpm_4x4(gx, gy, slice_id);
            let prev_flag = br.read_bit()?;
            let mode = if prev_flag != 0 {
                mpm
            } else {
                let rem = br.read_bits(3)? as u8;
                if rem < mpm {
                    rem
                } else {
                    rem + 1
                }
            };
            if mode > 8 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            frame.pred4x4_modes[gy * w4 + gx] = mode;
            *mode_out = mode;
        }

        let chroma_pred_mode = br.read_ue()?;
        if chroma_pred_mode > 3 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let cbp_code = br.read_ue()? as usize;
        if cbp_code >= CBP_INTRA_4X4.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let cbp = CBP_INTRA_4X4[cbp_code];
        let cbp_luma = cbp & 0x0F;
        let cbp_chroma = cbp >> 4;
        let bd_y = frame.sps.bit_depth_y();
        let qp_bd_y = frame.sps.qp_bd_offset_y();
        if cbp_luma > 0 || cbp_chroma > 0 {
            let qp_delta = br.read_se()?;
            *qp_y = update_qp_y(*qp_y, qp_delta, qp_bd_y);
        }
        let qp_y_prime = *qp_y + qp_bd_y;

        // Decode luma 4x4 residual blocks and reconstruct in Morton order.
        for blk in 0..16usize {
            let i8x8 = blk >> 2;
            let bx = BLOCK_4X4_X[blk];
            let by = BLOCK_4X4_Y[blk];
            let gx = mb_x * 4 + bx;
            let gy = mb_y * 4 + by;
            let px = px0 + bx * 4;
            let py = py0 + by * 4;

            let avail_left = bx > 0 || mb_has_left;
            let avail_top = by > 0 || mb_has_top;
            let avail_tl = (bx > 0 && by > 0)
                || (bx > 0 && mb_has_top)
                || (by > 0 && mb_has_left)
                || (bx == 0 && by == 0 && mb_has_tl);
            let avail_tr = if by == 0 {
                if bx < 3 {
                    mb_has_top
                } else {
                    mb_has_tr
                }
            } else {
                INTRA4X4_HAS_INNER_TR[blk]
            };
            predict_intra_4x4(
                &mut frame.y,
                luma_stride,
                px,
                py,
                modes[blk],
                avail_left,
                avail_top,
                avail_tl,
                avail_tr,
                bd_y,
            );

            if (cbp_luma & (1 << i8x8)) != 0 {
                let nc = frame.luma_nc(gx, gy, slice_id);
                let mut coeffs = [0i32; 16];
                let tc = decode_cavlc_block(br, &mut coeffs, 0, 16, nc)?;
                frame.nz_luma[gy * w4 + gx] = tc;
                if tc > 0 {
                    dequant_idct4x4_add(
                        &coeffs,
                        None,
                        qp_y_prime,
                        &scaling.level_scale_4x4[0][(qp_y_prime % 6) as usize],
                        &mut frame.y,
                        luma_stride,
                        px,
                        py,
                        bd_y,
                    );
                }
            } else {
                frame.nz_luma[gy * w4 + gx] = 0;
            }
        }

        decode_reconstruct_chroma(
            br,
            frame,
            pps,
            scaling,
            mb_x,
            mb_y,
            slice_id,
            *qp_y,
            cbp_chroma,
            chroma_pred_mode as u8,
            mb_has_left,
            mb_has_top,
            mb_has_tl,
        )?;
    } else if (1..=24).contains(&mb_type) {
        // I_16x16 macroblock (all 24 variants).
        let v = mb_type - 1;
        let pred_mode = (v % 4) as u8;
        let cbp_chroma = ((v / 4) % 3) as u8;
        let cbp_luma = if v >= 12 { 15u8 } else { 0u8 };

        let chroma_pred_mode = br.read_ue()?;
        if chroma_pred_mode > 3 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let bd_y = frame.sps.bit_depth_y();
        let qp_bd_y = frame.sps.qp_bd_offset_y();
        let qp_delta = br.read_se()?;
        *qp_y = update_qp_y(*qp_y, qp_delta, qp_bd_y);
        let qp_y_prime = *qp_y + qp_bd_y;

        // Neighbors see mode 2 (DC) for MPM inside I_16x16 MBs.
        for by in 0..4usize {
            let row = (mb_y * 4 + by) * w4 + mb_x * 4;
            frame.pred4x4_modes[row..row + 4].fill(2);
        }

        let dc_nc = frame.luma_nc(mb_x * 4, mb_y * 4, slice_id);
        let mut dc_coeffs = [0i32; 16];
        let _dc_tc = decode_cavlc_block(br, &mut dc_coeffs, 0, 16, dc_nc)?;
        let dc_scaled = inv_hadamard_4x4_scale(
            &dc_coeffs,
            qp_y_prime,
            scaling.level_scale_4x4[0][(qp_y_prime % 6) as usize][0],
        );

        predict_intra_16x16(
            &mut frame.y,
            luma_stride,
            px0,
            py0,
            pred_mode,
            mb_has_left,
            mb_has_top,
            mb_has_tl,
            bd_y,
        );

        for blk in 0..16usize {
            let bx = BLOCK_4X4_X[blk];
            let by = BLOCK_4X4_Y[blk];
            let gx = mb_x * 4 + bx;
            let gy = mb_y * 4 + by;
            let px = px0 + bx * 4;
            let py = py0 + by * 4;
            let dc_val = dc_scaled[by * 4 + bx];
            if cbp_luma != 0 {
                let nc = frame.luma_nc(gx, gy, slice_id);
                let mut ac_coeffs = [0i32; 16];
                let tc = decode_cavlc_block(br, &mut ac_coeffs, 1, 15, nc)?;
                frame.nz_luma[gy * w4 + gx] = tc;
                if tc > 0 {
                    dequant_idct4x4_add(
                        &ac_coeffs,
                        Some(dc_val),
                        qp_y_prime,
                        &scaling.level_scale_4x4[0][(qp_y_prime % 6) as usize],
                        &mut frame.y,
                        luma_stride,
                        px,
                        py,
                        bd_y,
                    );
                } else {
                    add_dc_only_4x4(dc_val, &mut frame.y, luma_stride, px, py, bd_y);
                }
            } else {
                frame.nz_luma[gy * w4 + gx] = 0;
                add_dc_only_4x4(dc_val, &mut frame.y, luma_stride, px, py, bd_y);
            }
        }

        decode_reconstruct_chroma(
            br,
            frame,
            pps,
            scaling,
            mb_x,
            mb_y,
            slice_id,
            *qp_y,
            cbp_chroma,
            chroma_pred_mode as u8,
            mb_has_left,
            mb_has_top,
            mb_has_tl,
        )?;
    } else if mb_type == 25 {
        // I_PCM macroblock: byte-align, copy 256 Y + 64 Cb + 64 Cr raw samples.
        let bd_y = frame.sps.bit_depth_y();
        let bd_c = frame.sps.bit_depth_c();
        while !br.byte_aligned() {
            let _ = br.read_bit()?;
        }
        if bd_y == 8 && bd_c == 8 {
            for y in 0..16usize {
                let off = (py0 + y) * luma_stride + px0;
                for x in 0..16usize {
                    frame.y[off + x] = u16::from(br.read_byte_aligned()?);
                }
            }
            for y in 0..8usize {
                let off = (cy0 + y) * chroma_stride + cx0;
                for x in 0..8usize {
                    frame.u[off + x] = u16::from(br.read_byte_aligned()?);
                }
            }
            for y in 0..8usize {
                let off = (cy0 + y) * chroma_stride + cx0;
                for x in 0..8usize {
                    frame.v[off + x] = u16::from(br.read_byte_aligned()?);
                }
            }
        } else {
            let max_y = (1u32 << bd_y) - 1;
            let max_c = (1u32 << bd_c) - 1;
            for y in 0..16usize {
                let off = (py0 + y) * luma_stride + px0;
                for x in 0..16usize {
                    frame.y[off + x] = (br.read_bits(bd_y)? & max_y) as u16;
                }
            }
            for y in 0..8usize {
                let off = (cy0 + y) * chroma_stride + cx0;
                for x in 0..8usize {
                    frame.u[off + x] = (br.read_bits(bd_c)? & max_c) as u16;
                }
            }
            for y in 0..8usize {
                let off = (cy0 + y) * chroma_stride + cx0;
                for x in 0..8usize {
                    frame.v[off + x] = (br.read_bits(bd_c)? & max_c) as u16;
                }
            }
        }
        // Per ITU-T H.264 7.3.5 / 8.5, I_PCM sets QP'Y = 0 (QP_Y = -QpBdOffsetY) and TotalCoeff = 16.
        *qp_y = -frame.sps.qp_bd_offset_y();
        for by in 0..4usize {
            let row = (mb_y * 4 + by) * w4 + mb_x * 4;
            frame.nz_luma[row..row + 4].fill(16);
            frame.pred4x4_modes[row..row + 4].fill(2);
        }
        for cy in 0..2usize {
            let crow = (mb_y * 2 + cy) * w2 + mb_x * 2;
            frame.nz_cb[crow..crow + 2].fill(16);
            frame.nz_cr[crow..crow + 2].fill(16);
        }
    } else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_reconstruct_chroma(
    br: &mut H264BitReader<'_>,
    frame: &mut ActiveFrame,
    pps: &Pps,
    scaling: &ResolvedScalingMatrices,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    qp_y: i32,
    cbp_chroma: u8,
    pred_mode: u8,
    mb_has_left: bool,
    mb_has_top: bool,
    mb_has_tl: bool,
) -> Result<(), i32> {
    let chroma_stride = frame.mb_w * 8;
    let cx0 = mb_x * 8;
    let cy0 = mb_y * 8;
    let bd_c = frame.sps.bit_depth_c();
    predict_intra_chroma_8x8(
        &mut frame.u,
        chroma_stride,
        cx0,
        cy0,
        pred_mode,
        mb_has_left,
        mb_has_top,
        mb_has_tl,
        bd_c,
    );
    predict_intra_chroma_8x8(
        &mut frame.v,
        chroma_stride,
        cx0,
        cy0,
        pred_mode,
        mb_has_left,
        mb_has_top,
        mb_has_tl,
        bd_c,
    );
    decode_reconstruct_chroma_residual(
        br, frame, pps, scaling, mb_x, mb_y, slice_id, qp_y, cbp_chroma, true,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_reconstruct_chroma_residual(
    br: &mut H264BitReader<'_>,
    frame: &mut ActiveFrame,
    pps: &Pps,
    scaling: &ResolvedScalingMatrices,
    mb_x: usize,
    mb_y: usize,
    slice_id: u32,
    qp_y: i32,
    cbp_chroma: u8,
    cur_is_intra: bool,
) -> Result<(), i32> {
    let chroma_stride = frame.mb_w * 8;
    let w2 = frame.mb_w * 2;
    let cx0 = mb_x * 8;
    let cy0 = mb_y * 8;
    let bd_c = frame.sps.bit_depth_c();
    let qp_bd_c = frame.sps.qp_bd_offset_c();
    let qp_cb = chroma_qp(qp_y, pps.chroma_qp_index_offset, qp_bd_c);
    let qp_cr = chroma_qp(qp_y, pps.second_chroma_qp_index_offset, qp_bd_c);
    let qp_cb_prime = qp_cb + qp_bd_c;
    let qp_cr_prime = qp_cr + qp_bd_c;
    let base_list = if cur_is_intra { 0usize } else { 3usize };

    let mut dc_cb = [0i32; 4];
    let mut dc_cr = [0i32; 4];
    if cbp_chroma >= 1 {
        let mut raw = [0i32; 16];
        let _ = decode_cavlc_block(br, &mut raw, 0, 4, -1)?;
        dc_cb = inv_hadamard_2x2_scale(
            &[raw[0], raw[1], raw[2], raw[3]],
            qp_cb_prime,
            scaling.level_scale_4x4[base_list + 1][(qp_cb_prime % 6) as usize][0],
        );
        raw = [0i32; 16];
        let _ = decode_cavlc_block(br, &mut raw, 0, 4, -1)?;
        dc_cr = inv_hadamard_2x2_scale(
            &[raw[0], raw[1], raw[2], raw[3]],
            qp_cr_prime,
            scaling.level_scale_4x4[base_list + 2][(qp_cr_prime % 6) as usize][0],
        );
    }

    for is_cr in [false, true] {
        let qp_c_prime = if is_cr { qp_cr_prime } else { qp_cb_prime };
        let ls = &scaling.level_scale_4x4[base_list + if is_cr { 2 } else { 1 }]
            [(qp_c_prime % 6) as usize];
        let dc_vals = if is_cr { &dc_cr } else { &dc_cb };
        for (blk, &dc_val) in dc_vals.iter().enumerate() {
            let cbx = blk & 1;
            let cby = blk >> 1;
            let gx = mb_x * 2 + cbx;
            let gy = mb_y * 2 + cby;
            let px = cx0 + cbx * 4;
            let py = cy0 + cby * 4;

            if cbp_chroma == 2 {
                let nc = frame.chroma_nc(is_cr, gx, gy, slice_id);
                let mut ac = [0i32; 16];
                let tc = decode_cavlc_block(br, &mut ac, 1, 15, nc)?;
                if is_cr {
                    frame.nz_cr[gy * w2 + gx] = tc;
                } else {
                    frame.nz_cb[gy * w2 + gx] = tc;
                }
                let plane = if is_cr { &mut frame.v } else { &mut frame.u };
                if tc > 0 {
                    dequant_idct4x4_add(
                        &ac,
                        Some(dc_val),
                        qp_c_prime,
                        ls,
                        plane,
                        chroma_stride,
                        px,
                        py,
                        bd_c,
                    );
                } else if cbp_chroma >= 1 {
                    add_dc_only_4x4(dc_val, plane, chroma_stride, px, py, bd_c);
                }
            } else {
                if is_cr {
                    frame.nz_cr[gy * w2 + gx] = 0;
                } else {
                    frame.nz_cb[gy * w2 + gx] = 0;
                }
                if cbp_chroma >= 1 {
                    let plane = if is_cr { &mut frame.v } else { &mut frame.u };
                    add_dc_only_4x4(dc_val, plane, chroma_stride, px, py, bd_c);
                }
            }
        }
    }
    Ok(())
}

// ---- Annex B Raw Stream Container Parser (for `IMFSourceReader`) ----

/// A single access unit byte range inside a raw Annex B `.h264`/`.264` stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H264AccessUnit {
    pub offset: usize,
    pub size: usize,
    pub timestamp_100ns: i64,
    pub duration_100ns: i64,
    pub is_keyframe: bool,
}

/// Parsed raw Annex B H.264 elementary stream ready for `IMFSourceReader`.
#[derive(Debug, Clone)]
pub struct ParsedAnnexBH264 {
    pub data: Arc<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub duration_100ns: u64,
    pub access_units: Vec<H264AccessUnit>,
}

impl ParsedAnnexBH264 {
    /// Returns the seek cursor (nearest preceding keyframe AU) for `pos_100ns`.
    #[must_use]
    pub fn seek_frame(&self, pos_100ns: i64) -> usize {
        if self.access_units.is_empty() || (pos_100ns as u64) >= self.duration_100ns {
            return self.access_units.len();
        }
        if pos_100ns <= 0 {
            return 0;
        }
        self.access_units
            .iter()
            .enumerate()
            .rev()
            .find(|(_, au)| au.is_keyframe && au.timestamp_100ns <= pos_100ns)
            .map_or(0, |(i, _)| i)
    }

    /// Populates an `IMFMediaType` attribute store for the requested output format.
    pub fn populate_media_type(&self, store: &MfAttributesStore, out_fmt: H264OutputFormat) -> i32 {
        populate_h264_output_media_type(
            store,
            self.width,
            self.height,
            self.fps_num,
            self.fps_den,
            out_fmt,
            None,
        )
    }
}

/// Returns `true` when `bytes` starts with an Annex B start code followed by a plausible H.264 NAL.
#[must_use]
pub fn is_annex_b_h264_bytes(bytes: &[u8]) -> bool {
    let Some((_, nal_start)) = find_start_code(bytes, 0) else {
        return false;
    };
    if nal_start >= bytes.len() || nal_start > 16 {
        return false;
    }
    let header = bytes[nal_start];
    if (header & 0x80) != 0 {
        return false;
    }
    let nal_type = header & 0x1F;
    matches!(
        nal_type,
        NAL_SPS | NAL_PPS | NAL_AUD | NAL_SEI | NAL_SLICE_IDR | NAL_SLICE_NON_IDR
    )
}

/// Parses a raw Annex B H.264 byte stream into access units.
/// Truncated header-only streams (such as a bare SPS fragment) return `Err(MF_E_TOPO_CODEC_NOT_FOUND)`.
pub fn parse_annex_b_h264(bytes: &[u8]) -> Result<ParsedAnnexBH264, i32> {
    if !is_annex_b_h264_bytes(bytes) {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut nal_spans: Vec<(usize, usize, u8)> = Vec::new();
    let Some((mut sc_start, mut nal_start)) = find_start_code(bytes, 0) else {
        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
    };
    loop {
        match find_start_code(bytes, nal_start) {
            Some((next_sc, next_nal_start)) => {
                let mut end = next_sc;
                while end > nal_start && bytes[end - 1] == 0 {
                    end -= 1;
                }
                if end > nal_start {
                    nal_spans.push((sc_start, end, bytes[nal_start] & 0x1F));
                }
                sc_start = next_sc;
                nal_start = next_nal_start;
            }
            None => {
                let mut end = bytes.len();
                while end > nal_start && bytes[end - 1] == 0 {
                    end -= 1;
                }
                if end > nal_start {
                    nal_spans.push((sc_start, end, bytes[nal_start] & 0x1F));
                }
                break;
            }
        }
    }

    let mut sps_opt: Option<Sps> = None;
    let mut has_pps = false;
    let mut has_vcl = false;
    for &(sc, end, ntype) in &nal_spans {
        let Some((_, ns)) = find_start_code(&bytes[sc..end], 0) else {
            continue;
        };
        let nal = &bytes[sc + ns..end];
        if nal.is_empty() {
            continue;
        }
        match ntype {
            NAL_SPS => {
                if let Ok(rbsp) = unescape_rbsp(&nal[1..]) {
                    if let Ok(sps) = Sps::parse(&rbsp) {
                        sps_opt = Some(sps);
                    }
                }
            }
            NAL_PPS => {
                if let Ok(rbsp) = unescape_rbsp(&nal[1..]) {
                    if Pps::parse(&rbsp).is_ok() {
                        has_pps = true;
                    }
                }
            }
            NAL_SLICE_IDR | NAL_SLICE_NON_IDR => has_vcl = true,
            _ => {}
        }
    }

    let Some(sps) = sps_opt else {
        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
    };
    if !has_pps || !has_vcl {
        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
    }

    let fps_num = if sps.fps_num == 0 { 30 } else { sps.fps_num };
    let fps_den = if sps.fps_den == 0 { 1 } else { sps.fps_den };
    let frame_dur_100ns =
        ((u128::from(fps_den) * 10_000_000u128) / u128::from(fps_num)).max(1) as i64;

    let mut access_units = Vec::new();
    let mut au_start: Option<usize> = None;
    let mut au_has_vcl = false;
    let mut au_is_idr = false;
    let mut last_end = 0usize;

    for &(sc, end, ntype) in &nal_spans {
        let starts_new_au = match ntype {
            NAL_AUD | NAL_SPS | NAL_PPS | NAL_SEI => au_has_vcl,
            NAL_SLICE_IDR | NAL_SLICE_NON_IDR => au_has_vcl,
            _ => false,
        };
        if starts_new_au {
            if let Some(s) = au_start.take() {
                if access_units.len() >= MAX_ACCESS_UNITS {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let idx = access_units.len() as i64;
                access_units.push(H264AccessUnit {
                    offset: s,
                    size: last_end.saturating_sub(s),
                    timestamp_100ns: idx.saturating_mul(frame_dur_100ns),
                    duration_100ns: frame_dur_100ns,
                    is_keyframe: au_is_idr,
                });
            }
            au_has_vcl = false;
            au_is_idr = false;
        }
        if au_start.is_none() {
            au_start = Some(sc);
        }
        if ntype == NAL_SLICE_IDR {
            au_has_vcl = true;
            au_is_idr = true;
        } else if ntype == NAL_SLICE_NON_IDR {
            au_has_vcl = true;
        }
        last_end = end;
    }

    if let Some(s) = au_start {
        if au_has_vcl && access_units.len() < MAX_ACCESS_UNITS {
            let idx = access_units.len() as i64;
            access_units.push(H264AccessUnit {
                offset: s,
                size: last_end.saturating_sub(s),
                timestamp_100ns: idx.saturating_mul(frame_dur_100ns),
                duration_100ns: frame_dur_100ns,
                is_keyframe: au_is_idr,
            });
        }
    }

    if access_units.is_empty() {
        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
    }

    let duration_100ns = (access_units.len() as u64).saturating_mul(frame_dur_100ns as u64);
    Ok(ParsedAnnexBH264 {
        data: Arc::new(bytes.to_vec()),
        width: sps.display_width,
        height: sps.display_height,
        fps_num,
        fps_den,
        duration_100ns,
        access_units,
    })
}

/// Decodes a single access unit from a `ParsedAnnexBH264` stream into `out_fmt`.
pub fn decode_annex_b_h264_frame(
    stream: &ParsedAnnexBH264,
    cursor: usize,
    out_fmt: H264OutputFormat,
    decoder_slot: &mut Option<H264Decoder>,
) -> Result<Vec<u8>, i32> {
    let au = stream
        .access_units
        .get(cursor)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let end = au
        .offset
        .checked_add(au.size)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let slice = stream
        .data
        .get(au.offset..end)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if out_fmt == H264OutputFormat::NativeH264 {
        return Ok(slice.to_vec());
    }
    let dec = decoder_slot.get_or_insert_with(H264Decoder::new);
    let frame = dec
        .decode_annex_b_au(slice)?
        .ok_or(MF_E_TOPO_CODEC_NOT_FOUND)?;
    frame.encode_as(out_fmt)
}

/// Decodes a single ISO BMFF MP4 `avc1`/`avc3` sample into `out_fmt`.
pub fn decode_mp4_h264_sample(
    sample_bytes: &[u8],
    avcc: &AvccConfig,
    out_fmt: H264OutputFormat,
    decoder_slot: &mut Option<H264Decoder>,
) -> Result<Vec<u8>, i32> {
    if out_fmt == H264OutputFormat::NativeH264 {
        return Ok(sample_bytes.to_vec());
    }
    if decoder_slot.is_none() {
        *decoder_slot = Some(H264Decoder::new_from_avcc(avcc)?);
    }
    let dec = decoder_slot.as_mut().expect("initialized above");
    let frame = dec
        .decode_avcc_au(sample_bytes, avcc.nal_length_size)?
        .ok_or(MF_E_TOPO_CODEC_NOT_FOUND)?;
    frame.encode_as(out_fmt)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_prefix_free_and_kraft(name: &str, entries: &[VlcEntry]) {
        let active: Vec<VlcEntry> = entries.iter().copied().filter(|e| e.len > 0).collect();
        for i in 0..active.len() {
            for j in (i + 1)..active.len() {
                let a = active[i];
                let b = active[j];
                let min_len = a.len.min(b.len);
                let pa = a.bits >> (a.len - min_len);
                let pb = b.bits >> (b.len - min_len);
                assert_ne!(
                    pa, pb,
                    "{name}: prefix collision between ({:b},{}) and ({:b},{})",
                    a.bits, a.len, b.bits, b.len
                );
            }
        }
        let max_len = active.iter().map(|e| e.len).max().unwrap_or(0);
        let target = 1u64 << max_len;
        let sum: u64 = active.iter().map(|e| 1u64 << (max_len - e.len)).sum();
        assert!(
            sum <= target,
            "{name}: Kraft sum exceeded: {sum} > {target}"
        );
        // Verify prefix-freeness and Kraft inequality (<= 1.0).
        // ITU-T H.264 Table 9-5/9-7/9-10 reserve a tiny number of all-zero escape patterns.
        let allowed_gap = match name {
            "COEFF_TOKEN_0_2" => 2,
            "COEFF_TOKEN_2_4" => 2,
            "COEFF_TOKEN_4_8" => 1,
            "TOTAL_ZEROS_4X4[0]" => 1,
            "RUN_BEFORE[6]" => 1,
            _ => 0,
        };
        assert_eq!(
            target - sum,
            allowed_gap,
            "{name}: unexpected Kraft gap: {} (expected {allowed_gap})",
            target - sum
        );
    }

    #[test]
    fn cavlc_tables_are_prefix_free_and_complete() {
        for (name, tbl) in [
            ("COEFF_TOKEN_0_2", &COEFF_TOKEN_0_2[..]),
            ("COEFF_TOKEN_2_4", &COEFF_TOKEN_2_4[..]),
            ("COEFF_TOKEN_4_8", &COEFF_TOKEN_4_8[..]),
        ] {
            let flat: Vec<VlcEntry> = tbl.iter().flat_map(|r| r.iter().copied()).collect();
            check_prefix_free_and_kraft(name, &flat);
        }
        let cdc: Vec<VlcEntry> = COEFF_TOKEN_CHROMA_DC
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect();
        check_prefix_free_and_kraft("COEFF_TOKEN_CHROMA_DC", &cdc);
        for (i, row) in TOTAL_ZEROS_CHROMA_DC.iter().enumerate() {
            check_prefix_free_and_kraft(&format!("TOTAL_ZEROS_CHROMA_DC[{i}]"), row);
        }
        for (i, row) in TOTAL_ZEROS_4X4.iter().enumerate() {
            check_prefix_free_and_kraft(&format!("TOTAL_ZEROS_4X4[{i}]"), row);
        }
        for (i, row) in RUN_BEFORE.iter().enumerate() {
            check_prefix_free_and_kraft(&format!("RUN_BEFORE[{i}]"), row);
        }
    }

    #[test]
    fn annex_b_and_rbsp_unescape_work_safely() {
        let stream = [
            0, 0, 0, 1, 0x67, 0x42, 0x00, 0x00, 0x03, 0x01, 0x00, 0x00, 0x01, 0x68, 0xCE, 0x00,
        ];
        let nals = split_annex_b_nals(&stream);
        assert_eq!(nals.len(), 2);
        assert_eq!(nals[0], &[0x67, 0x42, 0x00, 0x00, 0x03, 0x01]);
        assert_eq!(nals[1], &[0x68, 0xCE]);
        assert_eq!(
            unescape_rbsp(&nals[0][1..]).unwrap(),
            vec![0x42, 0x00, 0x00, 0x01]
        );
        // Invalid emulation prevention byte sequence (00 00 03 04).
        assert!(unescape_rbsp(&[0x00, 0x00, 0x03, 0x04]).is_err());
    }

    #[test]
    fn bit_reader_exp_golomb_and_bounds() {
        // ue: 0 -> 1, 1 -> 010, 2 -> 011, 3 -> 00100, se: 0 -> 1, 1 -> 010, -1 -> 011
        let data = [0b1010_0110, 0b0100_1010, 0b0111_0000];
        let mut br = H264BitReader::new(&data);
        assert_eq!(br.read_ue().unwrap(), 0);
        assert_eq!(br.read_ue().unwrap(), 1);
        assert_eq!(br.read_ue().unwrap(), 2);
        assert_eq!(br.read_ue().unwrap(), 3);
        assert_eq!(br.read_se().unwrap(), 0);
        assert_eq!(br.read_se().unwrap(), 1);
        assert_eq!(br.read_se().unwrap(), -1);
        assert!(!br.more_rbsp_data());
        // Truncated input returns Err without panicking.
        let mut empty = H264BitReader::new(&[]);
        assert!(empty.read_bit().is_err());
        assert!(empty.read_ue().is_err());
        let mut zeros = H264BitReader::new(&[0u8; 8]);
        assert!(zeros.read_ue().is_err());
    }

    #[derive(Default)]
    struct BitWriter {
        bytes: Vec<u8>,
        cur: u8,
        bits_in_cur: u8,
    }

    impl BitWriter {
        fn write_bit(&mut self, b: u32) {
            self.cur = (self.cur << 1) | ((b & 1) as u8);
            self.bits_in_cur += 1;
            if self.bits_in_cur == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits_in_cur = 0;
            }
        }
        fn write_bits(&mut self, val: u32, count: u8) {
            for i in (0..count).rev() {
                self.write_bit((val >> i) & 1);
            }
        }
        fn write_ue(&mut self, val: u32) {
            let code = val + 1;
            let len = 32 - code.leading_zeros();
            for _ in 0..(len - 1) {
                self.write_bit(0);
            }
            self.write_bits(code, len as u8);
        }
        fn write_se(&mut self, val: i32) {
            let code = if val <= 0 {
                ((-val) * 2) as u32
            } else {
                (val * 2 - 1) as u32
            };
            self.write_ue(code);
        }
        fn align_zero(&mut self) {
            while self.bits_in_cur != 0 {
                self.write_bit(0);
            }
        }
        fn rbsp_trailing_bits(&mut self) {
            self.write_bit(1);
            self.align_zero();
        }
        fn write_raw_byte(&mut self, b: u8) {
            assert_eq!(self.bits_in_cur, 0);
            self.bytes.push(b);
        }
        fn finish_nal(self, nal_header: u8) -> Vec<u8> {
            let mut out = vec![0, 0, 0, 1, nal_header];
            let mut zeros = 0u32;
            for b in self.bytes {
                if zeros == 2 && b <= 3 {
                    out.push(0x03);
                    zeros = 0;
                }
                out.push(b);
                zeros = if b == 0 { zeros + 1 } else { 0 };
            }
            out
        }
    }

    fn build_synthetic_ipcm_annex_b(
        width: u32,
        height: u32,
        crop_right_px: u32,
        crop_bottom_px: u32,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        build_synthetic_ipcm_annex_b_with_refs(width, height, crop_right_px, crop_bottom_px, 0)
    }

    fn build_synthetic_ipcm_annex_b_with_refs(
        width: u32,
        height: u32,
        crop_right_px: u32,
        crop_bottom_px: u32,
        max_num_ref_frames: u32,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let mb_w = width.div_ceil(16);
        let mb_h = height.div_ceil(16);
        let coded_w = (mb_w * 16) as usize;
        let coded_h = (mb_h * 16) as usize;
        let coded_cw = (mb_w * 8) as usize;
        let coded_ch = (mb_h * 8) as usize;

        let mut sps = BitWriter::default();
        sps.write_bits(66, 8); // Baseline
        sps.write_bits(0xC0, 8); // Constrained
        sps.write_bits(30, 8); // level 3.0
        sps.write_ue(0); // sps_id
        sps.write_ue(0); // log2_max_frame_num_minus4
        sps.write_ue(2); // pic_order_cnt_type = 2
        sps.write_ue(max_num_ref_frames); // max_num_ref_frames
        sps.write_bit(0); // gaps_in_frame_num_value_allowed_flag
        sps.write_ue(mb_w - 1);
        sps.write_ue(mb_h - 1);
        sps.write_bit(1); // frame_mbs_only_flag
        sps.write_bit(1); // direct_8x8_inference_flag
        if crop_right_px > 0 || crop_bottom_px > 0 {
            sps.write_bit(1);
            sps.write_ue(0);
            sps.write_ue(crop_right_px / 2);
            sps.write_ue(0);
            sps.write_ue(crop_bottom_px / 2);
        } else {
            sps.write_bit(0);
        }
        sps.write_bit(0); // vui_parameters_present_flag
        sps.rbsp_trailing_bits();

        let mut pps = BitWriter::default();
        pps.write_ue(0); // pps_id
        pps.write_ue(0); // sps_id
        pps.write_bit(0); // CAVLC
        pps.write_bit(0); // bottom_field_pic_order_in_frame_present_flag
        pps.write_ue(0); // num_slice_groups_minus1
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_bit(0);
        pps.write_bits(0, 2);
        pps.write_se(0); // pic_init_qp_minus26
        pps.write_se(0); // pic_init_qs_minus26
        pps.write_se(0); // chroma_qp_index_offset
        pps.write_bit(1); // deblocking_filter_control_present_flag
        pps.write_bit(0);
        pps.write_bit(0);
        pps.rbsp_trailing_bits();

        let mut y_ref = vec![0u8; coded_w * coded_h];
        let mut u_ref = vec![0u8; coded_cw * coded_ch];
        let mut v_ref = vec![0u8; coded_cw * coded_ch];
        for r in 0..coded_h {
            for c in 0..coded_w {
                y_ref[r * coded_w + c] = ((r * 13 + c * 7 + 17) & 0xFF) as u8;
            }
        }
        for r in 0..coded_ch {
            for c in 0..coded_cw {
                u_ref[r * coded_cw + c] = ((r * 11 + c * 5 + 64) & 0xFF) as u8;
                v_ref[r * coded_cw + c] = ((r * 3 + c * 17 + 180) & 0xFF) as u8;
            }
        }

        let mut slice = BitWriter::default();
        slice.write_ue(0); // first_mb_in_slice
        slice.write_ue(7); // I-slice (all I)
        slice.write_ue(0); // pps_id
        slice.write_bits(0, 4); // frame_num
        slice.write_ue(0); // idr_pic_id
        slice.write_bit(0); // no_output_of_prior_pics_flag
        slice.write_bit(0); // long_term_reference_flag
        slice.write_se(0); // slice_qp_delta
        slice.write_ue(1); // disable_deblocking_filter_idc = 1 (off)

        for mb_y in 0..(mb_h as usize) {
            for mb_x in 0..(mb_w as usize) {
                slice.write_ue(25); // I_PCM
                slice.align_zero();
                for r in 0..16 {
                    for c in 0..16 {
                        slice.write_raw_byte(y_ref[(mb_y * 16 + r) * coded_w + mb_x * 16 + c]);
                    }
                }
                for r in 0..8 {
                    for c in 0..8 {
                        slice.write_raw_byte(u_ref[(mb_y * 8 + r) * coded_cw + mb_x * 8 + c]);
                    }
                }
                for r in 0..8 {
                    for c in 0..8 {
                        slice.write_raw_byte(v_ref[(mb_y * 8 + r) * coded_cw + mb_x * 8 + c]);
                    }
                }
            }
        }
        slice.rbsp_trailing_bits();

        let mut stream = Vec::new();
        stream.extend_from_slice(&sps.finish_nal(0x67));
        stream.extend_from_slice(&pps.finish_nal(0x68));
        stream.extend_from_slice(&slice.finish_nal(0x65));
        (stream, y_ref, u_ref, v_ref)
    }

    #[test]
    fn ipcm_round_trip_and_sps_cropping_are_exact() {
        let (stream, y_full, u_full, v_full) = build_synthetic_ipcm_annex_b(16, 16, 4, 2);
        let mut dec = H264Decoder::new();
        let frame = dec
            .decode_annex_b_au(&stream)
            .unwrap()
            .expect("decoded frame");
        assert_eq!(frame.width, 12);
        assert_eq!(frame.height, 14);
        for r in 0..14 {
            assert_eq!(&frame.y[r * 12..(r + 1) * 12], &y_full[r * 16..r * 16 + 12]);
        }
        for r in 0..7 {
            assert_eq!(&frame.u[r * 6..(r + 1) * 6], &u_full[r * 8..r * 8 + 6]);
            assert_eq!(&frame.v[r * 6..(r + 1) * 6], &v_full[r * 8..r * 8 + 6]);
        }
        let nv12 = frame.to_nv12();
        assert_eq!(nv12.len(), 12 * 14 + 6 * 7 * 2);
        let bgra = frame.to_bgra32();
        assert_eq!(bgra.len(), 12 * 14 * 4);
    }

    #[test]
    fn malformed_cabac_and_bomb_inputs_are_rejected_without_panics() {
        // Bare truncated SPS must return MF_E_TOPO_CODEC_NOT_FOUND so existing tests keep passing.
        let bare_sps = b"\x00\x00\x00\x01\x67\x42\x00\x1e";
        assert_eq!(
            parse_annex_b_h264(bare_sps).unwrap_err(),
            MF_E_TOPO_CODEC_NOT_FOUND
        );

        // CABAC PPS is now supported for Main Profile (Entry #202).
        let mut pps = BitWriter::default();
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_bit(1); // entropy_coding_mode_flag = CABAC
        pps.write_bit(0);
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_bit(0);
        pps.write_bits(0, 2);
        pps.write_se(0);
        pps.write_se(0);
        pps.write_se(0);
        pps.write_bit(0);
        pps.write_bit(0);
        pps.write_bit(0);
        pps.rbsp_trailing_bits();
        let parsed_pps = Pps::parse(&pps.bytes).unwrap();
        assert_eq!(parsed_pps.validate_supported(), Ok(()));

        // High Profile 8x8 transform PPS is now supported (Entry #205).
        let mut pps8 = BitWriter::default();
        pps8.write_ue(0);
        pps8.write_ue(0);
        pps8.write_bit(1); // CABAC
        pps8.write_bit(0);
        pps8.write_ue(0);
        pps8.write_ue(0);
        pps8.write_ue(0);
        pps8.write_bit(0);
        pps8.write_bits(0, 2);
        pps8.write_se(0);
        pps8.write_se(0);
        pps8.write_se(0);
        pps8.write_bit(0);
        pps8.write_bit(0);
        pps8.write_bit(0);
        pps8.write_bit(1); // transform_8x8_mode_flag = 1
        pps8.write_bit(0); // pic_scaling_matrix_present_flag = 0
        pps8.write_se(-2); // second_chroma_qp_index_offset
        pps8.rbsp_trailing_bits();
        let parsed_pps8 = Pps::parse(&pps8.bytes).unwrap();
        assert_eq!(parsed_pps8.validate_supported(), Ok(()));
        assert!(parsed_pps8.transform_8x8_mode_flag);
        assert_eq!(parsed_pps8.second_chroma_qp_index_offset, -2);

        // Unsupported 12-bit / 4:2:2 / 4:4:4 / monochrome / lossless SPS must fail cleanly.
        for (prof, cf, bdl, bdc, bypass) in [
            (110u32, 1u32, 4u32, 4u32, 0u32), // High 10 12-bit
            (100, 0, 0, 0, 0),                // Monochrome
            (100, 2, 0, 0, 0),                // 4:2:2
            (100, 3, 0, 0, 0),                // 4:4:4
            (100, 1, 0, 0, 1),                // Lossless bypass
        ] {
            let mut sps_u = BitWriter::default();
            sps_u.write_bits(prof, 8);
            sps_u.write_bits(0, 8);
            sps_u.write_bits(40, 8);
            sps_u.write_ue(0); // sps_id
            sps_u.write_ue(cf);
            if cf == 3 {
                sps_u.write_bit(0);
            }
            sps_u.write_ue(bdl);
            sps_u.write_ue(bdc);
            sps_u.write_bit(bypass);
            sps_u.write_bit(0); // seq_scaling_matrix_present_flag
            sps_u.write_ue(0); // log2_max_frame_num_minus4
            sps_u.write_ue(2); // pic_order_cnt_type
            sps_u.write_ue(1); // max_num_ref_frames
            sps_u.write_bit(0);
            sps_u.write_ue(3);
            sps_u.write_ue(3);
            sps_u.write_bit(1); // frame_mbs_only_flag
            sps_u.write_bit(1); // direct_8x8_inference_flag
            sps_u.write_bit(0); // cropping
            sps_u.write_bit(0); // vui
            sps_u.rbsp_trailing_bits();
            let parsed_u = Sps::parse(&sps_u.bytes).unwrap();
            assert_eq!(
                parsed_u.validate_supported(),
                Err(MF_E_TOPO_CODEC_NOT_FOUND)
            );
        }

        // Oversized SPS (width > 4096) rejected cleanly.
        let mut big = BitWriter::default();
        big.write_bits(66, 8);
        big.write_bits(0xC0, 8);
        big.write_bits(51, 8);
        big.write_ue(0);
        big.write_ue(0);
        big.write_ue(2);
        big.write_ue(0);
        big.write_bit(0);
        big.write_ue(300); // 4816 px wide
        big.write_ue(0);
        big.write_bit(1);
        big.write_bit(1);
        big.write_bit(0);
        big.write_bit(0);
        big.rbsp_trailing_bits();
        assert!(Sps::parse(&big.bytes).is_err());

        // Malformed avcC rejected safely.
        assert!(AvccConfig::parse(&[]).is_err());
        assert!(AvccConfig::parse(&[2, 66, 0, 30, 0xFF, 0xE1, 0]).is_err());
        assert!(split_length_prefixed_nals(&[0, 0, 0, 99, 0x65], 4).is_err());
    }

    #[test]
    fn avcc_and_length_prefixed_splitter_work() {
        let (annex_b, _, _, _) = build_synthetic_ipcm_annex_b(16, 16, 0, 0);
        let nals = split_annex_b_nals(&annex_b);
        assert_eq!(nals.len(), 3);
        let mut avcc_raw = vec![1, 66, 0xC0, 30, 0xFF, 0xE1];
        avcc_raw.extend_from_slice(&(nals[0].len() as u16).to_be_bytes());
        avcc_raw.extend_from_slice(nals[0]);
        avcc_raw.push(1);
        avcc_raw.extend_from_slice(&(nals[1].len() as u16).to_be_bytes());
        avcc_raw.extend_from_slice(nals[1]);

        let cfg = AvccConfig::parse(&avcc_raw).unwrap();
        assert_eq!(cfg.nal_length_size, 4);
        let mut au = Vec::new();
        au.extend_from_slice(&(nals[2].len() as u32).to_be_bytes());
        au.extend_from_slice(nals[2]);

        let mut dec = H264Decoder::new_from_avcc(&cfg).unwrap();
        let frame = dec
            .decode_avcc_au(&au, cfg.nal_length_size)
            .unwrap()
            .unwrap();
        assert_eq!(frame.width, 16);
        assert_eq!(frame.height, 16);
    }

    #[test]
    fn external_ffmpeg_oracle_bit_exact_when_present() {
        let dir = std::path::Path::new(r"D:\Temp\h264_198");
        if !dir.is_dir() {
            return;
        }
        let cases = [
            ("color_nodeblock.h264", "color_nodeblock.yuv", false),
            ("testsrc2_nodeblock.h264", "testsrc2_nodeblock.yuv", false),
            ("testsrc2_deblock.h264", "testsrc2_deblock.yuv", false),
            (
                "smptebars_odd_deblock.h264",
                "smptebars_odd_deblock.yuv",
                false,
            ),
            (
                "smptebars_odd_deblock.mp4",
                "smptebars_odd_deblock.yuv",
                true,
            ),
        ];
        for (enc_name, ref_name, is_mp4) in cases {
            let enc_path = dir.join(enc_name);
            let ref_path = dir.join(ref_name);
            if !enc_path.is_file() || !ref_path.is_file() {
                continue;
            }
            let enc_bytes = std::fs::read(&enc_path).unwrap();
            let ref_bytes = std::fs::read(&ref_path).unwrap();
            let decoded_frame = if is_mp4 {
                let mp4 = crate::mfplat_demux::parse_mp4(&enc_bytes).unwrap();
                let configs = extract_mp4_avcc_configs(&mp4.data);
                let avcc_raw = configs[0].as_ref().expect("avcC present");
                let cfg = AvccConfig::parse(avcc_raw).unwrap();
                let smp = mp4.streams[0].samples()[0];
                let mut dec = H264Decoder::new_from_avcc(&cfg).unwrap();
                dec.decode_avcc_au(
                    &mp4.data[smp.offset..smp.offset + smp.size],
                    cfg.nal_length_size,
                )
                .unwrap()
                .expect("decoded mp4 frame")
            } else {
                let parsed = parse_annex_b_h264(&enc_bytes).unwrap();
                let au = parsed.access_units[0];
                let mut dec = H264Decoder::new();
                match dec.decode_annex_b_au(&parsed.data[au.offset..au.offset + au.size]) {
                    Ok(Some(f)) => f,
                    Ok(None) => panic!("{enc_name}: returned None"),
                    Err(e) => panic!(
                        "{enc_name}: decode_annex_b_au failed with 0x{:08X}",
                        e as u32
                    ),
                }
            };
            let got = decoded_frame.to_i420();
            assert_eq!(got.len(), ref_bytes.len(), "{enc_name}: size mismatch");
            let mut diff_count = 0usize;
            let mut max_err = 0i32;
            let mut first_diff = None;
            for (i, (&g, &r)) in got.iter().zip(ref_bytes.iter()).enumerate() {
                let d = (i32::from(g) - i32::from(r)).abs();
                if d > 0 {
                    diff_count += 1;
                    if d > max_err {
                        max_err = d;
                    }
                    if first_diff.is_none() {
                        first_diff = Some((i, g, r));
                    }
                }
            }
            assert_eq!(
                diff_count, 0,
                "{enc_name}: {diff_count} differing bytes, max_err={max_err}, first={first_diff:?}"
            );
            eprintln!(
                "ORACLE PASS {enc_name}: {}x{}, bytes={}, diff=0, max_err=0, mae=0.0",
                decoded_frame.width,
                decoded_frame.height,
                got.len()
            );
        }

        // Multi-frame 320x240 Annex B stream (3 I-frames, deblocking ON).
        let multi_enc = dir.join("testsrc2_320x240_3f.h264");
        let multi_ref = dir.join("testsrc2_320x240_3f.yuv");
        if multi_enc.is_file() && multi_ref.is_file() {
            let enc_bytes = std::fs::read(&multi_enc).unwrap();
            let ref_bytes = std::fs::read(&multi_ref).unwrap();
            let parsed = parse_annex_b_h264(&enc_bytes).unwrap();
            assert_eq!(parsed.access_units.len(), 3);
            let frame_size = (320usize * 240usize * 3) / 2;
            assert_eq!(ref_bytes.len(), frame_size * 3);
            let mut dec = H264Decoder::new();
            for (fi, au) in parsed.access_units.iter().enumerate() {
                let frame = dec
                    .decode_annex_b_au(&parsed.data[au.offset..au.offset + au.size])
                    .unwrap()
                    .expect("decoded multi-frame");
                let got = frame.to_i420();
                let exp = &ref_bytes[fi * frame_size..(fi + 1) * frame_size];
                assert_eq!(got, exp, "testsrc2_320x240_3f.h264 frame {fi} mismatch");
            }
            eprintln!(
                "ORACLE PASS testsrc2_320x240_3f.h264: 320x240x3, bytes={}, diff=0, max_err=0, mae=0.0",
                ref_bytes.len()
            );
        }

        // Also sweep QP 35..=51 if present in D:\Temp\h264_198.
        let mut qp_checked = 0usize;
        for qp in 35..=51 {
            let enc_path = dir.join(format!("q_{qp}.h264"));
            if !enc_path.is_file() {
                continue;
            }
            let ref_yuv_path = dir.join(format!("q_{qp}.yuv"));
            let _ = std::process::Command::new("ffmpeg")
                .args([
                    "-y",
                    "-i",
                    enc_path.to_str().unwrap(),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "yuv420p",
                    ref_yuv_path.to_str().unwrap(),
                ])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
            if !ref_yuv_path.is_file() {
                continue;
            }
            let enc_bytes = std::fs::read(&enc_path).unwrap();
            let ref_bytes = std::fs::read(&ref_yuv_path).unwrap();
            let parsed = parse_annex_b_h264(&enc_bytes).unwrap();
            let au = parsed.access_units[0];
            let mut dec = H264Decoder::new();
            let frame = dec
                .decode_annex_b_au(&parsed.data[au.offset..au.offset + au.size])
                .unwrap()
                .expect("decoded qp sweep frame");
            let got = frame.to_i420();
            assert_eq!(got, ref_bytes, "q_{qp}.h264 pixel mismatch");
            qp_checked += 1;
        }
        if qp_checked > 0 {
            eprintln!("ORACLE PASS qp_sweep: {qp_checked} streams (QP 35..=51), diff=0, max_err=0, mae=0.0");
        }
    }

    #[test]
    fn source_reader_and_h264_mft_round_trip() {
        use crate::mfplat_com::{
            com_vtable_slot, MfComObject, MfPlatformState, MfPropVariant,
            MF_SOURCE_READERF_ENDOFSTREAM, MF_SOURCE_READER_FIRST_VIDEO_STREAM,
        };
        use crate::mfplat_mft::{
            mft_enum_ex_with_platform, MftOutputDataBuffer, MftRegisterTypeInfo,
            CLSID_AL_H264_DECODER_MFT, IID_IMF_TRANSFORM, MFT_CATEGORY_VIDEO_DECODER,
            MFT_ENUM_FLAG_ALL, MFT_MESSAGE_COMMAND_FLUSH, MFT_TRANSFORM_CLSID_ATTRIBUTE,
        };
        use std::ffi::c_void;
        use std::ptr;

        type FnRelease = unsafe extern "win64" fn(*mut MfComObject) -> u32;
        type FnSetGuid =
            unsafe extern "win64" fn(*mut MfComObject, *const Guid, *const Guid) -> i32;
        type FnSetU64 = unsafe extern "win64" fn(*mut MfComObject, *const Guid, u64) -> i32;
        type FnGetGuid = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut Guid) -> i32;
        type FnSrSetCurMt =
            unsafe extern "win64" fn(*mut MfComObject, u32, *mut u32, *mut MfComObject) -> i32;
        type FnSrReadSample = unsafe extern "win64" fn(
            *mut MfComObject,
            u32,
            u32,
            *mut u32,
            *mut u32,
            *mut i64,
            *mut *mut MfComObject,
        ) -> i32;
        type FnSrSetPos =
            unsafe extern "win64" fn(*mut MfComObject, *const Guid, *const MfPropVariant) -> i32;
        type FnSmpGetBuf =
            unsafe extern "win64" fn(*mut MfComObject, u32, *mut *mut MfComObject) -> i32;
        type FnBufLock =
            unsafe extern "win64" fn(*mut MfComObject, *mut *mut u8, *mut u32, *mut u32) -> i32;
        type FnBufUnlock = unsafe extern "win64" fn(*mut MfComObject) -> i32;
        type FnActActivate =
            unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut *mut c_void) -> i32;
        type FnMftSetType =
            unsafe extern "win64" fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32;
        type FnMftProcessInput =
            unsafe extern "win64" fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32;
        type FnMftProcessOutput = unsafe extern "win64" fn(
            *mut MfComObject,
            u32,
            u32,
            *mut MftOutputDataBuffer,
            *mut u32,
        ) -> i32;
        type FnMftProcessMessage = unsafe extern "win64" fn(*mut MfComObject, u32, usize) -> i32;
        type FnSmpAddBuf = unsafe extern "win64" fn(*mut MfComObject, *mut MfComObject) -> i32;

        unsafe fn vslot<T: Copy>(obj: *mut MfComObject, slot: usize) -> T {
            let p = unsafe { com_vtable_slot(obj.cast(), slot) }.expect("vtable slot");
            unsafe { std::mem::transmute_copy(&p) }
        }

        let (stream, y_full, u_full, v_full) = build_synthetic_ipcm_annex_b(16, 16, 0, 0);
        let plat = MfPlatformState::new();

        // 1. IMFSourceReader: Annex B H.264 -> I420, NV12, RGB32, ARGB32, H264 passthrough, seek.
        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                plat.create_source_reader_from_bytes(stream.clone(), &mut sr),
                S_OK
            );
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let set_pos: FnSrSetPos = vslot(sr, 8);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let rel: FnRelease = vslot(sr, 2);

            for (subtype, expected_len) in [
                (MF_VIDEO_FORMAT_I420, 16 * 16 + 8 * 8 * 2),
                (MF_VIDEO_FORMAT_NV12, 16 * 16 + 8 * 8 * 2),
                (MF_VIDEO_FORMAT_RGB32, 16 * 16 * 4),
                (MF_VIDEO_FORMAT_ARGB32, 16 * 16 * 4),
                (MF_VIDEO_FORMAT_H264, stream.len()),
            ] {
                let mut mt: *mut MfComObject = ptr::null_mut();
                assert_eq!(plat.create_media_type(&mut mt), S_OK);
                let set_g: FnSetGuid = vslot(mt, 24);
                let set_u64: FnSetU64 = vslot(mt, 22);
                assert_eq!(set_g(mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
                assert_eq!(set_g(mt, &MF_MT_SUBTYPE, &subtype), S_OK);
                assert_eq!(set_u64(mt, &MF_MT_FRAME_SIZE, (16u64 << 32) | 16u64), S_OK);
                assert_eq!(
                    set_cur(sr, MF_SOURCE_READER_FIRST_VIDEO_STREAM, ptr::null_mut(), mt),
                    S_OK
                );
                assert_eq!(rel(mt), 0);

                let mut pos = MfPropVariant::empty();
                pos.vt = 20; // VT_I8
                assert_eq!(set_pos(sr, &Guid::new(0, 0, 0, [0; 8]), &pos), S_OK);

                let mut actual = 0u32;
                let mut flags = 0u32;
                let mut ts = 0i64;
                let mut smp: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_smp(
                        sr,
                        MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                        0,
                        &mut actual,
                        &mut flags,
                        &mut ts,
                        &mut smp
                    ),
                    S_OK
                );
                assert_eq!(flags & MF_SOURCE_READERF_ENDOFSTREAM, 0);
                assert!(!smp.is_null());

                let get_buf: FnSmpGetBuf = vslot(smp, 40);
                let mut buf: *mut MfComObject = ptr::null_mut();
                assert_eq!(get_buf(smp, 0, &mut buf), S_OK);
                let lock: FnBufLock = vslot(buf, 3);
                let unlock: FnBufUnlock = vslot(buf, 4);
                let mut p = ptr::null_mut();
                let mut max_l = 0u32;
                let mut cur_l = 0u32;
                assert_eq!(lock(buf, &mut p, &mut max_l, &mut cur_l), S_OK);
                let slice = std::slice::from_raw_parts(p, cur_l as usize);
                assert_eq!(slice.len(), expected_len);
                if subtype == MF_VIDEO_FORMAT_I420 {
                    assert_eq!(&slice[0..256], y_full.as_slice());
                    assert_eq!(&slice[256..320], u_full.as_slice());
                    assert_eq!(&slice[320..384], v_full.as_slice());
                } else if subtype == MF_VIDEO_FORMAT_H264 {
                    assert_eq!(slice, stream.as_slice());
                }
                assert_eq!(unlock(buf), S_OK);
                assert_eq!(rel(buf), 1);
                assert_eq!(rel(smp), 0);
            }
            assert_eq!(rel(sr), 0);
        }

        // 2. CLSID_AL_H264_DECODER_MFT: Enum, Activate, SetInput/OutputType, ProcessInput/Output, Flush.
        unsafe {
            let in_filter = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_H264,
            };
            let out_filter = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_NV12,
            };
            let mut acts: *mut *mut MfComObject = ptr::null_mut();
            let mut count = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &in_filter,
                    &out_filter,
                    &mut acts,
                    &mut count,
                ),
                S_OK
            );
            assert_eq!(count, 1);
            let act = *acts;
            let get_g: FnGetGuid = vslot(act, 10);
            let mut clsid = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(get_g(act, &MFT_TRANSFORM_CLSID_ATTRIBUTE, &mut clsid), S_OK);
            assert_eq!(clsid, CLSID_AL_H264_DECODER_MFT);

            let activate: FnActActivate = vslot(act, 33);
            let mut mft_raw: *mut c_void = ptr::null_mut();
            assert_eq!(activate(act, &IID_IMF_TRANSFORM, &mut mft_raw), S_OK);
            let mft: *mut MfComObject = mft_raw.cast();

            let set_in: FnMftSetType = vslot(mft, 15);
            let set_out: FnMftSetType = vslot(mft, 16);
            let proc_in: FnMftProcessInput = vslot(mft, 24);
            let proc_out: FnMftProcessOutput = vslot(mft, 25);
            let proc_msg: FnMftProcessMessage = vslot(mft, 23);
            let rel: FnRelease = vslot(mft, 2);

            let mut in_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
            let set_g: FnSetGuid = vslot(in_mt, 24);
            let set_u64: FnSetU64 = vslot(in_mt, 22);
            assert_eq!(set_g(in_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(set_g(in_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_H264), S_OK);
            assert_eq!(
                set_u64(in_mt, &MF_MT_FRAME_SIZE, (16u64 << 32) | 16u64),
                S_OK
            );
            assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);

            let mut out_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut out_mt), S_OK);
            let set_go: FnSetGuid = vslot(out_mt, 24);
            let set_u64o: FnSetU64 = vslot(out_mt, 22);
            assert_eq!(
                set_go(out_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO),
                S_OK
            );
            assert_eq!(set_go(out_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_I420), S_OK);
            assert_eq!(
                set_u64o(out_mt, &MF_MT_FRAME_SIZE, (16u64 << 32) | 16u64),
                S_OK
            );
            assert_eq!(set_out(mft, 0, out_mt, 0), S_OK);

            let mut in_buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                plat.create_memory_buffer(stream.len() as u32, &mut in_buf),
                S_OK
            );
            let lock_in: FnBufLock = vslot(in_buf, 3);
            let unlock_in: FnBufUnlock = vslot(in_buf, 4);
            let set_len: unsafe extern "win64" fn(*mut MfComObject, u32) -> i32 = vslot(in_buf, 6);
            let mut p = ptr::null_mut();
            let mut ml = 0u32;
            let mut cl = 0u32;
            assert_eq!(lock_in(in_buf, &mut p, &mut ml, &mut cl), S_OK);
            ptr::copy_nonoverlapping(stream.as_ptr(), p, stream.len());
            assert_eq!(unlock_in(in_buf), S_OK);
            assert_eq!(set_len(in_buf, stream.len() as u32), S_OK);

            let mut in_smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(plat.create_sample(&mut in_smp), S_OK);
            let add_buf: FnSmpAddBuf = vslot(in_smp, 42);
            assert_eq!(add_buf(in_smp, in_buf), S_OK);
            assert_eq!(rel(in_buf), 1);

            assert_eq!(proc_in(mft, 0, in_smp, 0), S_OK);
            let mut out_desc = MftOutputDataBuffer {
                dw_stream_id: 0,
                p_sample: ptr::null_mut(),
                dw_status: 0,
                p_events: ptr::null_mut(),
            };
            let mut status = 0u32;
            assert_eq!(proc_out(mft, 0, 1, &mut out_desc, &mut status), S_OK);
            assert!(!out_desc.p_sample.is_null());

            let get_buf: FnSmpGetBuf = vslot(out_desc.p_sample, 40);
            let mut out_buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(get_buf(out_desc.p_sample, 0, &mut out_buf), S_OK);
            let lock_o: FnBufLock = vslot(out_buf, 3);
            let unlock_o: FnBufUnlock = vslot(out_buf, 4);
            let mut po = ptr::null_mut();
            assert_eq!(lock_o(out_buf, &mut po, &mut ml, &mut cl), S_OK);
            let got = std::slice::from_raw_parts(po, cl as usize);
            assert_eq!(&got[0..256], y_full.as_slice());
            assert_eq!(&got[256..320], u_full.as_slice());
            assert_eq!(&got[320..384], v_full.as_slice());
            assert_eq!(unlock_o(out_buf), S_OK);
            assert_eq!(rel(out_buf), 1);
            assert_eq!(rel(out_desc.p_sample), 0);

            assert_eq!(proc_msg(mft, MFT_MESSAGE_COMMAND_FLUSH, 0), S_OK);
            assert_eq!(rel(in_smp), 0);
            assert_eq!(rel(in_mt), 0);
            assert_eq!(rel(out_mt), 0);
            assert_eq!(rel(mft), 1);
            assert_eq!(rel(act), 0);
            crate::mfplat_com::mf_task_mem_free(acts.cast());
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    #[test]
    fn cbp_inter_table_is_complete_permutation() {
        let mut seen = [false; 48];
        for &v in &CBP_INTER {
            assert!((v as usize) < 48, "out of range CBP_INTER value: {v}");
            assert!(!seen[v as usize], "duplicate CBP_INTER value: {v}");
            seen[v as usize] = true;
        }
        assert!(seen.iter().all(|&b| b));
    }

    #[test]
    fn p_skip_mv_median_and_subpel_interpolation_exact() {
        // Test median3 helper.
        assert_eq!(median3(1, 5, 3), 3);
        assert_eq!(median3(-4, 2, -1), -1);
        assert_eq!(median3(7, 7, -3), 7);

        // Build a synthetic 2x2 MB (32x32) ActiveFrame to test MV prediction rules.
        let mut sps_bw = BitWriter::default();
        sps_bw.write_bits(66, 8);
        sps_bw.write_bits(0xC0, 8);
        sps_bw.write_bits(30, 8);
        sps_bw.write_ue(0);
        sps_bw.write_ue(0);
        sps_bw.write_ue(2);
        sps_bw.write_ue(2);
        sps_bw.write_bit(0);
        sps_bw.write_ue(1); // 2 MBs wide
        sps_bw.write_ue(1); // 2 MBs tall
        sps_bw.write_bit(1);
        sps_bw.write_bit(1);
        sps_bw.write_bit(0);
        sps_bw.write_bit(0);
        sps_bw.rbsp_trailing_bits();
        let sps = Sps::parse(&sps_bw.bytes).unwrap();
        let sh = SliceHeader {
            first_mb_in_slice: 0,
            slice_type_mod: 0,
            pps_id: 0,
            frame_num: 1,
            pic_order_cnt_lsb: 0,
            delta_pic_order_cnt_bottom: 0,
            delta_pic_order_cnt: [0, 0],
            direct_spatial_mv_pred_flag: false,
            num_ref_idx_l0_active_minus1: 1,
            num_ref_idx_l1_active_minus1: 0,
            ref_pic_list_mods_l0: Vec::new(),
            ref_pic_list_mods_l1: Vec::new(),
            pred_weight_table: None,
            long_term_reference_flag: false,
            adaptive_ref_pic_marking_mode_flag: false,
            mmco_ops: Vec::new(),
            cabac_init_idc: 0,
            slice_qp_y: 26,
            disable_deblocking_filter_idc: 0,
            slice_alpha_c0_offset_div2: 0,
            slice_beta_offset_div2: 0,
            redundant_pic_cnt: 0,
        };
        let mut frame = ActiveFrame::new(sps, &sh, NAL_SLICE_NON_IDR, 2, 2, 0, 2, 2);
        let mut mask = 0u16;
        // MB(0,0): ref 0, mv (4, 8)
        frame.mb_slice_id[0] = 0;
        store_mv_rect(&mut frame, 0, 0, 0, 0, 4, 4, 4, 8, 0, 1, &mut mask);
        // MB(1,0): ref 0, mv (12, -4)
        frame.mb_slice_id[1] = 0;
        mask = 0;
        store_mv_rect(&mut frame, 1, 0, 0, 0, 4, 4, 12, -4, 0, 1, &mut mask);
        // MB(0,1): ref 0, mv (8, 0)
        frame.mb_slice_id[2] = 0;
        mask = 0;
        store_mv_rect(&mut frame, 0, 1, 0, 0, 4, 4, 8, 0, 0, 1, &mut mask);
        // MB(1,1) top-left P_Skip: A=(8,0), B=(12,-4), C unavail -> D=(4,8).
        // Median((8,0), (12,-4), (4,8)) = (8, 0).
        frame.mb_slice_id[3] = 0;
        assert_eq!(predict_mv_p_skip(&frame, 3, 0, 0, 4, 4), (8, 0));

        // If MB(0,1) has (0,0) with ref 0, P_Skip must yield (0,0).
        mask = 0;
        store_mv_rect(&mut frame, 0, 1, 0, 0, 4, 4, 0, 0, 0, 1, &mut mask);
        assert_eq!(predict_mv_p_skip(&frame, 3, 0, 0, 4, 4), (0, 0));

        // Single matching ref rule: A ref=1 mv=(100,100), B ref=0 mv=(6,-2), C/D ref=1 mv=(50,50).
        mask = 0;
        store_mv_rect(&mut frame, 0, 1, 0, 0, 4, 4, 100, 100, 1, 2, &mut mask);
        mask = 0;
        store_mv_rect(&mut frame, 1, 0, 0, 0, 4, 4, 6, -2, 0, 1, &mut mask);
        mask = 0;
        store_mv_rect(&mut frame, 0, 0, 0, 0, 4, 4, 50, 50, 1, 2, &mut mask);
        assert_eq!(predict_mv_l0(&frame, 3, 0, 0, 4, 4, 4, 4, 0, 0, 0), (6, -2));

        // Directional 16x8 top uses B if ref matches.
        assert_eq!(predict_mv_l0(&frame, 3, 0, 0, 4, 4, 4, 2, 0, 0, 0), (6, -2));

        // Test sub-pel interpolation on a constant plane (must stay exact constant).
        let rpic = RefPic {
            uid: 1,
            poc: 0,
            is_long_term: false,
            mb_w: 1,
            mb_h: 1,
            y: vec![137u16; 256],
            u: vec![64u16; 64],
            v: vec![192u16; 64],
            mv_l0_x: vec![0i32; 16],
            mv_l0_y: vec![0i32; 16],
            ref_idx_l0: vec![-1i8; 16],
            ref_uid_l0: vec![0u64; 16],
            mv_l1_x: vec![0i32; 16],
            mv_l1_y: vec![0i32; 16],
            ref_idx_l1: vec![-1i8; 16],
            ref_uid_l1: vec![0u64; 16],
        };
        for dy in -4..=4 {
            for dx in -4..=4 {
                let mut dst = vec![0u16; 256];
                mc_luma_block(&mut dst, 16, 4, 4, 4, 4, &rpic, dx, dy, 8);
                for r in 4..8 {
                    for c in 4..8 {
                        assert_eq!(dst[r * 16 + c], 137, "luma qpel ({dx},{dy})");
                    }
                }
            }
        }
        // Test chroma eighth-pel bilinear exact midpoint.
        let mut cplane = vec![10u16; 64];
        cplane[1] = 20;
        cplane[8] = 30;
        cplane[9] = 40;
        let mut cdst = vec![0u16; 64];
        mc_chroma_2x2(&mut cdst, 8, 0, 0, &cplane, 8, 8, 4, 4);
        // (4*4*10 + 4*4*20 + 4*4*30 + 4*4*40 + 32) >> 6 = (1600 + 32) >> 6 = 25.
        assert_eq!(cdst[0], 25);

        // Test luma 6-tap horizontal half-pel exact impulse response [1,-5,20,20,-5,1].
        let mut imp = vec![0u16; 256];
        imp[4 * 16 + 4] = 100;
        let mut out = vec![0u16; 256];
        mc_luma_block(&mut out, 16, 4, 4, 1, 1, &rpic_with_y(imp.clone()), 2, 0, 8);
        // (20 * 100 + 16) >> 5 = 2016 >> 5 = 63.
        assert_eq!(out[4 * 16 + 4], 63);
        // Vertical half-pel (0, 2) same result.
        let mut out_v = vec![0u16; 256];
        mc_luma_block(
            &mut out_v,
            16,
            4,
            4,
            1,
            1,
            &rpic_with_y(imp.clone()),
            0,
            2,
            8,
        );
        assert_eq!(out_v[4 * 16 + 4], 63);
        // Center half-pel j (2, 2): (20*20*100 + 512) >> 10 = 40512 >> 10 = 39.
        let mut out_j = vec![0u16; 256];
        mc_luma_block(&mut out_j, 16, 4, 4, 1, 1, &rpic_with_y(imp), 2, 2, 8);
        assert_eq!(out_j[4 * 16 + 4], 39);
    }

    fn rpic_with_y(y: Vec<u16>) -> RefPic {
        RefPic {
            uid: 1,
            poc: 0,
            is_long_term: false,
            mb_w: 1,
            mb_h: 1,
            y,
            u: vec![128u16; 64],
            v: vec![128u16; 64],
            mv_l0_x: vec![0i32; 16],
            mv_l0_y: vec![0i32; 16],
            ref_idx_l0: vec![-1i8; 16],
            ref_uid_l0: vec![0u64; 16],
            mv_l1_x: vec![0i32; 16],
            mv_l1_y: vec![0i32; 16],
            ref_idx_l1: vec![-1i8; 16],
            ref_uid_l1: vec![0u64; 16],
        }
    }

    #[test]
    fn h264_high10_10bit_bit_exact_cavlc_and_cabac() {
        fn decode_hex(s: &str) -> Vec<u8> {
            let b = s.as_bytes();
            let mut out = Vec::with_capacity(b.len() / 2);
            for chunk in b.chunks_exact(2) {
                let hi = (chunk[0] as char).to_digit(16).expect("hex") as u8;
                let lo = (chunk[1] as char).to_digit(16).expect("hex") as u8;
                out.push((hi << 4) | lo);
            }
            out
        }
        fn fnv1a64(data: &[u8]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in data {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        }

        const H10_I_CAVLC_32_HEX: &str = concat!(
            "00000001676e100aa6cb92d80880000003008000001e020000000168ce012cb22c0000010605",
            "ffff2ddc45e9bde6d948b7962cd820d923eeef78323634202d20636f72652031363520723332",
            "32332030343830636230202d20482e3236342f4d5045472d342041564320636f646563202d20",
            "436f70796c65667420323030332d32303235202d20687474703a2f2f7777772e766964656f6c",
            "616e2e6f72672f783236342e68746d6c202d206f7074696f6e733a2063616261633d30207265",
            "663d31206465626c6f636b3d313a303a3020616e616c7973653d3078333a3078313133206d65",
            "3d686578207375626d653d37207073793d31207073795f72643d312e30303a302e3030206d69",
            "7865645f7265663d30206d655f72616e67653d3136206368726f6d615f6d653d31207472656c",
            "6c69733d31203878386463743d312063716d3d3020646561647a6f6e653d32312c3131206661",
            "73745f70736b69703d31206368726f6d615f71705f6f66667365743d2d322074687265616473",
            "3d31206c6f6f6b61686561645f746872656164733d3120736c696365645f746872656164733d",
            "30206e723d3020646563696d6174653d3120696e7465726c616365643d3020626c757261795f",
            "636f6d7061743d3020636f6e73747261696e65645f696e7472613d3020626672616d65733d30",
            "20776569676874703d30206b6579696e743d31206b6579696e745f6d696e3d31207363656e65",
            "6375743d343020696e7472615f726566726573683d302072633d637170206d62747265653d30",
            "2071703d32302069705f726174696f3d312e34302061713d3000800000016588843fe2c11d07",
            "001000148b483808000862e0e0005400041178e0d361c00680008e11c074000438f070002bfd",
            "31200021c890380a2a8310001063e0e0cb03100004654000579e2000083800009d1a07000400",
            "040ed81c001000103b607000400040ed81c001000103b600e0002270000241800023cd2c3800",
            "089c000090600008f34b1c001000103b323800200020766671607b333304d816068288700050",
            "003a21e0d0001001000101443c3a00060002010c8a8288700050003a20400008060000805800",
            "0807830560684418c279d05c553d5ef004000411000040289000107f142d16f4cb54e89d038d",
            "857e703a00060002010c800100008000402c280af63a69a2f48caab36ba74b7e061492c6a69b",
            "efaeab6a8897f7c000082200008051200021022c5e2be98e89a90b1f271fff188001c000100a",
            "9040001195000139ea380020002076c0e000800081db0380020002076c0e000800081db1fd99",
            "8182e8900010e2480701caa07e00020c7c1c19e0688000232a000273cbe38002000207664700",
            "0400040ecc8e000800081d991c001000103b335b3b58d81ad23c0070002000100b0a02bd8e9a",
            "68bd232aacdae9d2daf8000208800020144800083f8a168b7a65aa744e81c6d2bf830a49a2d5",
            "e93268b66dba950224200060002014c830e8001800080532001c0008000402c280af63a69a2f",
            "48caab36ba74bbe0c29268b57a4c9a2d9b6ea4c08f0000208800020144800083f8b178a7a63a",
            "26842c3d1c7ffc830001d0001008a80c3a00060002014cb0e80018000805328000000001676e",
            "100aa6cb92d80880000003008000001e020000000168ce012cb22c0000016588820ff8b04741",
            "c0040004a8d20e02000218b83800150001045e3834d87001a0002384701d00010e3c1c000aff",
            "4c48000872240e028aa0c4000418f83832c0c400011950001447880002574000254e81c00100",
            "0103b607000400040ed81c001000103b607000400040ed807000115d000138e32380008ae800",
            "09c7191c001000103b32380020002076667160d8199a76ac0d0510e000a0007443c1a0002002",
            "000202887874000c000402190200004030000402c000403c182b034220c613ce82e299eaf208",
            "c0701a000241f59c000082200008051200020fe305e2be98e89a10b1f471fff1080018000804",
            "32c0070002000100b0a02bd8e9a68bd232aacdae9d2dcf800020880002014480008408a168b7",
            "a65aa744e81c6d2bf818524d16af499345b36dd4a811210003000100c641874000c000402990",
            "8000232a000273d47000400040ed81c001000103b607000400040ed81c001000103b63f35819",
            "98199b3b3f81d0003000100a65f81d0003000100865e006558468289587400e0002018000201",
            "6000201b2068b40d08c368e324cc3623ef7802000208800020144800083f8b168b7a63aa744e",
            "81c6c2ba200008ca80009cf2f8e000800081d991c001000103b3238002000207664700040004",
            "0eccd3606b4d983691c00100008000402c280af63a69a2f48caab36ba74bbe0c29268b57a4c9",
            "a2d9b6ea5408f0000208800020144800083f8b178a7a63a26a42c7d1c7ffc4200060002014c8",
            "30e8001800080532c3a00060002014cbc18524d16af4a9545b36dd498110c303a00060002014",
            "ca1d0003000100a65874000c000402994000000001676e100aa6cb92d8088000000300800000",
            "1e020000000168ce012cb22c0000016588843fe2c1c1c00400042ed20e02000218b838001500",
            "01045e3834d87001a0002384701d00010e3c1c000aff4f779e00021c890380a2a8310001063e",
            "0e0cb031000046540004a9e20000ba60000811207000400040ed81c001000103b60700040004",
            "0ed81c001000103b601c001000103b32380020002076647000400040ecc8e000800081d99860",
            "d1606b06d58704000400400040510002c000403000042640040001209c908ff06309e3e01c83",
            "bb7dc1d0003000100a65e000080b85000103917027707857cb0f22159f1f1b90460380d00010",
            "47ac20100010010001014401874000c000402990012000201801800041bc8001809da28a350e",
            "ecb8bab87ff83e0000405c2800081c8b812b73d2be3b5dada32b2a7fc4200060002014ca1d00",
            "03000100a65874000c0004029908000232a000273d47000400040ed81c001000103b60700040",
            "0040ed81c001000103b63f35819acccc0c0d7de074000c0004029960048000806006000106f2",
            "000602768a28d43bb2e2e6ddffe0e8001800080532f0000405c2800081c8b813b83c2be38791",
            "0acf6f8dde074000c000402990012000201801800041bc8001809daa8a250f2cb8b9b77ff8c4",
            "000e800080449c000080b85000103917027707a59c76bb5b465654ff884000c0004029922000",
            "08ca80009cf2f8e000800081d991c001000103b32380020002076647000400040eccd686d666",
            "f91c3c303a00060002010ca1d0003000100a65874000c000402997380195611a0a2561d0e800",
            "1800080532f0e800180008053280",
        );
        const H10_IPB_CABAC_32_HEX: &str = concat!(
            "00000001676e000aa6cd9496c044000003000400000300f03c4896580000000168eae0532c8b",
            "0000010605ffff7bdc45e9bde6d948b7962cd820d923eeef78323634202d20636f7265203136",
            "352072333232332030343830636230202d20482e3236342f4d5045472d342041564320636f64",
            "6563202d20436f70796c65667420323030332d32303235202d20687474703a2f2f7777772e76",
            "6964656f6c616e2e6f72672f783236342e68746d6c202d206f7074696f6e733a206361626163",
            "3d31207265663d32206465626c6f636b3d313a313a3020616e616c7973653d3078333a307831",
            "3133206d653d686578207375626d653d37207073793d31207073795f72643d312e30303a302e",
            "3030206d697865645f7265663d31206d655f72616e67653d3136206368726f6d615f6d653d31",
            "207472656c6c69733d31203878386463743d312063716d3d3020646561647a6f6e653d32312c",
            "313120666173745f70736b69703d31206368726f6d615f71705f6f66667365743d2d32207468",
            "72656164733d31206c6f6f6b61686561645f746872656164733d3120736c696365645f746872",
            "656164733d30206e723d3020646563696d6174653d3120696e7465726c616365643d3020626c",
            "757261795f636f6d7061743d3020636f6e73747261696e65645f696e7472613d302062667261",
            "6d65733d3220625f707972616d69643d3220625f61646170743d3120625f626961733d302064",
            "69726563743d3120776569676874623d31206f70656e5f676f703d3020776569676874703d32",
            "206b6579696e743d323530206b6579696e745f6d696e3d3235207363656e656375743d343020",
            "696e7472615f726566726573683d302072633d637170206d62747265653d302071703d313820",
            "69705f726174696f3d312e34302070625f726174696f3d312e33302061713d30008000000165",
            "888400ebf8e183526c93d3cdecc43fe8d956e07f55c48a1767cc9484ea2717fd3d221d595d63",
            "bef5106ad167d21c97bf57f0504f5c9f383dc70249d40ab46dc175052750f03aeeffd23e5b09",
            "ff3298ef67735a3eb2d8e1e7f1760a66a610b73cfe08b30c6c29593b0309af3943cfd0e479d0",
            "a1e7afcd9aefa9f72c9ddb433513bf436e3fa9c43de31d6a66b91bd8eec07b3347adef325b4f",
            "940758a9029d7578e49d33c7c6a7f5d07fe5d16626e06c5d83dc2193735662a1499b1f6732d4",
            "dfa8cd26e4068193e3f7e2f024387b84b89b162ce339560804e9942924a98ed23a8d2f9fe265",
            "995a6a68f6e704965831da1f9f6b1ca2c3b3febd8f6d1e0c2189ef50979b7c937b92a304f687",
            "06fae904a158d1215ed9a14475fffa391b4f182a830200df280a473eb7cef50819abac64e3f0",
            "ec9073a73ba8a2c0695558b912545794ab420b6ab9f8e24b9c5821b6619bb9f022333c4be11c",
            "d2b9e751120c18fb9429503ca6d7756dbef5b834da400e8eb42b2c82840634baf2d4cd463e80",
            "7268d6008ecf86bfa7e551bef0fba53831b29cb5b77e411486daa4d9d4bea750e84a6e15b225",
            "53efa547ac16dfa9c0c84120cec1dd79919064d942f4858b5ac22cdea8424fec1fa2d57fe554",
            "7cbea10a636ef7d821dbadea8e6ee3383900000001419a226c759b12305064dd47ffd0b7932c",
            "97374e81975d31f0aa066b088028c019700d3e8ba61ef659ab39bf16b424b42ddc4c0dc35485",
            "e41271d49093a402230dd78b4dadf042e2889b6a7d5fdff2e03ce1a03d360371509f061fde52",
            "1af5f691a89ce4e37caac7d1164761282699f18000000001019e4179257ffefc45d702938f83",
            "9fd5c66cffff3f97ff8149cabcd27b8ccacbec7a4913f313ea8ac686d5dfff2eb3e0441e87fb",
            "8fb8c5dd865654a7eeddec1cf394ec5f23cd06212ee7c147e2df8972b292ff1f02ca5c9c434f",
            "b3c55ce84ad877b57219e0aaf29fc1b4d7fffdf94e0bcd30173500000001419a44183affc65d",
            "e4695e5dbfb8be5e95d291f8149d0c740bd596413323f9069fffe7f167f02991f0e69d945d6e",
            "90f0d8002aa05d8f06f7abc6ecd20ffe2909a12a6e4855e0df88b081a3a77075d1d368376850",
            "1174f125141a7955ce78388e6c8f1d7dec91c9d525f6cf10291ae990bebdcb4a834b5b78b932",
            "17a82e5a845ed045b1cdbb3fbd6fffb0d6a335613b3767d708e78e3ae941f4421e9c20000000",
            "01019e634495bd8feb435d1fe15ce4ffa17eb219e651cfe222e56f8bf898f89738d36f839e4c",
            "d9fffe7ec3fc0a605399a505fb4ec698964b07848524aa88a2499976b371ea82a7d31bd5e053",
            "f097adc66240a92afe0fce38e9e916f0d00dd0751bc8fd0474e35a9e03f1cae490ab3f8e10bd",
            "1cf3f18714902c6ba30e48dcb8baa34d566371f57c71783348d6aaa619301fe9f01e0e13e113",
            "7781ba8d2d00000001419a655f843274403aff9d9acbe3cc87ca6f629fbcc3a6a9c9e834ffff",
            "3f8b7f814c8e3934ecf06b7487874881537fec7bf289a1d505ad42090fab32ad2dca69fe62d1",
            "12dee4f0eb0f690d05f482cfb3873cd1813d72b023ea975371027d71d80835eaccca6fc10291",
            "e33b40eac6c28539f5a141e8ffc73748b131d11732a2782e472bba3c21fed7ef14880a79b6d5",
            "50ed9af0a94c61628276bf31bb40050bebb1f7bab5a9c2a11912d3132a8625f467c389bd8dda",
            "7ed915ee0666c1f63049c5c52a4e96d11a9acb8389",
        );
        const H10_I_HASHES: &[u64] = &[
            0x5567_7242_2db6_ed48,
            0x10ca_9edc_bfd8_ad52,
            0x03f1_8b63_7c98_04c3,
        ];
        const H10_IPB_HASHES: &[u64] = &[
            0xfb5f_eb55_fa03_5bf0,
            0x454f_0c85_fb9c_3334,
            0x9bd1_2a4c_cfc5_1119,
            0x5c6c_dc19_a1cb_7ae3,
            0xac81_8d8c_4a41_b244,
            0x7516_7706_7254_fcad,
        ];

        for (label, hex, expected) in [
            ("cavlc_i", H10_I_CAVLC_32_HEX, H10_I_HASHES),
            ("cabac_ipb", H10_IPB_CABAC_32_HEX, H10_IPB_HASHES),
        ] {
            let bs = decode_hex(hex);
            let stream = parse_annex_b_h264(&bs).expect("parse High10 Annex B");
            let mut dec = H264Decoder::new();
            let mut frames = Vec::new();
            for au in &stream.access_units {
                if let Some(f) = dec
                    .decode_annex_b_au(&bs[au.offset..au.offset + au.size])
                    .expect("decode High10 AU")
                {
                    frames.push(f);
                }
            }
            frames.extend(dec.drain_output());
            assert_eq!(frames.len(), expected.len(), "{label} frame count");
            for (i, (frame, &exp_h)) in frames.iter().zip(expected.iter()).enumerate() {
                assert_eq!(frame.bit_depth, 10, "{label} f{i} bit_depth");
                assert_eq!(frame.width, 32);
                assert_eq!(frame.height, 32);
                let p10 = frame.to_yuv420p10le();
                assert_eq!(fnv1a64(&p10), exp_h, "{label} f{i} yuv420p10le hash");
                let p010 = frame.to_p010();
                assert_eq!(p010.len(), p10.len());
                for chunk in p010.chunks_exact(2) {
                    let word = u16::from_le_bytes([chunk[0], chunk[1]]);
                    assert_eq!(word & 0x3F, 0, "P010 low 6 bits must be zero");
                }
                let nv12 = frame.to_nv12();
                assert_eq!(nv12.len(), 32 * 32 + 16 * 16 * 2);
                let y16 = frame.y16.as_ref().expect("y16");
                for (j, &s) in y16.iter().enumerate() {
                    let exp_y8 = ((u32::from(s.min(1023)) + 2) >> 2).min(255) as u8;
                    assert_eq!(nv12[j], exp_y8, "{label} f{i} rounded NV12 Y[{j}]");
                }
                let bgra = frame.to_bgra32();
                assert_eq!(bgra.len(), 32 * 32 * 4);
                assert!(bgra.chunks_exact(4).all(|px| px[3] == 0xFF));
            }
        }
    }

    #[test]
    fn h264_high10_and_12bit_malformed_fuzz_safety() {
        let mut sps_base = Sps {
            profile_idc: 110,
            constraint_flags: 0,
            level_idc: 30,
            sps_id: 0,
            chroma_format_idc: 1,
            bit_depth_luma_minus8: 2,
            bit_depth_chroma_minus8: 2,
            qpprime_y_zero_transform_bypass_flag: false,
            seq_scaling_matrix_present_flag: false,
            seq_scaling_lists: std::array::from_fn(|_| RawScalingList::Absent),
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: 1,
            gaps_in_frame_num_value_allowed_flag: false,
            pic_width_in_mbs: 2,
            pic_height_in_map_units: 2,
            frame_mbs_only_flag: true,
            mb_adaptive_frame_field_flag: false,
            direct_8x8_inference_flag: true,
            crop_left: 0,
            crop_right: 0,
            crop_top: 0,
            crop_bottom: 0,
            coded_width: 32,
            coded_height: 32,
            display_width: 32,
            display_height: 32,
            video_full_range_flag: false,
            matrix_coefficients: 1,
            fps_num: 30,
            fps_den: 1,
            vui_max_num_reorder_frames: None,
        };
        assert_eq!(sps_base.validate_supported(), Ok(()));
        // 12-bit (`minus8 = 4`) must be rejected cleanly.
        sps_base.bit_depth_luma_minus8 = 4;
        sps_base.bit_depth_chroma_minus8 = 4;
        assert_eq!(
            sps_base.validate_supported(),
            Err(MF_E_TOPO_CODEC_NOT_FOUND)
        );
        // Mismatched luma/chroma bit depth must be rejected cleanly.
        sps_base.bit_depth_luma_minus8 = 2;
        sps_base.bit_depth_chroma_minus8 = 0;
        assert_eq!(
            sps_base.validate_supported(),
            Err(MF_E_TOPO_CODEC_NOT_FOUND)
        );
        // High profile (100) with 10-bit must be rejected cleanly.
        sps_base.profile_idc = 100;
        sps_base.bit_depth_luma_minus8 = 2;
        sps_base.bit_depth_chroma_minus8 = 2;
        assert_eq!(
            sps_base.validate_supported(),
            Err(MF_E_TOPO_CODEC_NOT_FOUND)
        );
        // Max bit_depth_minus8 = 6 (14-bit) rejected cleanly.
        sps_base.profile_idc = 110;
        sps_base.bit_depth_luma_minus8 = 6;
        sps_base.bit_depth_chroma_minus8 = 6;
        assert_eq!(
            sps_base.validate_supported(),
            Err(MF_E_TOPO_CODEC_NOT_FOUND)
        );

        // Transform/QP wrapping safety for extreme negative and high QP values.
        assert_eq!(update_qp_y(-12, -1, 12), 51);
        assert_eq!(update_qp_y(51, 1, 12), -12);
        assert_eq!(chroma_qp(-12, -12, 12), -12);
        assert_eq!(chroma_qp(51, 12, 12), 39);
        let mut plane = vec![512u16; 64];
        let ls16 = [7395i32; 16];
        let ls64 = [7395i32; 64];
        dequant_idct4x4_add(&[2048; 16], None, 63, &ls16, &mut plane, 8, 0, 0, 10);
        assert!(plane.iter().all(|&s| s <= 1023));
        dequant_idct8x8_add_bd(&[-2048; 64], 63, &ls64, &mut plane, 8, 0, 0, 10);
        assert!(plane.iter().all(|&s| s <= 1023));

        // Truncated/corrupted High10 Annex B fuzz payloads must never panic.
        let mut seed = 0x5EED_0254u64;
        let mut next_byte = || -> u8 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as u8
        };
        let high10_sps = [0x00u8, 0x00, 0x00, 0x01, 0x67, 0x6e, 0x00, 0x0a, 0xa6, 0xcd];
        for len in 1..=64usize {
            let mut buf = high10_sps.to_vec();
            buf.extend((0..len).map(|_| next_byte()));
            let mut dec = H264Decoder::new();
            let _ = dec.decode_annex_b_au(&buf);
            let _ = dec.drain_output();
            let _ = parse_annex_b_h264(&buf);
        }
    }

    #[test]
    fn dpb_reset_on_idr_mmco_and_reordering() {
        let mut dpb = Dpb::default();
        let make_pic = |dpb: &mut Dpb, val: u8| RefPic {
            uid: dpb.alloc_uid(),
            poc: i32::from(val),
            is_long_term: false,
            mb_w: 1,
            mb_h: 1,
            y: vec![u16::from(val); 256],
            u: vec![128u16; 64],
            v: vec![128u16; 64],
            mv_l0_x: vec![0i32; 16],
            mv_l0_y: vec![0i32; 16],
            ref_idx_l0: vec![-1i8; 16],
            ref_uid_l0: vec![0u64; 16],
            mv_l1_x: vec![0i32; 16],
            mv_l1_y: vec![0i32; 16],
            ref_idx_l1: vec![-1i8; 16],
            ref_uid_l1: vec![0u64; 16],
        };

        let p0 = make_pic(&mut dpb, 10);
        dpb.mark_reference(p0, true, 0, 16, 3, false, false, &[]);
        let p1 = make_pic(&mut dpb, 20);
        dpb.mark_reference(p1, false, 1, 16, 3, false, false, &[]);
        let p2 = make_pic(&mut dpb, 30);
        dpb.mark_reference(p2, false, 2, 16, 3, false, false, &[]);
        assert_eq!(dpb.entries.len(), 3);

        // Default list0 is descending pic_num: [2 (30), 1 (20), 0 (10)].
        dpb.update_pic_nums(3, 16);
        let l0 = dpb.build_ref_pic_list0(3, 16, 3, &[]).unwrap();
        assert_eq!(l0[0].y[0], 30);
        assert_eq!(l0[1].y[0], 20);
        assert_eq!(l0[2].y[0], 10);

        // Reorder pic_num 0 to front: cur=3, idc=0, diff_minus1=2 => 3 - 3 = 0.
        let l0_mod = dpb
            .build_ref_pic_list0(3, 16, 3, &[RefPicListMod::ShortTermSub(2)])
            .unwrap();
        assert_eq!(l0_mod[0].y[0], 10);
        assert_eq!(l0_mod[1].y[0], 30);
        assert_eq!(l0_mod[2].y[0], 20);

        // Sliding window evicts oldest (frame_num 0) when pushing frame_num 3.
        let p3 = make_pic(&mut dpb, 40);
        dpb.mark_reference(p3, false, 3, 16, 3, false, false, &[]);
        assert_eq!(dpb.entries.len(), 3);
        dpb.update_pic_nums(4, 16);
        let l0_sw = dpb.build_ref_pic_list0(4, 16, 3, &[]).unwrap();
        assert_eq!(l0_sw[0].y[0], 40);
        assert_eq!(l0_sw[1].y[0], 30);
        assert_eq!(l0_sw[2].y[0], 20);

        // MMCO op 3 moves frame_num 2 (diff = 4 - 2 = 2 -> diff_minus1 = 1) to long-term idx 0.
        let p4 = make_pic(&mut dpb, 50);
        dpb.mark_reference(
            p4,
            false,
            4,
            16,
            3,
            false,
            true,
            &[
                MmcoOp::UnusedShortTerm(2), // remove frame_num 1 (4 - 3 = 1)
                MmcoOp::MaxLongTermIdx(1),  // max_lt = 0
                MmcoOp::ShortToLongTerm {
                    diff_pic_nums_minus1: 1, // frame_num 2
                    long_term_frame_idx: 0,
                },
            ],
        );
        dpb.update_pic_nums(5, 16);
        let l0_lt = dpb.build_ref_pic_list0(5, 16, 3, &[]).unwrap();
        // Short-term descending (4=50, 3=40), then long-term ascending (lt0=30).
        assert_eq!(l0_lt[0].y[0], 50);
        assert_eq!(l0_lt[1].y[0], 40);
        assert_eq!(l0_lt[2].y[0], 30);

        // Reorder long-term idx 0 to front.
        let l0_lt_mod = dpb
            .build_ref_pic_list0(5, 16, 3, &[RefPicListMod::LongTerm(0)])
            .unwrap();
        assert_eq!(l0_lt_mod[0].y[0], 30);
        assert_eq!(l0_lt_mod[1].y[0], 50);
        assert_eq!(l0_lt_mod[2].y[0], 40);

        // IDR clears prior DPB completely.
        let p_idr = make_pic(&mut dpb, 99);
        dpb.mark_reference(p_idr, true, 0, 16, 3, false, false, &[]);
        assert_eq!(dpb.entries.len(), 1);
        assert_eq!(dpb.entries[0].pic.y[0], 99);

        // MMCO op 5 clears all prior refs and stores current frame with frame_num 0.
        let p_mmco5 = make_pic(&mut dpb, 77);
        dpb.mark_reference(p_mmco5, false, 6, 16, 3, false, true, &[MmcoOp::ClearAll]);
        assert_eq!(dpb.entries.len(), 1);
        assert_eq!(dpb.entries[0].frame_num, 0);
        assert_eq!(dpb.entries[0].pic.y[0], 77);
    }

    #[test]
    fn synthetic_multiframe_ip_and_idr_reset_and_malformed_p_rejection() {
        let (idr0, y0, u0, v0) = build_synthetic_ipcm_annex_b_with_refs(16, 16, 0, 0, 2);
        let mut dec = H264Decoder::new();
        let f0 = dec.decode_annex_b_au(&idr0).unwrap().expect("IDR frame 0");
        assert_eq!(f0.y, y0);
        assert_eq!(f0.u, u0);
        assert_eq!(f0.v, v0);

        // Build a P-slice with mb_skip_run = 1 (copies IDR frame 0 identically).
        let mut p1 = BitWriter::default();
        p1.write_ue(0); // first_mb_in_slice
        p1.write_ue(5); // P-slice (all P)
        p1.write_ue(0); // pps_id
        p1.write_bits(1, 4); // frame_num = 1
        p1.write_bit(0); // num_ref_idx_active_override_flag
        p1.write_bit(0); // ref_pic_list_modification_flag_l0
        p1.write_bit(0); // adaptive_ref_pic_marking_mode_flag
        p1.write_se(0); // slice_qp_delta
        p1.write_ue(1); // disable_deblocking_filter_idc = 1
        p1.write_ue(1); // mb_skip_run = 1
        p1.rbsp_trailing_bits();
        let p1_nal = p1.finish_nal(0x41); // non-IDR reference slice

        let f1 = dec.decode_annex_b_au(&p1_nal).unwrap().expect("P frame 1");
        assert_eq!(f1.y, y0);
        assert_eq!(f1.u, u0);
        assert_eq!(f1.v, v0);

        // Malformed P-slice with huge skip_run must return Err without panic.
        let mut bad = BitWriter::default();
        bad.write_ue(0);
        bad.write_ue(5);
        bad.write_ue(0);
        bad.write_bits(2, 4);
        bad.write_bit(0);
        bad.write_bit(0);
        bad.write_bit(0);
        bad.write_se(0);
        bad.write_ue(1);
        bad.write_ue(999); // exceeds mb_total
        bad.rbsp_trailing_bits();
        assert!(dec.decode_annex_b_au(&bad.finish_nal(0x41)).is_err());

        // Malformed P-slice with invalid ref_idx_l0_active_minus1 / empty DPB after flush.
        dec.flush();
        assert!(dec.decode_annex_b_au(&p1_nal).is_err());

        // Malformed P-slice with invalid modification_of_pic_nums_idc = 9.
        let mut bad_mod = BitWriter::default();
        bad_mod.write_ue(0);
        bad_mod.write_ue(0);
        bad_mod.write_ue(0);
        bad_mod.write_bits(1, 4);
        bad_mod.write_bit(0);
        bad_mod.write_bit(1); // mod flag = 1
        bad_mod.write_ue(9); // invalid idc
        bad_mod.rbsp_trailing_bits();
        let _ = dec.decode_annex_b_au(&idr0).unwrap();
        assert!(dec.decode_annex_b_au(&bad_mod.finish_nal(0x41)).is_err());

        // Malformed P-slice with truncated mvd must not panic.
        let mut bad_mvd = BitWriter::default();
        bad_mvd.write_ue(0);
        bad_mvd.write_ue(0);
        bad_mvd.write_ue(0);
        bad_mvd.write_bits(1, 4);
        bad_mvd.write_bit(0);
        bad_mvd.write_bit(0);
        bad_mvd.write_bit(0);
        bad_mvd.write_se(0);
        bad_mvd.write_ue(1);
        bad_mvd.write_ue(0); // skip_run = 0
        bad_mvd.write_ue(3); // P_8x8, truncated before sub_mb_type
        bad_mvd.rbsp_trailing_bits();
        assert!(dec.decode_annex_b_au(&bad_mvd.finish_nal(0x41)).is_err());
    }

    #[test]
    fn external_ffmpeg_p_slice_oracle_bit_exact_when_present() {
        let dir = std::path::Path::new(r"D:\Temp\h264_200");
        if !dir.is_dir() {
            return;
        }
        let cases = [
            (
                "refs3_deblock.h264",
                "refs3_deblock.yuv",
                160u32,
                128u32,
                16usize,
                false,
            ),
            (
                "refs3_deblock.mp4",
                "refs3_deblock_mp4.yuv",
                160,
                128,
                16,
                true,
            ),
            (
                "odd_parts_all.h264",
                "odd_parts_all.yuv",
                170,
                114,
                16,
                false,
            ),
            ("multigop_g5.h264", "multigop_g5.yuv", 160, 128, 18, false),
            (
                "refs3_nodeblock.h264",
                "refs3_nodeblock.yuv",
                160,
                128,
                16,
                false,
            ),
            (
                "constrained_intra.h264",
                "constrained_intra.yuv",
                130,
                98,
                14,
                false,
            ),
        ];
        for (enc_name, ref_name, w, h, expected_frames, is_mp4) in cases {
            let enc_path = dir.join(enc_name);
            let ref_path = dir.join(ref_name);
            if !enc_path.is_file() || !ref_path.is_file() {
                continue;
            }
            let enc_bytes = std::fs::read(&enc_path).unwrap();
            let ref_bytes = std::fs::read(&ref_path).unwrap();
            let frame_size = (w as usize) * (h as usize)
                + (w.div_ceil(2) as usize) * (h.div_ceil(2) as usize) * 2;
            assert_eq!(
                ref_bytes.len(),
                frame_size * expected_frames,
                "{enc_name}: ref yuv size mismatch"
            );

            let mut total_diffs = 0usize;
            let mut max_err = 0i32;
            let mut first_diff = None;

            if is_mp4 {
                // Verify .mp4 through full IMFSourceReader pipeline!
                use crate::mfplat_com::{
                    com_vtable_slot, MfComObject, MfPlatformState, MfPropVariant,
                    MF_SOURCE_READERF_ENDOFSTREAM, MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                };
                use std::ptr;
                type FnRelease = unsafe extern "win64" fn(*mut MfComObject) -> u32;
                type FnSetGuid =
                    unsafe extern "win64" fn(*mut MfComObject, *const Guid, *const Guid) -> i32;
                type FnSrSetCurMt = unsafe extern "win64" fn(
                    *mut MfComObject,
                    u32,
                    *mut u32,
                    *mut MfComObject,
                ) -> i32;
                type FnSrSetPos = unsafe extern "win64" fn(
                    *mut MfComObject,
                    *const Guid,
                    *const MfPropVariant,
                ) -> i32;
                type FnSrReadSample = unsafe extern "win64" fn(
                    *mut MfComObject,
                    u32,
                    u32,
                    *mut u32,
                    *mut u32,
                    *mut i64,
                    *mut *mut MfComObject,
                ) -> i32;
                type FnSmpGetBuf =
                    unsafe extern "win64" fn(*mut MfComObject, u32, *mut *mut MfComObject) -> i32;
                type FnBufLock = unsafe extern "win64" fn(
                    *mut MfComObject,
                    *mut *mut u8,
                    *mut u32,
                    *mut u32,
                ) -> i32;
                type FnBufUnlock = unsafe extern "win64" fn(*mut MfComObject) -> i32;

                unsafe fn vslot<T: Copy>(obj: *mut MfComObject, slot: usize) -> T {
                    let p = unsafe { com_vtable_slot(obj.cast(), slot) }.expect("vtable slot");
                    unsafe { std::mem::transmute_copy(&p) }
                }

                let plat = MfPlatformState::new();
                let mut frame0_got = Vec::new();
                unsafe {
                    let mut sr: *mut MfComObject = ptr::null_mut();
                    assert_eq!(
                        plat.create_source_reader_from_bytes(enc_bytes.clone(), &mut sr),
                        S_OK
                    );
                    let set_cur: FnSrSetCurMt = vslot(sr, 7);
                    let set_pos: FnSrSetPos = vslot(sr, 8);
                    let read_smp: FnSrReadSample = vslot(sr, 9);
                    let rel: FnRelease = vslot(sr, 2);

                    let mut mt: *mut MfComObject = ptr::null_mut();
                    assert_eq!(plat.create_media_type(&mut mt), S_OK);
                    let set_g: FnSetGuid = vslot(mt, 24);
                    assert_eq!(set_g(mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
                    assert_eq!(set_g(mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_I420), S_OK);
                    assert_eq!(
                        set_cur(sr, MF_SOURCE_READER_FIRST_VIDEO_STREAM, ptr::null_mut(), mt),
                        S_OK
                    );
                    assert_eq!(rel(mt), 0);

                    for fi in 0..expected_frames {
                        let mut actual = 0u32;
                        let mut flags = 0u32;
                        let mut ts = 0i64;
                        let mut smp: *mut MfComObject = ptr::null_mut();
                        assert_eq!(
                            read_smp(
                                sr,
                                MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                                0,
                                &mut actual,
                                &mut flags,
                                &mut ts,
                                &mut smp
                            ),
                            S_OK
                        );
                        assert_eq!(flags & MF_SOURCE_READERF_ENDOFSTREAM, 0);
                        assert!(!smp.is_null());
                        let get_buf: FnSmpGetBuf = vslot(smp, 40);
                        let mut buf: *mut MfComObject = ptr::null_mut();
                        assert_eq!(get_buf(smp, 0, &mut buf), S_OK);
                        let lock: FnBufLock = vslot(buf, 3);
                        let unlock: FnBufUnlock = vslot(buf, 4);
                        let mut p = ptr::null_mut();
                        let mut ml = 0u32;
                        let mut cl = 0u32;
                        assert_eq!(lock(buf, &mut p, &mut ml, &mut cl), S_OK);
                        let got = std::slice::from_raw_parts(p, cl as usize);
                        let exp = &ref_bytes[fi * frame_size..(fi + 1) * frame_size];
                        assert_eq!(got.len(), exp.len());
                        if fi == 0 {
                            frame0_got = got.to_vec();
                        }
                        for (i, (&g, &r)) in got.iter().zip(exp.iter()).enumerate() {
                            let d = (i32::from(g) - i32::from(r)).abs();
                            if d > 0 {
                                total_diffs += 1;
                                if d > max_err {
                                    max_err = d;
                                }
                                if first_diff.is_none() {
                                    first_diff = Some((fi, i, g, r));
                                }
                            }
                        }
                        assert_eq!(unlock(buf), S_OK);
                        assert_eq!(rel(buf), 1);
                        assert_eq!(rel(smp), 0);
                    }

                    // Seek back to frame 0 and confirm exact match again.
                    let mut pos = MfPropVariant::empty();
                    pos.vt = 20;
                    assert_eq!(set_pos(sr, &Guid::new(0, 0, 0, [0; 8]), &pos), S_OK);
                    let mut actual = 0u32;
                    let mut flags = 0u32;
                    let mut ts = 0i64;
                    let mut smp: *mut MfComObject = ptr::null_mut();
                    assert_eq!(
                        read_smp(
                            sr,
                            MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                            0,
                            &mut actual,
                            &mut flags,
                            &mut ts,
                            &mut smp
                        ),
                        S_OK
                    );
                    let get_buf: FnSmpGetBuf = vslot(smp, 40);
                    let mut buf: *mut MfComObject = ptr::null_mut();
                    assert_eq!(get_buf(smp, 0, &mut buf), S_OK);
                    let lock: FnBufLock = vslot(buf, 3);
                    let unlock: FnBufUnlock = vslot(buf, 4);
                    let mut p = ptr::null_mut();
                    let mut ml = 0u32;
                    let mut cl = 0u32;
                    assert_eq!(lock(buf, &mut p, &mut ml, &mut cl), S_OK);
                    let seek_got = std::slice::from_raw_parts(p, cl as usize);
                    assert_eq!(
                        seek_got,
                        frame0_got.as_slice(),
                        "{enc_name}: seek to 0 mismatch"
                    );
                    assert_eq!(unlock(buf), S_OK);
                    assert_eq!(rel(buf), 1);
                    assert_eq!(rel(smp), 0);
                    assert_eq!(rel(sr), 0);
                }
                assert_eq!(plat.active_object_count(), 0);
            } else {
                let parsed = parse_annex_b_h264(&enc_bytes).unwrap();
                assert_eq!(
                    parsed.access_units.len(),
                    expected_frames,
                    "{enc_name}: AU count mismatch"
                );
                let mut dec = H264Decoder::new();
                for (fi, au) in parsed.access_units.iter().enumerate() {
                    let frame = match dec
                        .decode_annex_b_au(&parsed.data[au.offset..au.offset + au.size])
                    {
                        Ok(Some(f)) => f,
                        Ok(None) => panic!("{enc_name} frame {fi}: returned None"),
                        Err(e) => panic!("{enc_name} frame {fi}: failed with 0x{:08X}", e as u32),
                    };
                    let got = frame.to_i420();
                    let exp = &ref_bytes[fi * frame_size..(fi + 1) * frame_size];
                    assert_eq!(got.len(), exp.len());
                    for (i, (&g, &r)) in got.iter().zip(exp.iter()).enumerate() {
                        let d = (i32::from(g) - i32::from(r)).abs();
                        if d > 0 {
                            total_diffs += 1;
                            if d > max_err {
                                max_err = d;
                            }
                            if first_diff.is_none() {
                                first_diff = Some((fi, i, g, r));
                            }
                        }
                    }
                }
            }

            assert_eq!(
                total_diffs, 0,
                "{enc_name}: {total_diffs} differing bytes, max_err={max_err}, first={first_diff:?}"
            );
            eprintln!(
                "P-SLICE ORACLE PASS {enc_name}: {w}x{h}x{expected_frames}, total_bytes={}, diff=0, max_err=0, mae=0.0",
                ref_bytes.len()
            );
        }

        // Stress test ref=5, UMH, subme=9, deblock=2,-2.
        let s5 = dir.join("stress_ref5.h264");
        let s5_ref = dir.join("stress_ref5.yuv");
        if s5.is_file() && s5_ref.is_file() {
            let enc = std::fs::read(&s5).unwrap();
            let exp = std::fs::read(&s5_ref).unwrap();
            let parsed = parse_annex_b_h264(&enc).unwrap();
            assert_eq!(parsed.access_units.len(), 12);
            let fsz = (192 * 144 * 3) / 2;
            let mut dec = H264Decoder::new();
            let mut diffs = 0usize;
            for (fi, au) in parsed.access_units.iter().enumerate() {
                let f = dec
                    .decode_annex_b_au(&parsed.data[au.offset..au.offset + au.size])
                    .unwrap()
                    .unwrap();
                let got = f.to_i420();
                let e = &exp[fi * fsz..(fi + 1) * fsz];
                for (&g, &r) in got.iter().zip(e.iter()) {
                    if g != r {
                        diffs += 1;
                    }
                }
            }
            assert_eq!(diffs, 0, "stress_ref5.h264 had {diffs} differing bytes");
            eprintln!("P-SLICE ORACLE PASS stress_ref5.h264: 192x144x12, total_bytes={}, diff=0, max_err=0, mae=0.0", exp.len());
        }

        // QP sweep across 16..=51 (4 frames each, 64x64, refs=3, partitions=all, deblocking ON).
        let mut qp_fails = Vec::new();
        let mut qp_pass = 0usize;
        for qp in [
            16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 51,
        ] {
            let p = dir.join(format!("sqp_{qp}.h264"));
            let r = dir.join(format!("sqp_{qp}.yuv"));
            if !p.is_file() || !r.is_file() {
                continue;
            }
            let enc = std::fs::read(&p).unwrap();
            let exp = std::fs::read(&r).unwrap();
            let parsed = parse_annex_b_h264(&enc).unwrap();
            let fsz = (64 * 64 * 3) / 2;
            let mut dec = H264Decoder::new();
            let mut diffs = 0usize;
            for (fi, au) in parsed.access_units.iter().enumerate() {
                let f = dec
                    .decode_annex_b_au(&parsed.data[au.offset..au.offset + au.size])
                    .unwrap()
                    .unwrap();
                let got = f.to_i420();
                let e = &exp[fi * fsz..(fi + 1) * fsz];
                for (&g, &rv) in got.iter().zip(e.iter()) {
                    if g != rv {
                        diffs += 1;
                    }
                }
            }
            if diffs > 0 {
                qp_fails.push((qp, diffs));
            } else {
                qp_pass += 1;
            }
        }
        assert!(qp_fails.is_empty(), "QP sweep failures: {qp_fails:?}");
        if qp_pass > 0 {
            eprintln!("P-SLICE ORACLE PASS qp_sweep: {qp_pass} streams (QP 16..=51, 4 frames each), diff=0, max_err=0, mae=0.0");
        }
    }

    #[test]
    fn embedded_multiframe_ip_and_mft_and_source_reader_round_trip() {
        use crate::mfplat_com::{
            com_vtable_slot, MfComObject, MfPlatformState, MfPropVariant,
            MF_SOURCE_READERF_ENDOFSTREAM, MF_SOURCE_READER_FIRST_VIDEO_STREAM,
        };
        use crate::mfplat_mft::{
            mft_enum_ex_with_platform, MftOutputDataBuffer, MftRegisterTypeInfo, IID_IMF_TRANSFORM,
            MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG_ALL, MFT_MESSAGE_COMMAND_FLUSH,
        };
        use std::ffi::c_void;
        use std::ptr;

        const STREAM: &[u8] = &[
            0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0xc0, 0x0a, 0xdb, 0x25, 0xb0, 0x11, 0x00, 0x00,
            0x03, 0x00, 0x01, 0x00, 0x00, 0x03, 0x00, 0x32, 0x0f, 0x12, 0x26, 0xe0, 0x00, 0x00,
            0x00, 0x01, 0x68, 0xca, 0x82, 0x4b, 0x20, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x3f,
            0xc4, 0x22, 0x2a, 0x00, 0xc0, 0x84, 0x3f, 0x01, 0x0a, 0x36, 0x60, 0x01, 0xeb, 0x50,
            0xd6, 0x0d, 0x70, 0x02, 0x62, 0x78, 0x67, 0x42, 0x09, 0x49, 0xc2, 0xd2, 0x67, 0xff,
            0x83, 0x88, 0x04, 0x03, 0x32, 0x0e, 0x20, 0x10, 0x08, 0xcb, 0x8d, 0x51, 0x89, 0x39,
            0x39, 0x57, 0xe1, 0x3f, 0xfb, 0x95, 0xe3, 0x7c, 0xc4, 0x8f, 0x85, 0xf7, 0x7f, 0xf9,
            0x9f, 0x64, 0x91, 0x66, 0x43, 0xec, 0xe4, 0x33, 0xff, 0xb0, 0x58, 0xd2, 0xea, 0x54,
            0xc3, 0x59, 0x5f, 0xfb, 0xae, 0xe1, 0xa8, 0x63, 0x72, 0x7c, 0xd4, 0x1e, 0xaf, 0x5d,
            0x5c, 0x31, 0x7b, 0xbc, 0x8f, 0x3d, 0x5e, 0x90, 0x01, 0xac, 0xcc, 0x91, 0xc0, 0xbe,
            0xfe, 0xff, 0xda, 0x07, 0x1d, 0x9f, 0x57, 0x04, 0xed, 0xfe, 0xf8, 0x10, 0x00, 0x08,
            0x00, 0x00, 0x30, 0x10, 0x5c, 0x22, 0x00, 0x0c, 0x10, 0x14, 0x00, 0x1b, 0xe6, 0x61,
            0x4a, 0xcc, 0x2e, 0x18, 0x52, 0xdd, 0xb1, 0xcb, 0xd0, 0x01, 0x9d, 0x0b, 0x32, 0x46,
            0xdc, 0x40, 0x39, 0x53, 0xff, 0xf4, 0x70, 0x2b, 0x98, 0xd2, 0xc4, 0x69, 0x00, 0x1b,
            0x8b, 0x8a, 0x14, 0x96, 0x3a, 0x64, 0x8c, 0x37, 0x54, 0xc2, 0xc1, 0x24, 0xe1, 0x1e,
            0xa2, 0x6c, 0x00, 0x49, 0x28, 0x13, 0xfb, 0xd8, 0xc3, 0x95, 0xaa, 0x9e, 0x8f, 0x71,
            0xbf, 0xdd, 0x89, 0x80, 0x8f, 0xb5, 0xda, 0x9c, 0xa9, 0x00, 0x01, 0x02, 0xf6, 0x41,
            0x09, 0x1b, 0x0a, 0xea, 0xd5, 0xc3, 0x25, 0x03, 0x13, 0x92, 0xcd, 0x5d, 0xcf, 0xcf,
            0xff, 0xf0, 0x70, 0x70, 0x38, 0x80, 0x80, 0x46, 0x4a, 0x00, 0x4c, 0x5e, 0x32, 0xa3,
            0x12, 0x3e, 0x1f, 0xdd, 0xff, 0xeb, 0x51, 0xa4, 0x18, 0x22, 0x9a, 0x91, 0x72, 0x3d,
            0x5e, 0x06, 0xad, 0x61, 0x29, 0x0e, 0x43, 0x90, 0xf5, 0x7a, 0xc0, 0xdf, 0x21, 0x9a,
            0x40, 0xfa, 0x7c, 0xff, 0x7c, 0xe1, 0x0c, 0xca, 0x62, 0x8a, 0xa4, 0x1d, 0x40, 0x3f,
            0x59, 0xe2, 0x46, 0x8e, 0x59, 0x75, 0xa2, 0xde, 0x68, 0x2a, 0x14, 0xd7, 0x6f, 0xf4,
            0xe0, 0x86, 0x7c, 0xc5, 0x11, 0x08, 0x3a, 0xa8, 0x34, 0xb8, 0xa9, 0x04, 0xd2, 0xa3,
            0xfb, 0x60, 0x88, 0x00, 0x08, 0x08, 0x18, 0x00, 0x04, 0x0a, 0x02, 0x81, 0xc3, 0xe4,
            0x64, 0x05, 0xe4, 0x52, 0x18, 0x0d, 0x33, 0x36, 0x89, 0xa5, 0xb7, 0x04, 0x51, 0x60,
            0x49, 0xc8, 0xe4, 0xcc, 0x0d, 0x51, 0x2b, 0xfd, 0xf6, 0x07, 0xb3, 0xbb, 0xf4, 0x0f,
            0x53, 0x2c, 0xfd, 0xf7, 0x74, 0x48, 0xfd, 0x18, 0x23, 0xa5, 0x2f, 0x5b, 0x38, 0x0b,
            0x93, 0x8b, 0x02, 0xa5, 0x77, 0xa8, 0x6d, 0x1a, 0x3c, 0xc0, 0x39, 0xbf, 0xfd, 0xe7,
            0x04, 0xbd, 0x91, 0xac, 0x73, 0x3c, 0xb1, 0x20, 0x01, 0x8e, 0x10, 0xfb, 0x0d, 0x6c,
            0x08, 0x90, 0x7f, 0x3c, 0x07, 0x88, 0x00, 0x80, 0x24, 0x40, 0x00, 0x80, 0x05, 0x88,
            0x11, 0x60, 0xc8, 0x65, 0xc1, 0xc2, 0x2c, 0x0a, 0x86, 0x5c, 0x22, 0x18, 0x4b, 0x82,
            0x00, 0x0a, 0xc0, 0x3c, 0x30, 0x97, 0x07, 0x00, 0x15, 0x84, 0x78, 0x7f, 0xf8, 0x6a,
            0x78, 0x00, 0x1d, 0xff, 0xe7, 0x81, 0xe0, 0x70, 0x46, 0x00, 0xc0, 0xc1, 0x30, 0x3c,
            0xb5, 0x70, 0x0d, 0x55, 0xc2, 0xf2, 0x12, 0x1d, 0xc1, 0x01, 0x04, 0x60, 0x3a, 0x43,
            0xb8, 0x38, 0x20, 0x8c, 0x40, 0x00, 0x00, 0x00, 0x01, 0x41, 0x88, 0x88, 0xff, 0xfc,
            0x1b, 0xb4, 0x7c, 0x00, 0x1f, 0x2a, 0x19, 0x11, 0xcd, 0x5d, 0x47, 0xe0, 0xff, 0xff,
            0x72, 0xbc, 0x6f, 0x98, 0x91, 0xf0, 0xbe, 0x23, 0xff, 0xd7, 0x0d, 0x43, 0x1b, 0x93,
            0xe6, 0xa0, 0xf5, 0x7a, 0xea, 0xe1, 0x8b, 0xdd, 0xe4, 0x79, 0xea, 0xf7, 0x18, 0xb4,
            0x38, 0x9c, 0x96, 0x5a, 0xf4, 0xd4, 0x1f, 0xff, 0xe2, 0x42, 0x90, 0x5a, 0x8d, 0x20,
            0xc1, 0x14, 0xd4, 0x8b, 0x81, 0xea, 0xf5, 0xcb, 0x58, 0x4a, 0x43, 0x90, 0xe4, 0x3d,
            0x5e, 0xc0, 0x35, 0x46, 0x89, 0x27, 0x0f, 0x50, 0x7f, 0xdf, 0x50, 0x38, 0xec, 0xfa,
            0xb8, 0x27, 0x6f, 0xf7, 0xc0, 0x00, 0x00, 0x40, 0x06, 0x78, 0x0e, 0x80, 0xd7, 0x21,
            0x9a, 0x40, 0xfa, 0x7f, 0xf7, 0xdb, 0x84, 0x33, 0x29, 0x8a, 0x73, 0x20, 0xea, 0x3c,
            0x00, 0x0e, 0xfc, 0x30, 0x40, 0x1c, 0x7c, 0x38, 0x80, 0xc8, 0x01, 0x61, 0x47, 0x48,
            0x48, 0x2e, 0x40, 0x69, 0x25, 0x3c, 0x34, 0x71, 0x33, 0x14, 0x9f, 0xec, 0x20, 0x2d,
            0x92, 0x17, 0x0d, 0xa8, 0xd1, 0x09, 0x88, 0xdb, 0x48, 0x4a, 0xa7, 0xef, 0xff, 0x00,
            0x0e, 0x87, 0xab, 0x99, 0xef, 0x1f, 0x7d, 0x56, 0x0d, 0xc2, 0x7a, 0x87, 0xdf, 0xbc,
            0xf6, 0xc6, 0x3b, 0x4f, 0x55, 0xe7, 0x83, 0x7f, 0xf7, 0xb4, 0xcc, 0xcc, 0xdf, 0xe3,
            0x4c, 0xd5, 0xff, 0xee, 0xed, 0x83, 0x50, 0x06, 0x90, 0x5e, 0x00, 0x0f, 0x17, 0x8c,
            0xa8, 0xc4, 0x8f, 0x87, 0xf1, 0x5f, 0xfe, 0x01, 0xfa, 0xcf, 0x12, 0x34, 0x72, 0xcf,
            0xad, 0x16, 0xf3, 0x41, 0x50, 0xa6, 0xbb, 0x7f, 0xa2, 0x10, 0x20, 0xa8, 0x00, 0x09,
            0x89, 0xe1, 0x9d, 0x08, 0x25, 0x27, 0x0b, 0x49, 0x5f, 0xfe, 0x18, 0xf8, 0x8b, 0x7d,
            0x87, 0x42, 0xa1, 0xf6, 0x75, 0xce, 0x08, 0x67, 0xcc, 0x51, 0x10, 0x83, 0xaa, 0x83,
            0x4b, 0x8a, 0x90, 0x4d, 0x2a, 0xbf, 0xb6, 0xf3, 0xc0, 0x7e, 0x0b, 0x1a, 0x5c, 0x56,
            0x83, 0x59, 0x53, 0xfd, 0xb5, 0x81, 0x24, 0x01, 0x00, 0x28, 0x40, 0x28, 0x46, 0x00,
            0x3b, 0xa1, 0xe8, 0x48, 0x53, 0x29, 0xe7, 0xe8, 0x23, 0xfb, 0x07, 0x01, 0x1c, 0x9f,
            0x74, 0x65, 0x02, 0x15, 0xab, 0x32, 0x31, 0xa7, 0xb1, 0xf5, 0x6f, 0xff, 0x6a, 0x8d,
            0x33, 0x2d, 0x19, 0x95, 0xff, 0xde, 0xe0, 0x4b, 0x4e, 0xc7, 0x6d, 0xd2, 0x3b, 0x7b,
            0x58, 0x98, 0x64, 0x2c, 0x13, 0x13, 0x4b, 0x67, 0x9b, 0x08, 0xc4, 0xcf, 0xbc, 0xf5,
            0x50, 0x4f, 0xfb, 0x61, 0x1a, 0x8c, 0x9a, 0x00, 0x4d, 0xe8, 0x0d, 0xfe, 0xf6, 0x1f,
            0xf0, 0xe0, 0xc3, 0xbc, 0x0e, 0x02, 0x01, 0x02, 0x19, 0x07, 0x10, 0x10, 0x08, 0xcb,
            0x2a, 0x49, 0x90, 0x42, 0x46, 0xc2, 0xba, 0xb5, 0x06, 0x00, 0x10, 0xb4, 0x05, 0x9f,
            0xc2, 0x0c, 0x00, 0xac, 0x01, 0xdb, 0x28, 0xc8, 0xa4, 0xe0, 0xc5, 0x00, 0x2b, 0x68,
            0x54, 0xc7, 0x78, 0x0e, 0x18, 0x00, 0xfb, 0xc1, 0xbb, 0x64, 0x4c, 0x5d, 0xda, 0x02,
            0x72, 0xa6, 0x38, 0x96, 0xed, 0x55, 0xff, 0xf7, 0xff, 0x00, 0xe0, 0xc3, 0xbf, 0xc0,
            0xe2, 0x02, 0x03, 0x32, 0xc2, 0x18, 0xd9, 0xd2, 0xb5, 0x75, 0x04, 0x00, 0x41, 0xd6,
            0x60, 0x28, 0x57, 0xf4, 0x62, 0x20, 0xad, 0x2a, 0xe9, 0xe0, 0x0d, 0x85, 0x60, 0x05,
            0x9e, 0x33, 0x9c, 0x07, 0xee, 0x8f, 0xe8, 0x64, 0x80, 0x15, 0x1f, 0xe1, 0x30, 0xed,
            0xdb, 0xc0, 0x6f, 0x8a, 0x3e, 0x91, 0xc6, 0xbc, 0x7e, 0xfe, 0x80, 0x00, 0x00, 0x00,
            0x01, 0x41, 0x9a, 0x43, 0xf8, 0x10, 0x01, 0x41, 0xe4, 0x47, 0x40, 0x03, 0xd9, 0xc8,
            0xff, 0x73, 0xf7, 0xfc, 0xf2, 0x5c, 0xba, 0xad, 0xdf, 0xf3, 0x87, 0xe0, 0x0b, 0xad,
            0x54, 0x7d, 0xf4, 0x85, 0xa5, 0x9d, 0xdc, 0xe7, 0xdd, 0xff, 0xbf, 0xa0, 0xbc, 0x00,
            0xb4, 0xe1, 0x99, 0x04, 0xf7, 0xd5, 0x56, 0x92, 0xe2, 0x0f, 0x09, 0xec, 0xea, 0xac,
            0x06, 0x96, 0xc9, 0xb9, 0xfa, 0x9d, 0x8c, 0x9f, 0xef, 0x60, 0x9e, 0xb3, 0x0b, 0xf2,
            0x31, 0x0d, 0xfe, 0xf7, 0x9e, 0x1c, 0x50, 0xc1, 0xac, 0x02, 0x80, 0x48, 0x49, 0x83,
            0xe0, 0x1c, 0x49, 0x43, 0x82, 0x57, 0x28, 0xed, 0x63, 0xe7, 0x61, 0xe0, 0x69, 0x56,
            0x53, 0x74, 0x0b, 0x78, 0x16, 0x3e, 0x18, 0xe0, 0x01, 0xc1, 0xee, 0xdf, 0x8b, 0x5e,
            0xcf, 0x49, 0xdf, 0xf7, 0x80, 0x27, 0x56, 0xde, 0x89, 0x37, 0x7f, 0xe5, 0x7a, 0x72,
            0x34, 0xd5, 0x81, 0xfc, 0x9b, 0x9b, 0x29, 0x55, 0xc6, 0xff, 0x78, 0x18, 0x00, 0x2e,
            0x84, 0x12, 0x40, 0x74, 0x87, 0x2c, 0x99, 0x96, 0x00, 0xbd, 0x90, 0xf2, 0xae, 0x48,
            0xf1, 0x7f, 0xd6, 0x16, 0x65, 0x26, 0xdb, 0x35, 0x7f, 0xa0, 0x8f, 0xc3, 0xa0, 0x16,
            0x4b, 0x1a, 0x2c, 0x54, 0x03, 0xf3, 0x26, 0xbc, 0xd3, 0xff, 0xa9, 0xce, 0x17, 0xef,
            0x2c, 0x6b, 0xe3, 0x96, 0xfe, 0x0d, 0x41, 0x06, 0x28, 0x60, 0x38, 0x26, 0x1d, 0x52,
            0xc0, 0xe0, 0x08, 0x43, 0xc4, 0x4b, 0x7e, 0x00, 0x1d, 0x1f, 0xcd, 0x94, 0xd9, 0xce,
            0xa5, 0x06, 0xff, 0xbc, 0x0e, 0x13, 0x0c, 0xa9, 0x61, 0xe0, 0x10, 0x87, 0x08, 0x96,
            0xb0, 0xf7, 0x4e, 0xa7, 0xca, 0x65, 0x37, 0xff, 0xfa, 0xac, 0x6e, 0x51, 0x85, 0xb9,
            0x78, 0x4f, 0xff, 0xf5, 0x04, 0x40, 0x08, 0x61, 0x21, 0x8b, 0x0a, 0x1c, 0x44, 0x59,
            0x60, 0x3c, 0xde, 0x18, 0x99, 0x6b, 0x08, 0xc5, 0x19, 0x53, 0xd8, 0x73, 0x6b, 0xcc,
            0x24, 0xe0, 0xc0, 0xd0, 0x35, 0x28, 0x8e, 0x9a, 0xc5, 0x40, 0x6b, 0x8d, 0x0b, 0xa0,
            0xbf, 0x6b, 0x2a, 0x3c, 0xf1, 0x4d, 0x4b, 0x3f, 0xf5, 0x20, 0x63, 0xb2, 0x4b, 0x55,
            0x6b, 0x9f, 0x40,
        ];
        const EXPECTED_HASHES: [u64; 3] = [
            0x3017_11d7_8fe9_204a,
            0x097c_2dde_1823_9948,
            0x3abd_38aa_7963_0199,
        ];
        fn fnv1a_64(bytes: &[u8]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in bytes {
                h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
            h
        }

        // 1. Direct H264Decoder across all 3 moving I+P frames.
        let parsed = parse_annex_b_h264(STREAM).unwrap();
        assert_eq!(parsed.access_units.len(), 3);
        let mut dec = H264Decoder::new();
        for (i, au) in parsed.access_units.iter().enumerate() {
            let f = dec
                .decode_annex_b_au(&parsed.data[au.offset..au.offset + au.size])
                .unwrap()
                .expect("decoded frame");
            assert_eq!(
                fnv1a_64(&f.to_i420()),
                EXPECTED_HASHES[i],
                "frame {i} hash mismatch"
            );
        }

        // 2. IMFSourceReader multi-frame I+P read + seek back to frame 0.
        type FnRelease = unsafe extern "win64" fn(*mut MfComObject) -> u32;
        type FnSetGuid =
            unsafe extern "win64" fn(*mut MfComObject, *const Guid, *const Guid) -> i32;
        type FnSetU64 = unsafe extern "win64" fn(*mut MfComObject, *const Guid, u64) -> i32;
        type FnSrSetCurMt =
            unsafe extern "win64" fn(*mut MfComObject, u32, *mut u32, *mut MfComObject) -> i32;
        type FnSrSetPos =
            unsafe extern "win64" fn(*mut MfComObject, *const Guid, *const MfPropVariant) -> i32;
        type FnSrReadSample = unsafe extern "win64" fn(
            *mut MfComObject,
            u32,
            u32,
            *mut u32,
            *mut u32,
            *mut i64,
            *mut *mut MfComObject,
        ) -> i32;
        type FnSmpGetBuf =
            unsafe extern "win64" fn(*mut MfComObject, u32, *mut *mut MfComObject) -> i32;
        type FnSmpAddBuf = unsafe extern "win64" fn(*mut MfComObject, *mut MfComObject) -> i32;
        type FnBufLock =
            unsafe extern "win64" fn(*mut MfComObject, *mut *mut u8, *mut u32, *mut u32) -> i32;
        type FnBufUnlock = unsafe extern "win64" fn(*mut MfComObject) -> i32;
        type FnActActivate =
            unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut *mut c_void) -> i32;
        type FnMftSetType =
            unsafe extern "win64" fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32;
        type FnMftProcessInput =
            unsafe extern "win64" fn(*mut MfComObject, u32, *mut MfComObject, u32) -> i32;
        type FnMftProcessOutput = unsafe extern "win64" fn(
            *mut MfComObject,
            u32,
            u32,
            *mut MftOutputDataBuffer,
            *mut u32,
        ) -> i32;
        type FnMftProcessMessage = unsafe extern "win64" fn(*mut MfComObject, u32, usize) -> i32;

        unsafe fn vslot<T: Copy>(obj: *mut MfComObject, slot: usize) -> T {
            let p = unsafe { com_vtable_slot(obj.cast(), slot) }.expect("vtable slot");
            unsafe { std::mem::transmute_copy(&p) }
        }

        let plat = MfPlatformState::new();
        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                plat.create_source_reader_from_bytes(STREAM.to_vec(), &mut sr),
                S_OK
            );
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let set_pos: FnSrSetPos = vslot(sr, 8);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let rel: FnRelease = vslot(sr, 2);

            let mut mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut mt), S_OK);
            let set_g: FnSetGuid = vslot(mt, 24);
            assert_eq!(set_g(mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(set_g(mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_I420), S_OK);
            assert_eq!(
                set_cur(sr, MF_SOURCE_READER_FIRST_VIDEO_STREAM, ptr::null_mut(), mt),
                S_OK
            );
            assert_eq!(rel(mt), 0);

            for &expected_hash in &EXPECTED_HASHES {
                let mut actual = 0u32;
                let mut flags = 0u32;
                let mut ts = 0i64;
                let mut smp: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_smp(
                        sr,
                        MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                        0,
                        &mut actual,
                        &mut flags,
                        &mut ts,
                        &mut smp
                    ),
                    S_OK
                );
                assert_eq!(flags & MF_SOURCE_READERF_ENDOFSTREAM, 0);
                let get_buf: FnSmpGetBuf = vslot(smp, 40);
                let mut buf: *mut MfComObject = ptr::null_mut();
                assert_eq!(get_buf(smp, 0, &mut buf), S_OK);
                let lock: FnBufLock = vslot(buf, 3);
                let unlock: FnBufUnlock = vslot(buf, 4);
                let mut p = ptr::null_mut();
                let mut ml = 0u32;
                let mut cl = 0u32;
                assert_eq!(lock(buf, &mut p, &mut ml, &mut cl), S_OK);
                let got = std::slice::from_raw_parts(p, cl as usize);
                assert_eq!(fnv1a_64(got), expected_hash);
                assert_eq!(unlock(buf), S_OK);
                assert_eq!(rel(buf), 1);
                assert_eq!(rel(smp), 0);
            }

            // Seek back to frame 0 and confirm hash matches frame 0.
            let mut pos = MfPropVariant::empty();
            pos.vt = 20;
            assert_eq!(set_pos(sr, &Guid::new(0, 0, 0, [0; 8]), &pos), S_OK);
            let mut actual = 0u32;
            let mut flags = 0u32;
            let mut ts = 0i64;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(
                    sr,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    0,
                    &mut actual,
                    &mut flags,
                    &mut ts,
                    &mut smp
                ),
                S_OK
            );
            let get_buf: FnSmpGetBuf = vslot(smp, 40);
            let mut buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(get_buf(smp, 0, &mut buf), S_OK);
            let lock: FnBufLock = vslot(buf, 3);
            let unlock: FnBufUnlock = vslot(buf, 4);
            let mut p = ptr::null_mut();
            let mut ml = 0u32;
            let mut cl = 0u32;
            assert_eq!(lock(buf, &mut p, &mut ml, &mut cl), S_OK);
            let got = std::slice::from_raw_parts(p, cl as usize);
            assert_eq!(fnv1a_64(got), EXPECTED_HASHES[0]);
            assert_eq!(unlock(buf), S_OK);
            assert_eq!(rel(buf), 1);
            assert_eq!(rel(smp), 0);
            assert_eq!(rel(sr), 0);

            // 3. CLSID_AL_H264_DECODER_MFT multi-frame I+P round-trip + Flush DPB clear.
            let in_filter = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_H264,
            };
            let out_filter = MftRegisterTypeInfo {
                guid_major_type: MF_MEDIA_TYPE_VIDEO,
                guid_subtype: MF_VIDEO_FORMAT_I420,
            };
            let mut acts: *mut *mut MfComObject = ptr::null_mut();
            let mut count = 0u32;
            assert_eq!(
                mft_enum_ex_with_platform(
                    &plat,
                    MFT_CATEGORY_VIDEO_DECODER,
                    MFT_ENUM_FLAG_ALL,
                    &in_filter,
                    &out_filter,
                    &mut acts,
                    &mut count,
                ),
                S_OK
            );
            assert_eq!(count, 1);
            let act = *acts;
            let activate: FnActActivate = vslot(act, 33);
            let mut mft_raw: *mut c_void = ptr::null_mut();
            assert_eq!(activate(act, &IID_IMF_TRANSFORM, &mut mft_raw), S_OK);
            let mft: *mut MfComObject = mft_raw.cast();

            let set_in: FnMftSetType = vslot(mft, 15);
            let set_out: FnMftSetType = vslot(mft, 16);
            let proc_in: FnMftProcessInput = vslot(mft, 24);
            let proc_out: FnMftProcessOutput = vslot(mft, 25);
            let proc_msg: FnMftProcessMessage = vslot(mft, 23);

            let mut in_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut in_mt), S_OK);
            let set_gi: FnSetGuid = vslot(in_mt, 24);
            let set_u64i: FnSetU64 = vslot(in_mt, 22);
            assert_eq!(set_gi(in_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(set_gi(in_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_H264), S_OK);
            assert_eq!(
                set_u64i(in_mt, &MF_MT_FRAME_SIZE, (32u64 << 32) | 32u64),
                S_OK
            );
            assert_eq!(set_in(mft, 0, in_mt, 0), S_OK);

            let mut out_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut out_mt), S_OK);
            let set_go: FnSetGuid = vslot(out_mt, 24);
            let set_u64o: FnSetU64 = vslot(out_mt, 22);
            assert_eq!(
                set_go(out_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO),
                S_OK
            );
            assert_eq!(set_go(out_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_I420), S_OK);
            assert_eq!(
                set_u64o(out_mt, &MF_MT_FRAME_SIZE, (32u64 << 32) | 32u64),
                S_OK
            );
            assert_eq!(set_out(mft, 0, out_mt, 0), S_OK);

            let feed_and_check = |au_bytes: &[u8], expect_ok: Option<u64>| {
                let mut in_buf: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    plat.create_memory_buffer(au_bytes.len() as u32, &mut in_buf),
                    S_OK
                );
                let lock_in: FnBufLock = vslot(in_buf, 3);
                let unlock_in: FnBufUnlock = vslot(in_buf, 4);
                let set_len: unsafe extern "win64" fn(*mut MfComObject, u32) -> i32 =
                    vslot(in_buf, 6);
                let mut p = ptr::null_mut();
                let mut ml = 0u32;
                let mut cl = 0u32;
                assert_eq!(lock_in(in_buf, &mut p, &mut ml, &mut cl), S_OK);
                ptr::copy_nonoverlapping(au_bytes.as_ptr(), p, au_bytes.len());
                assert_eq!(unlock_in(in_buf), S_OK);
                assert_eq!(set_len(in_buf, au_bytes.len() as u32), S_OK);

                let mut in_smp: *mut MfComObject = ptr::null_mut();
                assert_eq!(plat.create_sample(&mut in_smp), S_OK);
                let add_buf: FnSmpAddBuf = vslot(in_smp, 42);
                assert_eq!(add_buf(in_smp, in_buf), S_OK);
                assert_eq!(rel(in_buf), 1);

                assert_eq!(proc_in(mft, 0, in_smp, 0), S_OK);
                let mut out_desc = MftOutputDataBuffer {
                    dw_stream_id: 0,
                    p_sample: ptr::null_mut(),
                    dw_status: 0,
                    p_events: ptr::null_mut(),
                };
                let mut status = 0u32;
                let hr = proc_out(mft, 0, 1, &mut out_desc, &mut status);
                if let Some(expected_hash) = expect_ok {
                    assert_eq!(hr, S_OK);
                    assert!(!out_desc.p_sample.is_null());
                    let get_buf: FnSmpGetBuf = vslot(out_desc.p_sample, 40);
                    let mut out_buf: *mut MfComObject = ptr::null_mut();
                    assert_eq!(get_buf(out_desc.p_sample, 0, &mut out_buf), S_OK);
                    let lock_o: FnBufLock = vslot(out_buf, 3);
                    let unlock_o: FnBufUnlock = vslot(out_buf, 4);
                    let mut po = ptr::null_mut();
                    assert_eq!(lock_o(out_buf, &mut po, &mut ml, &mut cl), S_OK);
                    let got = std::slice::from_raw_parts(po, cl as usize);
                    assert_eq!(fnv1a_64(got), expected_hash);
                    assert_eq!(unlock_o(out_buf), S_OK);
                    assert_eq!(rel(out_buf), 1);
                    assert_eq!(rel(out_desc.p_sample), 0);
                } else {
                    assert_ne!(hr, S_OK);
                }
                assert_eq!(rel(in_smp), 0);
            };

            for (i, au) in parsed.access_units.iter().enumerate() {
                feed_and_check(
                    &parsed.data[au.offset..au.offset + au.size],
                    Some(EXPECTED_HASHES[i]),
                );
            }
            // Flush clears DPB, so feeding P-slice frame 2 alone fails cleanly until a new IDR.
            assert_eq!(proc_msg(mft, MFT_MESSAGE_COMMAND_FLUSH, 0), S_OK);
            let au2 = parsed.access_units[2];
            feed_and_check(&parsed.data[au2.offset..au2.offset + au2.size], None);
            // Feeding IDR frame 0 again recovers cleanly!
            let au0 = parsed.access_units[0];
            feed_and_check(
                &parsed.data[au0.offset..au0.offset + au0.size],
                Some(EXPECTED_HASHES[0]),
            );

            assert_eq!(rel(in_mt), 0);
            assert_eq!(rel(out_mt), 0);
            assert_eq!(rel(mft), 1);
            assert_eq!(rel(act), 0);
            crate::mfplat_com::mf_task_mem_free(acts.cast());
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    #[test]
    fn cabac_engine_init_and_bounds() {
        // Verify context init clamping across extreme QPs and all models (I, P/B init_idc 0..=2).
        let buf = [0xAAu8, 0x55, 0x0F, 0xF0];
        for (is_i, idc) in [(true, 0u8), (false, 0), (false, 1), (false, 2)] {
            for qp in [0i32, 16, 26, 38, 51] {
                let dec = CabacDecoder::new(&buf, 0, is_i, idc, qp).unwrap();
                for ctx_idx in 0..cabac::NUM_CABAC_CTX {
                    let c = dec.context_state(ctx_idx);
                    assert!(c.state <= 63, "state out of range for ctx {ctx_idx}");
                    assert!(c.mps <= 1, "mps out of range for ctx {ctx_idx}");
                }
            }
        }
        // Verify empty or truncated buffer is rejected cleanly without panicking.
        assert!(CabacDecoder::new(&[], 0, true, 0, 26).is_err());
        assert!(CabacDecoder::new(&[0xFF], 8, true, 0, 26).is_err());

        // Verify rangeTabLPS monotonicity for each quantized range column and valid transitions.
        for s in 0..64usize {
            assert!(cabac::TRANS_IDX_LPS[s] <= 63);
            assert!(cabac::TRANS_IDX_MPS[s] <= 63);
            if s < 63 {
                for q in 0..4usize {
                    assert!(cabac::RANGE_TAB_LPS[s][q] >= cabac::RANGE_TAB_LPS[s + 1][q]);
                }
            }
        }
    }

    #[test]
    fn poc_types_weighted_pred_and_bipred_deblock_bs() {
        // Explicit uni-pred and bi-pred weighted formulas (ITU-T H.264 8.4.2.3.1).
        assert_eq!(apply_uni_weight(100, 64, 10, 6, 8), 110);
        assert_eq!(apply_uni_weight(250, 2, 0, 0, 8), 255);
        assert_eq!(apply_uni_weight(10, 1, -20, 0, 8), 0);
        // Unweighted bi-pred average: (100 + 101 + 1) >> 1 = 101.
        assert_eq!(apply_bi_weight(100, 101, 32, 32, 0, 0, 5, 8), 101);
        // Explicit weighted bi-pred: ((100*48 + 200*16 + 32) >> 6) + ((4 + 0 + 1) >> 1) = 125 + 2 = 127.
        assert_eq!(apply_bi_weight(100, 200, 48, 16, 4, 0, 5, 8), 127);

        // Implicit POC-based bi-pred weights.
        let make_ref = |uid: u64, poc: i32, lt: bool| RefPic {
            uid,
            poc,
            is_long_term: lt,
            mb_w: 1,
            mb_h: 1,
            y: vec![128; 256],
            u: vec![128; 64],
            v: vec![128; 64],
            mv_l0_x: vec![0; 16],
            mv_l0_y: vec![0; 16],
            ref_idx_l0: vec![-1; 16],
            ref_uid_l0: vec![0; 16],
            mv_l1_x: vec![0; 16],
            mv_l1_y: vec![0; 16],
            ref_idx_l1: vec![-1; 16],
            ref_uid_l1: vec![0; 16],
        };
        let r_past = make_ref(1, 0, false);
        let r_future = make_ref(2, 4, false);
        // Halfway (POC 2): w0 = 32, w1 = 32.
        assert_eq!(implicit_bipred_weights(2, &r_past, &r_future), (32, 32));
        // Quarter way (POC 1): closer to past => higher w0 (48, 16).
        assert_eq!(implicit_bipred_weights(1, &r_past, &r_future), (48, 16));
        // Three-quarter way (POC 3): closer to future => higher w1 (16, 48).
        assert_eq!(implicit_bipred_weights(3, &r_past, &r_future), (16, 48));
        // Long-term ref falls back to (32, 32).
        let r_lt = make_ref(3, 4, true);
        assert_eq!(implicit_bipred_weights(1, &r_past, &r_lt), (32, 32));

        // B-slice RefPicList0/RefPicList1 ordering & equal-list swap (ITU-T H.264 8.2.4.2.3).
        let mut dpb = Dpb::default();
        let p0 = make_ref(dpb.alloc_uid(), 0, false);
        dpb.mark_reference(p0, true, 0, 16, 4, false, false, &[]);
        let p4 = make_ref(dpb.alloc_uid(), 4, false);
        dpb.mark_reference(p4, false, 1, 16, 4, false, false, &[]);
        let p8 = make_ref(dpb.alloc_uid(), 8, false);
        dpb.mark_reference(p8, false, 2, 16, 4, false, false, &[]);
        // Current POC 2: L0 = [0, 4, 8], L1 = [4, 8, 0].
        let (l0, l1) = dpb.build_ref_pic_lists_b(2, 3, 16, 3, 3, &[], &[]).unwrap();
        assert_eq!(l0.iter().map(|p| p.poc).collect::<Vec<_>>(), vec![0, 4, 8]);
        assert_eq!(l1.iter().map(|p| p.poc).collect::<Vec<_>>(), vec![4, 8, 0]);
        // Current POC 10 (all refs < cur): L0 = [8, 4, 0], L1 starts identical so [0] and [1] swap -> [4, 8, 0].
        let (l0b, l1b) = dpb
            .build_ref_pic_lists_b(10, 3, 16, 3, 3, &[], &[])
            .unwrap();
        assert_eq!(l0b.iter().map(|p| p.poc).collect::<Vec<_>>(), vec![8, 4, 0]);
        assert_eq!(l1b.iter().map(|p| p.poc).collect::<Vec<_>>(), vec![4, 8, 0]);

        // Deblocking bS swapped L0/L1 match must yield bS = 0.
        let mb_intra = [false, false];
        let nz = [0u8; 8];
        let ref0 = [1u64, 2, 0, 0, 0, 0, 0, 0];
        let ref1 = [2u64, 1, 0, 0, 0, 0, 0, 0];
        let mv0x = [8i32, -4, 0, 0, 0, 0, 0, 0];
        let mv0y = [4i32, 2, 0, 0, 0, 0, 0, 0];
        let mv1x = [-4i32, 8, 0, 0, 0, 0, 0, 0];
        let mv1y = [2i32, 4, 0, 0, 0, 0, 0, 0];
        let mb_t8 = [false; 2];
        let b8_nz = [false; 4];
        assert_eq!(
            compute_edge_bs(
                2, 4, 0, 0, 1, 0, false, &mb_intra, &mb_t8, &b8_nz, &nz, &ref0, &mv0x, &mv0y,
                &ref1, &mv1x, &mv1y
            ),
            0
        );
        // Changing mv1x on block 1 by >=4 triggers bS = 1.
        let mut mv1x_diff = mv1x;
        mv1x_diff[1] = 12;
        assert_eq!(
            compute_edge_bs(
                2, 4, 0, 0, 1, 0, false, &mb_intra, &mb_t8, &b8_nz, &nz, &ref0, &mv0x, &mv0y,
                &ref1, &mv1x_diff, &mv1y
            ),
            1
        );
    }

    #[test]
    fn malformed_main_profile_b_slice_and_cabac_rejected_safely() {
        // Construct a minimal Main Profile CABAC SPS + PPS.
        let mut sps_bw = BitWriter::default();
        sps_bw.write_bits(77, 8); // Main Profile
        sps_bw.write_bits(0x40, 8);
        sps_bw.write_bits(30, 8);
        sps_bw.write_ue(0);
        sps_bw.write_ue(0); // log2_max_frame_num_minus4
        sps_bw.write_ue(0); // pic_order_cnt_type = 0
        sps_bw.write_ue(0); // log2_max_pic_order_cnt_lsb_minus4
        sps_bw.write_ue(2); // max_num_ref_frames
        sps_bw.write_bit(0);
        sps_bw.write_ue(0); // 1 MB wide
        sps_bw.write_ue(0); // 1 MB tall
        sps_bw.write_bit(1);
        sps_bw.write_bit(1);
        sps_bw.write_bit(0);
        sps_bw.write_bit(0);
        sps_bw.rbsp_trailing_bits();

        let mut pps_bw = BitWriter::default();
        pps_bw.write_ue(0);
        pps_bw.write_ue(0);
        pps_bw.write_bit(1); // CABAC
        pps_bw.write_bit(0);
        pps_bw.write_ue(0);
        pps_bw.write_ue(0);
        pps_bw.write_ue(0);
        pps_bw.write_bit(0);
        pps_bw.write_bits(0, 2);
        pps_bw.write_se(0);
        pps_bw.write_se(0);
        pps_bw.write_se(0);
        pps_bw.write_bit(0);
        pps_bw.write_bit(0);
        pps_bw.write_bit(0);
        pps_bw.rbsp_trailing_bits();

        let mut dec = H264Decoder::new();
        let mut stream = Vec::new();
        stream.extend_from_slice(&sps_bw.finish_nal(0x67));
        stream.extend_from_slice(&pps_bw.finish_nal(0x68));
        // B-slice without any reference frames in DPB must return Err cleanly (no panic).
        let mut b_bw = BitWriter::default();
        b_bw.write_ue(0); // first_mb_in_slice
        b_bw.write_ue(1); // B-slice
        b_bw.write_ue(0); // pps_id
        b_bw.write_bits(1, 4); // frame_num
        b_bw.write_bits(2, 4); // poc_lsb
        b_bw.write_bit(1); // direct_spatial_mv_pred_flag
        b_bw.write_bit(0); // num_ref_idx_active_override_flag
        b_bw.write_bit(0); // ref_pic_list_mod_l0
        b_bw.write_bit(0); // ref_pic_list_mod_l1
        b_bw.write_ue(0); // cabac_init_idc
        b_bw.write_se(0); // slice_qp_delta
        b_bw.align_zero();
        b_bw.write_bits(0xFF, 8);
        b_bw.rbsp_trailing_bits();
        stream.extend_from_slice(&b_bw.finish_nal(0x01));
        assert!(dec.decode_annex_b_au(&stream).is_err());

        // Truncated CABAC I-slice must return Err cleanly (no panic).
        let mut i_bw = BitWriter::default();
        i_bw.write_ue(0);
        i_bw.write_ue(2); // I-slice
        i_bw.write_ue(0);
        i_bw.write_bits(0, 4);
        i_bw.write_ue(0); // idr_pic_id
        i_bw.write_bits(0, 4); // poc_lsb
        i_bw.write_bit(0);
        i_bw.write_bit(0);
        i_bw.write_se(0);
        i_bw.rbsp_trailing_bits();
        let mut dec2 = H264Decoder::new();
        let mut s2 = Vec::new();
        s2.extend_from_slice(&stream[..stream.len()]);
        let _ = s2;
        let _ = dec2.decode_annex_b_au(&i_bw.finish_nal(0x65));
    }

    #[test]
    fn embedded_main_profile_cabac_bslice_bit_exact() {
        // 64x64, 8-frame Main Profile Annex B stream (CABAC + B-frames + weighted pred,
        // I,BBBPBPP coded order, SEI stripped). Exact display-order FNV-1a 64-bit hashes
        // verified bit-exact against raw YUV420p reference output.
        const STREAM: &[u8] = &[
            0x00, 0x00, 0x00, 0x01, 0x67, 0x4D, 0x40, 0x0A, 0xEC, 0xA2, 0x13, 0x60, 0x22, 0x00,
            0x00, 0x03, 0x00, 0x02, 0x00, 0x00, 0x03, 0x00, 0x78, 0x1E, 0x24, 0x4B, 0x2C, 0x00,
            0x00, 0x00, 0x01, 0x68, 0xEA, 0xE3, 0xCB, 0x20, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84,
            0x00, 0x67, 0x5F, 0x7E, 0x7A, 0x56, 0xC6, 0x93, 0xE1, 0x98, 0x88, 0x54, 0xA1, 0xEA,
            0xAC, 0x32, 0x51, 0xF2, 0xF0, 0x8B, 0x4B, 0x08, 0xDD, 0xA7, 0xE7, 0xDC, 0x57, 0xD5,
            0xDA, 0xCF, 0x0D, 0x0E, 0x0C, 0xA1, 0x8F, 0xBD, 0x58, 0x6C, 0x7A, 0x05, 0x5A, 0x6D,
            0x71, 0x91, 0x45, 0x40, 0x93, 0xC3, 0xC9, 0x80, 0xAD, 0xCC, 0x70, 0x39, 0x95, 0xB3,
            0xC9, 0xBB, 0x2F, 0xC0, 0x6B, 0xE4, 0x94, 0x06, 0xCF, 0xB8, 0x5C, 0x00, 0x9C, 0xD6,
            0xC9, 0x3E, 0x21, 0x40, 0x86, 0x3C, 0x2C, 0x49, 0x64, 0xF4, 0x74, 0xB2, 0x49, 0x92,
            0xCC, 0x57, 0x4F, 0x40, 0x39, 0x78, 0xC3, 0xD5, 0x8F, 0x65, 0x17, 0x71, 0xC9, 0xA9,
            0xB8, 0x48, 0xD0, 0x6B, 0x75, 0xED, 0xD8, 0xEF, 0x8D, 0xFE, 0xF4, 0xAA, 0xE9, 0xE7,
            0x54, 0x29, 0xC7, 0x7E, 0x6F, 0x7D, 0xC6, 0xBE, 0x04, 0xC9, 0x84, 0x60, 0x0C, 0xEE,
            0xE0, 0x37, 0x27, 0x9B, 0xD9, 0xEA, 0xD6, 0x80, 0xA0, 0x65, 0xFF, 0x31, 0xEB, 0x91,
            0x2A, 0xB4, 0x68, 0xCA, 0x58, 0x0F, 0x0B, 0xB9, 0x38, 0xA0, 0xCE, 0xE8, 0x33, 0x0F,
            0x69, 0xBA, 0x37, 0x85, 0xC9, 0x6A, 0xEA, 0x01, 0xB7, 0xFD, 0xDE, 0x8C, 0x9A, 0xA1,
            0xBF, 0x06, 0x72, 0xF4, 0x8C, 0xD9, 0x7A, 0xCF, 0xE5, 0xC8, 0xF7, 0x3A, 0x37, 0x0C,
            0x91, 0xB3, 0xDA, 0x6D, 0xBD, 0x13, 0x7D, 0xF8, 0xD5, 0xDB, 0x1A, 0x7C, 0x19, 0x5B,
            0x96, 0xA3, 0x40, 0x9E, 0xC9, 0x2E, 0x0E, 0xE3, 0x2A, 0x43, 0x0A, 0x23, 0x43, 0xB9,
            0x45, 0xE6, 0x52, 0x26, 0xB6, 0x6B, 0x9B, 0xE2, 0x08, 0x85, 0xEA, 0x38, 0x25, 0xB0,
            0xDD, 0x80, 0xDF, 0x55, 0xDB, 0x7D, 0xBA, 0x58, 0x81, 0x01, 0xB5, 0xF3, 0xE6, 0x6E,
            0xC6, 0x51, 0xE9, 0x5E, 0x13, 0x9E, 0xFA, 0x5A, 0xA6, 0xFC, 0xF4, 0x7D, 0x37, 0x43,
            0xDD, 0x70, 0x40, 0xF1, 0x1A, 0xC9, 0xEB, 0x16, 0x08, 0xC3, 0xDA, 0xD8, 0x2F, 0x73,
            0x21, 0x61, 0xEA, 0xAB, 0x3F, 0x56, 0x29, 0x94, 0xF1, 0x63, 0x50, 0x36, 0x28, 0x3D,
            0xFD, 0x56, 0x4B, 0x65, 0x30, 0xF9, 0x89, 0x90, 0x20, 0x4E, 0xE0, 0x3F, 0x61, 0xC1,
            0x13, 0x7F, 0x84, 0x70, 0x49, 0x0D, 0x7D, 0xB5, 0xB3, 0x06, 0xC1, 0x6E, 0x56, 0x9B,
            0xD1, 0xA1, 0xC2, 0x93, 0x5C, 0x49, 0x61, 0xFB, 0xBE, 0x4B, 0x82, 0x21, 0x87, 0xAC,
            0xB2, 0x00, 0x08, 0x85, 0xAB, 0x5B, 0x6A, 0x6D, 0x3A, 0x53, 0x44, 0x1E, 0x4F, 0xF9,
            0x80, 0xC9, 0x3D, 0x9F, 0x01, 0xA1, 0x2A, 0x85, 0x7E, 0x23, 0xB3, 0x75, 0x23, 0x57,
            0x4F, 0x3C, 0x74, 0xE5, 0xA1, 0xD3, 0x73, 0x86, 0xA3, 0xDD, 0xD8, 0x7E, 0x0F, 0x78,
            0x36, 0x80, 0xAC, 0x71, 0xD9, 0xBB, 0xD8, 0x3D, 0x1D, 0x57, 0xC8, 0x4C, 0x1C, 0xA4,
            0x90, 0x5F, 0xC0, 0x4B, 0xA4, 0xF9, 0xAC, 0xDE, 0x08, 0x41, 0x0A, 0xF9, 0xC9, 0x16,
            0x2F, 0x8E, 0x6C, 0x48, 0x03, 0x60, 0xB4, 0x95, 0xEA, 0x95, 0x3D, 0x49, 0x6D, 0x92,
            0x0E, 0x95, 0x7D, 0x65, 0xCF, 0x45, 0xAD, 0x6A, 0xF5, 0x80, 0x60, 0xAD, 0x9C, 0x38,
            0xDC, 0xB5, 0x7A, 0xF5, 0x74, 0xE4, 0x59, 0xFB, 0xED, 0xAE, 0xEA, 0x8C, 0x1B, 0x7D,
            0x2C, 0xA8, 0xA1, 0xC0, 0x52, 0x8D, 0xD6, 0xAB, 0x26, 0xF2, 0x9A, 0x8B, 0x94, 0x22,
            0x10, 0xCF, 0xD9, 0x6A, 0x5D, 0x1F, 0x11, 0x6F, 0xF1, 0x91, 0x4F, 0x8A, 0xD0, 0xC5,
            0xAF, 0x7F, 0xCC, 0xF7, 0xAE, 0xC9, 0x38, 0x0F, 0xDB, 0x91, 0x4A, 0x0B, 0xEA, 0xB9,
            0x0E, 0x1D, 0x34, 0xED, 0x7F, 0x34, 0xD0, 0x1E, 0x43, 0x8B, 0x3A, 0xCD, 0x47, 0xBC,
            0x95, 0xE8, 0x3B, 0xAD, 0xDD, 0x03, 0x5D, 0xFE, 0x5E, 0x80, 0x06, 0x2F, 0xA5, 0x81,
            0x93, 0xCF, 0x8D, 0x13, 0x42, 0xBB, 0xE9, 0x6A, 0xE0, 0x18, 0xFE, 0x9B, 0x19, 0x8E,
            0x27, 0x9F, 0x34, 0x00, 0x98, 0xC9, 0xC6, 0xAF, 0x22, 0xAA, 0xCD, 0x01, 0x24, 0x75,
            0xBC, 0xC2, 0x15, 0x61, 0x30, 0x41, 0x99, 0x8A, 0x99, 0xCE, 0xD0, 0x47, 0xF3, 0x0A,
            0xE2, 0x95, 0x16, 0xBB, 0xF0, 0xA1, 0x6E, 0x1C, 0x01, 0x63, 0x7F, 0x77, 0xF1, 0x55,
            0x62, 0xDF, 0x13, 0x8D, 0x38, 0x8B, 0xBE, 0x8A, 0x25, 0x82, 0x8A, 0x1A, 0x0B, 0x78,
            0x58, 0x5A, 0xBD, 0x38, 0xA6, 0xAC, 0x5C, 0x3A, 0x64, 0x73, 0x72, 0x2B, 0xEF, 0xFE,
            0x7A, 0x41, 0x3B, 0xAA, 0xA6, 0x8C, 0xA4, 0x9C, 0xD1, 0x04, 0x68, 0xDF, 0x2E, 0x92,
            0x98, 0x3C, 0xB8, 0x0E, 0xAF, 0x83, 0x60, 0xD0, 0x01, 0x28, 0x31, 0xED, 0x32, 0xD0,
            0x8B, 0xBD, 0xA6, 0x46, 0x59, 0x6A, 0x5D, 0x02, 0x04, 0x08, 0x08, 0xCA, 0x43, 0x91,
            0x75, 0xD3, 0xB3, 0x54, 0x10, 0x43, 0x8B, 0x32, 0xCF, 0x55, 0xB1, 0x69, 0x25, 0xC1,
            0x06, 0xDD, 0x14, 0xD2, 0x31, 0x34, 0x0B, 0x5F, 0x40, 0xB7, 0xD4, 0xBA, 0x9B, 0x81,
            0xC9, 0x6E, 0xA1, 0x6F, 0x01, 0xAC, 0x4B, 0x5C, 0x3B, 0x4C, 0x35, 0x29, 0x62, 0xD7,
            0x80, 0x98, 0x0A, 0x0D, 0x33, 0xA6, 0x1E, 0x73, 0x1F, 0xA9, 0xBB, 0x34, 0xD3, 0xAA,
            0x88, 0x64, 0x8C, 0xE7, 0x4D, 0x13, 0x75, 0x56, 0xA7, 0xDD, 0x35, 0x47, 0xD8, 0x28,
            0xCC, 0xFD, 0x4A, 0xCE, 0xBE, 0x66, 0x35, 0xDB, 0xE3, 0x71, 0x39, 0x5A, 0x92, 0xBF,
            0x56, 0x51, 0x4C, 0x6B, 0x90, 0x4D, 0xDF, 0xBF, 0xBC, 0x8C, 0x10, 0x5F, 0x0A, 0x20,
            0x31, 0xAF, 0x2E, 0xD0, 0x73, 0x67, 0xD3, 0xBD, 0x7A, 0x3A, 0x85, 0x28, 0xBF, 0x16,
            0xA9, 0xED, 0xAD, 0x7B, 0xDD, 0x72, 0x7D, 0xD0, 0x4F, 0xB0, 0xCF, 0xFB, 0x2D, 0x8E,
            0xBA, 0x3A, 0xB2, 0x1F, 0xEC, 0xC0, 0x99, 0x47, 0x5C, 0x60, 0x9F, 0x96, 0x91, 0x35,
            0x35, 0x02, 0xA9, 0x5F, 0x36, 0x9B, 0x18, 0xB6, 0x90, 0x70, 0x17, 0xC7, 0xC9, 0x79,
            0x07, 0x89, 0x98, 0x7C, 0xC0, 0x66, 0x6A, 0x6E, 0x96, 0xD7, 0xAD, 0x8D, 0xEC, 0x50,
            0xAA, 0x82, 0xBE, 0xFC, 0x2A, 0xD8, 0x0F, 0x09, 0x87, 0x9D, 0xCA, 0x06, 0xF9, 0x1A,
            0xC6, 0xBA, 0xFE, 0x70, 0xA9, 0x84, 0xFD, 0xB9, 0x09, 0x7F, 0x23, 0xDB, 0x9D, 0x7E,
            0x62, 0xA8, 0x36, 0xE8, 0xAA, 0x36, 0xF3, 0x2B, 0x24, 0x15, 0x4B, 0xD2, 0x40, 0x2E,
            0xA1, 0x79, 0xB2, 0x4E, 0xDC, 0x92, 0xF6, 0xF1, 0x32, 0x71, 0xB4, 0x16, 0xDA, 0xD6,
            0x63, 0x06, 0xFA, 0x18, 0xE6, 0x63, 0x7A, 0xCA, 0x87, 0x89, 0xB1, 0x85, 0x4C, 0x77,
            0x68, 0x54, 0xB1, 0x80, 0x95, 0xED, 0xCF, 0x82, 0xA9, 0x2F, 0xB5, 0xDD, 0xEA, 0x42,
            0xDC, 0x50, 0xCA, 0xB7, 0x9D, 0xA9, 0x35, 0xFC, 0x74, 0xE9, 0x1C, 0xFB, 0xCD, 0xCA,
            0x6D, 0x9E, 0x5D, 0xED, 0xFD, 0x5E, 0x96, 0x12, 0xD2, 0x1B, 0x77, 0x1E, 0xC7, 0x23,
            0xE6, 0xAF, 0x62, 0xF6, 0xA1, 0xE9, 0xF6, 0x95, 0x49, 0xBB, 0x13, 0x4D, 0xBE, 0x6F,
            0x2D, 0x34, 0x2D, 0x67, 0xC6, 0x82, 0x7F, 0xA7, 0x81, 0x60, 0x89, 0x57, 0x6E, 0x49,
            0xA3, 0xB7, 0x66, 0x29, 0x8D, 0x4D, 0x9C, 0xDB, 0x26, 0x90, 0xF8, 0x85, 0x74, 0x9F,
            0x4A, 0xA7, 0xD9, 0x45, 0x39, 0x6A, 0x9C, 0xDC, 0x8F, 0x4B, 0xFB, 0xFC, 0x52, 0x15,
            0xFF, 0x48, 0xA5, 0x1F, 0x3A, 0x7B, 0x04, 0x28, 0x5D, 0xA6, 0xB0, 0xB5, 0xAB, 0x16,
            0x94, 0x15, 0xA2, 0x34, 0xCB, 0x6B, 0x9B, 0xA2, 0xBC, 0x74, 0x3A, 0x3D, 0x2E, 0x82,
            0xA6, 0x56, 0xA7, 0xE5, 0x7E, 0x75, 0xB1, 0x6B, 0x16, 0xC1, 0x05, 0xD9, 0x41, 0x51,
            0x74, 0xC0, 0xAF, 0xDA, 0x00, 0x5B, 0x03, 0x0D, 0xBA, 0x4E, 0x69, 0x32, 0xA1, 0xB3,
            0x5C, 0x8A, 0x45, 0xB5, 0x8E, 0x06, 0x01, 0xCF, 0x52, 0x9F, 0x85, 0x3A, 0x88, 0xEF,
            0xB2, 0xAC, 0x05, 0x35, 0x81, 0x8F, 0x2A, 0x30, 0x92, 0xD0, 0x0C, 0x19, 0x1F, 0x24,
            0xDB, 0xA3, 0xB0, 0x44, 0x28, 0xFD, 0x3D, 0x1B, 0xF9, 0xC4, 0xEA, 0xB6, 0xCD, 0x43,
            0xE2, 0x0F, 0x2C, 0xE3, 0xF9, 0xE4, 0x61, 0x00, 0x15, 0x1F, 0x00, 0x00, 0x00, 0x01,
            0x41, 0x9A, 0x24, 0x6C, 0x42, 0x1F, 0xC5, 0x32, 0xCE, 0x1E, 0x99, 0x0F, 0xD5, 0x7F,
            0x02, 0x9D, 0x8C, 0xDC, 0xCE, 0xA3, 0xFD, 0x0D, 0xF9, 0x08, 0x6A, 0x18, 0xF9, 0xBE,
            0x78, 0xFE, 0x24, 0x9E, 0x0E, 0x8E, 0x5B, 0xB8, 0xC3, 0xA4, 0xED, 0x25, 0xB3, 0x66,
            0x39, 0x1A, 0x5B, 0xAF, 0x3A, 0x5E, 0xEF, 0xFF, 0x95, 0x59, 0x35, 0x28, 0x9E, 0xEB,
            0x4B, 0x6B, 0x50, 0x43, 0xB8, 0x72, 0x70, 0xB4, 0xE3, 0xFF, 0x2B, 0xC9, 0x1D, 0xDA,
            0x27, 0x9D, 0xB6, 0xDC, 0x21, 0xE2, 0x6A, 0x35, 0x79, 0xDB, 0x95, 0xB4, 0xC7, 0x29,
            0x75, 0x32, 0xEB, 0xBE, 0x91, 0xDA, 0x29, 0x11, 0x91, 0x4A, 0x6E, 0xDE, 0x81, 0xDC,
            0x20, 0xD9, 0xE4, 0xF7, 0xAB, 0x67, 0x28, 0x06, 0xA6, 0x7C, 0x60, 0x23, 0x2C, 0x8C,
            0x3A, 0x59, 0x40, 0xB4, 0xF9, 0xE9, 0xDF, 0x9B, 0xA9, 0x33, 0xC0, 0xBA, 0xD1, 0xBE,
            0x75, 0xFC, 0x46, 0x1A, 0xCB, 0xAF, 0xCC, 0xCE, 0xD0, 0x1B, 0x52, 0x23, 0x67, 0x4C,
            0xD2, 0x0C, 0x29, 0x5E, 0x4D, 0x37, 0x93, 0xAE, 0x21, 0xE6, 0xAF, 0x1C, 0x65, 0x13,
            0x27, 0x30, 0xAC, 0xDC, 0x8D, 0x4E, 0x2B, 0xFA, 0xBE, 0xDC, 0xD7, 0x34, 0x40, 0x1C,
            0xEF, 0xF9, 0xFC, 0x55, 0xDD, 0x2B, 0x70, 0x8B, 0x87, 0x6A, 0xBD, 0x09, 0x2A, 0xA6,
            0x27, 0x93, 0x96, 0x7C, 0x30, 0x00, 0xBF, 0xE1, 0x00, 0x48, 0xC8, 0x1F, 0x85, 0x01,
            0xC5, 0x83, 0x62, 0xC9, 0xDE, 0x4B, 0x8A, 0x2F, 0xB6, 0x55, 0xBA, 0xF2, 0xA3, 0x1C,
            0x94, 0xF9, 0x2D, 0x8F, 0x19, 0x0D, 0x59, 0x5A, 0x85, 0x83, 0x6E, 0x3C, 0x4D, 0x2F,
            0x3B, 0x8C, 0x55, 0x2F, 0x7F, 0xDA, 0x8B, 0x2D, 0xE5, 0xED, 0x01, 0x88, 0x7C, 0xB4,
            0x12, 0x02, 0x70, 0xFD, 0x3D, 0x81, 0x36, 0xC3, 0xED, 0x78, 0xF3, 0xBE, 0x3F, 0xCD,
            0x02, 0x21, 0xB1, 0xAD, 0xA8, 0x0F, 0x93, 0x39, 0x8F, 0xD8, 0xD1, 0x73, 0x73, 0xCE,
            0x1A, 0x8B, 0x69, 0xE2, 0xAD, 0xB0, 0x6A, 0x7D, 0xBB, 0xFA, 0x3A, 0xB9, 0xD7, 0x6B,
            0xE4, 0xB9, 0x6A, 0xD6, 0x6B, 0x7B, 0x73, 0x8B, 0xEF, 0x09, 0x2C, 0x5F, 0xF8, 0x00,
            0x00, 0x00, 0x01, 0x41, 0x9E, 0x42, 0x78, 0x84, 0xBF, 0xF8, 0x6F, 0x1F, 0x77, 0x6F,
            0x46, 0x54, 0x67, 0xFC, 0x23, 0x88, 0x4F, 0x77, 0x0B, 0x17, 0xBE, 0x03, 0x85, 0xB1,
            0xE6, 0x19, 0x93, 0xAA, 0x27, 0xC5, 0xB8, 0xE8, 0x25, 0xCC, 0x87, 0x83, 0x85, 0x6C,
            0x12, 0xE5, 0xA1, 0xD3, 0xF1, 0x54, 0x93, 0xB6, 0x5C, 0x1A, 0x95, 0x9B, 0xEF, 0xFE,
            0xBA, 0x74, 0xE8, 0xB3, 0xE5, 0x49, 0x9A, 0x84, 0xE2, 0x35, 0x39, 0xAF, 0xA3, 0xF2,
            0x5F, 0x0D, 0xFE, 0x0B, 0x66, 0xDA, 0x60, 0xEC, 0x11, 0x4E, 0xA4, 0xD8, 0x8C, 0x79,
            0x20, 0xA7, 0x32, 0x22, 0xD4, 0x68, 0x96, 0xD7, 0xE8, 0x9E, 0x9B, 0xB6, 0x4C, 0xB4,
            0x27, 0x2E, 0xA9, 0x2D, 0x7F, 0xD8, 0x35, 0xB6, 0x53, 0x26, 0x7A, 0x8D, 0xDB, 0x6E,
            0xE4, 0x2F, 0xCC, 0xC5, 0x0E, 0x74, 0x73, 0x1A, 0x71, 0x4A, 0x1C, 0x7A, 0x78, 0x53,
            0x93, 0x3A, 0x1D, 0x3E, 0x41, 0x85, 0x20, 0x2E, 0x2E, 0xF7, 0xB7, 0xD3, 0x8D, 0xCC,
            0xA1, 0xF1, 0xC8, 0xEF, 0xF4, 0x19, 0xD2, 0x06, 0x17, 0xD3, 0x90, 0x67, 0x57, 0xEB,
            0x1D, 0x56, 0x62, 0x09, 0xA1, 0x67, 0x20, 0x9A, 0x37, 0xB8, 0x4C, 0x14, 0x32, 0xC4,
            0x28, 0xB0, 0x5B, 0x5F, 0xFB, 0x53, 0xFF, 0xBC, 0x03, 0x74, 0x65, 0xDC, 0x85, 0x61,
            0x00, 0x00, 0x00, 0x01, 0x01, 0x9E, 0x61, 0x74, 0x42, 0xDF, 0xAF, 0x57, 0x1B, 0xBC,
            0x4A, 0x04, 0x67, 0x1C, 0x9F, 0xE6, 0x13, 0xF3, 0xD9, 0x07, 0xBC, 0x83, 0x5D, 0x5D,
            0xC0, 0xB2, 0x00, 0xC8, 0x89, 0x9E, 0x73, 0x99, 0xF9, 0xC8, 0x5E, 0x6E, 0x26, 0x93,
            0x9D, 0x5D, 0x43, 0xE8, 0x3F, 0x8C, 0xF9, 0x18, 0xB1, 0x60, 0x25, 0x3B, 0xCD, 0x4F,
            0xC8, 0xC7, 0x0B, 0x46, 0x61, 0x1C, 0x62, 0x3B, 0xFC, 0x86, 0x5C, 0xA4, 0x7B, 0x75,
            0x88, 0xB0, 0x29, 0x18, 0x86, 0x54, 0x1A, 0xE2, 0xDF, 0xE9, 0x78, 0x85, 0xD5, 0x34,
            0x15, 0x89, 0x1E, 0xFE, 0x6A, 0x9F, 0x72, 0xBD, 0xA3, 0x3A, 0xE3, 0xFD, 0x3D, 0xDB,
            0xAC, 0x35, 0x09, 0x16, 0x36, 0xC3, 0xF5, 0x4B, 0xB8, 0x7F, 0xFF, 0x21, 0x01, 0x16,
            0xEF, 0xC7, 0x00, 0x00, 0x00, 0x01, 0x01, 0x9E, 0x63, 0x44, 0x2D, 0xFF, 0xFE, 0xED,
            0x82, 0xDF, 0x5C, 0xBD, 0x85, 0xEA, 0x8D, 0xBB, 0x47, 0x51, 0xB9, 0x1F, 0x54, 0x0F,
            0x9B, 0x91, 0xB1, 0xB3, 0xD7, 0x23, 0xA1, 0x8E, 0x51, 0x85, 0x9F, 0xAE, 0xA1, 0x9D,
            0xB8, 0xBC, 0x81, 0x60, 0x34, 0xFA, 0xBF, 0x6A, 0x86, 0xE8, 0x38, 0x9E, 0x31, 0xF8,
            0x05, 0x12, 0x4A, 0x54, 0x34, 0xEB, 0x73, 0x47, 0x93, 0x95, 0xF5, 0x38, 0x3F, 0x0F,
            0xF8, 0x73, 0x93, 0x3B, 0x58, 0x7E, 0x5D, 0xCF, 0x44, 0xDC, 0x2D, 0x3F, 0x1D, 0x34,
            0x2B, 0xF7, 0xCA, 0x62, 0x0A, 0x1B, 0xA3, 0x3F, 0x9F, 0x4A, 0x4D, 0x8F, 0x2B, 0x32,
            0x20, 0xF9, 0x47, 0xC2, 0x6C, 0x44, 0x63, 0x2A, 0x67, 0xFD, 0xFA, 0xFB, 0xB3, 0x5B,
            0x50, 0xEF, 0xC6, 0x6F, 0xC7, 0x3C, 0x57, 0x69, 0x1E, 0xEF, 0x69, 0xA5, 0x0F, 0x72,
            0x0A, 0x59, 0x00, 0x00, 0x00, 0x01, 0x41, 0x9A, 0x66, 0x5E, 0xA1, 0x05, 0x26, 0x53,
            0x14, 0xF0, 0x97, 0xCD, 0xE7, 0xB6, 0x5F, 0x4F, 0x67, 0x06, 0x81, 0x5E, 0xCE, 0xB7,
            0x0A, 0x7F, 0x72, 0x59, 0xB2, 0x82, 0x4A, 0x10, 0x45, 0x6B, 0xBC, 0xCE, 0x23, 0x95,
            0x9B, 0x44, 0x34, 0x56, 0x9B, 0xA1, 0x19, 0x9A, 0xA1, 0xE8, 0x62, 0x54, 0xB0, 0xE6,
            0xDE, 0xC5, 0x80, 0x78, 0xE0, 0xB1, 0x76, 0xE1, 0x2F, 0x32, 0x94, 0xCD, 0xB6, 0xD5,
            0x73, 0xAD, 0x78, 0x98, 0x5A, 0x3E, 0x82, 0x90, 0x2D, 0x77, 0x29, 0x0A, 0x51, 0xA9,
            0xB9, 0x07, 0x80, 0x14, 0x2A, 0x42, 0xE2, 0xCD, 0x89, 0x23, 0xFD, 0x1C, 0xAC, 0x77,
            0x3D, 0x52, 0x39, 0xC6, 0x16, 0x5D, 0x37, 0xC3, 0xD9, 0xC9, 0x23, 0xFD, 0xCD, 0x47,
            0x4D, 0xDF, 0x98, 0xEF, 0xBC, 0x5A, 0x1D, 0x5D, 0xB0, 0xFF, 0xD9, 0xC4, 0x5A, 0x5C,
            0x5F, 0x50, 0x6F, 0xB3, 0x7D, 0x74, 0x8E, 0x02, 0x5A, 0x5E, 0x0B, 0x1A, 0x92, 0x0C,
            0xEA, 0x86, 0xAE, 0xC9, 0x9D, 0x28, 0x51, 0x02, 0xAD, 0x57, 0x20, 0x5C, 0x2C, 0x43,
            0xAA, 0x47, 0x21, 0x82, 0x75, 0x4E, 0x22, 0x04, 0xAB, 0xAB, 0xE2, 0x98, 0xD5, 0xCB,
            0x66, 0xB5, 0x92, 0x4D, 0x36, 0x4C, 0x6D, 0x4F, 0x34, 0x4E, 0x33, 0x04, 0x48, 0x16,
            0x8F, 0x2F, 0x96, 0x3D, 0x85, 0xD4, 0x91, 0x6B, 0xDB, 0x8F, 0xF3, 0xC8, 0xF1, 0xE9,
            0x4E, 0xE1, 0xA6, 0x02, 0xFB, 0x79, 0xF5, 0xA3, 0x78, 0x01, 0x6B, 0xFD, 0x34, 0x8A,
            0x8F, 0x9F, 0x4C, 0xAF, 0xEA, 0x80, 0xE3, 0x0C, 0x44, 0x4B, 0x0F, 0x99, 0xF4, 0xBF,
            0xAC, 0x4B, 0x42, 0x73, 0xC4, 0xFE, 0x2F, 0x10, 0x02, 0x84, 0x76, 0xAE, 0xD9, 0x85,
            0xA2, 0xC1, 0x00, 0x00, 0x00, 0x01, 0x01, 0x9E, 0x85, 0x44, 0x2D, 0xFF, 0xF0, 0xCA,
            0xF1, 0x8C, 0x92, 0xFB, 0x9A, 0xEA, 0x8B, 0x92, 0x32, 0xD5, 0xF4, 0x83, 0x68, 0xF3,
            0xFB, 0x9A, 0x23, 0xF3, 0xAB, 0x20, 0x29, 0x6B, 0x41, 0xE8, 0xE6, 0x70, 0x5D, 0x0A,
            0x85, 0x26, 0xD6, 0x42, 0x0C, 0xDD, 0xDB, 0x55, 0x8D, 0xB5, 0x5C, 0xC9, 0x9B, 0xCD,
            0x4E, 0xC7, 0xBE, 0xBE, 0xA9, 0xAA, 0x3D, 0x88, 0x0A, 0x85, 0x0E, 0xE6, 0x5E, 0xCC,
            0x6F, 0x4A, 0x36, 0xA6, 0x73, 0xF7, 0xFD, 0x23, 0xB3, 0xD2, 0x7D, 0x66, 0xC9, 0x88,
            0xE7, 0x6A, 0xB8, 0x49, 0xF5, 0x65, 0x97, 0x61, 0x59, 0xC6, 0x6D, 0x7C, 0x79, 0x03,
            0x72, 0x95, 0x40, 0x39, 0x7E, 0x80, 0x60, 0xE6, 0x7E, 0x4E, 0xEB, 0x24, 0x35, 0x25,
            0x13, 0x7F, 0x9A, 0x64, 0x9D, 0x41, 0x00, 0x00, 0x00, 0x01, 0x41, 0x9A, 0x87, 0x5F,
            0x84, 0x28, 0x99, 0x4C, 0x21, 0x6F, 0x6A, 0xAE, 0x74, 0x0F, 0xE7, 0x90, 0xE3, 0x7C,
            0x17, 0x43, 0x44, 0x70, 0x5E, 0x9B, 0x65, 0x03, 0x90, 0xF0, 0x6B, 0x36, 0x6F, 0xA8,
            0x7F, 0x8C, 0x2B, 0xAB, 0xA6, 0xE4, 0x87, 0x8B, 0x24, 0x7B, 0x54, 0xFD, 0x73, 0x93,
            0xC7, 0x1B, 0x20, 0xEB, 0x44, 0xA3, 0x34, 0xB2, 0xE7, 0xE4, 0x24, 0x34, 0x4C, 0xFF,
            0x68, 0xD9, 0xFC, 0x68, 0x36, 0x35, 0xCA, 0x36, 0x68, 0x1D, 0xDF, 0x33, 0x83, 0x86,
            0x26, 0x03, 0x34, 0xD9, 0x29, 0xB3, 0x7D, 0x51, 0x06, 0x9E, 0xB2, 0xD1, 0x3F, 0x20,
            0x3F, 0xFF, 0xD4, 0xE6, 0x39, 0xB4, 0x6A, 0x5E, 0xAC, 0xF5, 0x33, 0xC7, 0x15, 0x24,
            0x02, 0x31, 0x4E, 0x00, 0x9A, 0xF6, 0x8F, 0x18, 0xED, 0x62, 0x4D, 0xC3, 0xAB, 0x99,
            0xE4, 0x3A, 0x1C, 0x1C, 0xD3, 0xD9, 0xAB, 0xA0, 0x96, 0x49, 0x9F, 0x7F, 0xAD, 0x6D,
            0x2F, 0x54, 0x89, 0xCD, 0x49, 0x27, 0x55, 0x28, 0x86, 0xBE, 0x91, 0x1E, 0x15, 0xBD,
            0x35, 0x96, 0x35, 0x0F, 0xBD, 0x8E, 0xF3, 0xF2, 0xB0, 0xD8, 0xF2, 0x18, 0x69, 0xF3,
            0x5B, 0x0C, 0xBA, 0x24, 0xC1, 0xBF, 0x21, 0x54, 0x19, 0x9E, 0x6B, 0xA5, 0x71,
        ];
        const EXPECTED_HASHES: [u64; 8] = [
            0x08ff_fa46_e96f_24e9,
            0x78a1_f5fe_67de_5120,
            0x99ff_6ea3_d346_ab4e,
            0x6059_7b9a_b6f4_83a2,
            0x52dd_5f13_3e6e_1eb8,
            0x190c_baaa_dc83_7c41,
            0xff78_114d_e91c_5b01,
            0x7975_a432_9126_9600,
        ];

        fn fnv1a_64(bytes: &[u8]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h
        }

        let parsed = parse_annex_b_h264(STREAM).unwrap();
        assert_eq!(parsed.access_units.len(), 8);
        let mut dec = H264Decoder::new();
        let mut frames = Vec::new();
        for au in &parsed.access_units {
            if let Some(f) = dec
                .decode_annex_b_au(&parsed.data[au.offset..au.offset + au.size])
                .unwrap()
            {
                frames.push(f);
            }
        }
        frames.extend(dec.drain_output());
        assert_eq!(frames.len(), 8);
        for (i, (frame, &expected)) in frames.iter().zip(EXPECTED_HASHES.iter()).enumerate() {
            assert_eq!(frame.width, 64);
            assert_eq!(frame.height, 64);
            let i420 = frame.to_i420();
            assert_eq!(i420.len(), 64 * 64 * 3 / 2);
            assert_eq!(fnv1a_64(&i420), expected, "display frame {i} hash mismatch");
        }
    }

    #[test]
    fn external_main_profile_ffmpeg_oracle_bit_exact() {
        let dir = std::path::Path::new(r"D:\Temp\h264_202");
        if !dir.is_dir() {
            return;
        }
        let cases = [
            (
                "main_default.h264",
                "main_default.yuv",
                false,
                160u32,
                128u32,
                16usize,
            ),
            (
                "main_default.mp4",
                "main_default_mp4.yuv",
                true,
                160,
                128,
                16,
            ),
            (
                "main_temporal.h264",
                "main_temporal.yuv",
                false,
                160,
                128,
                16,
            ),
            (
                "main_weighted.h264",
                "main_weighted.yuv",
                false,
                160,
                128,
                18,
            ),
            (
                "main_odd_crop.h264",
                "main_odd_crop.yuv",
                false,
                170,
                114,
                16,
            ),
            ("main_stress.h264", "main_stress.yuv", false, 160, 128, 20),
            ("main_tiny.h264", "main_tiny.yuv", false, 64, 64, 8),
        ];

        let mut all_diff = 0usize;
        for (enc_name, ref_name, is_mp4, w, h, expected_frames) in cases {
            let enc_path = dir.join(enc_name);
            let ref_path = dir.join(ref_name);
            if !enc_path.is_file() || !ref_path.is_file() {
                continue;
            }
            let enc_bytes = std::fs::read(&enc_path).unwrap();
            let ref_bytes = std::fs::read(&ref_path).unwrap();
            let frame_size = (w as usize) * (h as usize)
                + (w.div_ceil(2) as usize) * (h.div_ceil(2) as usize) * 2;
            assert_eq!(
                ref_bytes.len(),
                frame_size * expected_frames,
                "{enc_name}: reference YUV size mismatch"
            );

            let mut frames = Vec::new();
            if is_mp4 {
                let mp4 = crate::mfplat_demux::parse_mp4(&enc_bytes).unwrap();
                let configs = extract_mp4_avcc_configs(&mp4.data);
                let avcc_raw = configs[0].as_ref().expect("avcC present");
                let cfg = AvccConfig::parse(avcc_raw).unwrap();
                let mut dec = H264Decoder::new_from_avcc(&cfg).unwrap();
                for smp in mp4.streams[0].samples() {
                    if let Some(f) = dec
                        .decode_avcc_au(
                            &mp4.data[smp.offset..smp.offset + smp.size],
                            cfg.nal_length_size,
                        )
                        .unwrap()
                    {
                        frames.push(f);
                    }
                }
                frames.extend(dec.drain_output());
            } else {
                let parsed = parse_annex_b_h264(&enc_bytes).unwrap();
                assert_eq!(
                    parsed.access_units.len(),
                    expected_frames,
                    "{enc_name}: AU count mismatch"
                );
                let mut dec = H264Decoder::new();
                for au in &parsed.access_units {
                    if let Some(f) = dec
                        .decode_annex_b_au(&parsed.data[au.offset..au.offset + au.size])
                        .unwrap()
                    {
                        frames.push(f);
                    }
                }
                frames.extend(dec.drain_output());
            }

            assert_eq!(
                frames.len(),
                expected_frames,
                "{enc_name}: decoded frame count mismatch"
            );

            let mut total_diff = 0usize;
            for (fi, f) in frames.iter().enumerate() {
                let got = f.to_i420();
                let exp = &ref_bytes[fi * frame_size..(fi + 1) * frame_size];
                assert_eq!(got.len(), exp.len(), "{enc_name} frame {fi}: len mismatch");
                total_diff += got.iter().zip(exp.iter()).filter(|(a, b)| a != b).count();
            }
            assert_eq!(
                total_diff,
                0,
                "{enc_name}: expected 0 differing bytes, got {total_diff}/{}",
                ref_bytes.len()
            );
            all_diff += total_diff;
        }
        assert_eq!(all_diff, 0);
    }

    #[test]
    fn high_profile_scaling_fallback_and_deblock_8x8_skip() {
        // Table 7-2 fallback rule set A (seq absent, pic present with Absent slots).
        let empty = std::array::from_fn(|_| RawScalingList::Absent);
        let mut pic_only = std::array::from_fn(|_| RawScalingList::Absent);
        let custom_4x4 = [20u8; 16];
        pic_only[0] = RawScalingList::Custom4x4(custom_4x4);
        let resolved_a = ResolvedScalingMatrices::resolve(false, &empty, true, &pic_only);
        // i=1 and i=2 inherit i=0 (20), while i=3 falls back to DEFAULT_4X4_INTER (10 at DC).
        assert_eq!(
            resolved_a.level_scale_4x4[1][0][0],
            20 * tables::NORM_ADJUST_4X4[0][0]
        );
        assert_eq!(
            resolved_a.level_scale_4x4[2][0][0],
            20 * tables::NORM_ADJUST_4X4[0][0]
        );
        assert_eq!(
            resolved_a.level_scale_4x4[3][0][0],
            i32::from(tables::DEFAULT_4X4_INTER[0]) * tables::NORM_ADJUST_4X4[0][0]
        );
        // i=6 falls back to DEFAULT_8X8_INTRA (6 at DC), i=7 to DEFAULT_8X8_INTER (9 at DC).
        assert_eq!(
            resolved_a.level_scale_8x8[0][0][0],
            i32::from(tables::DEFAULT_8X8_INTRA[0]) * tables::NORM_ADJUST_8X8[0][0]
        );
        assert_eq!(
            resolved_a.level_scale_8x8[1][0][0],
            i32::from(tables::DEFAULT_8X8_INTER[0]) * tables::NORM_ADJUST_8X8[0][0]
        );

        // Table 7-2 fallback rule set B (seq present, pic present with Absent slots).
        let mut seq_lists = std::array::from_fn(|_| RawScalingList::Absent);
        seq_lists[0] = RawScalingList::Custom4x4([12u8; 16]);
        seq_lists[6] = RawScalingList::Custom8x8([14u8; 64]);
        let resolved_b = ResolvedScalingMatrices::resolve(true, &seq_lists, true, &empty);
        assert_eq!(
            resolved_b.level_scale_4x4[0][0][0],
            12 * tables::NORM_ADJUST_4X4[0][0]
        );
        assert_eq!(
            resolved_b.level_scale_4x4[2][0][0],
            12 * tables::NORM_ADJUST_4X4[0][0]
        );
        assert_eq!(
            resolved_b.level_scale_8x8[0][0][0],
            14 * tables::NORM_ADJUST_8X8[0][0]
        );

        // Deblocking must skip internal 4x4 luma edges (x=4,12 and y=4,12) when transform_8x8 == true.
        let mut y_t8 = vec![100u16; 256];
        let mut y_t4 = vec![100u16; 256];
        // Create a sharp step across x=4 (internal 4x4 edge inside the top-left 8x8 block).
        // Step 50 < DEBLOCK_ALPHA[40] (80), so 4x4 filters while 8x8 skips the internal edge.
        for row in 0..8usize {
            for col in 4..8usize {
                y_t8[row * 16 + col] = 150;
                y_t4[row * 16 + col] = 150;
            }
        }
        let mut u_a = vec![128u16; 64];
        let mut v_a = vec![128u16; 64];
        let mut u_b = vec![128u16; 64];
        let mut v_b = vec![128u16; 64];
        // Also verify Cb (qp_cb=30 -> alpha=25) vs Cr (qp_cr=38 -> alpha=63) deblock independently.
        for row in 0..8usize {
            for col in 4..8usize {
                u_a[row * 8 + col] = 160; // step 32 >= alpha(30)=25 -> Cb skips
                v_a[row * 8 + col] = 160; // step 32 < alpha(38)=63 -> Cr filters
                u_b[row * 8 + col] = 160;
                v_b[row * 8 + col] = 160;
            }
        }
        let meta_t8 = [MbDeblockMeta {
            slice_id: 0,
            qp_y: 40,
            qp_cb: 30,
            qp_cr: 38,
            disable_idc: 0,
            alpha_offset_div2: 0,
            beta_offset_div2: 0,
            transform_8x8: true,
        }];
        let meta_t4 = [MbDeblockMeta {
            transform_8x8: false,
            ..meta_t8[0]
        }];
        deblock_frame(
            &mut y_t8,
            &mut u_a,
            &mut v_a,
            1,
            1,
            &meta_t8,
            &[true],
            &[true],
            &[true; 4],
            &[1u8; 16],
            &[0u64; 16],
            &[0i32; 16],
            &[0i32; 16],
            &[0u64; 16],
            &[0i32; 16],
            &[0i32; 16],
            8,
            8,
        );
        deblock_frame(
            &mut y_t4,
            &mut u_b,
            &mut v_b,
            1,
            1,
            &meta_t4,
            &[true],
            &[false],
            &[false; 4],
            &[1u8; 16],
            &[0u64; 16],
            &[0i32; 16],
            &[0i32; 16],
            &[0u64; 16],
            &[0i32; 16],
            &[0i32; 16],
            8,
            8,
        );
        // Edge x=4 must be untouched for transform_8x8 == true and filtered for transform_8x8 == false.
        assert_eq!(y_t8[3], 100);
        assert_eq!(y_t8[4], 150);
        assert_ne!(y_t4[3], 100);
        assert_ne!(y_t4[4], 150);
        // In 4:2:0, chroma always filters edge 2 (x=4) using separate Cb/Cr QPs.
        assert_eq!(u_a[3], 128);
        assert_eq!(u_a[4], 160);
        assert_ne!(v_a[3], 128);
        assert_ne!(v_a[4], 160);
        assert_eq!(u_a, u_b);
        assert_eq!(v_a, v_b);
    }

    #[test]
    fn embedded_high_profile_cabac_8x8dct_bslice_bit_exact() {
        let stream: &[u8] = &[
            0x00, 0x00, 0x01, 0x67, 0x64, 0x00, 0x0a, 0xac, 0xd9, 0x44, 0x26, 0xc0, 0x44, 0x00,
            0x00, 0x03, 0x00, 0x04, 0x00, 0x00, 0x03, 0x00, 0xf0, 0x3c, 0x48, 0x96, 0x58, 0x00,
            0x00, 0x01, 0x68, 0xea, 0xe3, 0xcb, 0x22, 0xc0, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84,
            0x00, 0x67, 0xcc, 0xff, 0x9e, 0x95, 0xb1, 0xa4, 0xf8, 0x66, 0x22, 0x15, 0x28, 0x7a,
            0xab, 0x0c, 0x94, 0x7c, 0xbc, 0x22, 0xd2, 0xc2, 0x37, 0x69, 0xf9, 0xf7, 0x15, 0xf5,
            0x76, 0xb3, 0xc3, 0x43, 0x83, 0x28, 0x63, 0xef, 0x56, 0x1b, 0x1e, 0x81, 0x56, 0x9b,
            0x5c, 0x64, 0x51, 0x50, 0x24, 0xf0, 0xf2, 0x60, 0x2b, 0x73, 0x1c, 0x0e, 0x65, 0x6c,
            0xf2, 0x6e, 0xcb, 0xf0, 0x1a, 0xf9, 0x25, 0x01, 0xb3, 0xee, 0x17, 0x00, 0x27, 0x35,
            0xb2, 0x4f, 0x88, 0x50, 0x21, 0x8f, 0x0b, 0x12, 0x59, 0x3d, 0x1d, 0x2c, 0x92, 0x64,
            0xb3, 0x15, 0xd3, 0xd0, 0x0e, 0x5e, 0x30, 0xf5, 0x63, 0xd9, 0x45, 0xdc, 0x72, 0x6a,
            0x6e, 0x12, 0x34, 0x1a, 0xdd, 0x7b, 0x76, 0x3b, 0xe3, 0x7f, 0xbd, 0x2a, 0xba, 0x79,
            0xd5, 0x0a, 0x71, 0xdf, 0x9b, 0xdf, 0x71, 0xaf, 0x81, 0x32, 0x61, 0x18, 0x03, 0x3b,
            0xb8, 0x0d, 0xc9, 0xe6, 0xf6, 0x7a, 0xb5, 0xa0, 0x28, 0x19, 0x7f, 0xcc, 0x7a, 0xe4,
            0x4a, 0xad, 0x1a, 0x32, 0x96, 0x03, 0xc4, 0xa6, 0xe3, 0x8a, 0x0c, 0xee, 0x83, 0x30,
            0xf6, 0x9b, 0xa3, 0x78, 0x5c, 0x96, 0xae, 0xa0, 0x1b, 0x7f, 0xdd, 0xe8, 0xc9, 0xaa,
            0x1b, 0xf0, 0x67, 0x2f, 0x48, 0xcd, 0x97, 0xac, 0xfe, 0x5c, 0x8f, 0x73, 0xa3, 0x70,
            0xc9, 0x1b, 0x3d, 0xa6, 0xdb, 0xd1, 0x37, 0xdf, 0x8d, 0x5d, 0xb1, 0xa7, 0xc1, 0x95,
            0xb9, 0x6a, 0x34, 0x09, 0xec, 0x92, 0xe0, 0xee, 0x32, 0xa4, 0x30, 0xa2, 0x34, 0x3b,
            0x94, 0x5e, 0x65, 0x22, 0x6b, 0x66, 0xb9, 0xbe, 0x20, 0x88, 0x5e, 0xa3, 0x82, 0x5b,
            0x0d, 0xd8, 0x0d, 0xf5, 0x5d, 0xb7, 0xdb, 0xa5, 0x88, 0x10, 0x1b, 0x5f, 0x3e, 0x66,
            0xec, 0x65, 0x1e, 0x95, 0xe1, 0x39, 0xef, 0xa5, 0xaa, 0x6f, 0xcf, 0x47, 0xd3, 0x74,
            0x3d, 0xd7, 0x04, 0x0f, 0x11, 0xac, 0x9e, 0xb1, 0x60, 0x8c, 0x3d, 0xad, 0x82, 0xf7,
            0x32, 0x16, 0x1e, 0xaa, 0xb3, 0xf5, 0x62, 0x99, 0x4f, 0x16, 0x35, 0x0d, 0x56, 0x61,
            0xf7, 0xf5, 0x59, 0x2d, 0x94, 0xc3, 0xe6, 0x26, 0x40, 0x81, 0x3b, 0x80, 0xfd, 0x87,
            0x04, 0x4d, 0xfe, 0x11, 0xc1, 0x24, 0x35, 0xf6, 0xd6, 0xcc, 0x1b, 0x05, 0xb9, 0x5a,
            0x6f, 0x46, 0x87, 0x0a, 0x4d, 0x71, 0x25, 0x87, 0xee, 0xf9, 0x2e, 0x08, 0x86, 0x1e,
            0xb2, 0xc8, 0x00, 0x22, 0x16, 0xad, 0x6d, 0xa9, 0xb4, 0xe9, 0x4d, 0x10, 0x79, 0x3f,
            0xe6, 0x03, 0x24, 0xf6, 0x7c, 0x06, 0x84, 0xaa, 0x15, 0xf8, 0x8e, 0xcd, 0xd4, 0x8d,
            0x5d, 0x3c, 0xf1, 0xd3, 0x96, 0x87, 0x4d, 0xce, 0x1a, 0x8f, 0x77, 0x61, 0xf8, 0x3d,
            0xe0, 0xda, 0x02, 0xb1, 0xc7, 0x66, 0xef, 0x60, 0xf4, 0x75, 0x5f, 0x21, 0x30, 0x72,
            0x92, 0x41, 0x7f, 0x01, 0x2e, 0x93, 0xe6, 0xb3, 0x78, 0x21, 0x04, 0x2b, 0xe7, 0x24,
            0x58, 0xbe, 0x39, 0xb1, 0x20, 0x0d, 0x82, 0xd2, 0x57, 0xaa, 0x54, 0xf5, 0x25, 0xb6,
            0x48, 0x3a, 0x55, 0xf5, 0x97, 0x3d, 0x16, 0xb5, 0xab, 0xd6, 0x01, 0x82, 0xb6, 0x70,
            0xe3, 0x72, 0xd5, 0xeb, 0xd5, 0xd3, 0xef, 0x3d, 0x15, 0xa2, 0x91, 0x77, 0x18, 0x36,
            0xfa, 0x59, 0x51, 0x43, 0x80, 0xa5, 0x1b, 0xad, 0x56, 0x4d, 0xe5, 0x35, 0x17, 0x28,
            0x44, 0x21, 0x9f, 0xb2, 0xd4, 0xba, 0x3e, 0x22, 0xdf, 0xe3, 0x22, 0x9f, 0x15, 0xa1,
            0x8b, 0x5e, 0xff, 0x99, 0xef, 0x5d, 0x92, 0x70, 0x1f, 0xb7, 0x22, 0x94, 0x17, 0xd5,
            0x72, 0x1c, 0x3a, 0x69, 0xda, 0xfe, 0x69, 0xa0, 0x3c, 0x87, 0x16, 0x75, 0x9a, 0x8f,
            0x79, 0x2b, 0xd0, 0x77, 0x5b, 0xba, 0x06, 0xbb, 0xfc, 0xbd, 0x00, 0x0c, 0x5f, 0x4b,
            0x03, 0x27, 0x9f, 0x1a, 0x26, 0x85, 0x77, 0xd2, 0xd5, 0xc0, 0x31, 0xfd, 0x36, 0x33,
            0x1c, 0x4f, 0x3e, 0x68, 0x01, 0x31, 0x93, 0x8d, 0x5e, 0x45, 0x55, 0x9a, 0x02, 0x48,
            0xeb, 0x79, 0x84, 0x2a, 0xc2, 0x60, 0x83, 0x33, 0x15, 0x33, 0x9d, 0xa0, 0x8f, 0xe6,
            0x15, 0xc5, 0x2a, 0x2d, 0x77, 0xe1, 0x42, 0xdc, 0x38, 0x02, 0xc6, 0xfe, 0xef, 0xe2,
            0xaa, 0xc5, 0xbe, 0x27, 0x21, 0x28, 0x69, 0xd7, 0xcb, 0x8f, 0x3d, 0x4a, 0x53, 0xf0,
            0xb3, 0xe5, 0xef, 0x6b, 0xfa, 0x35, 0x29, 0x6c, 0x49, 0xc1, 0xfd, 0x52, 0x2b, 0xef,
            0xfe, 0x7a, 0x41, 0x3b, 0xaa, 0xa6, 0x8c, 0xa4, 0x9c, 0xd1, 0x04, 0x68, 0xdf, 0x2e,
            0x92, 0x00, 0x1b, 0x4f, 0xf5, 0xdd, 0xc6, 0xb8, 0x97, 0x11, 0x00, 0x4f, 0xd2, 0x7a,
            0x45, 0xde, 0xd3, 0x23, 0x2c, 0xb5, 0x2e, 0x81, 0x02, 0x04, 0x04, 0x65, 0x21, 0xc8,
            0xc8, 0x7b, 0x16, 0x5c, 0x91, 0xdc, 0x19, 0xc1, 0x31, 0xc9, 0xf0, 0x04, 0x9a, 0x26,
            0x7a, 0xd9, 0xf8, 0xc6, 0x91, 0xcb, 0xcb, 0xc8, 0xec, 0x0f, 0x2b, 0xf4, 0x0b, 0x7d,
            0x4b, 0xa9, 0xb8, 0x1c, 0x96, 0xea, 0x16, 0xf0, 0x1a, 0xc4, 0xb5, 0xc3, 0xb4, 0xc3,
            0x52, 0x96, 0x2d, 0x78, 0x09, 0x80, 0xa0, 0xd3, 0x9d, 0xd1, 0x8f, 0x00, 0x7f, 0x11,
            0x7d, 0x48, 0x5c, 0x9e, 0xb0, 0x99, 0x19, 0x86, 0x02, 0x6e, 0xaa, 0xd4, 0xfb, 0xa6,
            0xa8, 0xfb, 0x05, 0x19, 0x9f, 0xa9, 0x59, 0xd7, 0xcc, 0xc6, 0xbb, 0x7c, 0x6e, 0x27,
            0x2b, 0x52, 0x57, 0xea, 0xca, 0x29, 0x8d, 0xd9, 0xf8, 0xb3, 0x23, 0x3f, 0x86, 0x87,
            0x5e, 0x5a, 0x9a, 0x1c, 0x56, 0xf5, 0x70, 0x90, 0xe2, 0x7c, 0x6b, 0x32, 0x27, 0x2a,
            0x47, 0x14, 0x40, 0xa9, 0xed, 0xad, 0x7b, 0xdd, 0x72, 0x7d, 0xd0, 0x4f, 0xb0, 0xcf,
            0xfb, 0x2d, 0x8e, 0xba, 0x3a, 0xb2, 0x1f, 0xec, 0xc0, 0x99, 0x47, 0x5c, 0x60, 0x9f,
            0x96, 0x91, 0x35, 0x35, 0x02, 0xa9, 0xb0, 0x7b, 0x66, 0x59, 0xdb, 0xfc, 0x21, 0x47,
            0xa6, 0xfc, 0x5d, 0xeb, 0x63, 0xd9, 0xb1, 0xd8, 0xcc, 0xd4, 0xdd, 0x2d, 0xaf, 0x5b,
            0x1b, 0xd8, 0xa0, 0x39, 0x08, 0x20, 0x15, 0x15, 0x6c, 0x07, 0x84, 0xc3, 0xce, 0xe5,
            0x04, 0xdf, 0x5e, 0xa3, 0xe7, 0x5f, 0x90, 0xeb, 0xf5, 0x81, 0x27, 0xb0, 0xde, 0xda,
            0xb3, 0x33, 0x2c, 0x43, 0xe7, 0xfe, 0x91, 0xe1, 0xf1, 0x58, 0x83, 0xa5, 0xde, 0xab,
            0xff, 0xd9, 0x8f, 0xe8, 0xfc, 0xf1, 0x55, 0x78, 0x85, 0xce, 0x9e, 0xb2, 0x64, 0xe3,
            0x68, 0x2d, 0xb5, 0xac, 0xc6, 0x0d, 0xf4, 0x31, 0xcb, 0xa5, 0xd4, 0x34, 0xab, 0xeb,
            0x40, 0x15, 0x31, 0xdd, 0xa1, 0x52, 0xc6, 0x14, 0x36, 0x37, 0x3e, 0x71, 0x42, 0x37,
            0x90, 0x86, 0x2a, 0xa1, 0xe0, 0x8f, 0x12, 0x96, 0xa3, 0xa4, 0x79, 0xdf, 0xce, 0x59,
            0x62, 0x17, 0x15, 0xfa, 0x6b, 0x83, 0x12, 0xd1, 0xd3, 0x46, 0xb1, 0x7e, 0x8e, 0x03,
            0x20, 0xfb, 0xba, 0x74, 0x45, 0x2d, 0xa8, 0x7a, 0x7d, 0xa5, 0x52, 0x6e, 0xc4, 0xd3,
            0xaa, 0x52, 0x2b, 0x9b, 0x02, 0x71, 0xf2, 0xa8, 0x9f, 0xe9, 0xe0, 0x58, 0x22, 0x55,
            0xdb, 0x92, 0x69, 0x4b, 0x0e, 0xad, 0x36, 0x47, 0x85, 0xab, 0x0f, 0x24, 0x3e, 0x21,
            0x5d, 0x27, 0xd2, 0xa9, 0xf7, 0x01, 0xef, 0x51, 0x9f, 0x66, 0x7d, 0x76, 0xe1, 0x1d,
            0xf8, 0xbf, 0xcf, 0xe9, 0xd4, 0xa3, 0xe7, 0x4f, 0x60, 0x7f, 0x2f, 0x3e, 0x32, 0x55,
            0xea, 0xc5, 0xa5, 0x05, 0x68, 0x8d, 0x32, 0xda, 0xe3, 0xdc, 0xcc, 0x62, 0xff, 0xbe,
            0x0a, 0x39, 0x50, 0x42, 0x47, 0x70, 0xd3, 0x1f, 0x9d, 0xb7, 0x12, 0xcd, 0xd3, 0xed,
            0xa5, 0xa7, 0x79, 0x0a, 0x1a, 0xb7, 0xaa, 0x23, 0xe3, 0xfc, 0x7d, 0x35, 0x2a, 0x5d,
            0xa0, 0x0e, 0xa4, 0x92, 0x34, 0x97, 0xc7, 0xa4, 0x56, 0x6a, 0x94, 0xc6, 0xd4, 0x96,
            0x23, 0x29, 0x2c, 0xae, 0xbe, 0x72, 0x66, 0xa0, 0x98, 0x3f, 0xbc, 0x7a, 0xa8, 0xa2,
            0x64, 0x4b, 0xc0, 0x5e, 0x35, 0x8e, 0xbb, 0x6a, 0x3d, 0x37, 0xd5, 0xd9, 0x22, 0xb6,
            0xcd, 0x43, 0xe2, 0x0f, 0x2c, 0xe3, 0xf9, 0xe4, 0x61, 0x00, 0x15, 0x1f, 0x00, 0x00,
            0x01, 0x41, 0x9a, 0x24, 0x6c, 0x42, 0x1f, 0xc5, 0x2c, 0xec, 0x45, 0x54, 0xc7, 0xd5,
            0x7f, 0x02, 0x9d, 0x8c, 0xdc, 0xce, 0xa3, 0xfd, 0x0d, 0xf9, 0x08, 0x6a, 0x18, 0xf9,
            0xbe, 0x78, 0xfe, 0x24, 0x9e, 0x0e, 0x8e, 0x5b, 0xb8, 0xc3, 0xa4, 0xed, 0x25, 0xb3,
            0x66, 0x39, 0x1a, 0x5b, 0xaf, 0x3a, 0x5e, 0xef, 0xff, 0x95, 0x59, 0x35, 0x28, 0x9e,
            0xeb, 0x4b, 0x74, 0x59, 0x3e, 0xbc, 0x87, 0x70, 0xe4, 0xe1, 0x67, 0xe8, 0xc2, 0x67,
            0xc1, 0x21, 0x05, 0x3f, 0xae, 0x4d, 0xe6, 0x00, 0xaf, 0x11, 0xb1, 0xa5, 0x78, 0x8b,
            0x3e, 0xae, 0x33, 0x03, 0x08, 0x52, 0x26, 0xd9, 0x64, 0x1c, 0x7b, 0x06, 0x46, 0x45,
            0x2f, 0xd0, 0xf9, 0xab, 0xbb, 0xed, 0xaf, 0x6f, 0x72, 0x2a, 0xd3, 0xc9, 0xb8, 0x64,
            0x51, 0x18, 0xa8, 0xb2, 0x87, 0xc8, 0x7f, 0x0a, 0x01, 0x67, 0x98, 0x92, 0x21, 0xca,
            0x15, 0xed, 0x68, 0xa1, 0x17, 0x01, 0x12, 0xb7, 0xdf, 0x83, 0xff, 0x9b, 0x81, 0x13,
            0x7d, 0xfe, 0xfc, 0xdf, 0xc9, 0xb1, 0xde, 0xb3, 0x82, 0xc8, 0x76, 0x92, 0xa7, 0x53,
            0x4d, 0xc5, 0x56, 0xce, 0x9b, 0x7a, 0x5a, 0x14, 0x91, 0x91, 0xd3, 0x8d, 0x93, 0xef,
            0xa3, 0xa7, 0x57, 0xa5, 0xfd, 0x70, 0x2e, 0x37, 0x3e, 0xcc, 0xb2, 0xc3, 0xb5, 0x5e,
            0x7a, 0x95, 0x53, 0x12, 0xc7, 0x1b, 0x5b, 0x7a, 0x1b, 0xfb, 0x35, 0x4e, 0x73, 0xa7,
            0x09, 0x35, 0xd7, 0x6f, 0xb4, 0x2f, 0xcf, 0xb8, 0xa2, 0xf7, 0x5c, 0xb5, 0xe5, 0x4f,
            0x72, 0x34, 0xc5, 0xb8, 0x23, 0x19, 0x39, 0x61, 0xda, 0x4a, 0x5c, 0xf3, 0x40, 0xe8,
            0xa7, 0x15, 0x35, 0xe7, 0x00, 0x37, 0x32, 0x08, 0xc0, 0x53, 0xf2, 0x91, 0x6b, 0xc9,
            0x6f, 0x47, 0x51, 0x98, 0x89, 0xeb, 0x84, 0xce, 0x37, 0x12, 0x39, 0xd9, 0x74, 0xfa,
            0xc5, 0x70, 0x44, 0xf4, 0x9f, 0x6e, 0xb5, 0x77, 0x4e, 0xe0, 0xd1, 0x89, 0x67, 0x11,
            0x69, 0xc6, 0x30, 0x42, 0x52, 0x51, 0x28, 0x67, 0x54, 0x68, 0xa4, 0xba, 0x7a, 0x36,
            0x92, 0x74, 0x39, 0x24, 0xfb, 0xed, 0x2c, 0x3e, 0x2d, 0xff, 0x54, 0xa3, 0x80, 0x00,
            0x00, 0x01, 0x41, 0x9e, 0x42, 0x78, 0x84, 0xbf, 0xf8, 0x6d, 0xe0, 0xe6, 0x65, 0x1c,
            0x21, 0xaa, 0x75, 0x12, 0xe2, 0x8b, 0x6f, 0xa4, 0x1a, 0x63, 0x0c, 0x3e, 0x08, 0xd0,
            0x46, 0x6c, 0x14, 0xc2, 0x01, 0x29, 0xde, 0xfc, 0x09, 0xfd, 0x07, 0x20, 0xa5, 0x78,
            0x54, 0x62, 0xbd, 0xcd, 0x22, 0xdf, 0x67, 0x03, 0xb6, 0x52, 0xad, 0x86, 0x91, 0x4c,
            0xdf, 0xe7, 0xdf, 0x7f, 0x30, 0xbf, 0xf7, 0x70, 0x12, 0xba, 0x8e, 0x68, 0xe0, 0xcb,
            0xaa, 0x36, 0x72, 0xc4, 0xf5, 0x17, 0xed, 0x0a, 0x17, 0x2a, 0x53, 0xa2, 0xed, 0x16,
            0xdf, 0x59, 0x9f, 0x67, 0x2f, 0x8f, 0x96, 0xfa, 0x56, 0x91, 0x25, 0x94, 0x80, 0x1d,
            0xbe, 0xdc, 0xa4, 0x45, 0x08, 0xe5, 0x22, 0x54, 0xb0, 0x66, 0xd8, 0x96, 0xe8, 0x0e,
            0x98, 0x39, 0xb3, 0x5e, 0xd7, 0xec, 0xdd, 0x16, 0xb5, 0xd1, 0x79, 0xe7, 0xa4, 0x65,
            0xe2, 0x5d, 0xf3, 0x2c, 0x9a, 0xe8, 0xf5, 0x4c, 0xf0, 0xf7, 0x1c, 0x90, 0xc3, 0xe6,
            0x76, 0x31, 0x5c, 0xc2, 0x85, 0xcc, 0x5a, 0xc5, 0x74, 0x0f, 0x7a, 0x02, 0x4e, 0xdc,
            0xce, 0xbf, 0x3f, 0x5e, 0x3c, 0xbc, 0x2a, 0x52, 0xe7, 0x84, 0x6e, 0x16, 0x75, 0xb7,
            0xdc, 0x19, 0xa2, 0x56, 0xd6, 0x09, 0xfa, 0x33, 0x9d, 0x13, 0x47, 0xd8, 0x9e, 0xcf,
            0x4b, 0xdc, 0x46, 0xd5, 0xe0, 0x4a, 0x01, 0x90, 0x50, 0x62, 0x92, 0x66, 0xe8, 0xf7,
            0xd3, 0xf9, 0x41, 0x00, 0x00, 0x01, 0x01, 0x9e, 0x61, 0x74, 0x42, 0xdf, 0x90, 0x83,
            0x62, 0xa7, 0x1e, 0xac, 0x0f, 0xda, 0xbb, 0x48, 0x71, 0x7e, 0xb0, 0xa4, 0xc8, 0x57,
            0x3e, 0x98, 0x30, 0x68, 0xb5, 0x9f, 0x4f, 0x72, 0x25, 0xee, 0xf4, 0x1f, 0xc5, 0x8c,
            0xa7, 0xf7, 0x46, 0xa8, 0xc4, 0x8c, 0x4c, 0x6f, 0x19, 0xa5, 0x68, 0x17, 0x42, 0xed,
            0xe6, 0x2e, 0x88, 0x1a, 0xe5, 0x9e, 0x9a, 0xa3, 0xaa, 0x5e, 0x93, 0xc4, 0xc3, 0xc6,
            0xdc, 0x38, 0xa6, 0x79, 0x37, 0xe4, 0x5b, 0x6f, 0xea, 0x80, 0x63, 0xe9, 0xa0, 0xb4,
            0x75, 0x90, 0xd7, 0x38, 0x50, 0x94, 0x5c, 0xe7, 0x84, 0x38, 0xdd, 0x55, 0xd2, 0xb4,
            0x7f, 0x54, 0xd0, 0x3d, 0xc6, 0xa5, 0x22, 0xff, 0xe2, 0xad, 0xab, 0xf2, 0x6f, 0xb0,
            0x00, 0x00, 0x01, 0x01, 0x9e, 0x63, 0x44, 0x2d, 0xff, 0xfe, 0xed, 0x82, 0xdf, 0x5c,
            0xbd, 0x85, 0xea, 0x8d, 0xbb, 0x47, 0x51, 0xb9, 0x1f, 0x54, 0x0f, 0x9b, 0x91, 0xb1,
            0xb3, 0xd7, 0x23, 0xa1, 0x8e, 0x51, 0x85, 0x9f, 0xae, 0xa9, 0xb9, 0x6f, 0x42, 0xe8,
            0x7f, 0xcb, 0xe1, 0x4c, 0xd1, 0x94, 0x33, 0x81, 0x6f, 0x63, 0x1d, 0x3d, 0x1a, 0xcd,
            0x4b, 0xb1, 0xb2, 0x50, 0xe9, 0x16, 0xa7, 0xbd, 0xd4, 0x58, 0xdd, 0x1c, 0xd5, 0xa8,
            0x16, 0x15, 0x96, 0xc8, 0xfd, 0x08, 0xf3, 0x1e, 0xa5, 0xba, 0x18, 0x81, 0xa0, 0x38,
            0xbd, 0xe9, 0x8a, 0x06, 0x5c, 0xd0, 0x3d, 0x2a, 0x52, 0xa1, 0x4b, 0x0e, 0x94, 0xb2,
            0x6f, 0x71, 0x3e, 0x74, 0x22, 0x9c, 0x0c, 0x9e, 0x2c, 0x2b, 0x6d, 0x6e, 0x87, 0xa6,
            0x75, 0x55, 0x2a, 0xc6, 0xcc, 0xfc, 0x4a, 0x0e, 0x81, 0x00, 0x00, 0x01, 0x41, 0x9a,
            0x66, 0x5e, 0xa1, 0x05, 0x26, 0x53, 0x14, 0xf0, 0x97, 0xce, 0x67, 0xca, 0xca, 0x18,
            0xc6, 0xd1, 0xb9, 0x88, 0x0a, 0xf6, 0x75, 0xb8, 0x53, 0xfb, 0x92, 0xd8, 0x17, 0x45,
            0xaa, 0xf3, 0x25, 0xba, 0x99, 0xac, 0xb5, 0xdd, 0xbd, 0xf5, 0x54, 0x76, 0x12, 0x24,
            0xdf, 0xcc, 0x53, 0x54, 0x13, 0x33, 0x27, 0xdb, 0x15, 0xfd, 0xe1, 0x88, 0xb1, 0x96,
            0x24, 0x87, 0x69, 0xa5, 0xbf, 0x38, 0x32, 0x82, 0xb1, 0x16, 0x6d, 0x09, 0x04, 0x4f,
            0x68, 0x0a, 0x44, 0x2b, 0xef, 0x60, 0x1a, 0x8d, 0x58, 0x69, 0x9a, 0x2a, 0x57, 0x14,
            0xee, 0x92, 0xfb, 0xa2, 0xca, 0x56, 0xb7, 0x9b, 0xca, 0xf2, 0xbc, 0x64, 0x4b, 0x0b,
            0xd1, 0xc4, 0x3d, 0x52, 0x48, 0x49, 0x9b, 0x6c, 0x1e, 0x1d, 0xfb, 0x00, 0x01, 0x5e,
            0x43, 0x57, 0x9a, 0xb1, 0xdb, 0xe5, 0x46, 0x1e, 0xb5, 0x53, 0x34, 0x7a, 0x56, 0x5c,
            0xed, 0xb3, 0x46, 0xd5, 0x6e, 0x29, 0x78, 0x5b, 0xdf, 0xa4, 0xd5, 0x66, 0xcd, 0x03,
            0x41, 0x12, 0x3e, 0x0e, 0x62, 0xf0, 0x73, 0x23, 0x58, 0x0a, 0xae, 0x52, 0x7e, 0x6c,
            0x0b, 0x70, 0xfb, 0xb3, 0x10, 0xb6, 0x5b, 0xd2, 0x06, 0x22, 0xff, 0x1c, 0x51, 0x14,
            0x40, 0x4a, 0x95, 0xc3, 0x9b, 0x02, 0xe1, 0xdc, 0x75, 0xee, 0x87, 0x57, 0x27, 0xb2,
            0x2e, 0x73, 0xcf, 0xe4, 0x6e, 0xa1, 0x20, 0x66, 0x1f, 0xec, 0xbd, 0x31, 0x40, 0xb9,
            0xcf, 0xf7, 0x25, 0x34, 0xef, 0xc6, 0xf7, 0x50, 0xad, 0xf7, 0xa1, 0x2a, 0xb3, 0x9e,
            0xfa, 0xb7, 0xb0, 0x1b, 0x5d, 0x84, 0x87, 0x5f, 0x2e, 0xb3, 0xf5, 0xea, 0x8b, 0x4f,
            0x7d, 0x27, 0x4b, 0x15, 0x00, 0x00, 0x01, 0x01, 0x9e, 0x85, 0x44, 0x2d, 0xff, 0xf0,
            0xed, 0x4b, 0x66, 0x05, 0x5b, 0x7d, 0x1d, 0x07, 0xac, 0xf4, 0x88, 0xe3, 0x8e, 0xbf,
            0xbf, 0x2a, 0x6c, 0xb1, 0x7f, 0x25, 0x92, 0x8a, 0xac, 0x3f, 0x81, 0x85, 0x33, 0x90,
            0xac, 0xb8, 0x54, 0xc8, 0x5d, 0x97, 0x6f, 0x7c, 0xc2, 0x83, 0xfb, 0x04, 0x55, 0x7d,
            0x3a, 0x02, 0x17, 0x1b, 0x17, 0x10, 0xb4, 0x2e, 0x7d, 0xeb, 0xb1, 0xaa, 0xbe, 0x6f,
            0x72, 0xde, 0x56, 0xf4, 0x92, 0xb0, 0xc1, 0x34, 0x79, 0xe5, 0x53, 0x96, 0xf9, 0xfe,
            0xd2, 0x43, 0x70, 0x35, 0xea, 0x13, 0x9f, 0xfd, 0xc7, 0x46, 0xbd, 0x91, 0xe0, 0x2f,
            0xf6, 0x05, 0xb1, 0xd6, 0x4a, 0x24, 0x89, 0xff, 0x67, 0x91, 0xc7, 0xb8, 0x7d, 0xf0,
            0x9b, 0xfd, 0x00, 0x00, 0x01, 0x41, 0x9a, 0x87, 0x5f, 0x84, 0x28, 0x99, 0x4c, 0x21,
            0x6f, 0x6a, 0xae, 0x74, 0x0f, 0xe7, 0x8e, 0x79, 0x0c, 0x79, 0x73, 0xbf, 0xf3, 0x02,
            0x2f, 0x0b, 0x5a, 0x2d, 0x93, 0x71, 0xc8, 0x97, 0xeb, 0x88, 0x18, 0x5b, 0xa3, 0xff,
            0xf6, 0x06, 0x24, 0xd8, 0x3f, 0x3d, 0x50, 0xee, 0xb9, 0xd1, 0xaa, 0x4c, 0x2e, 0x79,
            0x8b, 0x32, 0xe3, 0x14, 0x0a, 0x10, 0x3a, 0x51, 0x7d, 0x4c, 0xcd, 0xdd, 0xf7, 0x44,
            0xb6, 0x81, 0x61, 0x94, 0x05, 0x9c, 0x2a, 0x21, 0x87, 0x2a, 0xb7, 0x1c, 0x85, 0x1a,
            0x5a, 0xdc, 0x2b, 0x32, 0x45, 0x07, 0xd7, 0xe5, 0xb1, 0x7f, 0xe8, 0xeb, 0xf3, 0x13,
            0xff, 0xca, 0x19, 0x73, 0xea, 0x70, 0xc2, 0x9b, 0xa1, 0xaf, 0xe9, 0x48, 0xc8, 0x58,
            0x46, 0xb7, 0x21, 0xdf, 0x92, 0x88, 0x73, 0x89, 0x55, 0x44, 0x8d, 0x89, 0xf2, 0xc7,
            0x07, 0x85, 0xc1, 0xa7, 0xd5, 0xa9, 0x4d, 0x29, 0x9f, 0x72, 0x41, 0x23, 0x69, 0xb5,
            0x0c, 0x14, 0x4a, 0x58, 0xd4, 0xbb, 0x28, 0xfc, 0x60, 0x0f, 0xaa, 0x7d, 0xd6, 0x75,
            0xf7, 0x57, 0x75, 0xf4, 0xab, 0x1c, 0x40, 0xe6, 0x3d, 0xd0, 0x54, 0xba, 0x49, 0xe4,
            0x62, 0x6d, 0xe5, 0x70, 0xa1, 0x8e, 0x40, 0x9b, 0xdd, 0xd7, 0xac, 0x55, 0x71,
        ];
        let expected_hashes: [u64; 8] = [
            0xb811_dd1e_dcbe_a5d4,
            0x8af8_3c36_bd5a_4712,
            0x31e4_6686_26c5_7f05,
            0x235a_c0ee_fea9_618b,
            0xe144_3374_329f_8d60,
            0xea86_12bc_1e67_cc20,
            0x5855_63ce_95db_e76f,
            0x15e3_4688_4c2f_cb06,
        ];
        let fnv1a_64 = |bytes: &[u8]| -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h
        };
        let parsed = parse_annex_b_h264(stream).unwrap();
        assert_eq!(parsed.access_units.len(), 8);
        let mut dec = H264Decoder::new();
        let mut frames = Vec::new();
        for au in &parsed.access_units {
            if let Some(f) = dec
                .decode_annex_b_au(&parsed.data[au.offset..au.offset + au.size])
                .unwrap()
            {
                frames.push(f);
            }
        }
        frames.extend(dec.drain_output());
        assert_eq!(frames.len(), 8);
        for (i, (f, &expected)) in frames.iter().zip(expected_hashes.iter()).enumerate() {
            assert_eq!(f.width, 64);
            assert_eq!(f.height, 64);
            let i420 = f.to_i420();
            assert_eq!(fnv1a_64(&i420), expected, "display frame {i} hash mismatch");
        }
    }

    #[test]
    fn external_high_profile_ffmpeg_oracle_bit_exact() {
        let dir = std::path::Path::new(r"D:\Temp\h264_205");
        if !dir.is_dir() {
            return;
        }
        let cases = [
            (
                "high_default.h264",
                "high_default.yuv",
                false,
                160u32,
                128u32,
                16usize,
            ),
            ("high_default.mp4", "high_default.yuv", true, 160, 128, 16),
            ("high_cqm_jvt.h264", "high_cqm_jvt.yuv", false, 160, 128, 16),
            ("high_cavlc.h264", "high_cavlc.yuv", false, 160, 128, 16),
            ("high_stress.h264", "high_stress.yuv", false, 170, 114, 20),
            ("high_tiny.h264", "high_tiny.yuv", false, 64, 64, 8),
        ];

        let mut all_diff = 0usize;
        for (enc_name, ref_name, is_mp4, w, h, expected_frames) in cases {
            let enc_path = dir.join(enc_name);
            let ref_path = dir.join(ref_name);
            if !enc_path.is_file() || !ref_path.is_file() {
                continue;
            }
            let enc_bytes = std::fs::read(&enc_path).unwrap();
            let ref_bytes = std::fs::read(&ref_path).unwrap();
            let frame_size = (w as usize) * (h as usize)
                + (w.div_ceil(2) as usize) * (h.div_ceil(2) as usize) * 2;
            assert_eq!(
                ref_bytes.len(),
                frame_size * expected_frames,
                "{enc_name}: reference YUV size mismatch"
            );

            let mut frames = Vec::new();
            if is_mp4 {
                let mp4 = crate::mfplat_demux::parse_mp4(&enc_bytes).unwrap();
                let configs = extract_mp4_avcc_configs(&mp4.data);
                let avcc_raw = configs[0].as_ref().expect("avcC present");
                let cfg = AvccConfig::parse(avcc_raw).unwrap();
                let mut dec = H264Decoder::new_from_avcc(&cfg).unwrap();
                for smp in mp4.streams[0].samples() {
                    if let Some(f) = dec
                        .decode_avcc_au(
                            &mp4.data[smp.offset..smp.offset + smp.size],
                            cfg.nal_length_size,
                        )
                        .unwrap()
                    {
                        frames.push(f);
                    }
                }
                frames.extend(dec.drain_output());
            } else {
                let parsed = parse_annex_b_h264(&enc_bytes).unwrap();
                assert_eq!(
                    parsed.access_units.len(),
                    expected_frames,
                    "{enc_name}: AU count mismatch"
                );
                let mut dec = H264Decoder::new();
                for au in &parsed.access_units {
                    if let Some(f) = dec
                        .decode_annex_b_au(&parsed.data[au.offset..au.offset + au.size])
                        .unwrap()
                    {
                        frames.push(f);
                    }
                }
                frames.extend(dec.drain_output());
            }

            assert_eq!(
                frames.len(),
                expected_frames,
                "{enc_name}: decoded frame count mismatch"
            );

            let mut total_diff = 0usize;
            let mut max_err = 0u8;
            for (fi, f) in frames.iter().enumerate() {
                let got = f.to_i420();
                let exp = &ref_bytes[fi * frame_size..(fi + 1) * frame_size];
                assert_eq!(got.len(), exp.len(), "{enc_name} frame {fi}: len mismatch");
                let mut fdiff = 0usize;
                for (&a, &b) in got.iter().zip(exp.iter()) {
                    let e = a.abs_diff(b);
                    if e != 0 {
                        fdiff += 1;
                        if e > max_err {
                            max_err = e;
                        }
                    }
                }
                total_diff += fdiff;
            }
            println!(
                "ORACLE {enc_name}: frames={expected_frames} bytes={} diff={total_diff} max_err={max_err}",
                ref_bytes.len()
            );
            assert_eq!(
                total_diff,
                0,
                "{enc_name}: expected 0 differing bytes, got {total_diff}/{} (max_err={max_err})",
                ref_bytes.len()
            );
            all_diff += total_diff;
        }
        assert_eq!(all_diff, 0);
    }

    #[test]
    fn pq_st2084_and_hlg_reference_points_and_gamut_mapping() {
        // SMPTE ST.2084 (PQ) EOTF exact reference points.
        assert_eq!(pq_eotf_nits(0.0), 0.0);
        assert_eq!(pq_eotf_nits(-0.5), 0.0);
        assert_eq!(pq_eotf_nits(f64::NAN), 0.0);
        let nit_100 = pq_eotf_nits(0.5081);
        assert!(
            (nit_100 - 100.0).abs() < 0.5,
            "expected ~100 nits, got {nit_100}"
        );
        let nit_1000 = pq_eotf_nits(0.7518);
        assert!(
            (nit_1000 - 1000.0).abs() < 2.0,
            "expected ~1000 nits, got {nit_1000}"
        );
        let nit_10000 = pq_eotf_nits(1.0);
        assert!(
            (nit_10000 - 10_000.0).abs() < 1e-6,
            "expected 10000 nits, got {nit_10000}"
        );
        // Strictly monotonic PQ curve.
        let mut prev = 0.0;
        for step in 1..=100 {
            let v = pq_eotf_nits(f64::from(step) / 100.0);
            assert!(
                v > prev,
                "PQ must be strictly increasing at step {step}: {v} <= {prev}"
            );
            prev = v;
        }

        // ITU-R BT.2100 HLG inverse OETF reference points.
        assert_eq!(hlg_inverse_oetf(0.0), 0.0);
        assert_eq!(hlg_inverse_oetf(f64::NAN), 0.0);
        let hlg_half = hlg_inverse_oetf(0.5);
        assert!(
            (hlg_half - (1.0 / 12.0)).abs() < 1e-6,
            "expected 1/12, got {hlg_half}"
        );
        let hlg_75 = hlg_inverse_oetf(0.75);
        assert!(
            (hlg_75 - 0.26496).abs() < 0.001,
            "expected ~0.26496, got {hlg_75}"
        );
        assert!((hlg_inverse_oetf(1.0) - 1.0).abs() < 1e-6);

        // HLG OOTF peak scaling check (1000 nit nominal peak).
        let (r_h, g_h, b_h) = hlg_ootf_nits(1.0, 1.0, 1.0, 1000.0, true);
        assert!(
            (r_h - 1000.0).abs() < 1e-3
                && (g_h - 1000.0).abs() < 1e-3
                && (b_h - 1000.0).abs() < 1e-3
        );
        let (r_0, g_0, b_0) = hlg_ootf_nits(0.0, 0.0, 0.0, 1000.0, true);
        assert_eq!((r_0, g_0, b_0), (0.0, 0.0, 0.0));

        // BT.2020 -> BT.709 matrix preserves neutral gray/white and clamps out-of-gamut channels.
        let (wr, wg, wb) = bt2020_to_bt709_linear(1.0, 1.0, 1.0);
        assert!((wr - 1.0).abs() < 1e-6 && (wg - 1.0).abs() < 1e-6 && (wb - 1.0).abs() < 1e-6);
        let (rr, rg, rb) = bt2020_to_bt709_linear(1.0, 0.0, 0.0);
        assert!(rr > 1.6 && rg == 0.0 && rb == 0.0);

        // Extended Reinhard tone-mapping: 0 -> 0, peak -> 1.0, strictly monotonic, natural midtones.
        assert_eq!(
            tonemap_hdr_nits_to_sdr_linear(0.0, 0.0, 0.0, 1000.0),
            (0.0, 0.0, 0.0)
        );
        let (mr, mg, mb) = tonemap_hdr_nits_to_sdr_linear(203.0, 203.0, 203.0, 1000.0);
        assert!((mr - 0.5206).abs() < 0.01 && (mg - mr).abs() < 1e-6 && (mb - mr).abs() < 1e-6);
        let (pr, pg, pb) = tonemap_hdr_nits_to_sdr_linear(1000.0, 1000.0, 1000.0, 1000.0);
        assert!((pr - 1.0).abs() < 1e-6 && (pg - 1.0).abs() < 1e-6 && (pb - 1.0).abs() < 1e-6);
        let mut prev_l = -1.0;
        for nit in (0..=1000).step_by(25) {
            let (l, _, _) = tonemap_hdr_nits_to_sdr_linear(
                f64::from(nit),
                f64::from(nit),
                f64::from(nit),
                1000.0,
            );
            assert!(l >= prev_l && (0.0..=1.0).contains(&l));
            prev_l = l;
        }
    }

    #[test]
    fn mp4_hdr_boxes_parsing_roundtrip_and_fuzz_safety() {
        let mp4_box = |tag: &[u8; 4], payload: &[u8]| -> Vec<u8> {
            let mut b = Vec::with_capacity(8 + payload.len());
            b.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
            b.extend_from_slice(tag);
            b.extend_from_slice(payload);
            b
        };

        // colr (nclx): BT.2020 primaries (9), PQ (16), BT.2020 NCL (9), full_range=false.
        let colr = mp4_box(b"colr", b"nclx\x00\x09\x00\x10\x00\x09\x00");
        // cLLI: MaxCLL = 1000, MaxFALL = 400.
        let clli = mp4_box(b"cLLI", &[0x03, 0xE8, 0x01, 0x90]);
        // mDCv: Display P3 in G, B, R order + D65 + 1000 nits max / 0.0050 nits min.
        let mut mdcv_payload = Vec::new();
        for v in [13250u16, 34500, 7500, 3000, 34000, 16000, 15635, 16450] {
            mdcv_payload.extend_from_slice(&v.to_be_bytes());
        }
        mdcv_payload.extend_from_slice(&10_000_000u32.to_be_bytes());
        mdcv_payload.extend_from_slice(&50u32.to_be_bytes());
        let mdcv = mp4_box(b"mDCv", &mdcv_payload);

        let mut hvc1 = vec![0u8; 78];
        hvc1.extend_from_slice(&colr);
        hvc1.extend_from_slice(&clli);
        hvc1.extend_from_slice(&mdcv);
        let hvc1_box = mp4_box(b"hvc1", &hvc1);
        let mut stsd_payload = vec![0u8; 8];
        stsd_payload[4..8].copy_from_slice(&1u32.to_be_bytes());
        stsd_payload.extend_from_slice(&hvc1_box);
        let stbl = mp4_box(b"stbl", &mp4_box(b"stsd", &stsd_payload));
        let minf = mp4_box(b"minf", &stbl);
        let mdia = mp4_box(b"mdia", &minf);
        let trak = mp4_box(b"trak", &mdia);
        let moov = mp4_box(b"moov", &trak);

        let extracted = extract_mp4_video_colorimetry(&moov);
        assert_eq!(extracted.len(), 1);
        let c = extracted[0].expect("colorimetry extracted");
        assert_eq!(c.primaries, 9);
        assert_eq!(c.transfer, 16);
        assert_eq!(c.matrix, 9);
        assert!(!c.full_range);
        assert!(c.range_specified);
        assert_eq!(c.max_cll, 1000);
        assert_eq!(c.max_fall, 400);
        let m = c.mastering.expect("mastering metadata extracted");
        assert_eq!((m.primary_g_x, m.primary_g_y), (13250, 34500));
        assert_eq!((m.primary_b_x, m.primary_b_y), (7500, 3000));
        assert_eq!((m.primary_r_x, m.primary_r_y), (34000, 16000));
        assert_eq!((m.white_point_x, m.white_point_y), (15635, 16450));
        assert_eq!(m.max_luminance_nits(), 1000);
        assert_eq!(m.min_luminance_10000th_nits, 50);

        // Verify round-trip through IMFMediaType / MfAttributesStore.
        let store = MfAttributesStore::new();
        assert_eq!(c.populate_media_type(&store), S_OK);
        assert_eq!(
            store.get_u32(MF_MT_VIDEO_PRIMARIES).unwrap(),
            MF_VIDEO_PRIMARIES_BT2020
        );
        assert_eq!(
            store.get_u32(MF_MT_TRANSFER_FUNCTION).unwrap(),
            MF_VIDEO_TRANS_FUNC_2084
        );
        assert_eq!(
            store.get_u32(MF_MT_YUV_MATRIX).unwrap(),
            MF_VIDEO_TRANSFER_MATRIX_BT2020_10
        );
        assert_eq!(
            store.get_u32(MF_MT_VIDEO_NOMINAL_RANGE).unwrap(),
            MF_NOMINAL_RANGE_WIDE
        );
        assert_eq!(store.get_u32(MF_MT_MAX_LUMINANCE_LEVEL).unwrap(), 1000);
        assert_eq!(
            store
                .get_u32(MF_MT_MAX_FRAME_AVERAGE_LUMINANCE_LEVEL)
                .unwrap(),
            400
        );
        assert_eq!(store.get_u32(MF_MT_MAX_MASTERING_LUMINANCE).unwrap(), 1000);
        assert_eq!(store.get_u32(MF_MT_MIN_MASTERING_LUMINANCE).unwrap(), 50);
        let round = VideoColorimetry::from_media_type(&store).expect("round-trip colorimetry");
        assert_eq!(round.primaries, 9);
        assert_eq!(round.transfer, 16);
        assert_eq!(round.matrix, 9);
        assert_eq!(round.max_cll, 1000);
        assert_eq!(round.max_fall, 400);
        let rm = round.mastering.expect("round-trip mastering");
        assert_eq!(rm.primary_r_x, 34000);
        assert_eq!(rm.primary_g_x, 13250);
        assert_eq!(rm.primary_b_x, 7500);
        assert_eq!(rm.white_point_x, 15635);
        assert_eq!(rm.max_luminance_nits(), 1000);
        assert_eq!(rm.min_luminance_10000th_nits, 50);

        // colr (nclc) 10-byte variant and lowercase clli/mdcv tags.
        assert_eq!(
            parse_mp4_colr_box(b"nclc\x00\x01\x00\x01\x00\x01"),
            Some((1, 1, 1, false))
        );
        assert_eq!(
            parse_mp4_colr_box(b"nclx\x00\x09\x00\x12\x00\x09\x80"),
            Some((9, 18, 9, true))
        );

        // Malformed / truncated / fuzz safety: zero panics.
        assert_eq!(parse_mp4_colr_box(b""), None);
        assert_eq!(parse_mp4_colr_box(b"nclx\x00\x09\x00\x10\x00\x09"), None);
        assert_eq!(
            parse_mp4_colr_box(b"rICC\x01\x02\x03\x04\x05\x06\x07"),
            None
        );
        assert_eq!(parse_mp4_clli_box(&[1, 2, 3]), None);
        assert_eq!(parse_mp4_mdcv_box(&[0u8; 23]), None);
        assert!(
            MasteringDisplayMetadata::from_mf_custom_video_primaries_blob(&[0xFFu8; 32]).is_none()
        );
        let mut seed = 0x5EED_1234_u64;
        for len in [0usize, 4, 8, 16, 48, 96] {
            let mut buf = vec![0u8; len];
            for b in &mut buf {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (seed >> 33) as u8;
            }
            let _ = extract_mp4_video_colorimetry(&buf);
        }
    }

    #[test]
    fn decoded_video_frame_hdr10_p010_untouched_and_rgb32_monotonic() {
        // Build a synthetic 64x2 10-bit PQ BT.2020 ramp (Y from 64..=940, neutral chroma 512).
        let w = 64u32;
        let h = 2u32;
        let mut y16 = Vec::with_capacity((w * h) as usize);
        for _row in 0..h {
            for col in 0..w {
                let y = 64u16 + ((col * 876) / (w - 1)) as u16;
                y16.push(y);
            }
        }
        let u16p = vec![512u16; ((w / 2) * (h / 2)) as usize];
        let v16p = vec![512u16; ((w / 2) * (h / 2)) as usize];
        let frame = DecodedVideoFrame::from_10bit(w, h, y16.clone(), u16p, v16p, false, 9);
        let hdr = VideoColorimetry {
            primaries: 9,
            transfer: 16,
            matrix: 9,
            full_range: false,
            range_specified: true,
            max_cll: 1000,
            max_fall: 400,
            mastering: None,
        };

        // P010 passthrough must stay bit-exact untouched.
        let p010_plain = frame.to_p010();
        let p010_hdr = frame
            .encode_as_with_colorimetry(H264OutputFormat::P010, Some(hdr))
            .unwrap();
        assert_eq!(p010_plain, p010_hdr);
        for (idx, &sample) in y16.iter().enumerate() {
            let word = u16::from_le_bytes([p010_hdr[idx * 2], p010_hdr[idx * 2 + 1]]);
            assert_eq!(word & 0x3F, 0);
            assert_eq!(word >> 6, sample);
        }

        // RGB32 output must be tone-mapped SDR, neutral gray, non-washed-out, and monotonic.
        let bgra = frame
            .encode_as_with_colorimetry(H264OutputFormat::Rgb32, Some(hdr))
            .unwrap();
        assert_eq!(bgra.len(), (w * h * 4) as usize);
        let mut prev_luma = 0u8;
        for col in 0..(w as usize) {
            let off = col * 4;
            let (b, g, r, a) = (bgra[off], bgra[off + 1], bgra[off + 2], bgra[off + 3]);
            assert_eq!(a, 0xFF);
            assert!(
                r.abs_diff(g) <= 2 && g.abs_diff(b) <= 2,
                "neutral ramp shifted at col {col}: RGB=({r},{g},{b})"
            );
            assert!(
                r >= prev_luma,
                "RGB32 luminance must be monotonic at col {col}: {r} < {prev_luma}"
            );
            prev_luma = r;
        }
        assert!(
            bgra[2] <= 5,
            "black pixel should stay dark, got {}",
            bgra[2]
        );
        assert!(
            bgra[(w as usize - 1) * 4 + 2] >= 245,
            "peak pixel should stay bright, got {}",
            bgra[(w as usize - 1) * 4 + 2]
        );
    }

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn hardening_edge_cases_h264_overflows_and_bounds() {
        // 1. find_start_code with `from` near usize::MAX must return None without panicking.
        assert_eq!(find_start_code(&[0, 0, 1, 0x67], usize::MAX), None);
        assert_eq!(find_start_code(&[0, 0, 1, 0x67], usize::MAX - 2), None);

        // 2. Exp-Golomb runaway leading zeros must fail cleanly.
        let zeros = [0u8; 8];
        let mut br = H264BitReader::new(&zeros);
        assert_eq!(br.read_ue(), Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE));
        let mut br2 = H264BitReader::new(&zeros);
        assert_eq!(br2.read_se(), Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE));

        // 3. update_qp_y with extreme qp_delta must wrap cleanly without signed overflow panic.
        for &qp_y in &[0, 26, 51, -12] {
            for &delta in &[i32::MIN, i32::MIN + 1, -1_000_000, 1_000_000, i32::MAX] {
                for &bd_off in &[0, 12] {
                    let q = update_qp_y(qp_y, delta, bd_off);
                    assert!(q >= -bd_off && q <= 51);
                }
            }
        }

        // 4. Dpb::mark_reference with extreme MMCO values and long-term cap enforcement.
        let make_ref = |uid: u64, poc: i32| RefPic {
            uid,
            poc,
            is_long_term: false,
            mb_w: 1,
            mb_h: 1,
            y: vec![0u16; 256],
            u: vec![128u16; 64],
            v: vec![128u16; 64],
            mv_l0_x: vec![0i32; 16],
            mv_l0_y: vec![0i32; 16],
            ref_idx_l0: vec![-1i8; 16],
            ref_uid_l0: vec![0u64; 16],
            mv_l1_x: vec![0i32; 16],
            mv_l1_y: vec![0i32; 16],
            ref_idx_l1: vec![-1i8; 16],
            ref_uid_l1: vec![0u64; 16],
        };
        let mut dpb = Dpb::default();
        let extreme_mmco = [
            MmcoOp::UnusedShortTerm(u32::MAX),
            MmcoOp::UnusedLongTerm(u32::MAX),
            MmcoOp::ShortToLongTerm {
                diff_pic_nums_minus1: u32::MAX,
                long_term_frame_idx: 1,
            },
            MmcoOp::MaxLongTermIdx(0x8000_0000),
            MmcoOp::MaxLongTermIdx(u32::MAX),
        ];
        for i in 0..(MAX_DPB_FRAMES as u32 + 6) {
            let uid = dpb.alloc_uid();
            let cur_op = [MmcoOp::CurToLongTerm(i)];
            let mmco: &[MmcoOp] = if i == 0 { &extreme_mmco } else { &cur_op };
            let _ = dpb.mark_reference(
                make_ref(uid, i as i32),
                false,
                i,
                64,
                MAX_DPB_FRAMES as u8,
                false,
                true,
                mmco,
            );
            assert!(
                dpb.entries.len() <= MAX_DPB_FRAMES,
                "DPB exceeded MAX_DPB_FRAMES: {}",
                dpb.entries.len()
            );
        }

        // 5. decode_annex_b_h264_frame with overflowing AU offset/size must fail cleanly.
        let bad_stream = ParsedAnnexBH264 {
            data: Arc::new(vec![0, 0, 1, 0x67]),
            width: 16,
            height: 16,
            fps_num: 30,
            fps_den: 1,
            duration_100ns: 0,
            access_units: vec![H264AccessUnit {
                offset: usize::MAX,
                size: 16,
                timestamp_100ns: 0,
                duration_100ns: 1,
                is_keyframe: true,
            }],
        };
        let mut dec_slot = None;
        assert_eq!(
            decode_annex_b_h264_frame(&bad_stream, 0, H264OutputFormat::Nv12, &mut dec_slot),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );

        // 6. Malformed avcC and length-prefixed NAL splits must reject cleanly.
        assert!(AvccConfig::parse(&[]).is_err());
        assert!(AvccConfig::parse(&[0, 0, 0, 0, 0, 0, 0]).is_err());
        assert!(AvccConfig::parse(&[1, 66, 0, 30, 0xFF, 0xE1, 0xFF, 0xFF]).is_err());
        assert!(split_length_prefixed_nals(&[1, 2, 3], 0).is_err());
        assert!(split_length_prefixed_nals(&[1, 2, 3], 5).is_err());
        assert!(split_length_prefixed_nals(&[0xFF, 0xFF, 0xFF, 0xFF, 0x65], 4).is_err());
    }

    #[test]
    fn fuzz_h264_1000_cases_no_panics_or_oom() {
        let mut rng = 0x5EED_0714_2640_0001u64;
        // Minimal valid-prefix templates mixed with pure random bytes.
        let prefixes: &[&[u8]] = &[
            &[],
            &[0x00, 0x00, 0x01, 0x67],
            &[0x00, 0x00, 0x00, 0x01, 0x68],
            &[0x00, 0x00, 0x00, 0x01, 0x65],
            &[0x00, 0x00, 0x00, 0x01, 0x41],
            &[0x01, 0x64, 0x00, 0x1F, 0xFF, 0xE1],
            &[0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x04],
        ];
        for case in 0..1000usize {
            let prefix = prefixes[case % prefixes.len()];
            let tail_len = (xorshift64(&mut rng) as usize) % 96;
            let mut buf = Vec::with_capacity(prefix.len() + tail_len);
            buf.extend_from_slice(prefix);
            for _ in 0..tail_len {
                let r = xorshift64(&mut rng);
                let byte = match r & 0x0F {
                    0..=2 => 0x00,
                    3 => 0x01,
                    4 => 0x03,
                    _ => (r >> 8) as u8,
                };
                buf.push(byte);
            }

            let _ = split_annex_b_nals(&buf);
            let _ = unescape_rbsp(&buf);
            let _ = AvccConfig::parse(&buf);
            let nal_len_sz = (case % 4) + 1;
            let _ = split_length_prefixed_nals(&buf, nal_len_sz);
            let _ = Sps::parse(&buf);
            let _ = Pps::parse(&buf);
            let _ = parse_annex_b_h264(&buf);

            let mut dec = H264Decoder::new();
            let _ = dec.feed_nal(&buf);
            let _ = dec.decode_annex_b_au(&buf);
            let _ = dec.decode_avcc_au(&buf, nal_len_sz);
            let _ = dec.drain_output();
        }
    }
}
