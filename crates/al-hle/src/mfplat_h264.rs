//! Built-from-scratch ITU-T H.264 / ISO/IEC 14496-10 Constrained Baseline
//! video decoder (Part 1: Annex B / `avcC` framing, SPS/PPS, CAVLC I-slices,
//! intra prediction, 4x4 integer IDCT, in-loop deblocking, NV12/I420/RGB32).
//!
//! Written strictly from the public ITU-T H.264 / ISO/IEC 14496-10 and
//! ISO/IEC 14496-15 specifications using Rust `std` only (zero external crates).

#[path = "mfplat_h264_tables.rs"]
mod tables;

use crate::d3d12_com::{Guid, S_OK};
use crate::mfplat_com::{
    MfAttributesStore, MF_E_INVALIDMEDIATYPE, MF_E_TOPO_CODEC_NOT_FOUND,
    MF_E_UNSUPPORTED_BYTESTREAM_TYPE, MF_MEDIA_TYPE_VIDEO, MF_MT_ALL_SAMPLES_INDEPENDENT,
    MF_MT_COMPRESSED, MF_MT_DEFAULT_STRIDE, MF_MT_FIXED_SIZE_SAMPLES, MF_MT_FRAME_RATE,
    MF_MT_FRAME_SIZE, MF_MT_INTERLACE_MODE, MF_MT_MAJOR_TYPE, MF_MT_PIXEL_ASPECT_RATIO,
    MF_MT_SAMPLE_SIZE, MF_MT_SUBTYPE, MF_MT_USER_DATA, MF_VIDEO_FORMAT_H264, MF_VIDEO_FORMAT_I420,
    MF_VIDEO_FORMAT_NV12, MF_VIDEO_FORMAT_RGB32,
};
use std::sync::Arc;
use tables::{
    VlcEntry, CBP_INTRA_4X4, CHROMA_QP_TABLE, COEFF_TOKEN_0_2, COEFF_TOKEN_2_4, COEFF_TOKEN_4_8,
    COEFF_TOKEN_CHROMA_DC, DEBLOCK_ALPHA, DEBLOCK_BETA, DEBLOCK_TC0, LEVEL_SCALE_4X4, RUN_BEFORE,
    TOTAL_ZEROS_4X4, TOTAL_ZEROS_CHROMA_DC, ZIGZAG_4X4,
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

// ---- Decoded Frame & Pixel Format Conversions ----

/// Decoded planar 4:2:0 video frame with SPS `frame_cropping` already applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedVideoFrame {
    pub width: u32,
    pub height: u32,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub full_range: bool,
    pub matrix_coefficients: u8,
}

impl DecodedVideoFrame {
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

    /// Converts the planar 4:2:0 frame into top-down `BGRA32` / `RGB32` (`alpha = 0xFF`).
    #[must_use]
    pub fn to_bgra32(&self) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w.div_ceil(2);
        let mut out = vec![0u8; w.saturating_mul(h).saturating_mul(4)];
        let is_bt709 = self.matrix_coefficients == 1;
        for row in 0..h {
            let cy = (row / 2).min(self.height.div_ceil(2).saturating_sub(1) as usize);
            for col in 0..w {
                let cx = (col / 2).min(cw.saturating_sub(1));
                let y_val = i32::from(self.y[row * w + col]);
                let cb_val = i32::from(self.u[cy * cw + cx]) - 128;
                let cr_val = i32::from(self.v[cy * cw + cx]) - 128;
                let (r, g, b) = yuv_to_rgb(y_val, cb_val, cr_val, self.full_range, is_bt709);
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
        match fmt {
            H264OutputFormat::Nv12 => Ok(self.to_nv12()),
            H264OutputFormat::I420 => Ok(self.to_i420()),
            H264OutputFormat::Rgb32 | H264OutputFormat::Argb32 => Ok(self.to_bgra32()),
            H264OutputFormat::NativeH264 => Err(MF_E_INVALIDMEDIATYPE),
        }
    }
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

// ---- Annex B, `avcC`, and RBSP Unescaping ----

/// Finds the next Annex B start code (`0x000001` or `0x00000001`) at or after `from`.
/// Returns `(start_of_zeros, start_of_nal_byte)`.
fn find_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    let len = data.len();
    if from + 3 > len {
        return None;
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

fn scan_mp4_for_avcc(data: &[u8], depth: usize, out: &mut Vec<Option<Vec<u8>>>) {
    if depth >= MAX_MP4_BOX_DEPTH {
        return;
    }
    let mut pos = 0usize;
    while let Some((box_type, payload, next)) = next_mp4_box(data, pos) {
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
                            if &ctype == b"avcC" {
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
    pub log2_max_frame_num_minus4: u8,
    pub pic_order_cnt_type: u8,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub delta_pic_order_always_zero_flag: bool,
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
                        let size = if i < 6 { 16 } else { 64 };
                        skip_scaling_list(&mut br, size)?;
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
                let _offset_for_non_ref_pic = br.read_se()?;
                let _offset_for_top_to_bottom_field = br.read_se()?;
                let num_ref = br.read_ue()?;
                if num_ref > 255 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                for _ in 0..num_ref {
                    let _ = br.read_se()?;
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
        if br.bits_remaining() > 0 && br.read_bit()? != 0 {
            parse_vui_parameters(
                &mut br,
                &mut video_full_range_flag,
                &mut matrix_coefficients,
                &mut fps_num,
                &mut fps_den,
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
            log2_max_frame_num_minus4: log2_max_frame_num_minus4 as u8,
            pic_order_cnt_type: pic_order_cnt_type as u8,
            log2_max_pic_order_cnt_lsb_minus4,
            delta_pic_order_always_zero_flag,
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
        })
    }

    /// Checks whether this SPS can be decoded by our Part 1 Constrained Baseline decoder.
    pub fn validate_supported(&self) -> Result<(), i32> {
        if !matches!(self.profile_idc, 66 | 77 | 88)
            || self.chroma_format_idc != 1
            || self.bit_depth_luma_minus8 != 0
            || self.bit_depth_chroma_minus8 != 0
            || self.qpprime_y_zero_transform_bypass_flag
            || self.seq_scaling_matrix_present_flag
            || !self.frame_mbs_only_flag
        {
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        }
        Ok(())
    }
}

fn skip_scaling_list(br: &mut H264BitReader<'_>, size: usize) -> Result<(), i32> {
    let mut last_scale = 8i32;
    let mut next_scale = 8i32;
    for _ in 0..size {
        if next_scale != 0 {
            let delta_scale = br.read_se()?;
            next_scale = (last_scale + delta_scale + 256) % 256;
        }
        last_scale = if next_scale == 0 {
            last_scale
        } else {
            next_scale
        };
    }
    Ok(())
}

fn parse_vui_parameters(
    br: &mut H264BitReader<'_>,
    full_range: &mut bool,
    matrix_coeffs: &mut u8,
    fps_num: &mut u32,
    fps_den: &mut u32,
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
    }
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
        if !(-26..=25).contains(&pic_init_qp_minus26)
            || !(-26..=25).contains(&pic_init_qs_minus26)
            || !(-12..=12).contains(&chroma_qp_index_offset)
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let deblocking_filter_control_present_flag = br.read_bit()? != 0;
        let constrained_intra_pred_flag = br.read_bit()? != 0;
        let redundant_pic_cnt_present_flag = br.read_bit()? != 0;

        let mut transform_8x8_mode_flag = false;
        let mut second_chroma_qp_index_offset = chroma_qp_index_offset;
        if br.more_rbsp_data() {
            transform_8x8_mode_flag = br.read_bit()? != 0;
            let pic_scaling_matrix_present_flag = br.read_bit()? != 0;
            if pic_scaling_matrix_present_flag {
                let count = if transform_8x8_mode_flag { 8 } else { 6 };
                for i in 0..count {
                    if br.read_bit()? != 0 {
                        let size = if i < 6 { 16 } else { 64 };
                        skip_scaling_list(&mut br, size)?;
                    }
                }
            }
            if br.bits_remaining() > 0 {
                if let Ok(off2) = br.read_se() {
                    if (-12..=12).contains(&off2) {
                        second_chroma_qp_index_offset = off2;
                    }
                }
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
        })
    }

    /// Checks whether this PPS is supported by our Part 1 CAVLC decoder.
    pub fn validate_supported(&self) -> Result<(), i32> {
        if self.entropy_coding_mode_flag
            || self.num_slice_groups_minus1 > 0
            || self.transform_8x8_mode_flag
        {
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        }
        Ok(())
    }
}

/// Parsed H.264 slice header for an I-slice.
#[derive(Debug, Clone)]
struct SliceHeader {
    first_mb_in_slice: u32,
    slice_type_mod: u32,
    pps_id: u8,
    slice_qp_y: i32,
    disable_deblocking_filter_idc: u32,
    slice_alpha_c0_offset_div2: i32,
    slice_beta_offset_div2: i32,
    redundant_pic_cnt: u32,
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
    // Part 1 supports I-slices only (slice_type % 5 == 2).
    if slice_type_mod != 2 {
        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
    }
    let pps_id = br.read_ue()?;
    if pps_id as usize >= MAX_PPS_COUNT {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let pps = pps_table[pps_id as usize]
        .as_ref()
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    pps.validate_supported()?;
    let sps = sps_table[pps.sps_id as usize]
        .as_ref()
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    sps.validate_supported()?;

    let _frame_num = br.read_bits(sps.log2_max_frame_num_minus4 + 4)?;
    if nal_unit_type == NAL_SLICE_IDR {
        let _idr_pic_id = br.read_ue()?;
    }
    if sps.pic_order_cnt_type == 0 {
        let _poc_lsb = br.read_bits(sps.log2_max_pic_order_cnt_lsb_minus4 + 4)?;
        if pps.bottom_field_pic_order_in_frame_present_flag {
            let _delta_poc_bottom = br.read_se()?;
        }
    } else if sps.pic_order_cnt_type == 1 && !sps.delta_pic_order_always_zero_flag {
        let _delta0 = br.read_se()?;
        if pps.bottom_field_pic_order_in_frame_present_flag {
            let _delta1 = br.read_se()?;
        }
    }
    let redundant_pic_cnt = if pps.redundant_pic_cnt_present_flag {
        br.read_ue()?
    } else {
        0
    };

    if nal_ref_idc != 0 {
        if nal_unit_type == NAL_SLICE_IDR {
            let _no_output_of_prior_pics_flag = br.read_bit()?;
            let _long_term_reference_flag = br.read_bit()?;
        } else if br.read_bit()? != 0 {
            // adaptive_ref_pic_marking_mode_flag == 1
            for _ in 0..64 {
                let mmco = br.read_ue()?;
                if mmco == 0 {
                    break;
                }
                match mmco {
                    1 | 3 => {
                        let _ = br.read_ue()?;
                        if mmco == 3 {
                            let _ = br.read_ue()?;
                        }
                    }
                    2 | 4 | 6 => {
                        let _ = br.read_ue()?;
                        if mmco == 6 {
                            let _ = br.read_ue()?;
                        }
                    }
                    5 => {}
                    _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
                }
            }
        }
    }

    let slice_qp_delta = br.read_se()?;
    let slice_qp_y = 26 + pps.pic_init_qp_minus26 + slice_qp_delta;
    if !(0..=51).contains(&slice_qp_y) {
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
        let mut level_code = (level_prefix.min(15) << suffix_length) + level_suffix;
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
            coeffs[ZIGZAG_4X4[scan_idx]] = levels[i];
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

#[inline]
fn level_scale_4x4(qp_mod6: usize, row: usize, col: usize) -> i32 {
    let class = match (row & 1, col & 1) {
        (0, 0) => 0,
        (1, 1) => 2,
        _ => 1,
    };
    LEVEL_SCALE_4X4[qp_mod6][class]
}

#[inline]
fn chroma_qp(qp_y: i32, offset: i32) -> i32 {
    let qpi = (qp_y + offset).clamp(0, 51);
    if qpi < 30 {
        qpi
    } else {
        i32::from(CHROMA_QP_TABLE[(qpi - 30) as usize])
    }
}

/// 4x4 inverse Hadamard DC transform and scaling for `I_16x16` luma (ITU-T H.264 8.5.10).
fn inv_hadamard_4x4_scale(coeffs: &[i32; 16], qp_y: i32) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let base = r * 4;
        let t0 = coeffs[base] + coeffs[base + 3];
        let t1 = coeffs[base + 1] + coeffs[base + 2];
        let t2 = coeffs[base + 1] - coeffs[base + 2];
        let t3 = coeffs[base] - coeffs[base + 3];
        tmp[base] = t0 + t1;
        tmp[base + 1] = t3 + t2;
        tmp[base + 2] = t0 - t1;
        tmp[base + 3] = t3 - t2;
    }
    let mut out = [0i32; 16];
    let qp_div6 = qp_y / 6;
    let ls = LEVEL_SCALE_4X4[(qp_y % 6) as usize][0];
    for c in 0..4 {
        let t0 = tmp[c] + tmp[12 + c];
        let t1 = tmp[4 + c] + tmp[8 + c];
        let t2 = tmp[4 + c] - tmp[8 + c];
        let t3 = tmp[c] - tmp[12 + c];
        let vals = [t0 + t1, t3 + t2, t0 - t1, t3 - t2];
        for r in 0..4 {
            let scaled = vals[r] * ls;
            out[r * 4 + c] = if qp_y >= 36 {
                scaled << (qp_div6 - 6)
            } else {
                (scaled + (1 << (5 - qp_div6))) >> (6 - qp_div6)
            };
        }
    }
    out
}

/// 2x2 inverse Hadamard DC transform and scaling for 4:2:0 chroma (ITU-T H.264 8.5.11).
fn inv_hadamard_2x2_scale(coeffs: &[i32; 4], qp_c: i32) -> [i32; 4] {
    let g0 = coeffs[0] + coeffs[1];
    let g1 = coeffs[0] - coeffs[1];
    let g2 = coeffs[2] + coeffs[3];
    let g3 = coeffs[2] - coeffs[3];
    let f = [g0 + g2, g1 + g3, g0 - g2, g1 - g3];
    let ls = LEVEL_SCALE_4X4[(qp_c % 6) as usize][0];
    let shift = qp_c / 6;
    [
        ((f[0] * ls) << shift) >> 5,
        ((f[1] * ls) << shift) >> 5,
        ((f[2] * ls) << shift) >> 5,
        ((f[3] * ls) << shift) >> 5,
    ]
}

/// Scales and runs the 4x4 inverse integer DCT, adding the residual onto a `stride`-spaced
/// destination plane containing the predicted 4x4 block (ITU-T H.264 8.5.12).
fn dequant_idct4x4_add(
    coeffs: &[i32; 16],
    dc_override: Option<i32>,
    qp: i32,
    plane: &mut [u8],
    stride: usize,
    px: usize,
    py: usize,
) {
    let qp_div6 = qp / 6;
    let qp_mod6 = (qp % 6) as usize;
    let mut d = [0i32; 16];
    for r in 0..4 {
        for c in 0..4 {
            let idx = r * 4 + c;
            if idx == 0 {
                if let Some(dc) = dc_override {
                    d[0] = dc;
                    continue;
                }
            }
            let val = coeffs[idx];
            if val == 0 {
                continue;
            }
            let ls = level_scale_4x4(qp_mod6, r, c);
            d[idx] = if qp >= 24 {
                (val * ls) << (qp_div6 - 4)
            } else {
                (val * ls + (1 << (3 - qp_div6))) >> (4 - qp_div6)
            };
        }
    }

    // Horizontal 1D inverse transform.
    let mut f = [0i32; 16];
    for r in 0..4 {
        let base = r * 4;
        let e0 = d[base] + d[base + 2];
        let e1 = d[base] - d[base + 2];
        let e2 = (d[base + 1] >> 1) - d[base + 3];
        let e3 = d[base + 1] + (d[base + 3] >> 1);
        f[base] = e0 + e3;
        f[base + 1] = e1 + e2;
        f[base + 2] = e1 - e2;
        f[base + 3] = e0 - e3;
    }

    // Vertical 1D inverse transform + round + add to prediction.
    for c in 0..4 {
        let g0 = f[c] + f[8 + c];
        let g1 = f[c] - f[8 + c];
        let g2 = (f[4 + c] >> 1) - f[12 + c];
        let g3 = f[4 + c] + (f[12 + c] >> 1);
        let h = [g0 + g3, g1 + g2, g1 - g2, g0 - g3];
        for (r, &hr) in h.iter().enumerate() {
            let res = (hr + 32) >> 6;
            let off = (py + r) * stride + (px + c);
            plane[off] = (i32::from(plane[off]) + res).clamp(0, 255) as u8;
        }
    }
}

/// Fast DC-only residual add when all 15 AC coefficients are zero.
fn add_dc_only_4x4(dc: i32, plane: &mut [u8], stride: usize, px: usize, py: usize) {
    let res = (dc + 32) >> 6;
    if res == 0 {
        return;
    }
    for r in 0..4 {
        let row_off = (py + r) * stride + px;
        for c in 0..4 {
            plane[row_off + c] = (i32::from(plane[row_off + c]) + res).clamp(0, 255) as u8;
        }
    }
}

// ---- Intra Prediction (ITU-T H.264 Section 8.3) ----

/// Predicts a single 4x4 luma block using one of the 9 `Intra_4x4` modes.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn predict_intra_4x4(
    plane: &mut [u8],
    stride: usize,
    px: usize,
    py: usize,
    mode: u8,
    avail_left: bool,
    avail_top: bool,
    avail_tl: bool,
    avail_tr: bool,
) {
    let mut t = [128i32; 8];
    let mut l = [128i32; 4];
    let tl = if avail_tl {
        i32::from(plane[(py - 1) * stride + (px - 1)])
    } else {
        128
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

    let mut pred = [[0u8; 4]; 4];
    match mode {
        // Mode 0: Vertical
        0 => {
            for y in 0..4 {
                for x in 0..4 {
                    pred[y][x] = t[x] as u8;
                }
            }
        }
        // Mode 1: Horizontal
        1 => {
            for y in 0..4 {
                for x in 0..4 {
                    pred[y][x] = l[y] as u8;
                }
            }
        }
        // Mode 2: DC
        2 => {
            let dc = match (avail_left, avail_top) {
                (true, true) => (t[0] + t[1] + t[2] + t[3] + l[0] + l[1] + l[2] + l[3] + 4) >> 3,
                (false, true) => (t[0] + t[1] + t[2] + t[3] + 2) >> 2,
                (true, false) => (l[0] + l[1] + l[2] + l[3] + 2) >> 2,
                (false, false) => 128,
            };
            for row in &mut pred {
                row.fill(dc as u8);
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
                    pred[y][x] = v as u8;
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
                    pred[y][x] = v as u8;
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
                    pred[y][x] = v as u8;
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
                    pred[y][x] = v as u8;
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
                    pred[y][x] = v as u8;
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
                    pred[y][x] = v as u8;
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
    plane: &mut [u8],
    stride: usize,
    px: usize,
    py: usize,
    mode: u8,
    avail_left: bool,
    avail_top: bool,
    avail_tl: bool,
) {
    match mode {
        // Vertical
        0 => {
            for y in 0..16 {
                let row_off = (py + y) * stride + px;
                let top_off = (py - 1) * stride + px;
                plane.copy_within(top_off..top_off + 16, row_off);
            }
        }
        // Horizontal
        1 => {
            for y in 0..16 {
                let val = plane[(py + y) * stride + (px - 1)];
                let row_off = (py + y) * stride + px;
                plane[row_off..row_off + 16].fill(val);
            }
        }
        // DC
        2 => {
            let dc = match (avail_left, avail_top) {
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
                (false, false) => 128,
            };
            let b = dc as u8;
            for y in 0..16 {
                let row_off = (py + y) * stride + px;
                plane[row_off..row_off + 16].fill(b);
            }
        }
        // Plane
        _ => {
            let top_p = |x: isize| -> i32 {
                if x == -1 {
                    if avail_tl {
                        i32::from(plane[(py - 1) * stride + (px - 1)])
                    } else {
                        128
                    }
                } else {
                    i32::from(plane[(py - 1) * stride + (px + x as usize)])
                }
            };
            let left_p = |y: isize| -> i32 {
                if y == -1 {
                    if avail_tl {
                        i32::from(plane[(py - 1) * stride + (px - 1)])
                    } else {
                        128
                    }
                } else {
                    i32::from(plane[(py + y as usize) * stride + (px - 1)])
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
                        ((a + b * (x - 7) + c * (y - 7) + 16) >> 5).clamp(0, 255) as u8;
                }
            }
        }
    }
}

/// Predicts an 8x8 chroma block using one of the 4 `Intra_Chroma` modes.
#[allow(clippy::too_many_arguments)]
fn predict_intra_chroma_8x8(
    plane: &mut [u8],
    stride: usize,
    px: usize,
    py: usize,
    mode: u8,
    avail_left: bool,
    avail_top: bool,
    avail_tl: bool,
) {
    match mode {
        // DC (per 4x4 subblock availability per ITU-T H.264 8.3.4.1)
        0 => {
            let mut sum_t0 = 0i32;
            let mut sum_t1 = 0i32;
            let mut sum_l0 = 0i32;
            let mut sum_l1 = 0i32;
            if avail_top {
                for x in 0..4 {
                    sum_t0 += i32::from(plane[(py - 1) * stride + px + x]);
                    sum_t1 += i32::from(plane[(py - 1) * stride + px + 4 + x]);
                }
            }
            if avail_left {
                for y in 0..4 {
                    sum_l0 += i32::from(plane[(py + y) * stride + (px - 1)]);
                    sum_l1 += i32::from(plane[(py + 4 + y) * stride + (px - 1)]);
                }
            }
            let dc00 = match (avail_left, avail_top) {
                (true, true) => (sum_l0 + sum_t0 + 4) >> 3,
                (true, false) => (sum_l0 + 2) >> 2,
                (false, true) => (sum_t0 + 2) >> 2,
                (false, false) => 128,
            } as u8;
            let dc40 = if avail_top {
                (sum_t1 + 2) >> 2
            } else if avail_left {
                (sum_l0 + 2) >> 2
            } else {
                128
            } as u8;
            let dc04 = if avail_left {
                (sum_l1 + 2) >> 2
            } else if avail_top {
                (sum_t0 + 2) >> 2
            } else {
                128
            } as u8;
            let dc44 = match (avail_left, avail_top) {
                (true, true) => (sum_l1 + sum_t1 + 4) >> 3,
                (true, false) => (sum_l1 + 2) >> 2,
                (false, true) => (sum_t1 + 2) >> 2,
                (false, false) => 128,
            } as u8;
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
            for y in 0..8 {
                let val = plane[(py + y) * stride + (px - 1)];
                let row_off = (py + y) * stride + px;
                plane[row_off..row_off + 8].fill(val);
            }
        }
        // Vertical
        2 => {
            for y in 0..8 {
                let row_off = (py + y) * stride + px;
                let top_off = (py - 1) * stride + px;
                plane.copy_within(top_off..top_off + 8, row_off);
            }
        }
        // Plane
        _ => {
            let top_p = |x: isize| -> i32 {
                if x == -1 {
                    if avail_tl {
                        i32::from(plane[(py - 1) * stride + (px - 1)])
                    } else {
                        128
                    }
                } else {
                    i32::from(plane[(py - 1) * stride + (px + x as usize)])
                }
            };
            let left_p = |y: isize| -> i32 {
                if y == -1 {
                    if avail_tl {
                        i32::from(plane[(py - 1) * stride + (px - 1)])
                    } else {
                        128
                    }
                } else {
                    i32::from(plane[(py + y as usize) * stride + (px - 1)])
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
                        ((a + b * (x - 3) + c * (y - 3) + 16) >> 5).clamp(0, 255) as u8;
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
        }
    }
}

#[inline]
fn filter_sample_luma(
    plane: &mut [u8],
    p3_idx: usize,
    step: isize,
    bs: u8,
    alpha: i32,
    beta: i32,
    tc0: i32,
) {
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
            plane[idx(3)] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u8;
            plane[idx(2)] = ((p2 + p1 + p0 + q0 + 2) >> 2) as u8;
            plane[idx(1)] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
        } else {
            plane[idx(3)] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
        }
        if cond_q {
            plane[idx(4)] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u8;
            plane[idx(5)] = ((p0 + q0 + q1 + q2 + 2) >> 2) as u8;
            plane[idx(6)] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u8;
        } else {
            plane[idx(4)] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
        }
    } else {
        let mut tc = tc0;
        if ap < beta {
            plane[idx(2)] = (p1 + ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-tc0, tc0))
                .clamp(0, 255) as u8;
            tc += 1;
        }
        if aq < beta {
            plane[idx(5)] = (q1 + ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-tc0, tc0))
                .clamp(0, 255) as u8;
            tc += 1;
        }
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        plane[idx(3)] = (p0 + delta).clamp(0, 255) as u8;
        plane[idx(4)] = (q0 - delta).clamp(0, 255) as u8;
    }
}

#[inline]
fn filter_sample_chroma(
    plane: &mut [u8],
    p1_idx: usize,
    step: isize,
    bs: u8,
    alpha: i32,
    beta: i32,
    tc0: i32,
) {
    let idx = |k: isize| -> usize { (p1_idx as isize + k * step) as usize };
    let p1 = i32::from(plane[idx(0)]);
    let p0 = i32::from(plane[idx(1)]);
    let q0 = i32::from(plane[idx(2)]);
    let q1 = i32::from(plane[idx(3)]);

    if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
        return;
    }

    if bs == 4 {
        plane[idx(1)] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
        plane[idx(2)] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
    } else {
        let tc = tc0 + 1;
        let delta = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
        plane[idx(1)] = (p0 + delta).clamp(0, 255) as u8;
        plane[idx(2)] = (q0 - delta).clamp(0, 255) as u8;
    }
}

#[inline]
fn deblock_thresholds(meta_q: MbDeblockMeta, qp_p: i32, qp_q: i32, bs: u8) -> (i32, i32, i32) {
    let qp_av = (qp_p + qp_q + 1) >> 1;
    let idx_a = (qp_av + meta_q.alpha_offset_div2 * 2).clamp(0, 51) as usize;
    let idx_b = (qp_av + meta_q.beta_offset_div2 * 2).clamp(0, 51) as usize;
    let tc0 = if (1..=3).contains(&bs) {
        DEBLOCK_TC0[idx_a][(bs - 1) as usize]
    } else {
        0
    };
    (DEBLOCK_ALPHA[idx_a], DEBLOCK_BETA[idx_b], tc0)
}

fn deblock_frame(
    y_plane: &mut [u8],
    u_plane: &mut [u8],
    v_plane: &mut [u8],
    mb_w: usize,
    mb_h: usize,
    meta: &[MbDeblockMeta],
) {
    let luma_stride = mb_w * 16;
    let chroma_stride = mb_w * 8;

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
            for edge in 0..4usize {
                let (bs, mp) = if edge == 0 {
                    if mb_x == 0 {
                        continue;
                    }
                    let left = meta[mb_y * mb_w + (mb_x - 1)];
                    if mq.disable_idc == 2 && left.slice_id != mq.slice_id {
                        continue;
                    }
                    (4u8, left)
                } else {
                    (3u8, mq)
                };

                let (alpha_y, beta_y, tc0_y) = deblock_thresholds(mq, mp.qp_y, mq.qp_y, bs);
                if alpha_y > 0 && beta_y > 0 {
                    let ex = x0 + edge * 4;
                    for dy in 0..16usize {
                        let p3_idx = (y0 + dy) * luma_stride + (ex - 4);
                        filter_sample_luma(y_plane, p3_idx, 1, bs, alpha_y, beta_y, tc0_y);
                    }
                }
                if (edge & 1) == 0 {
                    let cex = cx0 + (edge / 2) * 4;
                    let (alpha_cb, beta_cb, tc0_cb) =
                        deblock_thresholds(mq, mp.qp_cb, mq.qp_cb, bs);
                    if alpha_cb > 0 && beta_cb > 0 {
                        for dy in 0..8usize {
                            let p1_idx = (cy0 + dy) * chroma_stride + (cex - 2);
                            filter_sample_chroma(u_plane, p1_idx, 1, bs, alpha_cb, beta_cb, tc0_cb);
                        }
                    }
                    let (alpha_cr, beta_cr, tc0_cr) =
                        deblock_thresholds(mq, mp.qp_cr, mq.qp_cr, bs);
                    if alpha_cr > 0 && beta_cr > 0 {
                        for dy in 0..8usize {
                            let p1_idx = (cy0 + dy) * chroma_stride + (cex - 2);
                            filter_sample_chroma(v_plane, p1_idx, 1, bs, alpha_cr, beta_cr, tc0_cr);
                        }
                    }
                }
            }

            // Horizontal edges (0, 4, 8, 12 for luma; 0, 4 for chroma).
            for edge in 0..4usize {
                let (bs, mp) = if edge == 0 {
                    if mb_y == 0 {
                        continue;
                    }
                    let top = meta[(mb_y - 1) * mb_w + mb_x];
                    if mq.disable_idc == 2 && top.slice_id != mq.slice_id {
                        continue;
                    }
                    (4u8, top)
                } else {
                    (3u8, mq)
                };

                let (alpha_y, beta_y, tc0_y) = deblock_thresholds(mq, mp.qp_y, mq.qp_y, bs);
                if alpha_y > 0 && beta_y > 0 {
                    let ey = y0 + edge * 4;
                    for dx in 0..16usize {
                        let p3_idx = (ey - 4) * luma_stride + (x0 + dx);
                        filter_sample_luma(
                            y_plane,
                            p3_idx,
                            luma_stride as isize,
                            bs,
                            alpha_y,
                            beta_y,
                            tc0_y,
                        );
                    }
                }
                if (edge & 1) == 0 {
                    let cey = cy0 + (edge / 2) * 4;
                    let (alpha_cb, beta_cb, tc0_cb) =
                        deblock_thresholds(mq, mp.qp_cb, mq.qp_cb, bs);
                    if alpha_cb > 0 && beta_cb > 0 {
                        for dx in 0..8usize {
                            let p1_idx = (cey - 2) * chroma_stride + (cx0 + dx);
                            filter_sample_chroma(
                                u_plane,
                                p1_idx,
                                chroma_stride as isize,
                                bs,
                                alpha_cb,
                                beta_cb,
                                tc0_cb,
                            );
                        }
                    }
                    let (alpha_cr, beta_cr, tc0_cr) =
                        deblock_thresholds(mq, mp.qp_cr, mq.qp_cr, bs);
                    if alpha_cr > 0 && beta_cr > 0 {
                        for dx in 0..8usize {
                            let p1_idx = (cey - 2) * chroma_stride + (cx0 + dx);
                            filter_sample_chroma(
                                v_plane,
                                p1_idx,
                                chroma_stride as isize,
                                bs,
                                alpha_cr,
                                beta_cr,
                                tc0_cr,
                            );
                        }
                    }
                }
            }
        }
    }
}

// ---- Frame Assembly & Constrained Baseline I-Slice Decoder ----

#[derive(Debug, Clone)]
struct ActiveFrame {
    sps: Sps,
    mb_w: usize,
    mb_h: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    mb_slice_id: Vec<u32>,
    mb_deblock: Vec<MbDeblockMeta>,
    nz_luma: Vec<u8>,
    nz_cb: Vec<u8>,
    nz_cr: Vec<u8>,
    pred4x4_modes: Vec<u8>,
    decoded_mbs: usize,
    next_slice_id: u32,
}

impl ActiveFrame {
    fn new(sps: Sps) -> Self {
        let mb_w = sps.pic_width_in_mbs as usize;
        let mb_h = sps.pic_height_in_map_units as usize;
        let mb_count = mb_w * mb_h;
        let luma_len = mb_w * 16 * mb_h * 16;
        let chroma_len = mb_w * 8 * mb_h * 8;
        Self {
            sps,
            mb_w,
            mb_h,
            y: vec![0u8; luma_len],
            u: vec![128u8; chroma_len],
            v: vec![128u8; chroma_len],
            mb_slice_id: vec![u32::MAX; mb_count],
            mb_deblock: vec![MbDeblockMeta::default(); mb_count],
            nz_luma: vec![0u8; mb_w * 4 * mb_h * 4],
            nz_cb: vec![0u8; mb_w * 2 * mb_h * 2],
            nz_cr: vec![0u8; mb_w * 2 * mb_h * 2],
            pred4x4_modes: vec![2u8; mb_w * 4 * mb_h * 4],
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

    fn finalize(mut self) -> DecodedVideoFrame {
        deblock_frame(
            &mut self.y,
            &mut self.u,
            &mut self.v,
            self.mb_w,
            self.mb_h,
            &self.mb_deblock,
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

        let (y, u, v) = if crop_x == 0 && crop_y == 0 && disp_w == coded_w && disp_h == coded_h {
            (self.y, self.u, self.v)
        } else {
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
            (y_out, u_out, v_out)
        };

        DecodedVideoFrame {
            width: self.sps.display_width,
            height: self.sps.display_height,
            y,
            u,
            v,
            full_range: self.sps.video_full_range_flag,
            matrix_coefficients: self.sps.matrix_coefficients,
        }
    }
}

/// Built-from-scratch H.264 Constrained Baseline decoder (Part 1: I-slices).
#[derive(Debug, Clone)]
pub struct H264Decoder {
    sps_table: Vec<Option<Sps>>,
    pps_table: Vec<Option<Pps>>,
    active_frame: Option<ActiveFrame>,
    nal_length_size: usize,
}

impl Default for H264Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl H264Decoder {
    /// Creates a new H.264 decoder with empty SPS/PPS tables.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sps_table: vec![None; MAX_SPS_COUNT],
            pps_table: vec![None; MAX_PPS_COUNT],
            active_frame: None,
            nal_length_size: 4,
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
        // Validate any parsed SPS/PPS up front so unsupported High/CABAC configs fail honestly.
        for sps in dec.sps_table.iter().flatten() {
            sps.validate_supported()?;
        }
        for pps in dec.pps_table.iter().flatten() {
            pps.validate_supported()?;
        }
        Ok(dec)
    }

    /// Clears any in-progress frame assembly state while keeping loaded SPS/PPS.
    pub fn reset(&mut self) {
        self.active_frame = None;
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
                    completed = Some(frame.finalize());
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
                    completed = Some(frame.finalize());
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

        if sh.first_mb_in_slice == 0 || self.active_frame.is_none() {
            self.active_frame = Some(ActiveFrame::new(sps));
        }
        let frame = self.active_frame.as_mut().expect("initialized above");
        let slice_id = frame.next_slice_id;
        frame.next_slice_id = frame.next_slice_id.saturating_add(1);
        let mut qp_y = sh.slice_qp_y;
        let mut mb_addr = sh.first_mb_in_slice as usize;
        let _ = sh.slice_type_mod;

        let luma_stride = frame.mb_w * 16;
        let chroma_stride = frame.mb_w * 8;
        let w4 = frame.mb_w * 4;
        let w2 = frame.mb_w * 2;

        while mb_addr < mb_total {
            let mb_x = mb_addr % frame.mb_w;
            let mb_y = mb_addr / frame.mb_w;
            frame.mb_slice_id[mb_addr] = slice_id;

            let mb_type = br.read_ue()?;
            let mb_has_left = mb_x > 0 && frame.same_slice(mb_x - 1, mb_y, slice_id);
            let mb_has_top = mb_y > 0 && frame.same_slice(mb_x, mb_y - 1, slice_id);
            let mb_has_tl = mb_x > 0 && mb_y > 0 && frame.same_slice(mb_x - 1, mb_y - 1, slice_id);
            let mb_has_tr =
                mb_x + 1 < frame.mb_w && mb_y > 0 && frame.same_slice(mb_x + 1, mb_y - 1, slice_id);

            let px0 = mb_x * 16;
            let py0 = mb_y * 16;
            let cx0 = mb_x * 8;
            let cy0 = mb_y * 8;

            if mb_type == 0 {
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
                if cbp_luma > 0 || cbp_chroma > 0 {
                    let qp_delta = br.read_se()?;
                    qp_y = (qp_y + qp_delta).rem_euclid(52);
                }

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
                    );

                    if (cbp_luma & (1 << i8x8)) != 0 {
                        let nc = frame.luma_nc(gx, gy, slice_id);
                        let mut coeffs = [0i32; 16];
                        let tc = decode_cavlc_block(&mut br, &mut coeffs, 0, 16, nc)?;
                        frame.nz_luma[gy * w4 + gx] = tc;
                        if tc > 0 {
                            dequant_idct4x4_add(
                                &coeffs,
                                None,
                                qp_y,
                                &mut frame.y,
                                luma_stride,
                                px,
                                py,
                            );
                        }
                    } else {
                        frame.nz_luma[gy * w4 + gx] = 0;
                    }
                }

                // Decode and reconstruct Cb/Cr planes.
                decode_reconstruct_chroma(
                    &mut br,
                    frame,
                    &pps,
                    mb_x,
                    mb_y,
                    slice_id,
                    qp_y,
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
                let qp_delta = br.read_se()?;
                qp_y = (qp_y + qp_delta).rem_euclid(52);

                // Neighbors see mode 2 (DC) for MPM inside I_16x16 MBs.
                for by in 0..4usize {
                    let row = (mb_y * 4 + by) * w4 + mb_x * 4;
                    frame.pred4x4_modes[row..row + 4].fill(2);
                }

                let dc_nc = frame.luma_nc(mb_x * 4, mb_y * 4, slice_id);
                let mut dc_coeffs = [0i32; 16];
                let _dc_tc = decode_cavlc_block(&mut br, &mut dc_coeffs, 0, 16, dc_nc)?;
                let dc_scaled = inv_hadamard_4x4_scale(&dc_coeffs, qp_y);

                predict_intra_16x16(
                    &mut frame.y,
                    luma_stride,
                    px0,
                    py0,
                    pred_mode,
                    mb_has_left,
                    mb_has_top,
                    mb_has_tl,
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
                        let tc = decode_cavlc_block(&mut br, &mut ac_coeffs, 1, 15, nc)?;
                        frame.nz_luma[gy * w4 + gx] = tc;
                        if tc > 0 {
                            dequant_idct4x4_add(
                                &ac_coeffs,
                                Some(dc_val),
                                qp_y,
                                &mut frame.y,
                                luma_stride,
                                px,
                                py,
                            );
                        } else {
                            add_dc_only_4x4(dc_val, &mut frame.y, luma_stride, px, py);
                        }
                    } else {
                        frame.nz_luma[gy * w4 + gx] = 0;
                        add_dc_only_4x4(dc_val, &mut frame.y, luma_stride, px, py);
                    }
                }

                decode_reconstruct_chroma(
                    &mut br,
                    frame,
                    &pps,
                    mb_x,
                    mb_y,
                    slice_id,
                    qp_y,
                    cbp_chroma,
                    chroma_pred_mode as u8,
                    mb_has_left,
                    mb_has_top,
                    mb_has_tl,
                )?;
            } else if mb_type == 25 {
                // I_PCM macroblock: byte-align, copy 256 Y + 64 Cb + 64 Cr raw bytes.
                while !br.byte_aligned() {
                    let _ = br.read_bit()?;
                }
                for y in 0..16usize {
                    let off = (py0 + y) * luma_stride + px0;
                    for x in 0..16usize {
                        frame.y[off + x] = br.read_byte_aligned()?;
                    }
                }
                for y in 0..8usize {
                    let off = (cy0 + y) * chroma_stride + cx0;
                    for x in 0..8usize {
                        frame.u[off + x] = br.read_byte_aligned()?;
                    }
                }
                for y in 0..8usize {
                    let off = (cy0 + y) * chroma_stride + cx0;
                    for x in 0..8usize {
                        frame.v[off + x] = br.read_byte_aligned()?;
                    }
                }
                // Per ITU-T H.264 7.3.5 / 8.5, I_PCM sets QP_Y = 0 and TotalCoeff = 16.
                qp_y = 0;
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

            frame.mb_deblock[mb_addr] = MbDeblockMeta {
                slice_id,
                qp_y,
                qp_cb: chroma_qp(qp_y, pps.chroma_qp_index_offset),
                qp_cr: chroma_qp(qp_y, pps.second_chroma_qp_index_offset),
                disable_idc: sh.disable_deblocking_filter_idc,
                alpha_offset_div2: sh.slice_alpha_c0_offset_div2,
                beta_offset_div2: sh.slice_beta_offset_div2,
            };
            frame.decoded_mbs += 1;
            mb_addr += 1;

            if !br.more_rbsp_data() {
                break;
            }
        }

        if frame.decoded_mbs >= mb_total {
            let done = self.active_frame.take().expect("active frame present");
            Ok(Some(done.finalize()))
        } else {
            Ok(None)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_reconstruct_chroma(
    br: &mut H264BitReader<'_>,
    frame: &mut ActiveFrame,
    pps: &Pps,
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
    let w2 = frame.mb_w * 2;
    let cx0 = mb_x * 8;
    let cy0 = mb_y * 8;
    let qp_cb = chroma_qp(qp_y, pps.chroma_qp_index_offset);
    let qp_cr = chroma_qp(qp_y, pps.second_chroma_qp_index_offset);

    predict_intra_chroma_8x8(
        &mut frame.u,
        chroma_stride,
        cx0,
        cy0,
        pred_mode,
        mb_has_left,
        mb_has_top,
        mb_has_tl,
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
    );

    let mut dc_cb = [0i32; 4];
    let mut dc_cr = [0i32; 4];
    if cbp_chroma >= 1 {
        let mut raw = [0i32; 16];
        let _ = decode_cavlc_block(br, &mut raw, 0, 4, -1)?;
        dc_cb = inv_hadamard_2x2_scale(&[raw[0], raw[1], raw[2], raw[3]], qp_cb);
        raw = [0i32; 16];
        let _ = decode_cavlc_block(br, &mut raw, 0, 4, -1)?;
        dc_cr = inv_hadamard_2x2_scale(&[raw[0], raw[1], raw[2], raw[3]], qp_cr);
    }

    for is_cr in [false, true] {
        let qp_c = if is_cr { qp_cr } else { qp_cb };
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
                    dequant_idct4x4_add(&ac, Some(dc_val), qp_c, plane, chroma_stride, px, py);
                } else if cbp_chroma >= 1 {
                    add_dc_only_4x4(dc_val, plane, chroma_stride, px, py);
                }
            } else {
                if is_cr {
                    frame.nz_cr[gy * w2 + gx] = 0;
                } else {
                    frame.nz_cb[gy * w2 + gx] = 0;
                }
                if cbp_chroma >= 1 {
                    let plane = if is_cr { &mut frame.v } else { &mut frame.u };
                    add_dc_only_4x4(dc_val, plane, chroma_stride, px, py);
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
                    timestamp_100ns: idx * frame_dur_100ns,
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
                timestamp_100ns: idx * frame_dur_100ns,
                duration_100ns: frame_dur_100ns,
                is_keyframe: au_is_idr,
            });
        }
    }

    if access_units.is_empty() {
        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
    }

    let duration_100ns = (access_units.len() as u64) * (frame_dur_100ns as u64);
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
    let slice = &stream.data[au.offset..au.offset + au.size];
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
        sps.write_ue(0); // max_num_ref_frames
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

        // CABAC PPS must fail cleanly with MF_E_TOPO_CODEC_NOT_FOUND.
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
        assert_eq!(
            parsed_pps.validate_supported(),
            Err(MF_E_TOPO_CODEC_NOT_FOUND)
        );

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
}
