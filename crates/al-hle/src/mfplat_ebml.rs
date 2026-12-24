//! Pure-Rust Matroska (`.mkv`) and WebM (`.webm`) EBML container demuxer
//! for Media Foundation `IMFSourceReader`.
//!
//! Written strictly from public specifications (RFC 8794 EBML and the
//! Matroska / WebM container specifications) using Rust `std` only.

use crate::d3d12_com::{Guid, E_OUTOFMEMORY, S_OK};
use crate::mfplat_com::{
    MfAttributesStore, MF_AUDIO_FORMAT_AAC, MF_AUDIO_FORMAT_FLOAT, MF_AUDIO_FORMAT_PCM,
    MF_E_UNSUPPORTED_BYTESTREAM_TYPE, MF_MAX_BUFFER_BYTES, MF_MEDIA_TYPE_AUDIO,
    MF_MEDIA_TYPE_VIDEO, MF_MT_ALL_SAMPLES_INDEPENDENT, MF_MT_AUDIO_AVG_BYTES_PER_SECOND,
    MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_BLOCK_ALIGNMENT, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_COMPRESSED, MF_MT_DEFAULT_STRIDE,
    MF_MT_FIXED_SIZE_SAMPLES, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE, MF_MT_INTERLACE_MODE,
    MF_MT_MAJOR_TYPE, MF_MT_PIXEL_ASPECT_RATIO, MF_MT_SAMPLE_SIZE, MF_MT_SUBTYPE, MF_MT_USER_DATA,
    MF_VIDEO_FORMAT_AV01, MF_VIDEO_FORMAT_H264, MF_VIDEO_FORMAT_HEVC, MF_VIDEO_FORMAT_VP90,
};
use crate::mfplat_demux::DemuxedSample;
use std::sync::Arc;

#[path = "mfplat_av1.rs"]
pub(crate) mod mfplat_av1;

#[path = "mfplat_vp9.rs"]
pub(crate) mod mfplat_vp9;

const MAX_EBML_DEPTH: usize = 16;
const MAX_EBML_SAMPLES_PER_TRACK: usize = 1_000_000;
const MAX_EBML_TOTAL_SAMPLES: usize = 1_000_000;
const MAX_EBML_TRACKS: usize = 64;
const MAX_EBML_DOC_TYPE_BYTES: usize = 64;
const MAX_EBML_CODEC_ID_BYTES: usize = 256;
const MAX_EBML_CODEC_PRIVATE_BYTES: usize = 1024 * 1024;
const DEFAULT_TIMESTAMP_SCALE_NS: u64 = 1_000_000;
const MF_VIDEO_INTERLACE_PROGRESSIVE: u32 = 2;

// ---- Standard EBML / Matroska Element IDs (RFC 8794 & Matroska Spec) ----

const ID_EBML: u32 = 0x1A45_DFA3;
const ID_EBML_DOC_TYPE: u32 = 0x4282;
const ID_VOID: u32 = 0xEC;
const ID_CRC32: u32 = 0xBF;

const ID_SEGMENT: u32 = 0x1853_8067;
const ID_SEEK_HEAD: u32 = 0x114D_9B74;
const ID_INFO: u32 = 0x1549_A966;
const ID_TIMESTAMP_SCALE: u32 = 0x002A_D7B1;
const ID_DURATION: u32 = 0x4489;

const ID_TRACKS: u32 = 0x1654_AE6B;
const ID_TRACK_ENTRY: u32 = 0xAE;
const ID_TRACK_NUMBER: u32 = 0xD7;
const ID_TRACK_TYPE: u32 = 0x83;
const ID_DEFAULT_DURATION: u32 = 0x0023_E383;
const ID_CODEC_ID: u32 = 0x86;
const ID_CODEC_PRIVATE: u32 = 0x63A2;
const ID_CODEC_DELAY: u32 = 0x56AA;

const ID_VIDEO: u32 = 0xE0;
const ID_PIXEL_WIDTH: u32 = 0xB0;
const ID_PIXEL_HEIGHT: u32 = 0xBA;

// Matroska / WebM Video Colour & HDR Metadata Elements (Matroska Spec §10.3.3.1).
const ID_COLOUR: u32 = 0x55B0;
const ID_COLOUR_MATRIX_COEFFICIENTS: u32 = 0x55B1;
const ID_COLOUR_RANGE: u32 = 0x55B9;
const ID_COLOUR_TRANSFER_CHARACTERISTICS: u32 = 0x55BA;
const ID_COLOUR_PRIMARIES: u32 = 0x55BB;
const ID_COLOUR_MAX_CLL: u32 = 0x55BC;
const ID_COLOUR_MAX_FALL: u32 = 0x55BD;

const ID_MASTERING_METADATA: u32 = 0x55D0;
const ID_MASTERING_PRIMARY_R_X: u32 = 0x55D1;
const ID_MASTERING_PRIMARY_R_Y: u32 = 0x55D2;
const ID_MASTERING_PRIMARY_G_X: u32 = 0x55D3;
const ID_MASTERING_PRIMARY_G_Y: u32 = 0x55D4;
const ID_MASTERING_PRIMARY_B_X: u32 = 0x55D5;
const ID_MASTERING_PRIMARY_B_Y: u32 = 0x55D6;
const ID_MASTERING_WHITE_POINT_X: u32 = 0x55D7;
const ID_MASTERING_WHITE_POINT_Y: u32 = 0x55D8;
const ID_MASTERING_LUMINANCE_MAX: u32 = 0x55D9;
const ID_MASTERING_LUMINANCE_MIN: u32 = 0x55DA;

const ID_AUDIO: u32 = 0xE1;
const ID_SAMPLING_FREQUENCY: u32 = 0xB5;
const ID_OUTPUT_SAMPLING_FREQUENCY: u32 = 0x78B5;
const ID_CHANNELS: u32 = 0x9F;
const ID_BIT_DEPTH: u32 = 0x6264;

const ID_CLUSTER: u32 = 0x1F43_B675;
const ID_CLUSTER_TIMESTAMP: u32 = 0xE7;
const ID_SIMPLE_BLOCK: u32 = 0xA3;
const ID_BLOCK_GROUP: u32 = 0xA0;
const ID_BLOCK: u32 = 0xA1;
const ID_BLOCK_DURATION: u32 = 0x9B;
const ID_REFERENCE_BLOCK: u32 = 0xFB;
const ID_DISCARD_PADDING: u32 = 0x75A2;

const ID_CUES: u32 = 0x1C53_BB6B;
const ID_CHAPTERS: u32 = 0x1043_A770;
const ID_TAGS: u32 = 0x1254_C367;
const ID_ATTACHMENTS: u32 = 0x1941_A469;

const TRACK_TYPE_VIDEO: u64 = 1;
const TRACK_TYPE_AUDIO: u64 = 2;

/// `MFAudioFormat_Opus` (`0000704f-0000-0010-8000-00aa00389b71`, `WAVE_FORMAT_OPUS`).
pub const MF_AUDIO_FORMAT_OPUS: Guid = Guid::new(
    0x0000_704f,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFAudioFormat_Vorbis` (`00006771-0000-0010-8000-00aa00389b71`).
pub const MF_AUDIO_FORMAT_VORBIS: Guid = Guid::new(
    0x0000_6771,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFAudioFormat_FLAC` (`0000f1ac-0000-0010-8000-00aa00389b71`, `WAVE_FORMAT_FLAC`).
pub const MF_AUDIO_FORMAT_FLAC: Guid = Guid::new(
    0x0000_f1ac,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// `MFVideoFormat_VP80` (`30385056-0000-0010-8000-00aa00389b71`).
pub const MF_VIDEO_FORMAT_VP80: Guid = Guid::new(
    0x3038_5056,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// Parsed stream metadata and sample table inside an EBML (`.mkv`/`.webm`) container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EbmlStreamInfo {
    Video {
        track_number: u64,
        codec_id: String,
        codec_private: Vec<u8>,
        subtype: Guid,
        compressed: bool,
        width: u32,
        height: u32,
        fps_num: u32,
        fps_den: u32,
        duration_100ns: u64,
        colorimetry: Option<crate::mfplat_h264::VideoColorimetry>,
        samples: Vec<DemuxedSample>,
    },
    Audio {
        track_number: u64,
        codec_id: String,
        codec_private: Vec<u8>,
        subtype: Guid,
        compressed: bool,
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        block_align: u16,
        avg_bytes_per_sec: u32,
        duration_100ns: u64,
        codec_delay_ns: u64,
        sample_discard_padding_ns: Vec<i64>,
        samples: Vec<DemuxedSample>,
    },
}

impl EbmlStreamInfo {
    /// Returns `true` if this stream carries video samples.
    #[must_use]
    pub const fn is_video(&self) -> bool {
        matches!(self, Self::Video { .. })
    }

    /// Returns `true` if this stream carries audio samples.
    #[must_use]
    pub const fn is_audio(&self) -> bool {
        matches!(self, Self::Audio { .. })
    }

    /// Major media type GUID (`MFMediaType_Video` or `MFMediaType_Audio`).
    #[must_use]
    pub const fn major_type(&self) -> Guid {
        match self {
            Self::Video { .. } => MF_MEDIA_TYPE_VIDEO,
            Self::Audio { .. } => MF_MEDIA_TYPE_AUDIO,
        }
    }

    /// Native Media Foundation subtype GUID for this stream.
    #[must_use]
    pub const fn subtype(&self) -> Guid {
        match self {
            Self::Video { subtype, .. } | Self::Audio { subtype, .. } => *subtype,
        }
    }

    /// Returns `true` if the track payload is uncompressed PCM/raw media.
    #[must_use]
    pub const fn is_uncompressed(&self) -> bool {
        match self {
            Self::Video { compressed, .. } | Self::Audio { compressed, .. } => !*compressed,
        }
    }

    /// Stream duration in 100-nanosecond units.
    #[must_use]
    pub const fn duration_100ns(&self) -> u64 {
        match self {
            Self::Video { duration_100ns, .. } | Self::Audio { duration_100ns, .. } => {
                *duration_100ns
            }
        }
    }

    /// Demuxed sample table in container order.
    #[must_use]
    pub fn samples(&self) -> &[DemuxedSample] {
        match self {
            Self::Video { samples, .. } | Self::Audio { samples, .. } => samples,
        }
    }

    /// Populates an `IMFAttributes` / `IMFMediaType` store with this stream's native format.
    pub fn populate_media_type(&self, store: &MfAttributesStore) -> i32 {
        match self {
            Self::Video {
                codec_private,
                subtype,
                compressed,
                width,
                height,
                fps_num,
                fps_den,
                colorimetry,
                ..
            } => {
                let frame_size = (u64::from(*width) << 32) | u64::from(*height);
                let frame_rate = (u64::from(*fps_num) << 32) | u64::from(*fps_den);
                let par = (1u64 << 32) | 1u64;
                for result in [
                    store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
                    store.set_guid(MF_MT_SUBTYPE, *subtype),
                    store.set_u64(MF_MT_FRAME_SIZE, frame_size),
                    store.set_u64(MF_MT_FRAME_RATE, frame_rate),
                    store.set_u64(MF_MT_PIXEL_ASPECT_RATIO, par),
                    store.set_u32(MF_MT_INTERLACE_MODE, MF_VIDEO_INTERLACE_PROGRESSIVE),
                    store.set_u32(MF_MT_COMPRESSED, u32::from(*compressed)),
                    store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, u32::from(!*compressed)),
                    store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 0),
                ] {
                    if result != S_OK {
                        return result;
                    }
                }
                if !*compressed {
                    let hr = store.set_u32(MF_MT_DEFAULT_STRIDE, *width);
                    if hr != S_OK {
                        return hr;
                    }
                }
                if !codec_private.is_empty() {
                    let hr = store.set_blob(MF_MT_USER_DATA, codec_private);
                    if hr != S_OK {
                        return hr;
                    }
                }
                if let Some(c) = colorimetry {
                    let hr = c.populate_media_type(store);
                    if hr != S_OK {
                        return hr;
                    }
                }
                S_OK
            }
            Self::Audio {
                codec_private,
                subtype,
                compressed,
                channels,
                sample_rate,
                bits_per_sample,
                block_align,
                avg_bytes_per_sec,
                ..
            } => {
                for result in [
                    store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                    store.set_guid(MF_MT_SUBTYPE, *subtype),
                    store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(*channels)),
                    store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, *sample_rate),
                    store.set_u32(MF_MT_COMPRESSED, u32::from(*compressed)),
                    store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
                    store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, u32::from(!*compressed)),
                ] {
                    if result != S_OK {
                        return result;
                    }
                }
                if *bits_per_sample > 0 {
                    let hr =
                        store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, u32::from(*bits_per_sample));
                    if hr != S_OK {
                        return hr;
                    }
                }
                if *block_align > 0 {
                    let hr = store.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, u32::from(*block_align));
                    if hr != S_OK {
                        return hr;
                    }
                    let hr = store.set_u32(MF_MT_SAMPLE_SIZE, u32::from(*block_align));
                    if hr != S_OK {
                        return hr;
                    }
                }
                if *avg_bytes_per_sec > 0 {
                    let hr = store.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, *avg_bytes_per_sec);
                    if hr != S_OK {
                        return hr;
                    }
                }
                if !codec_private.is_empty() {
                    let hr = store.set_blob(MF_MT_USER_DATA, codec_private);
                    if hr != S_OK {
                        return hr;
                    }
                }
                S_OK
            }
        }
    }
}

/// Parsed Matroska (`.mkv`) or WebM (`.webm`) container ready for `IMFSourceReader`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedEbml {
    pub doc_type: String,
    pub data: Arc<Vec<u8>>,
    pub timestamp_scale_ns: u64,
    pub duration_100ns: u64,
    pub streams: Vec<EbmlStreamInfo>,
}

/// Returns `true` when `bytes` starts with the EBML header element ID (`0x1A 0x45 0xDF 0xA3`).
#[must_use]
pub fn is_ebml_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && bytes[0..4] == [0x1A, 0x45, 0xDF, 0xA3]
}

/// Decodes an EBML Element ID VINT (1..=4 bytes, retaining the marker bit).
pub fn read_ebml_id(bytes: &[u8], pos: usize) -> Result<(u32, usize), i32> {
    let b0 = *bytes.get(pos).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if b0 == 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let len = (b0.leading_zeros() as usize) + 1;
    if len > 4 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let end = pos
        .checked_add(len)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let slice = bytes
        .get(pos..end)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let mut id = 0u32;
    for &b in slice {
        id = (id << 8) | u32::from(b);
    }
    let marker_bit = 1u32 << (7 * len);
    let data_bits = id & (marker_bit - 1);
    if data_bits == 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    Ok((id, len))
}

/// Decodes an EBML Data Size VINT (1..=8 bytes, masking the marker bit).
///
/// Returns `Ok((None, len))` when all data bits are 1 (unknown/indefinite element size).
pub fn read_ebml_size(bytes: &[u8], pos: usize) -> Result<(Option<u64>, usize), i32> {
    let b0 = *bytes.get(pos).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if b0 == 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let len = (b0.leading_zeros() as usize) + 1;
    if len > 8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let end = pos
        .checked_add(len)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let slice = bytes
        .get(pos..end)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let mask = if len == 8 { 0 } else { 0xFFu8 >> len };
    let mut val = u64::from(slice[0] & mask);
    for &b in &slice[1..] {
        val = (val << 8) | u64::from(b);
    }
    let all_ones = (1u64 << (7 * len)) - 1;
    if val == all_ones {
        Ok((None, len))
    } else {
        Ok((Some(val), len))
    }
}

fn read_ebml_uint(slice: &[u8]) -> Result<u64, i32> {
    if slice.len() > 8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut val = 0u64;
    for &b in slice {
        val = (val << 8) | u64::from(b);
    }
    Ok(val)
}

fn read_ebml_sint(slice: &[u8]) -> Result<i64, i32> {
    if slice.is_empty() {
        return Ok(0);
    }
    if slice.len() > 8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let fill = if (slice[0] & 0x80) != 0 {
        0xFFu8
    } else {
        0x00u8
    };
    let mut buf = [fill; 8];
    buf[8 - slice.len()..].copy_from_slice(slice);
    Ok(i64::from_be_bytes(buf))
}

fn read_ebml_float(slice: &[u8]) -> Result<f64, i32> {
    match slice.len() {
        0 => Ok(0.0),
        4 => Ok(f64::from(f32::from_be_bytes([
            slice[0], slice[1], slice[2], slice[3],
        ]))),
        8 => Ok(f64::from_be_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])),
        _ => Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    }
}

fn read_ebml_string(slice: &[u8]) -> Result<String, i32> {
    let trimmed = match slice.iter().position(|&b| b == 0) {
        Some(idx) => &slice[..idx],
        None => slice,
    };
    std::str::from_utf8(trimmed)
        .map(ToOwned::to_owned)
        .map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
}

#[inline]
fn ns_to_100ns_i64(ns: i128) -> i64 {
    if ns <= 0 {
        0
    } else {
        let q = ns / 100;
        if q > i128::from(i64::MAX) {
            i64::MAX
        } else {
            q as i64
        }
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn next_known_element(bytes: &[u8], pos: usize, end: usize) -> Result<(u32, usize, usize), i32> {
    let window = bytes.get(..end).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let (id, id_len) = read_ebml_id(window, pos)?;
    let size_pos = pos
        .checked_add(id_len)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let (size_opt, size_len) = read_ebml_size(window, size_pos)?;
    let payload_start = size_pos
        .checked_add(size_len)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let size = size_opt.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let size_usize = usize::try_from(size).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let payload_end = payload_start
        .checked_add(size_usize)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if payload_end > end {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    Ok((id, payload_start, payload_end))
}

#[derive(Debug, Clone)]
struct RawTrackBuilder {
    track_number: Option<u64>,
    track_type: Option<u64>,
    default_duration_ns: u64,
    codec_id: Option<String>,
    codec_private: Vec<u8>,
    pixel_width: u32,
    pixel_height: u32,
    colorimetry: Option<crate::mfplat_h264::VideoColorimetry>,
    sample_rate_hz: f64,
    channels: u16,
    bit_depth: u16,
    codec_delay_ns: u64,
    sample_discard_padding_ns: Vec<i64>,
    samples: Vec<DemuxedSample>,
}

impl Default for RawTrackBuilder {
    fn default() -> Self {
        Self {
            track_number: None,
            track_type: None,
            default_duration_ns: 0,
            codec_id: None,
            codec_private: Vec::new(),
            pixel_width: 0,
            pixel_height: 0,
            colorimetry: None,
            sample_rate_hz: 8000.0,
            channels: 1,
            bit_depth: 0,
            codec_delay_ns: 0,
            sample_discard_padding_ns: Vec::new(),
            samples: Vec::new(),
        }
    }
}

fn parse_ebml_header(bytes: &[u8], start: usize, end: usize) -> Result<String, i32> {
    let mut doc_type = "matroska".to_owned();
    let mut pos = start;
    while pos < end {
        let (id, p_start, p_end) = next_known_element(bytes, pos, end)?;
        if id == ID_EBML_DOC_TYPE {
            if p_end.saturating_sub(p_start) > MAX_EBML_DOC_TYPE_BYTES {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            doc_type = read_ebml_string(&bytes[p_start..p_end])?;
        }
        pos = p_end;
    }
    if doc_type != "matroska" && doc_type != "webm" {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    Ok(doc_type)
}

fn parse_segment_info(bytes: &[u8], start: usize, end: usize) -> Result<(u64, u64), i32> {
    let mut timestamp_scale = DEFAULT_TIMESTAMP_SCALE_NS;
    let mut duration_ticks: Option<f64> = None;
    let mut pos = start;
    while pos < end {
        let (id, p_start, p_end) = next_known_element(bytes, pos, end)?;
        match id {
            ID_TIMESTAMP_SCALE => {
                let scale = read_ebml_uint(&bytes[p_start..p_end])?;
                if scale == 0 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                timestamp_scale = scale;
            }
            ID_DURATION => {
                duration_ticks = Some(read_ebml_float(&bytes[p_start..p_end])?);
            }
            _ => {}
        }
        pos = p_end;
    }
    let duration_100ns = match duration_ticks {
        Some(d) if d.is_finite() && d > 0.0 => {
            let ns = d * (timestamp_scale as f64);
            let hns = ns / 100.0;
            if hns.is_finite() && hns >= 0.0 {
                hns.round() as u64
            } else {
                0
            }
        }
        _ => 0,
    };
    Ok((timestamp_scale, duration_100ns))
}

fn float_to_chroma_u16(val: f64) -> Option<u16> {
    if !val.is_finite() || val < 0.0 || val > 1.31 {
        return None;
    }
    Some((val * 50_000.0).round().clamp(0.0, f64::from(u16::MAX)) as u16)
}

fn float_to_lum_10000th(val: f64) -> Option<u32> {
    if !val.is_finite() || val < 0.0 {
        return None;
    }
    let scaled = (val * 10_000.0).round();
    if !scaled.is_finite() {
        return None;
    }
    Some(scaled.clamp(0.0, f64::from(u32::MAX)) as u32)
}

fn parse_mastering_metadata(
    bytes: &[u8],
    start: usize,
    end: usize,
) -> Option<crate::mfplat_h264::MasteringDisplayMetadata> {
    let mut meta = crate::mfplat_h264::MasteringDisplayMetadata::default();
    let mut found = false;
    let mut pos = start;
    while pos < end {
        let Ok((id, p_start, p_end)) = next_known_element(bytes, pos, end) else {
            break;
        };
        let slice = &bytes[p_start..p_end];
        match id {
            ID_MASTERING_PRIMARY_R_X => {
                if let Ok(v) = read_ebml_float(slice) {
                    if let Some(c) = float_to_chroma_u16(v) {
                        meta.primary_r_x = c;
                        found = true;
                    }
                }
            }
            ID_MASTERING_PRIMARY_R_Y => {
                if let Ok(v) = read_ebml_float(slice) {
                    if let Some(c) = float_to_chroma_u16(v) {
                        meta.primary_r_y = c;
                        found = true;
                    }
                }
            }
            ID_MASTERING_PRIMARY_G_X => {
                if let Ok(v) = read_ebml_float(slice) {
                    if let Some(c) = float_to_chroma_u16(v) {
                        meta.primary_g_x = c;
                        found = true;
                    }
                }
            }
            ID_MASTERING_PRIMARY_G_Y => {
                if let Ok(v) = read_ebml_float(slice) {
                    if let Some(c) = float_to_chroma_u16(v) {
                        meta.primary_g_y = c;
                        found = true;
                    }
                }
            }
            ID_MASTERING_PRIMARY_B_X => {
                if let Ok(v) = read_ebml_float(slice) {
                    if let Some(c) = float_to_chroma_u16(v) {
                        meta.primary_b_x = c;
                        found = true;
                    }
                }
            }
            ID_MASTERING_PRIMARY_B_Y => {
                if let Ok(v) = read_ebml_float(slice) {
                    if let Some(c) = float_to_chroma_u16(v) {
                        meta.primary_b_y = c;
                        found = true;
                    }
                }
            }
            ID_MASTERING_WHITE_POINT_X => {
                if let Ok(v) = read_ebml_float(slice) {
                    if let Some(c) = float_to_chroma_u16(v) {
                        meta.white_point_x = c;
                        found = true;
                    }
                }
            }
            ID_MASTERING_WHITE_POINT_Y => {
                if let Ok(v) = read_ebml_float(slice) {
                    if let Some(c) = float_to_chroma_u16(v) {
                        meta.white_point_y = c;
                        found = true;
                    }
                }
            }
            ID_MASTERING_LUMINANCE_MAX => {
                if let Ok(v) = read_ebml_float(slice) {
                    if let Some(l) = float_to_lum_10000th(v) {
                        meta.max_luminance_10000th_nits = l;
                        found = true;
                    }
                }
            }
            ID_MASTERING_LUMINANCE_MIN => {
                if let Ok(v) = read_ebml_float(slice) {
                    if let Some(l) = float_to_lum_10000th(v) {
                        meta.min_luminance_10000th_nits = l;
                        found = true;
                    }
                }
            }
            _ => {}
        }
        pos = p_end;
    }
    if found {
        Some(meta)
    } else {
        None
    }
}

fn parse_video_colour(
    bytes: &[u8],
    start: usize,
    end: usize,
) -> Option<crate::mfplat_h264::VideoColorimetry> {
    let mut color = crate::mfplat_h264::VideoColorimetry::default();
    let mut found = false;
    let mut pos = start;
    while pos < end {
        let Ok((id, p_start, p_end)) = next_known_element(bytes, pos, end) else {
            break;
        };
        let slice = &bytes[p_start..p_end];
        match id {
            ID_COLOUR_MATRIX_COEFFICIENTS => {
                if let Ok(v) = read_ebml_uint(slice) {
                    color.matrix = v.min(255) as u8;
                    found = true;
                }
            }
            ID_COLOUR_RANGE => {
                if let Ok(v) = read_ebml_uint(slice) {
                    match v {
                        1 => {
                            color.full_range = false;
                            color.range_specified = true;
                            found = true;
                        }
                        2 => {
                            color.full_range = true;
                            color.range_specified = true;
                            found = true;
                        }
                        _ => {}
                    }
                }
            }
            ID_COLOUR_TRANSFER_CHARACTERISTICS => {
                if let Ok(v) = read_ebml_uint(slice) {
                    color.transfer = v.min(255) as u8;
                    found = true;
                }
            }
            ID_COLOUR_PRIMARIES => {
                if let Ok(v) = read_ebml_uint(slice) {
                    color.primaries = v.min(255) as u8;
                    found = true;
                }
            }
            ID_COLOUR_MAX_CLL => {
                if let Ok(v) = read_ebml_uint(slice) {
                    color.max_cll = v.min(u64::from(u16::MAX)) as u16;
                    found = true;
                }
            }
            ID_COLOUR_MAX_FALL => {
                if let Ok(v) = read_ebml_uint(slice) {
                    color.max_fall = v.min(u64::from(u16::MAX)) as u16;
                    found = true;
                }
            }
            ID_MASTERING_METADATA => {
                if let Some(m) = parse_mastering_metadata(bytes, p_start, p_end) {
                    color.mastering = Some(m);
                    found = true;
                }
            }
            _ => {}
        }
        pos = p_end;
    }
    if found {
        Some(color)
    } else {
        None
    }
}

fn parse_video_settings(
    bytes: &[u8],
    start: usize,
    end: usize,
    track: &mut RawTrackBuilder,
) -> Result<(), i32> {
    let mut pos = start;
    while pos < end {
        let (id, p_start, p_end) = next_known_element(bytes, pos, end)?;
        match id {
            ID_PIXEL_WIDTH => {
                let w = read_ebml_uint(&bytes[p_start..p_end])?;
                track.pixel_width =
                    u32::try_from(w).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            }
            ID_PIXEL_HEIGHT => {
                let h = read_ebml_uint(&bytes[p_start..p_end])?;
                track.pixel_height =
                    u32::try_from(h).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            }
            ID_COLOUR => {
                if let Some(c) = parse_video_colour(bytes, p_start, p_end) {
                    track.colorimetry = Some(match track.colorimetry {
                        Some(prev) => c.merge_fallback(prev),
                        None => c,
                    });
                }
            }
            _ => {}
        }
        pos = p_end;
    }
    Ok(())
}

fn parse_audio_settings(
    bytes: &[u8],
    start: usize,
    end: usize,
    track: &mut RawTrackBuilder,
) -> Result<(), i32> {
    let mut pos = start;
    let mut output_rate: Option<f64> = None;
    let mut input_rate: Option<f64> = None;
    while pos < end {
        let (id, p_start, p_end) = next_known_element(bytes, pos, end)?;
        match id {
            ID_SAMPLING_FREQUENCY => {
                input_rate = Some(read_ebml_float(&bytes[p_start..p_end])?);
            }
            ID_OUTPUT_SAMPLING_FREQUENCY => {
                output_rate = Some(read_ebml_float(&bytes[p_start..p_end])?);
            }
            ID_CHANNELS => {
                let ch = read_ebml_uint(&bytes[p_start..p_end])?;
                track.channels = u16::try_from(ch).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            }
            ID_BIT_DEPTH => {
                let bd = read_ebml_uint(&bytes[p_start..p_end])?;
                track.bit_depth =
                    u16::try_from(bd).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            }
            _ => {}
        }
        pos = p_end;
    }
    if let Some(rate) = output_rate.or(input_rate) {
        if !rate.is_finite() || rate <= 0.0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        track.sample_rate_hz = rate;
    }
    Ok(())
}

fn parse_track_entry(bytes: &[u8], start: usize, end: usize) -> Result<RawTrackBuilder, i32> {
    let mut track = RawTrackBuilder::default();
    let mut pos = start;
    while pos < end {
        let (id, p_start, p_end) = next_known_element(bytes, pos, end)?;
        match id {
            ID_TRACK_NUMBER => {
                let num = read_ebml_uint(&bytes[p_start..p_end])?;
                if num == 0 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                track.track_number = Some(num);
            }
            ID_TRACK_TYPE => {
                track.track_type = Some(read_ebml_uint(&bytes[p_start..p_end])?);
            }
            ID_DEFAULT_DURATION => {
                track.default_duration_ns = read_ebml_uint(&bytes[p_start..p_end])?;
            }
            ID_CODEC_ID => {
                if p_end.saturating_sub(p_start) > MAX_EBML_CODEC_ID_BYTES {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                track.codec_id = Some(read_ebml_string(&bytes[p_start..p_end])?);
            }
            ID_CODEC_PRIVATE => {
                if p_end.saturating_sub(p_start) > MAX_EBML_CODEC_PRIVATE_BYTES {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                track.codec_private = bytes[p_start..p_end].to_vec();
            }
            ID_CODEC_DELAY => {
                track.codec_delay_ns = read_ebml_uint(&bytes[p_start..p_end])?;
            }
            ID_VIDEO => {
                parse_video_settings(bytes, p_start, p_end, &mut track)?;
            }
            ID_AUDIO => {
                parse_audio_settings(bytes, p_start, p_end, &mut track)?;
            }
            _ => {}
        }
        pos = p_end;
    }
    Ok(track)
}

fn parse_tracks(
    bytes: &[u8],
    start: usize,
    end: usize,
    tracks: &mut Vec<RawTrackBuilder>,
) -> Result<(), i32> {
    let mut pos = start;
    while pos < end {
        let (id, p_start, p_end) = next_known_element(bytes, pos, end)?;
        if id == ID_TRACK_ENTRY {
            if tracks.len() >= MAX_EBML_TRACKS {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let entry = parse_track_entry(bytes, p_start, p_end)?;
            if entry.track_number.is_some()
                && entry.codec_id.is_some()
                && matches!(entry.track_type, Some(TRACK_TYPE_VIDEO | TRACK_TYPE_AUDIO))
            {
                tracks.push(entry);
            }
        }
        pos = p_end;
    }
    Ok(())
}

fn parse_laced_frames(
    bytes: &[u8],
    payload_start: usize,
    payload_end: usize,
    lacing_mode: u8,
) -> Result<Vec<(usize, usize)>, i32> {
    if lacing_mode == 0 {
        return Ok(vec![(
            payload_start,
            payload_end.saturating_sub(payload_start),
        )]);
    }
    if payload_start >= payload_end {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let window = bytes
        .get(..payload_end)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let frame_count = usize::from(window[payload_start]) + 1;
    let mut pos = payload_start + 1;
    let mut frames = Vec::with_capacity(frame_count);

    match lacing_mode {
        1 => {
            // Xiph lacing: frame_count - 1 variable 255-terminated lengths.
            let mut sizes = Vec::with_capacity(frame_count - 1);
            for _ in 0..(frame_count - 1) {
                let mut sz = 0usize;
                loop {
                    let b = *window.get(pos).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                    pos += 1;
                    sz = sz
                        .checked_add(usize::from(b))
                        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                    if b < 255 {
                        break;
                    }
                }
                sizes.push(sz);
            }
            for sz in sizes {
                let end = pos
                    .checked_add(sz)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                if end > payload_end {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                frames.push((pos, sz));
                pos = end;
            }
            frames.push((pos, payload_end.saturating_sub(pos)));
        }
        2 => {
            // Fixed-size lacing: remaining bytes split evenly (must be non-empty so
            // a tiny 7-byte SimpleBlock cannot amplify into 256 zero-byte samples).
            let rem = payload_end.saturating_sub(pos);
            if rem == 0 || rem % frame_count != 0 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let frame_sz = rem / frame_count;
            for _ in 0..frame_count {
                frames.push((pos, frame_sz));
                pos += frame_sz;
            }
        }
        3 => {
            // EBML lacing: first size is unsigned VINT, middle sizes are signed VINT deltas.
            let mut sizes = Vec::with_capacity(frame_count - 1);
            if frame_count > 1 {
                let (first_opt, len0) = read_ebml_size(window, pos)?;
                let first_u64 = first_opt.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let mut prev =
                    i64::try_from(first_u64).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                pos += len0;
                sizes.push(usize::try_from(prev).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?);
                for _ in 1..(frame_count - 1) {
                    let (delta_opt, d_len) = read_ebml_size(window, pos)?;
                    let delta_raw = delta_opt.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                    pos += d_len;
                    let bias = (1i64 << (7 * d_len - 1)) - 1;
                    let delta = (delta_raw as i64) - bias;
                    prev = prev
                        .checked_add(delta)
                        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                    if prev < 0 {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    sizes
                        .push(usize::try_from(prev).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?);
                }
            }
            for sz in sizes {
                let end = pos
                    .checked_add(sz)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                if end > payload_end {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                frames.push((pos, sz));
                pos = end;
            }
            frames.push((pos, payload_end.saturating_sub(pos)));
        }
        _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    }

    Ok(frames)
}

#[allow(clippy::too_many_arguments)]
fn emit_block_samples(
    bytes: &[u8],
    block_start: usize,
    block_end: usize,
    cluster_timestamp: u64,
    timestamp_scale_ns: u64,
    override_duration_100ns: Option<i64>,
    force_keyframe: Option<bool>,
    discard_padding_ns: i64,
    tracks: &mut [RawTrackBuilder],
    total_samples: &mut usize,
) -> Result<(), i32> {
    let window = bytes
        .get(..block_end)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let (track_opt, tn_len) = read_ebml_size(window, block_start)?;
    let track_num = track_opt.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if track_num == 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let header_pos = block_start
        .checked_add(tn_len)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let payload_start = header_pos
        .checked_add(3)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if payload_start > block_end {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let rel_ts = i16::from_be_bytes([window[header_pos], window[header_pos + 1]]);
    let flags = window[header_pos + 2];
    let is_keyframe = force_keyframe.unwrap_or((flags & 0x80) != 0);
    let lacing_mode = (flags >> 1) & 0x03;

    let Some(track) = tracks
        .iter_mut()
        .find(|t| t.track_number == Some(track_num))
    else {
        return Ok(());
    };

    let frames = parse_laced_frames(bytes, payload_start, block_end, lacing_mode)?;
    let base_ts_ns = (i128::from(cluster_timestamp) + i128::from(rel_ts))
        .checked_mul(i128::from(timestamp_scale_ns))
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;

    let per_frame_ns = if let Some(dur_100ns) = override_duration_100ns {
        let count = frames.len().max(1) as i128;
        (i128::from(dur_100ns) * 100) / count
    } else {
        i128::from(track.default_duration_ns)
    };

    let frame_count = frames.len();
    for (idx, (offset, size)) in frames.into_iter().enumerate() {
        if track.samples.len() >= MAX_EBML_SAMPLES_PER_TRACK
            || *total_samples >= MAX_EBML_TOTAL_SAMPLES
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let frame_ts_ns = base_ts_ns.saturating_add((idx as i128).saturating_mul(per_frame_ns));
        let ts_100ns = ns_to_100ns_i64(frame_ts_ns);
        let dur_100ns = if per_frame_ns > 0 {
            ns_to_100ns_i64(per_frame_ns)
        } else {
            0
        };
        let dp = if (discard_padding_ns > 0 && idx + 1 == frame_count)
            || (discard_padding_ns < 0 && idx == 0)
        {
            discard_padding_ns
        } else {
            0
        };
        if track.track_type == Some(TRACK_TYPE_AUDIO)
            && (dp != 0 || !track.sample_discard_padding_ns.is_empty())
        {
            if track.sample_discard_padding_ns.is_empty() {
                track
                    .sample_discard_padding_ns
                    .resize(track.samples.len(), 0);
            }
            track.sample_discard_padding_ns.push(dp);
        }
        track.samples.push(DemuxedSample {
            offset,
            size,
            timestamp_100ns: ts_100ns,
            duration_100ns: dur_100ns,
            is_keyframe: if idx == 0 { is_keyframe } else { false },
        });
        *total_samples += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn parse_block_group(
    bytes: &[u8],
    start: usize,
    end: usize,
    cluster_timestamp: u64,
    timestamp_scale_ns: u64,
    tracks: &mut [RawTrackBuilder],
    total_samples: &mut usize,
) -> Result<(), i32> {
    let mut block_range: Option<(usize, usize)> = None;
    let mut block_duration_ticks: Option<u64> = None;
    let mut has_reference_block = false;
    let mut discard_padding_ns = 0i64;
    let mut pos = start;
    while pos < end {
        let (id, p_start, p_end) = next_known_element(bytes, pos, end)?;
        match id {
            ID_BLOCK => {
                block_range = Some((p_start, p_end));
            }
            ID_BLOCK_DURATION => {
                block_duration_ticks = Some(read_ebml_uint(&bytes[p_start..p_end])?);
            }
            ID_REFERENCE_BLOCK => {
                has_reference_block = true;
            }
            ID_DISCARD_PADDING => {
                discard_padding_ns = read_ebml_sint(&bytes[p_start..p_end])?;
            }
            _ => {}
        }
        pos = p_end;
    }
    if let Some((b_start, b_end)) = block_range {
        let dur_100ns = block_duration_ticks.map(|ticks| {
            let ns = i128::from(ticks).saturating_mul(i128::from(timestamp_scale_ns));
            ns_to_100ns_i64(ns)
        });
        emit_block_samples(
            bytes,
            b_start,
            b_end,
            cluster_timestamp,
            timestamp_scale_ns,
            dur_100ns,
            Some(!has_reference_block),
            discard_padding_ns,
            tracks,
            total_samples,
        )?;
    }
    Ok(())
}

fn is_segment_top_level_id(id: u32) -> bool {
    matches!(
        id,
        ID_SEEK_HEAD
            | ID_INFO
            | ID_TRACKS
            | ID_CLUSTER
            | ID_CUES
            | ID_CHAPTERS
            | ID_TAGS
            | ID_ATTACHMENTS
            | ID_SEGMENT
    )
}

#[allow(clippy::too_many_arguments)]
fn parse_cluster(
    bytes: &[u8],
    start: usize,
    known_end: Option<usize>,
    limit_end: usize,
    timestamp_scale_ns: u64,
    tracks: &mut [RawTrackBuilder],
    total_samples: &mut usize,
) -> Result<usize, i32> {
    let mut cluster_timestamp = 0u64;
    let mut pos = start;
    let end_limit = known_end.unwrap_or(limit_end);
    let window = bytes
        .get(..end_limit)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    while pos < end_limit {
        let (id, id_len) = read_ebml_id(window, pos)?;
        if known_end.is_none() && is_segment_top_level_id(id) {
            return Ok(pos);
        }
        let size_pos = pos
            .checked_add(id_len)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let (size_opt, size_len) = read_ebml_size(window, size_pos)?;
        let p_start = size_pos
            .checked_add(size_len)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let size = size_opt.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let sz_usize = usize::try_from(size).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let p_end = p_start
            .checked_add(sz_usize)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if p_end > end_limit {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        match id {
            ID_CLUSTER_TIMESTAMP => {
                cluster_timestamp = read_ebml_uint(&bytes[p_start..p_end])?;
            }
            ID_SIMPLE_BLOCK => {
                emit_block_samples(
                    bytes,
                    p_start,
                    p_end,
                    cluster_timestamp,
                    timestamp_scale_ns,
                    None,
                    None,
                    0,
                    tracks,
                    total_samples,
                )?;
            }
            ID_BLOCK_GROUP => {
                parse_block_group(
                    bytes,
                    p_start,
                    p_end,
                    cluster_timestamp,
                    timestamp_scale_ns,
                    tracks,
                    total_samples,
                )?;
            }
            _ => {}
        }
        pos = p_end;
    }
    Ok(pos)
}

fn map_ebml_video_codec(codec_id: &str) -> (Guid, bool) {
    match codec_id {
        "V_VP9" => (MF_VIDEO_FORMAT_VP90, true),
        "V_VP8" => (MF_VIDEO_FORMAT_VP80, true),
        "V_AV1" => (MF_VIDEO_FORMAT_AV01, true),
        "V_MPEG4/ISO/AVC" => (MF_VIDEO_FORMAT_H264, true),
        "V_MPEGH/ISO/HEVC" => (MF_VIDEO_FORMAT_HEVC, true),
        _ => {
            let b = codec_id.as_bytes();
            let fcc = u32::from_le_bytes([
                *b.first().unwrap_or(&b'V'),
                *b.get(1).unwrap_or(&b'_'),
                *b.get(2).unwrap_or(&b'X'),
                *b.get(3).unwrap_or(&b'X'),
            ]);
            (
                Guid::new(
                    fcc,
                    0x0000,
                    0x0010,
                    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
                ),
                true,
            )
        }
    }
}

fn map_ebml_audio_codec(codec_id: &str) -> (Guid, bool) {
    if codec_id == "A_PCM/INT/LIT" {
        return (MF_AUDIO_FORMAT_PCM, false);
    }
    if codec_id == "A_PCM/FLOAT/IEEE" {
        return (MF_AUDIO_FORMAT_FLOAT, false);
    }
    if codec_id == "A_OPUS" {
        return (MF_AUDIO_FORMAT_OPUS, true);
    }
    if codec_id == "A_VORBIS" {
        return (MF_AUDIO_FORMAT_VORBIS, true);
    }
    if codec_id == "A_FLAC" {
        return (MF_AUDIO_FORMAT_FLAC, true);
    }
    if codec_id == "A_AAC" || codec_id.starts_with("A_AAC/") {
        return (MF_AUDIO_FORMAT_AAC, true);
    }
    let b = codec_id.as_bytes();
    let fcc = u32::from_le_bytes([
        *b.first().unwrap_or(&b'A'),
        *b.get(1).unwrap_or(&b'_'),
        *b.get(2).unwrap_or(&b'X'),
        *b.get(3).unwrap_or(&b'X'),
    ]);
    (
        Guid::new(
            fcc,
            0x0000,
            0x0010,
            [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
        ),
        true,
    )
}

fn compute_fps_from_track(default_duration_ns: u64, samples: &[DemuxedSample]) -> (u32, u32) {
    if default_duration_ns > 0 {
        let g = gcd_u64(1_000_000_000, default_duration_ns);
        let num = 1_000_000_000 / g;
        let den = default_duration_ns / g;
        if let (Ok(n), Ok(d)) = (u32::try_from(num), u32::try_from(den)) {
            if n > 0 && d > 0 {
                return (n, d);
            }
        }
    }
    if samples.len() >= 2 {
        let first_ts = samples.first().map_or(0, |s| s.timestamp_100ns);
        let last_ts = samples.last().map_or(0, |s| s.timestamp_100ns);
        let span = last_ts.saturating_sub(first_ts);
        if span > 0 {
            let avg_100ns = (span as u64) / ((samples.len() - 1) as u64);
            if avg_100ns > 0 {
                let g = gcd_u64(10_000_000, avg_100ns);
                let num = 10_000_000 / g;
                let den = avg_100ns / g;
                if let (Ok(n), Ok(d)) = (u32::try_from(num), u32::try_from(den)) {
                    if n > 0 && d > 0 {
                        return (n, d);
                    }
                }
            }
        }
    }
    (30, 1)
}

fn finalize_track(
    mut raw: RawTrackBuilder,
    info_duration_100ns: u64,
) -> Result<EbmlStreamInfo, i32> {
    let track_number = raw.track_number.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let track_type = raw.track_type.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let codec_id = raw.codec_id.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;

    // Fill missing durations from adjacent sample deltas when available.
    for i in 0..raw.samples.len() {
        if raw.samples[i].duration_100ns == 0 && i + 1 < raw.samples.len() {
            let delta = raw.samples[i + 1]
                .timestamp_100ns
                .saturating_sub(raw.samples[i].timestamp_100ns);
            if delta > 0 {
                raw.samples[i].duration_100ns = delta;
            }
        }
    }

    match track_type {
        TRACK_TYPE_VIDEO => {
            if raw.pixel_width == 0 || raw.pixel_height == 0 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let (subtype, compressed) = map_ebml_video_codec(&codec_id);
            let (fps_num, fps_den) = compute_fps_from_track(raw.default_duration_ns, &raw.samples);
            let sample_end = raw.samples.last().map_or(0, |s| {
                s.timestamp_100ns.saturating_add(s.duration_100ns).max(0) as u64
            });
            let duration_100ns = if sample_end > 0 {
                sample_end
            } else {
                info_duration_100ns
            };
            Ok(EbmlStreamInfo::Video {
                track_number,
                codec_id,
                codec_private: raw.codec_private,
                subtype,
                compressed,
                width: raw.pixel_width,
                height: raw.pixel_height,
                fps_num,
                fps_den,
                duration_100ns,
                colorimetry: raw.colorimetry,
                samples: raw.samples,
            })
        }
        TRACK_TYPE_AUDIO => {
            let sample_rate = raw.sample_rate_hz.round();
            if !sample_rate.is_finite() || sample_rate <= 0.0 || sample_rate > u32::MAX as f64 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let sample_rate_u32 = sample_rate as u32;
            if !(1..=8).contains(&raw.channels) {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let (subtype, compressed) = map_ebml_audio_codec(&codec_id);
            let bits = if raw.bit_depth > 0 {
                raw.bit_depth
            } else if subtype == MF_AUDIO_FORMAT_FLOAT {
                32
            } else if subtype == MF_AUDIO_FORMAT_PCM {
                16
            } else {
                0
            };
            if !compressed {
                let valid_bits = if subtype == MF_AUDIO_FORMAT_PCM {
                    matches!(bits, 8 | 16 | 24 | 32)
                } else {
                    matches!(bits, 32 | 64)
                };
                if !valid_bits {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
            }
            let block_align = if !compressed {
                raw.channels.saturating_mul(bits / 8)
            } else {
                0
            };
            let avg_bytes_per_sec = if block_align > 0 {
                sample_rate_u32.saturating_mul(u32::from(block_align))
            } else {
                0
            };
            if !compressed && block_align > 0 {
                let align_usize = usize::from(block_align);
                for smp in &mut raw.samples {
                    if smp.size % align_usize != 0 {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    if smp.duration_100ns == 0 {
                        let frames = (smp.size / align_usize) as u128;
                        smp.duration_100ns =
                            ((frames * 10_000_000u128) / u128::from(sample_rate_u32)) as i64;
                    }
                }
            }
            let sample_end = raw.samples.last().map_or(0, |s| {
                s.timestamp_100ns.saturating_add(s.duration_100ns).max(0) as u64
            });
            let duration_100ns = if sample_end > 0 {
                sample_end
            } else {
                info_duration_100ns
            };
            Ok(EbmlStreamInfo::Audio {
                track_number,
                codec_id,
                codec_private: raw.codec_private,
                subtype,
                compressed,
                channels: raw.channels,
                sample_rate: sample_rate_u32,
                bits_per_sample: bits,
                block_align,
                avg_bytes_per_sec,
                duration_100ns,
                codec_delay_ns: raw.codec_delay_ns,
                sample_discard_padding_ns: raw.sample_discard_padding_ns,
                samples: raw.samples,
            })
        }
        _ => Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    }
}

/// Parses a Matroska (`.mkv`) or WebM (`.webm`) EBML container from `bytes`.
pub fn parse_ebml(bytes: &[u8]) -> Result<ParsedEbml, i32> {
    if bytes.len() > MF_MAX_BUFFER_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    if !is_ebml_bytes(bytes) {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let (ebml_id, hdr_start, hdr_end) = next_known_element(bytes, 0, bytes.len())?;
    if ebml_id != ID_EBML {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let doc_type = parse_ebml_header(bytes, hdr_start, hdr_end)?;

    // Locate the first Segment element (skipping optional Void/CRC-32 between EBML and Segment).
    let mut pos = hdr_end;
    let (seg_start, seg_end) = loop {
        if pos >= bytes.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let (id, id_len) = read_ebml_id(bytes, pos)?;
        let size_pos = pos
            .checked_add(id_len)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let (size_opt, size_len) = read_ebml_size(bytes, size_pos)?;
        let p_start = size_pos
            .checked_add(size_len)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let p_end = match size_opt {
            Some(sz) => {
                let sz_usize = usize::try_from(sz).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let end = p_start
                    .checked_add(sz_usize)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                if end > bytes.len() {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                end
            }
            None => bytes.len(),
        };
        if id == ID_SEGMENT {
            break (p_start, p_end);
        }
        if (id == ID_VOID || id == ID_CRC32) && size_opt.is_some() {
            pos = p_end;
            continue;
        }
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    };

    let mut timestamp_scale_ns = DEFAULT_TIMESTAMP_SCALE_NS;
    let mut info_duration_100ns = 0u64;
    let mut raw_tracks = Vec::new();
    let mut total_samples = 0usize;
    let mut depth_steps = 0usize;

    pos = seg_start;
    let seg_window = bytes
        .get(..seg_end)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    while pos < seg_end {
        depth_steps += 1;
        if depth_steps > MAX_EBML_DEPTH * 65_536 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let (id, id_len) = read_ebml_id(seg_window, pos)?;
        let size_pos = pos
            .checked_add(id_len)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let (size_opt, size_len) = read_ebml_size(seg_window, size_pos)?;
        let p_start = size_pos
            .checked_add(size_len)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;

        if id == ID_CLUSTER {
            let known_end = match size_opt {
                Some(sz) => {
                    let sz_usize =
                        usize::try_from(sz).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                    let end = p_start
                        .checked_add(sz_usize)
                        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                    if end > seg_end {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    Some(end)
                }
                None => None,
            };
            pos = parse_cluster(
                bytes,
                p_start,
                known_end,
                seg_end,
                timestamp_scale_ns,
                &mut raw_tracks,
                &mut total_samples,
            )?;
            continue;
        }

        let size = size_opt.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let sz_usize = usize::try_from(size).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let p_end = p_start
            .checked_add(sz_usize)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if p_end > seg_end {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        match id {
            ID_INFO => {
                (timestamp_scale_ns, info_duration_100ns) =
                    parse_segment_info(bytes, p_start, p_end)?;
            }
            ID_TRACKS => {
                parse_tracks(bytes, p_start, p_end, &mut raw_tracks)?;
            }
            ID_SEEK_HEAD | ID_CUES | ID_CHAPTERS | ID_TAGS | ID_ATTACHMENTS | ID_VOID
            | ID_CRC32 => {}
            _ => {}
        }
        pos = p_end;
    }

    if raw_tracks.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut streams = Vec::with_capacity(raw_tracks.len());
    for raw in raw_tracks {
        streams.push(finalize_track(raw, info_duration_100ns)?);
    }

    let duration_100ns = if info_duration_100ns > 0 {
        info_duration_100ns
    } else {
        streams
            .iter()
            .map(EbmlStreamInfo::duration_100ns)
            .max()
            .unwrap_or(0)
    };

    Ok(ParsedEbml {
        doc_type,
        data: Arc::new(bytes.to_vec()),
        timestamp_scale_ns,
        duration_100ns,
        streams,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3d12_com::S_OK;
    use crate::mfplat_com::{
        create_source_reader_from_url_with_platform, MfComObject, MfPlatformState, MfPropVariant,
        MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND,
        MF_MT_COMPRESSED, MF_MT_FRAME_SIZE, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_MT_USER_DATA,
        MF_PD_DURATION, MF_SAMPLE_EXTENSION_CLEAN_POINT, MF_SOURCE_READERF_ENDOFSTREAM,
        MF_SOURCE_READER_ALL_STREAMS, MF_SOURCE_READER_ANY_STREAM,
        MF_SOURCE_READER_FIRST_AUDIO_STREAM, MF_SOURCE_READER_FIRST_VIDEO_STREAM,
        MF_VIDEO_FORMAT_NV12, VT_UI8,
    };
    use crate::vfs::VfsRouter;
    use std::ffi::c_void;
    use std::ptr;

    type FnRelease = unsafe extern "win64" fn(*mut MfComObject) -> u32;
    type FnGetGuid = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut Guid) -> i32;
    type FnGetU32 = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut u32) -> i32;
    type FnGetU64 = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut u64) -> i32;
    type FnGetBlobSize = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut u32) -> i32;
    type FnSetGuid = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *const Guid) -> i32;
    type FnSrGetNatMt =
        unsafe extern "win64" fn(*mut MfComObject, u32, u32, *mut *mut MfComObject) -> i32;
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
    type FnSrGetPresAttr =
        unsafe extern "win64" fn(*mut MfComObject, u32, *const Guid, *mut MfPropVariant) -> i32;
    type FnSmpToContig = unsafe extern "win64" fn(*mut MfComObject, *mut *mut MfComObject) -> i32;

    unsafe fn vslot<T: Copy>(obj: *mut MfComObject, idx: usize) -> T {
        let vtbl = unsafe { (*obj).lp_vtbl };
        let ptr_slot = unsafe { *vtbl.add(idx) };
        unsafe { std::mem::transmute_copy(&ptr_slot) }
    }

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn ebml_id_bytes(id: u32) -> Vec<u8> {
        if id <= 0xFF {
            vec![id as u8]
        } else if id <= 0xFFFF {
            (id as u16).to_be_bytes().to_vec()
        } else if id <= 0xFF_FFFF {
            let b = id.to_be_bytes();
            vec![b[1], b[2], b[3]]
        } else {
            id.to_be_bytes().to_vec()
        }
    }

    fn ebml_vint_size(size: u64) -> Vec<u8> {
        if size < 0x7F {
            vec![(size as u8) | 0x80]
        } else if size < 0x3FFF {
            let v = (size as u16) | 0x4000;
            v.to_be_bytes().to_vec()
        } else {
            let v = size | 0x1000_0000;
            (v as u32).to_be_bytes().to_vec()
        }
    }

    fn ebml_elem(id: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = ebml_id_bytes(id);
        out.extend_from_slice(&ebml_vint_size(payload.len() as u64));
        out.extend_from_slice(payload);
        out
    }

    fn ebml_uint(id: u32, val: u64) -> Vec<u8> {
        let bytes = if val <= 0xFF {
            vec![val as u8]
        } else if val <= 0xFFFF {
            (val as u16).to_be_bytes().to_vec()
        } else if val <= 0xFFFF_FFFF {
            (val as u32).to_be_bytes().to_vec()
        } else {
            val.to_be_bytes().to_vec()
        };
        ebml_elem(id, &bytes)
    }

    fn ebml_f64(id: u32, val: f64) -> Vec<u8> {
        ebml_elem(id, &val.to_be_bytes())
    }

    fn simple_block(track_num: u64, rel_ts: i16, keyframe: bool, data: &[u8]) -> Vec<u8> {
        let mut payload = ebml_vint_size(track_num);
        payload.extend_from_slice(&rel_ts.to_be_bytes());
        payload.push(if keyframe { 0x80 } else { 0x00 });
        payload.extend_from_slice(data);
        ebml_elem(ID_SIMPLE_BLOCK, &payload)
    }

    fn build_ebml_header(doc_type: &str) -> Vec<u8> {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&ebml_uint(0x4286, 1));
        hdr.extend_from_slice(&ebml_uint(0x42F7, 1));
        hdr.extend_from_slice(&ebml_uint(0x42F2, 4));
        hdr.extend_from_slice(&ebml_uint(0x42F3, 8));
        hdr.extend_from_slice(&ebml_elem(ID_EBML_DOC_TYPE, doc_type.as_bytes()));
        hdr.extend_from_slice(&ebml_uint(0x4287, 4));
        hdr.extend_from_slice(&ebml_uint(0x4285, 2));
        ebml_elem(ID_EBML, &hdr)
    }

    fn build_pcm_mkv(
        doc_type: &str,
        codec_id: &str,
        sample_rate: f64,
        channels: u64,
        bit_depth: u64,
        unknown_sizes: bool,
    ) -> Vec<u8> {
        let mut out = build_ebml_header(doc_type);

        let mut info = Vec::new();
        info.extend_from_slice(&ebml_uint(ID_TIMESTAMP_SCALE, 1_000_000));
        info.extend_from_slice(&ebml_f64(ID_DURATION, 40.0));
        let info_elem = ebml_elem(ID_INFO, &info);

        let mut audio = Vec::new();
        audio.extend_from_slice(&ebml_f64(ID_SAMPLING_FREQUENCY, sample_rate));
        audio.extend_from_slice(&ebml_uint(ID_CHANNELS, channels));
        audio.extend_from_slice(&ebml_uint(ID_BIT_DEPTH, bit_depth));
        let mut track = Vec::new();
        track.extend_from_slice(&ebml_uint(ID_TRACK_NUMBER, 1));
        track.extend_from_slice(&ebml_uint(ID_TRACK_TYPE, TRACK_TYPE_AUDIO));
        track.extend_from_slice(&ebml_elem(ID_CODEC_ID, codec_id.as_bytes()));
        track.extend_from_slice(&ebml_elem(ID_AUDIO, &audio));
        let tracks_elem = ebml_elem(ID_TRACKS, &ebml_elem(ID_TRACK_ENTRY, &track));

        // 2 clusters, 20 ms apart: 8 bytes per block (2 stereo 16-bit frames or 1 stereo 32-bit float frame).
        let mut c1 = Vec::new();
        c1.extend_from_slice(&ebml_uint(ID_CLUSTER_TIMESTAMP, 0));
        c1.extend_from_slice(&simple_block(
            1,
            0,
            true,
            &[0x11, 0x22, 0x33, 0x44, 0x12, 0x23, 0x34, 0x45],
        ));

        let mut c2 = Vec::new();
        c2.extend_from_slice(&ebml_uint(ID_CLUSTER_TIMESTAMP, 20));
        c2.extend_from_slice(&simple_block(
            1,
            0,
            true,
            &[0x55, 0x66, 0x77, 0x88, 0x56, 0x67, 0x78, 0x89],
        ));

        let mut seg_body = Vec::new();
        seg_body.extend_from_slice(&info_elem);
        seg_body.extend_from_slice(&tracks_elem);
        if unknown_sizes {
            seg_body.extend_from_slice(&ebml_id_bytes(ID_CLUSTER));
            seg_body.push(0xFF);
            seg_body.extend_from_slice(&c1);
            seg_body.extend_from_slice(&ebml_id_bytes(ID_CLUSTER));
            seg_body.push(0xFF);
            seg_body.extend_from_slice(&c2);
            out.extend_from_slice(&ebml_id_bytes(ID_SEGMENT));
            out.extend_from_slice(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
            out.extend_from_slice(&seg_body);
        } else {
            seg_body.extend_from_slice(&ebml_elem(ID_CLUSTER, &c1));
            seg_body.extend_from_slice(&ebml_elem(ID_CLUSTER, &c2));
            out.extend_from_slice(&ebml_elem(ID_SEGMENT, &seg_body));
        }
        out
    }

    #[test]
    fn ebml_vint_and_malformed_bounds_safety() {
        assert_eq!(
            read_ebml_id(&[0x1A, 0x45, 0xDF, 0xA3], 0),
            Ok((0x1A45_DFA3, 4))
        );
        assert_eq!(read_ebml_id(&[0xA3], 0), Ok((0xA3, 1)));
        assert_eq!(read_ebml_size(&[0x85], 0), Ok((Some(5), 1)));
        assert_eq!(read_ebml_size(&[0x40, 0x80], 0), Ok((Some(128), 2)));
        assert_eq!(read_ebml_size(&[0xFF], 0), Ok((None, 1)));
        assert_eq!(
            read_ebml_size(&[0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF], 0),
            Ok((None, 8))
        );

        // Zero byte, truncated VINT, non-EBML header, and truncated payload must fail cleanly.
        assert_eq!(
            read_ebml_id(&[0x00], 0),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        assert_eq!(
            read_ebml_id(&[0x40], 0),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        assert_eq!(
            read_ebml_size(&[0x00], 0),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        assert_eq!(
            read_ebml_size(&[0x20, 0x01], 0),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        assert_eq!(
            parse_ebml(b"\x1A\x45\xDF\xA3\x9F\x42\x82"),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        // Unknown docType rejected cleanly.
        let bad_doc = build_ebml_header("invalid_doctype");
        assert_eq!(parse_ebml(&bad_doc), Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE));
    }

    #[test]
    fn ebml_pcm_int_and_float_extraction_and_unknown_size_clusters() {
        let platform = MfPlatformState::new();
        for &(codec_id, bits, expected_subtype, unknown_sizes) in &[
            ("A_PCM/INT/LIT", 16u64, MF_AUDIO_FORMAT_PCM, false),
            ("A_PCM/INT/LIT", 16u64, MF_AUDIO_FORMAT_PCM, true),
            ("A_PCM/FLOAT/IEEE", 32u64, MF_AUDIO_FORMAT_FLOAT, false),
        ] {
            let mkv = build_pcm_mkv("matroska", codec_id, 48_000.0, 2, bits, unknown_sizes);
            unsafe {
                let mut sr: *mut MfComObject = ptr::null_mut();
                assert_eq!(platform.create_source_reader_from_bytes(mkv, &mut sr), S_OK);
                let get_nat: FnSrGetNatMt = vslot(sr, 5);
                let set_cur: FnSrSetCurMt = vslot(sr, 7);
                let set_pos: FnSrSetPos = vslot(sr, 8);
                let read_smp: FnSrReadSample = vslot(sr, 9);
                let rel: FnRelease = vslot(sr, 2);

                let mut mt: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    get_nat(sr, MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, &mut mt),
                    S_OK
                );
                let get_g: FnGetGuid = vslot(mt, 10);
                let get_u32: FnGetU32 = vslot(mt, 7);
                let mut sub = Guid::new(0, 0, 0, [0; 8]);
                assert_eq!(get_g(mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
                assert_eq!(sub, expected_subtype);
                let mut ch = 0u32;
                let mut rate = 0u32;
                let mut b = 0u32;
                let mut comp = 1u32;
                assert_eq!(get_u32(mt, &MF_MT_AUDIO_NUM_CHANNELS, &mut ch), S_OK);
                assert_eq!(
                    get_u32(mt, &MF_MT_AUDIO_SAMPLES_PER_SECOND, &mut rate),
                    S_OK
                );
                assert_eq!(get_u32(mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, &mut b), S_OK);
                assert_eq!(get_u32(mt, &MF_MT_COMPRESSED, &mut comp), S_OK);
                assert_eq!((ch, rate, b, comp), (2, 48_000, bits as u32, 0));

                assert_eq!(set_cur(sr, 0, ptr::null_mut(), mt), S_OK);
                let rel_mt: FnRelease = vslot(mt, 2);
                assert_eq!(rel_mt(mt), 0);

                // Read first cluster PCM sample (t = 0)
                let mut flags = 0u32;
                let mut ts = -1i64;
                let mut smp1: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp1),
                    S_OK
                );
                assert_eq!((flags, ts), (0, 0));
                let to_contig: FnSmpToContig = vslot(smp1, 41);
                let mut buf1: *mut MfComObject = ptr::null_mut();
                assert_eq!(to_contig(smp1, &mut buf1), S_OK);
                assert_eq!(
                    (*buf1).as_media_buffer().unwrap().read_bytes(),
                    &[0x11, 0x22, 0x33, 0x44, 0x12, 0x23, 0x34, 0x45]
                );
                let rel_buf: FnRelease = vslot(buf1, 2);
                let rel_smp: FnRelease = vslot(smp1, 2);
                assert_eq!(rel_buf(buf1), 1);
                assert_eq!(rel_smp(smp1), 0);

                // Read second cluster PCM sample (t = 20 ms = 200_000 100ns)
                let mut smp2: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp2),
                    S_OK
                );
                assert_eq!((flags, ts), (0, 200_000));
                assert_eq!(rel_smp(smp2), 0);

                // EOS
                let mut smp_eos: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp_eos),
                    S_OK
                );
                assert_eq!(flags, MF_SOURCE_READERF_ENDOFSTREAM);
                assert!(smp_eos.is_null());

                // Seek back to 200_000 100ns (20 ms) -> lands on cluster 2 sample
                let mut pv = MfPropVariant::empty();
                pv.vt = crate::mfplat_com::VT_I8;
                pv.payload[0] = 200_000u64;
                assert_eq!(set_pos(sr, ptr::null(), &pv), S_OK);
                let mut smp_seek: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_smp(
                        sr,
                        0,
                        0,
                        ptr::null_mut(),
                        &mut flags,
                        &mut ts,
                        &mut smp_seek
                    ),
                    S_OK
                );
                assert_eq!((flags, ts), (0, 200_000));
                let mut buf_seek: *mut MfComObject = ptr::null_mut();
                assert_eq!(to_contig(smp_seek, &mut buf_seek), S_OK);
                assert_eq!(
                    (*buf_seek).as_media_buffer().unwrap().read_bytes(),
                    &[0x55, 0x66, 0x77, 0x88, 0x56, 0x67, 0x78, 0x89]
                );
                assert_eq!(rel_buf(buf_seek), 1);
                assert_eq!(rel_smp(smp_seek), 0);

                assert_eq!(rel(sr), 0);
            }
        }
        assert_eq!(platform.active_object_count(), 0);
    }

    #[test]
    fn ebml_webm_multitrack_vp9_opus_blockgroup_seek_and_codec_not_found() {
        let platform = MfPlatformState::new();
        let mut out = build_ebml_header("webm");

        let mut info = Vec::new();
        info.extend_from_slice(&ebml_uint(ID_TIMESTAMP_SCALE, 1_000_000));
        info.extend_from_slice(&ebml_f64(ID_DURATION, 100.0));

        // Track 1: V_VP9 640x360, DefaultDuration = 33_333_333 ns
        let mut v_settings = Vec::new();
        v_settings.extend_from_slice(&ebml_uint(ID_PIXEL_WIDTH, 640));
        v_settings.extend_from_slice(&ebml_uint(ID_PIXEL_HEIGHT, 360));
        let mut t1 = Vec::new();
        t1.extend_from_slice(&ebml_uint(ID_TRACK_NUMBER, 1));
        t1.extend_from_slice(&ebml_uint(ID_TRACK_TYPE, TRACK_TYPE_VIDEO));
        t1.extend_from_slice(&ebml_uint(ID_DEFAULT_DURATION, 33_333_333));
        t1.extend_from_slice(&ebml_elem(ID_CODEC_ID, b"V_VP9"));
        t1.extend_from_slice(&ebml_elem(ID_VIDEO, &v_settings));

        // Track 2: A_OPUS 48kHz stereo with CodecPrivate OpusHead
        let opus_head = b"OpusHead\x01\x02\x38\x01\x80\xBB\x00\x00\x00\x00\x00";
        let mut a_settings = Vec::new();
        a_settings.extend_from_slice(&ebml_f64(ID_SAMPLING_FREQUENCY, 48_000.0));
        a_settings.extend_from_slice(&ebml_uint(ID_CHANNELS, 2));
        let mut t2 = Vec::new();
        t2.extend_from_slice(&ebml_uint(ID_TRACK_NUMBER, 2));
        t2.extend_from_slice(&ebml_uint(ID_TRACK_TYPE, TRACK_TYPE_AUDIO));
        t2.extend_from_slice(&ebml_elem(ID_CODEC_ID, b"A_OPUS"));
        t2.extend_from_slice(&ebml_elem(ID_CODEC_PRIVATE, opus_head));
        t2.extend_from_slice(&ebml_elem(ID_AUDIO, &a_settings));

        let mut tracks_body = ebml_elem(ID_TRACK_ENTRY, &t1);
        tracks_body.extend_from_slice(&ebml_elem(ID_TRACK_ENTRY, &t2));

        // Cluster 0: VP9 keyframe at 0ms + BlockGroup non-keyframe (ReferenceBlock) at 33ms + Opus fixed-lace 2 frames at 10ms.
        let mut c1 = Vec::new();
        c1.extend_from_slice(&ebml_uint(ID_CLUSTER_TIMESTAMP, 0));
        c1.extend_from_slice(&simple_block(1, 0, true, b"VP9_KF0"));
        // Opus fixed-lacing (flags = 0x84 = keyframe | fixed-size lacing), 2 frames of 3 bytes each.
        let mut opus_laced = ebml_vint_size(2);
        opus_laced.extend_from_slice(&10i16.to_be_bytes());
        opus_laced.push(0x84);
        opus_laced.push(1); // 2 frames
        opus_laced.extend_from_slice(b"OP1OP2");
        c1.extend_from_slice(&ebml_elem(ID_SIMPLE_BLOCK, &opus_laced));

        let mut bg_block = ebml_vint_size(1);
        bg_block.extend_from_slice(&33i16.to_be_bytes());
        bg_block.push(0x00);
        bg_block.extend_from_slice(b"VP9_P1");
        let mut bg = ebml_elem(ID_BLOCK, &bg_block);
        bg.extend_from_slice(&ebml_elem(ID_BLOCK_DURATION, &[33]));
        bg.extend_from_slice(&ebml_elem(ID_REFERENCE_BLOCK, &[0xDF]));
        c1.extend_from_slice(&ebml_elem(ID_BLOCK_GROUP, &bg));

        // Cluster 2 at 66ms: VP9 keyframe at 66ms
        let mut c2 = Vec::new();
        c2.extend_from_slice(&ebml_uint(ID_CLUSTER_TIMESTAMP, 66));
        c2.extend_from_slice(&simple_block(1, 0, true, b"VP9_KF2"));

        let mut seg = ebml_elem(ID_INFO, &info);
        seg.extend_from_slice(&ebml_elem(ID_TRACKS, &tracks_body));
        seg.extend_from_slice(&ebml_elem(ID_CLUSTER, &c1));
        seg.extend_from_slice(&ebml_elem(ID_CLUSTER, &c2));
        out.extend_from_slice(&ebml_elem(ID_SEGMENT, &seg));

        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_source_reader_from_bytes(out, &mut sr), S_OK);
            let get_nat: FnSrGetNatMt = vslot(sr, 5);
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let set_pos: FnSrSetPos = vslot(sr, 8);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let get_pres: FnSrGetPresAttr = vslot(sr, 12);
            let rel: FnRelease = vslot(sr, 2);

            // Check duration = 100 ms = 1_000_000 100ns
            let mut pv_dur = MfPropVariant::empty();
            assert_eq!(
                get_pres(
                    sr,
                    MF_SOURCE_READER_ALL_STREAMS,
                    &MF_PD_DURATION,
                    &mut pv_dur
                ),
                S_OK
            );
            assert_eq!((pv_dur.vt, pv_dur.payload[0]), (VT_UI8, 1_000_000));

            // Video native type is VP90, compressed=1, 640x360.
            let mut v_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                get_nat(sr, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, &mut v_mt),
                S_OK
            );
            let get_g: FnGetGuid = vslot(v_mt, 10);
            let get_u64: FnGetU64 = vslot(v_mt, 8);
            let mut v_sub = Guid::new(0, 0, 0, [0; 8]);
            let mut frame_sz = 0u64;
            assert_eq!(get_g(v_mt, &MF_MT_SUBTYPE, &mut v_sub), S_OK);
            assert_eq!(v_sub, MF_VIDEO_FORMAT_VP90);
            assert_eq!(get_u64(v_mt, &MF_MT_FRAME_SIZE, &mut frame_sz), S_OK);
            assert_eq!(frame_sz, (640u64 << 32) | 360u64);
            let rel_mt: FnRelease = vslot(v_mt, 2);
            assert_eq!(rel_mt(v_mt), 0);

            // Audio native type is Opus with CodecPrivate in MF_MT_USER_DATA.
            let mut a_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                get_nat(sr, MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, &mut a_mt),
                S_OK
            );
            let mut a_sub = Guid::new(0, 0, 0, [0; 8]);
            let get_blob_sz: FnGetBlobSize = vslot(a_mt, 14);
            let mut ud_len = 0u32;
            assert_eq!(get_g(a_mt, &MF_MT_SUBTYPE, &mut a_sub), S_OK);
            assert_eq!(a_sub, MF_AUDIO_FORMAT_OPUS);
            assert_eq!(get_blob_sz(a_mt, &MF_MT_USER_DATA, &mut ud_len), S_OK);
            assert_eq!(ud_len as usize, opus_head.len());
            assert_eq!(rel_mt(a_mt), 0);

            // Requesting decoded NV12 or decoded PCM on compressed WebM tracks returns MF_E_TOPO_CODEC_NOT_FOUND.
            let mut dec_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_media_type(&mut dec_mt), S_OK);
            let set_g: FnSetGuid = vslot(dec_mt, 24);
            assert_eq!(set_g(dec_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO), S_OK);
            assert_eq!(set_g(dec_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_NV12), S_OK);
            // WebM V_VP9 now has a built-in pure-Rust VP9 decoder, so NV12 decode succeeds.
            assert_eq!(
                set_cur(
                    sr,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    ptr::null_mut(),
                    dec_mt
                ),
                S_OK
            );
            // Reset back to native VP9 passthrough so the interleaved read check below receives raw packets.
            assert_eq!(set_g(dec_mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_VP90), S_OK);
            assert_eq!(
                set_cur(
                    sr,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    ptr::null_mut(),
                    dec_mt
                ),
                S_OK
            );
            assert_eq!(set_g(dec_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO), S_OK);
            assert_eq!(set_g(dec_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_PCM), S_OK);
            // WebM A_OPUS now has a built-in pure-Rust Opus decoder, so PCM decode succeeds.
            assert_eq!(
                set_cur(
                    sr,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    ptr::null_mut(),
                    dec_mt
                ),
                S_OK
            );
            // Reset back to native Opus passthrough so the interleaved read check below receives raw packets.
            assert_eq!(set_g(dec_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_OPUS), S_OK);
            assert_eq!(
                set_cur(
                    sr,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    ptr::null_mut(),
                    dec_mt
                ),
                S_OK
            );
            assert_eq!(rel_mt(dec_mt), 0);

            // Read first 4 interleaved samples via ANY_STREAM: VP9 KF0 (0), Opus OP1 (10ms), Opus OP2 (10ms), VP9 P1 (33ms).
            let mut seen = Vec::new();
            let rel_smp: FnRelease = vslot(sr, 2);
            let _ = rel_smp;
            for _ in 0..4 {
                let mut act = 0u32;
                let mut flags = 0u32;
                let mut ts = 0i64;
                let mut smp: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_smp(
                        sr,
                        MF_SOURCE_READER_ANY_STREAM,
                        0,
                        &mut act,
                        &mut flags,
                        &mut ts,
                        &mut smp
                    ),
                    S_OK
                );
                let get_u32: FnGetU32 = vslot(smp, 7);
                let mut clean = 0u32;
                assert_eq!(
                    get_u32(smp, &MF_SAMPLE_EXTENSION_CLEAN_POINT, &mut clean),
                    S_OK
                );
                let to_contig: FnSmpToContig = vslot(smp, 41);
                let mut buf: *mut MfComObject = ptr::null_mut();
                assert_eq!(to_contig(smp, &mut buf), S_OK);
                let bytes = (*buf).as_media_buffer().unwrap().read_bytes();
                seen.push((act, ts, clean, bytes));
                let r_buf: FnRelease = vslot(buf, 2);
                let r_smp: FnRelease = vslot(smp, 2);
                assert_eq!(r_buf(buf), 1);
                assert_eq!(r_smp(smp), 0);
            }
            assert_eq!(
                seen,
                vec![
                    (0, 0, 1, b"VP9_KF0".to_vec()),
                    (1, 100_000, 1, b"OP1".to_vec()),
                    (1, 100_000, 0, b"OP2".to_vec()),
                    (0, 330_000, 0, b"VP9_P1".to_vec()),
                ]
            );

            // Seek to 70 ms (700_000 100ns) -> video snaps back to keyframe at 66 ms (660_000).
            let mut pv = MfPropVariant::empty();
            pv.vt = crate::mfplat_com::VT_I8;
            pv.payload[0] = 700_000u64;
            assert_eq!(set_pos(sr, ptr::null(), &pv), S_OK);
            let mut act = 0u32;
            let mut flags = 0u32;
            let mut ts = 0i64;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(
                    sr,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    0,
                    &mut act,
                    &mut flags,
                    &mut ts,
                    &mut smp
                ),
                S_OK
            );
            assert_eq!((act, ts), (0, 660_000));
            let r_smp: FnRelease = vslot(smp, 2);
            assert_eq!(r_smp(smp), 0);
            assert_eq!(rel(sr), 0);
        }
        assert_eq!(platform.active_object_count(), 0);
    }

    #[test]
    fn ebml_vfs_sandbox_path_check() {
        let platform = MfPlatformState::new();
        let tmp_dir = std::env::temp_dir().join(format!(
            "al_ebml_vfs_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let mkv_path = tmp_dir.join("tone.mkv");
        let mkv_bytes = build_pcm_mkv("matroska", "A_PCM/INT/LIT", 48_000.0, 2, 16, false);
        std::fs::write(&mkv_path, mkv_bytes).expect("write mkv");

        let vfs = VfsRouter::default();
        vfs.mount_root("T:\\", &tmp_dir).expect("mount T:\\");

        unsafe {
            let good_url = wide_z("file:///T:/tone.mkv");
            let mut sr_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_source_reader_from_url_with_platform(
                    &platform,
                    Some(&vfs),
                    good_url.as_ptr(),
                    ptr::null_mut(),
                    &mut sr_raw,
                ),
                S_OK
            );
            let sr = sr_raw.cast::<MfComObject>();
            let rel: FnRelease = vslot(sr, 2);
            assert_eq!(rel(sr), 0);

            // Unmounted drive / traversal attempt must be rejected by VfsRouter.
            let bad_url = wide_z("Z:\\..\\etc\\passwd");
            let mut bad_sr: *mut c_void = 1usize as *mut c_void;
            assert_eq!(
                create_source_reader_from_url_with_platform(
                    &platform,
                    Some(&vfs),
                    bad_url.as_ptr(),
                    ptr::null_mut(),
                    &mut bad_sr,
                ),
                MF_E_UNSUPPORTED_BYTESTREAM_TYPE
            );
            assert!(bad_sr.is_null());
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
        assert_eq!(platform.active_object_count(), 0);
    }

    #[test]
    fn ebml_xiph_and_ebml_lacing_plus_av1_and_global_url_lock() {
        // Test Xiph lacing (3 frames) and EBML lacing (3 frames) + V_AV1 subtype.
        let mut out = build_ebml_header("webm");
        let mut info = Vec::new();
        info.extend_from_slice(&ebml_uint(ID_TIMESTAMP_SCALE, 1_000_000));
        let mut v_set = Vec::new();
        v_set.extend_from_slice(&ebml_uint(ID_PIXEL_WIDTH, 1280));
        v_set.extend_from_slice(&ebml_uint(ID_PIXEL_HEIGHT, 720));
        let mut t1 = Vec::new();
        t1.extend_from_slice(&ebml_uint(ID_TRACK_NUMBER, 1));
        t1.extend_from_slice(&ebml_uint(ID_TRACK_TYPE, TRACK_TYPE_VIDEO));
        t1.extend_from_slice(&ebml_elem(ID_CODEC_ID, b"V_AV1"));
        t1.extend_from_slice(&ebml_elem(ID_VIDEO, &v_set));

        let mut c1 = Vec::new();
        c1.extend_from_slice(&ebml_uint(ID_CLUSTER_TIMESTAMP, 0));
        // Xiph lace (flags = 0x82 = keyframe | Xiph lacing), 3 frames: len 2, 3, remaining 4.
        let mut xiph = ebml_vint_size(1);
        xiph.extend_from_slice(&0i16.to_be_bytes());
        xiph.push(0x82);
        xiph.push(2); // 3 frames
        xiph.push(2);
        xiph.push(3);
        xiph.extend_from_slice(b"AABBBCCCC");
        c1.extend_from_slice(&ebml_elem(ID_SIMPLE_BLOCK, &xiph));

        // EBML lace (flags = 0x06 = EBML lacing), 3 frames: 3, 2 (delta -1 -> 0xBF^0x80? 1-byte signed bias 63 -> 62 = 0xBE), 4.
        let mut ebml_l = ebml_vint_size(1);
        ebml_l.extend_from_slice(&40i16.to_be_bytes());
        ebml_l.push(0x06);
        ebml_l.push(2); // 3 frames
        ebml_l.push(0x83); // first frame = 3
        ebml_l.push(0xBE); // delta = 62 - 63 = -1 -> second frame = 2
        ebml_l.extend_from_slice(b"DDDEEEEEE"); // 3 + 2 + 4 = 9 bytes
        c1.extend_from_slice(&ebml_elem(ID_SIMPLE_BLOCK, &ebml_l));

        let mut seg = ebml_elem(ID_INFO, &info);
        seg.extend_from_slice(&ebml_elem(ID_TRACKS, &ebml_elem(ID_TRACK_ENTRY, &t1)));
        seg.extend_from_slice(&ebml_elem(ID_CLUSTER, &c1));
        out.extend_from_slice(&ebml_elem(ID_SEGMENT, &seg));

        let parsed = parse_ebml(&out).expect("parse laced av1 webm");
        assert_eq!(parsed.streams.len(), 1);
        assert_eq!(parsed.streams[0].subtype(), MF_VIDEO_FORMAT_AV01);
        let samples = parsed.streams[0].samples();
        assert_eq!(samples.len(), 6);
        assert_eq!(
            &parsed.data[samples[0].offset..samples[0].offset + samples[0].size],
            b"AA"
        );
        assert_eq!(
            &parsed.data[samples[1].offset..samples[1].offset + samples[1].size],
            b"BBB"
        );
        assert_eq!(
            &parsed.data[samples[2].offset..samples[2].offset + samples[2].size],
            b"CCCC"
        );
        assert_eq!(
            &parsed.data[samples[3].offset..samples[3].offset + samples[3].size],
            b"DDD"
        );
        assert_eq!(
            &parsed.data[samples[4].offset..samples[4].offset + samples[4].size],
            b"EE"
        );
        assert_eq!(
            &parsed.data[samples[5].offset..samples[5].offset + samples[5].size],
            b"EEEE"
        );

        // Also verify global MFCreateSourceReaderFromURL path under GLOBAL_OS_EXT_TEST_LOCK.
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let tmp_dir = std::env::temp_dir().join("al_ebml_global_url_test");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
        std::fs::write(tmp_dir.join("clip.webm"), &out).expect("write webm");

        let vfs = std::sync::Arc::new(VfsRouter::default());
        vfs.mount_root("T:\\", &tmp_dir).expect("mount T:\\");
        let os_ext = crate::win64_os_ext::default_os_ext();
        os_ext.mfplat.attach_vfs(vfs);
        unsafe {
            let url = wide_z("T:\\clip.webm");
            let mut sr_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                crate::mfplat_com::MFCreateSourceReaderFromURL(
                    url.as_ptr(),
                    ptr::null_mut(),
                    &mut sr_raw,
                ),
                S_OK
            );
            let sr = sr_raw.cast::<MfComObject>();
            let rel: FnRelease = vslot(sr, 2);
            assert_eq!(rel(sr), 0);
        }
        os_ext.mfplat.detach_runtime_hooks();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn ebml_codec_delay_and_discard_padding_parsing() {
        let mut ebml_hdr = ebml_elem(0x4286, &[1]);
        ebml_hdr.extend_from_slice(&ebml_elem(0x4282, b"webm"));
        let mut out = ebml_elem(ID_EBML, &ebml_hdr);

        let info = ebml_uint(ID_TIMESTAMP_SCALE, 1_000_000);
        let opus_head = b"OpusHead\x01\x02\x00\x00\x80\xBB\x00\x00\x00\x00\x00";
        let mut a_settings = ebml_f64(ID_SAMPLING_FREQUENCY, 48_000.0);
        a_settings.extend_from_slice(&ebml_uint(ID_CHANNELS, 2));
        let mut t1 = ebml_uint(ID_TRACK_NUMBER, 1);
        t1.extend_from_slice(&ebml_uint(ID_TRACK_TYPE, TRACK_TYPE_AUDIO));
        t1.extend_from_slice(&ebml_uint(ID_DEFAULT_DURATION, 20_000_000));
        t1.extend_from_slice(&ebml_elem(ID_CODEC_ID, b"A_OPUS"));
        t1.extend_from_slice(&ebml_elem(ID_CODEC_PRIVATE, opus_head));
        t1.extend_from_slice(&ebml_uint(ID_CODEC_DELAY, 6_500_000));
        t1.extend_from_slice(&ebml_elem(ID_AUDIO, &a_settings));
        let tracks = ebml_elem(ID_TRACK_ENTRY, &t1);

        let mut c1 = ebml_uint(ID_CLUSTER_TIMESTAMP, 0);
        // BlockGroup 0: negative DiscardPadding (-2_500_000 ns) on a 2-frame fixed-lace block.
        let mut b0 = ebml_vint_size(1);
        b0.extend_from_slice(&0i16.to_be_bytes());
        b0.push(0x84);
        b0.push(1); // 2 frames
        b0.extend_from_slice(b"AABB");
        let mut bg0 = ebml_elem(ID_BLOCK, &b0);
        bg0.extend_from_slice(&ebml_elem(
            ID_DISCARD_PADDING,
            &(-2_500_000i32).to_be_bytes(),
        ));
        c1.extend_from_slice(&ebml_elem(ID_BLOCK_GROUP, &bg0));

        // BlockGroup 1: positive DiscardPadding (+13_500_000 ns) on a 2-frame fixed-lace block.
        let mut b1 = ebml_vint_size(1);
        b1.extend_from_slice(&40i16.to_be_bytes());
        b1.push(0x84);
        b1.push(1); // 2 frames
        b1.extend_from_slice(b"CCDD");
        let mut bg1 = ebml_elem(ID_BLOCK, &b1);
        bg1.extend_from_slice(&ebml_elem(ID_DISCARD_PADDING, &13_500_000i32.to_be_bytes()));
        c1.extend_from_slice(&ebml_elem(ID_BLOCK_GROUP, &bg1));

        // SimpleBlock (zero discard padding).
        c1.extend_from_slice(&simple_block(1, 80, true, b"EE"));

        let mut seg = ebml_elem(ID_INFO, &info);
        seg.extend_from_slice(&ebml_elem(ID_TRACKS, &tracks));
        seg.extend_from_slice(&ebml_elem(ID_CLUSTER, &c1));
        out.extend_from_slice(&ebml_elem(ID_SEGMENT, &seg));

        let parsed = parse_ebml(&out).expect("parse WebM with DiscardPadding");
        match &parsed.streams[0] {
            EbmlStreamInfo::Audio {
                codec_delay_ns,
                sample_discard_padding_ns,
                samples,
                ..
            } => {
                assert_eq!(*codec_delay_ns, 6_500_000);
                assert_eq!(samples.len(), 5);
                assert_eq!(
                    sample_discard_padding_ns,
                    &vec![-2_500_000, 0, 0, 13_500_000, 0]
                );
            }
            _ => panic!("expected audio stream"),
        }
    }

    #[test]
    fn ebml_video_colour_and_mastering_metadata_and_fuzz_safety() {
        let mut mastering = Vec::new();
        mastering.extend_from_slice(&ebml_elem(ID_MASTERING_PRIMARY_R_X, &0.68f32.to_be_bytes()));
        mastering.extend_from_slice(&ebml_elem(ID_MASTERING_PRIMARY_R_Y, &0.32f32.to_be_bytes()));
        mastering.extend_from_slice(&ebml_elem(
            ID_MASTERING_PRIMARY_G_X,
            &0.265f32.to_be_bytes(),
        ));
        mastering.extend_from_slice(&ebml_elem(ID_MASTERING_PRIMARY_G_Y, &0.69f32.to_be_bytes()));
        mastering.extend_from_slice(&ebml_elem(ID_MASTERING_PRIMARY_B_X, &0.15f32.to_be_bytes()));
        mastering.extend_from_slice(&ebml_elem(ID_MASTERING_PRIMARY_B_Y, &0.06f32.to_be_bytes()));
        mastering.extend_from_slice(&ebml_elem(
            ID_MASTERING_WHITE_POINT_X,
            &0.3127f32.to_be_bytes(),
        ));
        mastering.extend_from_slice(&ebml_elem(
            ID_MASTERING_WHITE_POINT_Y,
            &0.329f32.to_be_bytes(),
        ));
        mastering.extend_from_slice(&ebml_elem(
            ID_MASTERING_LUMINANCE_MAX,
            &1000.0f32.to_be_bytes(),
        ));
        mastering.extend_from_slice(&ebml_elem(
            ID_MASTERING_LUMINANCE_MIN,
            &0.005f32.to_be_bytes(),
        ));

        let mut colour = Vec::new();
        colour.extend_from_slice(&ebml_elem(ID_COLOUR_MATRIX_COEFFICIENTS, &[9]));
        colour.extend_from_slice(&ebml_elem(ID_COLOUR_RANGE, &[1])); // broadcast / limited
        colour.extend_from_slice(&ebml_elem(ID_COLOUR_TRANSFER_CHARACTERISTICS, &[16])); // PQ
        colour.extend_from_slice(&ebml_elem(ID_COLOUR_PRIMARIES, &[9])); // BT.2020
        colour.extend_from_slice(&ebml_elem(ID_COLOUR_MAX_CLL, &1000u16.to_be_bytes()));
        colour.extend_from_slice(&ebml_elem(ID_COLOUR_MAX_FALL, &400u16.to_be_bytes()));
        colour.extend_from_slice(&ebml_elem(ID_MASTERING_METADATA, &mastering));

        let mut video = ebml_elem(ID_PIXEL_WIDTH, &[64]);
        video.extend_from_slice(&ebml_elem(ID_PIXEL_HEIGHT, &[64]));
        video.extend_from_slice(&ebml_elem(ID_COLOUR, &colour));

        let mut entry = ebml_elem(ID_TRACK_NUMBER, &[1]);
        entry.extend_from_slice(&ebml_elem(ID_TRACK_TYPE, &[1]));
        entry.extend_from_slice(&ebml_elem(ID_CODEC_ID, b"V_VP9"));
        entry.extend_from_slice(&ebml_elem(ID_VIDEO, &video));

        let mut ebml_hdr = ebml_uint(0x4286, 1);
        ebml_hdr.extend_from_slice(&ebml_elem(0x4282, b"webm"));
        let mut out = ebml_elem(ID_EBML, &ebml_hdr);
        let info = ebml_elem(ID_TIMESTAMP_SCALE, &1_000_000u32.to_be_bytes());
        let tracks = ebml_elem(ID_TRACK_ENTRY, &entry);
        let mut c1 = ebml_elem(ID_CLUSTER_TIMESTAMP, &[0]);
        c1.extend_from_slice(&simple_block(1, 0, true, b"\x82\x49\x83\x42"));
        let mut seg = ebml_elem(ID_INFO, &info);
        seg.extend_from_slice(&ebml_elem(ID_TRACKS, &tracks));
        seg.extend_from_slice(&ebml_elem(ID_CLUSTER, &c1));
        out.extend_from_slice(&ebml_elem(ID_SEGMENT, &seg));

        let parsed = parse_ebml(&out).expect("parse WebM with HDR Colour + MasteringMetadata");
        let store = MfAttributesStore::new();
        assert_eq!(parsed.streams[0].populate_media_type(&store), S_OK);
        assert_eq!(
            store
                .get_u32(crate::mfplat_h264::MF_MT_VIDEO_PRIMARIES)
                .unwrap(),
            crate::mfplat_h264::MF_VIDEO_PRIMARIES_BT2020
        );
        assert_eq!(
            store
                .get_u32(crate::mfplat_h264::MF_MT_TRANSFER_FUNCTION)
                .unwrap(),
            crate::mfplat_h264::MF_VIDEO_TRANS_FUNC_2084
        );
        assert_eq!(
            store.get_u32(crate::mfplat_h264::MF_MT_YUV_MATRIX).unwrap(),
            crate::mfplat_h264::MF_VIDEO_TRANSFER_MATRIX_BT2020_10
        );
        assert_eq!(
            store
                .get_u32(crate::mfplat_h264::MF_MT_VIDEO_NOMINAL_RANGE)
                .unwrap(),
            crate::mfplat_h264::MF_NOMINAL_RANGE_WIDE
        );
        assert_eq!(
            store
                .get_u32(crate::mfplat_h264::MF_MT_MAX_LUMINANCE_LEVEL)
                .unwrap(),
            1000
        );
        assert_eq!(
            store
                .get_u32(crate::mfplat_h264::MF_MT_MAX_FRAME_AVERAGE_LUMINANCE_LEVEL)
                .unwrap(),
            400
        );
        assert_eq!(
            store
                .get_u32(crate::mfplat_h264::MF_MT_MAX_MASTERING_LUMINANCE)
                .unwrap(),
            1000
        );
        assert_eq!(
            store
                .get_u32(crate::mfplat_h264::MF_MT_MIN_MASTERING_LUMINANCE)
                .unwrap(),
            50
        );
        match &parsed.streams[0] {
            EbmlStreamInfo::Video { colorimetry, .. } => {
                let c = colorimetry.expect("colorimetry present");
                let m = c.mastering.expect("mastering present");
                assert_eq!(m.primary_r_x, 34000);
                assert_eq!(m.primary_g_x, 13250);
                assert_eq!(m.primary_b_x, 7500);
                assert_eq!(m.white_point_x, 15635);
            }
            _ => panic!("expected video stream"),
        }

        // Malformed / NaN / Inf / truncated MasteringMetadata and Colour fuzz safety.
        let mut bad_mastering = Vec::new();
        bad_mastering.extend_from_slice(&ebml_elem(
            ID_MASTERING_PRIMARY_R_X,
            &f32::NAN.to_be_bytes(),
        ));
        bad_mastering.extend_from_slice(&ebml_elem(
            ID_MASTERING_LUMINANCE_MAX,
            &f32::INFINITY.to_be_bytes(),
        ));
        bad_mastering.extend_from_slice(&ebml_elem(
            ID_MASTERING_LUMINANCE_MIN,
            &(-5.0f32).to_be_bytes(),
        ));
        bad_mastering.push(0x55);
        assert!(parse_mastering_metadata(&bad_mastering, 0, bad_mastering.len()).is_none());
        let mut bad_colour = ebml_elem(ID_COLOUR_PRIMARIES, &[9, 9, 9, 9, 9, 9, 9, 9, 9]);
        bad_colour.extend_from_slice(&ebml_elem(ID_MASTERING_METADATA, &bad_mastering));
        bad_colour.extend_from_slice(&[0x55, 0xBA, 0x84, 0x01]); // truncated uint
        let _ = parse_video_colour(&bad_colour, 0, bad_colour.len());
    }

    #[test]
    fn ebml_truncated_lacing_and_timestamp_overflow_guards() {
        // Xiph lacing that would read past payload_end must fail cleanly.
        let xiph_trunc = [
            0x01, // 2 frames
            0xFF, 0xFF, // unterminated Xiph size inside block
            0xAA, // trailing byte outside payload_end
        ];
        assert_eq!(
            parse_laced_frames(&xiph_trunc, 0, 3, 1).unwrap_err(),
            MF_E_UNSUPPORTED_BYTESTREAM_TYPE
        );

        // EBML lacing that would read past payload_end must fail cleanly.
        let ebml_trunc = [
            0x01, // 2 frames
            0x40, // 2-byte VINT truncated by payload_end
            0x01, // byte outside payload_end
        ];
        assert_eq!(
            parse_laced_frames(&ebml_trunc, 0, 2, 3).unwrap_err(),
            MF_E_UNSUPPORTED_BYTESTREAM_TYPE
        );

        // Block track number VINT truncated inside block_end must fail cleanly.
        let block_trunc = [0x40, 0x01, 0x00, 0x00, 0x80];
        let mut tracks = Vec::new();
        let mut total_samples = 0usize;
        assert_eq!(
            emit_block_samples(
                &block_trunc,
                0,
                1,
                0,
                1_000_000,
                None,
                None,
                0,
                &mut tracks,
                &mut total_samples
            )
            .unwrap_err(),
            MF_E_UNSUPPORTED_BYTESTREAM_TYPE
        );

        // Invalid VINT leading zero byte and >8-byte size sentinel rejected.
        assert_eq!(
            read_ebml_size(&[0x00, 0x01], 0).unwrap_err(),
            MF_E_UNSUPPORTED_BYTESTREAM_TYPE
        );
        assert_eq!(
            read_ebml_id(&[0x00, 0x01], 0).unwrap_err(),
            MF_E_UNSUPPORTED_BYTESTREAM_TYPE
        );
        assert_eq!(
            read_ebml_id(&[0x08, 0x01, 0x02, 0x03, 0x04], 0).unwrap_err(),
            MF_E_UNSUPPORTED_BYTESTREAM_TYPE
        );

        // Track number 0 rejected cleanly.
        let zero_tn_block = [0x80, 0x00, 0x00, 0x80, 0xAA];
        assert_eq!(
            emit_block_samples(
                &zero_tn_block,
                0,
                zero_tn_block.len(),
                0,
                1_000_000,
                None,
                None,
                0,
                &mut tracks,
                &mut total_samples
            )
            .unwrap_err(),
            MF_E_UNSUPPORTED_BYTESTREAM_TYPE
        );

        // Huge BlockDuration * TimestampScale in BlockGroup must not panic.
        let mut bg = ebml_elem(ID_BLOCK, &[0x81, 0x00, 0x00, 0x80, 0xAA]);
        bg.extend_from_slice(&ebml_uint(ID_BLOCK_DURATION, u64::MAX));
        let video_track = RawTrackBuilder {
            track_number: Some(1),
            track_type: Some(TRACK_TYPE_VIDEO),
            codec_id: Some("V_VP9".to_owned()),
            pixel_width: 16,
            pixel_height: 16,
            ..Default::default()
        };
        let _ = parse_block_group(
            &bg,
            0,
            bg.len(),
            0,
            u64::MAX,
            &mut [video_track],
            &mut total_samples,
        );
    }

    #[test]
    fn ebml_malformed_fuzz_1000_iterations_no_panic() {
        let seed = build_pcm_mkv("webm", "A_PCM/INT/LIT", 48_000.0, 2, 16, false);
        let mut state: u64 = 0x5EED_0702_EB31_0002;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for i in 0..1_000usize {
            let mut buf = if i % 2 == 0 {
                seed.clone()
            } else {
                let len = (next_u64() as usize) % 256;
                let mut v = Vec::with_capacity(len + 4);
                v.extend_from_slice(&[0x1A, 0x45, 0xDF, 0xA3]);
                for _ in 0..len {
                    v.push((next_u64() & 0xFF) as u8);
                }
                v
            };

            let mutations = 1 + ((next_u64() as usize) % 8);
            for _ in 0..mutations {
                if buf.is_empty() {
                    break;
                }
                let idx = (next_u64() as usize) % buf.len();
                match next_u64() % 4 {
                    0 => buf[idx] = (next_u64() & 0xFF) as u8,
                    1 => buf[idx] = 0xFF,
                    2 => buf[idx] = 0x00,
                    _ => buf[idx] ^= 1u8 << (next_u64() % 8),
                }
            }
            if i % 5 == 0 && buf.len() > 4 {
                let new_len = (next_u64() as usize) % buf.len();
                buf.truncate(new_len);
            }

            let _ = parse_ebml(&buf);
        }
    }
}
