//! Pure-Rust RIFF/AVI (`.avi`) container demuxer for Media Foundation `IMFSourceReader`.
//!
//! Parses `RIFF`/`AVI `, `LIST hdrl` (`avih` and `LIST strl` with `strh`/`strf`),
//! `LIST movi` (`00dc`/`00db`/`01wb` and `LIST rec `), optional `idx1` keyframe
//! index, and optional trailing `RIFF`/`AVIX` chunks using Rust `std` only.
//! Uncompressed PCM / IEEE float and G.711 / ADPCM audio streams reuse the
//! pure-Rust decoders in [`crate::mfplat_adpcm`], while native video and
//! compressed audio streams pass through with 100ns keyframe-aware seeking.

use crate::d3d12_com::{Guid, S_OK};
use crate::mfplat_adpcm::{
    CompressedWavOutputFormat, ParsedCompressedWav, MF_AUDIO_FORMAT_ALAW,
    MF_AUDIO_FORMAT_IMA_ADPCM, MF_AUDIO_FORMAT_MS_ADPCM, MF_AUDIO_FORMAT_MULAW, WAVE_FORMAT_ALAW,
    WAVE_FORMAT_IMA_ADPCM, WAVE_FORMAT_MS_ADPCM, WAVE_FORMAT_MULAW,
};
use crate::mfplat_com::{
    MfAttributesStore, MF_AUDIO_FORMAT_AAC, MF_AUDIO_FORMAT_FLOAT, MF_AUDIO_FORMAT_PCM,
    MF_E_INVALIDMEDIATYPE, MF_E_TOPO_CODEC_NOT_FOUND, MF_E_UNSUPPORTED_BYTESTREAM_TYPE,
    MF_MAX_BUFFER_BYTES, MF_MEDIA_TYPE_AUDIO, MF_MEDIA_TYPE_VIDEO, MF_MT_ALL_SAMPLES_INDEPENDENT,
    MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_BLOCK_ALIGNMENT,
    MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_COMPRESSED,
    MF_MT_DEFAULT_STRIDE, MF_MT_FIXED_SIZE_SAMPLES, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE,
    MF_MT_INTERLACE_MODE, MF_MT_MAJOR_TYPE, MF_MT_PIXEL_ASPECT_RATIO, MF_MT_SAMPLE_SIZE,
    MF_MT_SUBTYPE, MF_VIDEO_FORMAT_AV01, MF_VIDEO_FORMAT_H264, MF_VIDEO_FORMAT_HEVC,
    MF_VIDEO_FORMAT_I420, MF_VIDEO_FORMAT_NV12, MF_VIDEO_FORMAT_RGB32, MF_VIDEO_FORMAT_VP90,
};
use crate::mfplat_demux::DemuxedSample;
use crate::mfplat_ebml::MF_VIDEO_FORMAT_VP80;
use crate::mfplat_mp3::MF_AUDIO_FORMAT_MP3;
use std::collections::HashMap;
use std::sync::Arc;

const MAX_AVI_LIST_DEPTH: usize = 16;
const MAX_AVI_STREAMS: usize = 64;
const MAX_AVI_CHUNKS: usize = 1_000_000;
const MAX_AVI_MOVI_LISTS: usize = 64;
const AVIIF_KEYFRAME: u32 = 0x0000_0010;
const MF_VIDEO_INTERLACE_PROGRESSIVE: u32 = 2;

/// `MFVideoFormat_RGB24` (`e436eb7d-524f-11ce-9f53-0020af0ba770`).
pub const MF_VIDEO_FORMAT_RGB24: Guid = Guid::new(
    0xE436_EB7D,
    0x524F,
    0x11CE,
    [0x9F, 0x53, 0x00, 0x20, 0xAF, 0x0B, 0xA7, 0x70],
);

/// Standard Media Foundation FourCC subtype GUID (`XXXXXXXX-0000-0010-8000-00aa00389b71`).
#[must_use]
pub const fn mf_fourcc_guid(fourcc: [u8; 4]) -> Guid {
    Guid::new(
        u32::from_le_bytes(fourcc),
        0x0000,
        0x0010,
        [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
    )
}

/// Returns `true` when `bytes` begins with a `RIFF....AVI ` signature.
#[must_use]
pub fn is_avi_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"AVI "
}

#[derive(Debug, Clone, Copy, Default)]
struct AviMainHeader {
    microsec_per_frame: u32,
    total_frames: u32,
    streams_declared: u32,
    width: u32,
    height: u32,
}

#[derive(Debug, Clone, Copy)]
struct AviStreamHeader {
    fcc_type: [u8; 4],
    fcc_handler: [u8; 4],
    scale: u32,
    rate: u32,
    length: u32,
    sample_size: u32,
}

#[derive(Debug, Clone)]
enum ParsedStrf {
    Video {
        width: u32,
        height: u32,
        bits_per_sample: u16,
        compression: [u8; 4],
    },
    Audio {
        format_tag: u16,
        channels: u16,
        sample_rate: u32,
        avg_bytes_per_sec: u32,
        block_align: u16,
        bits_per_sample: u16,
        raw_fmt: Vec<u8>,
    },
}

#[derive(Debug, Clone)]
struct RawStreamDecl {
    header: AviStreamHeader,
    strf: ParsedStrf,
}

#[derive(Debug, Clone, Copy)]
struct MoviChunkRecord {
    chunk_header_offset: usize,
    stream_idx: usize,
    kind: [u8; 2],
    payload_offset: usize,
    payload_size: usize,
}

/// Parsed stream inside a RIFF/AVI container.
#[derive(Debug, Clone)]
pub enum AviStreamInfo {
    Video {
        codec_fourcc: [u8; 4],
        subtype: Guid,
        compressed: bool,
        width: u32,
        height: u32,
        bits_per_sample: u16,
        fps_num: u32,
        fps_den: u32,
        duration_100ns: u64,
        samples: Vec<DemuxedSample>,
    },
    PcmAudio {
        subtype: Guid,
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        block_align: u16,
        avg_bytes_per_sec: u32,
        duration_100ns: u64,
        samples: Vec<DemuxedSample>,
    },
    CompressedWavAudio {
        format_tag: u16,
        decoded: ParsedCompressedWav,
    },
    CompressedAudio {
        format_tag: u16,
        subtype: Guid,
        channels: u16,
        sample_rate: u32,
        bits_per_sample: u16,
        block_align: u16,
        avg_bytes_per_sec: u32,
        duration_100ns: u64,
        samples: Vec<DemuxedSample>,
    },
}

impl AviStreamInfo {
    /// Returns `true` if this stream carries video samples.
    #[must_use]
    pub const fn is_video(&self) -> bool {
        matches!(self, Self::Video { .. })
    }

    /// Returns `true` if this stream carries audio samples.
    #[must_use]
    pub const fn is_audio(&self) -> bool {
        !self.is_video()
    }

    /// Major media type GUID (`MFMediaType_Video` or `MFMediaType_Audio`).
    #[must_use]
    pub const fn major_type(&self) -> Guid {
        match self {
            Self::Video { .. } => MF_MEDIA_TYPE_VIDEO,
            _ => MF_MEDIA_TYPE_AUDIO,
        }
    }

    /// Native Media Foundation subtype GUID for this stream.
    #[must_use]
    pub const fn native_subtype(&self) -> Guid {
        match *self {
            Self::Video { subtype, .. }
            | Self::PcmAudio { subtype, .. }
            | Self::CompressedAudio { subtype, .. } => subtype,
            Self::CompressedWavAudio { format_tag, .. } => match format_tag {
                WAVE_FORMAT_MS_ADPCM => MF_AUDIO_FORMAT_MS_ADPCM,
                WAVE_FORMAT_ALAW => MF_AUDIO_FORMAT_ALAW,
                WAVE_FORMAT_MULAW => MF_AUDIO_FORMAT_MULAW,
                WAVE_FORMAT_IMA_ADPCM => MF_AUDIO_FORMAT_IMA_ADPCM,
                _ => MF_AUDIO_FORMAT_PCM,
            },
        }
    }

    /// Stream duration in 100-nanosecond units.
    #[must_use]
    pub fn duration_100ns(&self) -> u64 {
        match self {
            Self::Video { duration_100ns, .. }
            | Self::PcmAudio { duration_100ns, .. }
            | Self::CompressedAudio { duration_100ns, .. } => *duration_100ns,
            Self::CompressedWavAudio { decoded, .. } => decoded.duration_100ns(),
        }
    }

    /// Default read-sample chunk size in frames for `StreamCursor`.
    #[must_use]
    pub fn default_chunk_frames(&self) -> usize {
        match self {
            Self::CompressedWavAudio { decoded, .. } => {
                ((decoded.sample_rate as usize) / 50).clamp(1, 16_384)
            }
            _ => 1,
        }
    }

    /// Returns the timestamp in 100ns of sample `cursor`, or `None` at EOS.
    #[must_use]
    pub fn sample_timestamp_100ns(&self, cursor: usize) -> Option<i64> {
        match self {
            Self::Video { samples, .. }
            | Self::PcmAudio { samples, .. }
            | Self::CompressedAudio { samples, .. } => {
                samples.get(cursor).map(|s| s.timestamp_100ns)
            }
            Self::CompressedWavAudio { decoded, .. } => decoded.sample_timestamp_100ns(cursor),
        }
    }

    /// Returns the cursor index for seeking to `pos_100ns` (keyframe-aware).
    #[must_use]
    pub fn seek_cursor(&self, pos_100ns: i64) -> usize {
        match self {
            Self::CompressedWavAudio { decoded, .. } => decoded.seek_cursor(pos_100ns),
            Self::Video {
                samples,
                duration_100ns,
                ..
            }
            | Self::PcmAudio {
                samples,
                duration_100ns,
                ..
            }
            | Self::CompressedAudio {
                samples,
                duration_100ns,
                ..
            } => {
                if samples.is_empty() || pos_100ns <= 0 {
                    0
                } else if *duration_100ns > 0 && (pos_100ns as u64) >= *duration_100ns {
                    samples.len()
                } else {
                    samples
                        .iter()
                        .enumerate()
                        .rev()
                        .find(|(_, s)| s.is_keyframe && s.timestamp_100ns <= pos_100ns)
                        .map_or(0, |(i, _)| i)
                }
            }
        }
    }

    /// Populates an `IMFAttributes` / `IMFMediaType` store for this stream.
    pub fn populate_media_type(
        &self,
        store: &MfAttributesStore,
        use_current: bool,
        cwav_fmt: CompressedWavOutputFormat,
    ) -> i32 {
        match self {
            Self::Video {
                subtype,
                compressed,
                width,
                height,
                bits_per_sample,
                fps_num,
                fps_den,
                ..
            } => {
                let frame_size = (u64::from(*width) << 32) | u64::from(*height);
                let frame_rate = (u64::from(*fps_num) << 32) | u64::from(*fps_den);
                let par = (1u64 << 32) | 1u64;
                let stride = if *compressed {
                    0
                } else if *subtype == MF_VIDEO_FORMAT_I420 || *subtype == MF_VIDEO_FORMAT_NV12 {
                    *width
                } else {
                    width.saturating_mul(u32::from((*bits_per_sample).max(8) / 8))
                };
                for hr in [
                    store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_VIDEO),
                    store.set_guid(MF_MT_SUBTYPE, *subtype),
                    store.set_u64(MF_MT_FRAME_SIZE, frame_size),
                    store.set_u64(MF_MT_FRAME_RATE, frame_rate),
                    store.set_u64(MF_MT_PIXEL_ASPECT_RATIO, par),
                    store.set_u32(MF_MT_INTERLACE_MODE, MF_VIDEO_INTERLACE_PROGRESSIVE),
                    store.set_u32(MF_MT_DEFAULT_STRIDE, stride),
                    store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, u32::from(!*compressed)),
                    store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, u32::from(!*compressed)),
                    store.set_u32(MF_MT_COMPRESSED, u32::from(*compressed)),
                ] {
                    if hr != S_OK {
                        return hr;
                    }
                }
                if !*compressed {
                    let sample_sz =
                        if *subtype == MF_VIDEO_FORMAT_I420 || *subtype == MF_VIDEO_FORMAT_NV12 {
                            (*width).saturating_mul(*height).saturating_mul(3) / 2
                        } else {
                            stride.saturating_mul(*height)
                        };
                    let hr = store.set_u32(MF_MT_SAMPLE_SIZE, sample_sz);
                    if hr != S_OK {
                        return hr;
                    }
                }
                S_OK
            }
            Self::PcmAudio {
                subtype,
                channels,
                sample_rate,
                bits_per_sample,
                block_align,
                avg_bytes_per_sec,
                ..
            } => {
                for hr in [
                    store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                    store.set_guid(MF_MT_SUBTYPE, *subtype),
                    store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(*channels)),
                    store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, *sample_rate),
                    store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, u32::from(*bits_per_sample)),
                    store.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, u32::from(*block_align)),
                    store.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, *avg_bytes_per_sec),
                    store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 1),
                    store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
                    store.set_u32(MF_MT_COMPRESSED, 0),
                    store.set_u32(MF_MT_SAMPLE_SIZE, u32::from(*block_align)),
                ] {
                    if hr != S_OK {
                        return hr;
                    }
                }
                S_OK
            }
            Self::CompressedWavAudio { decoded, .. } => {
                if use_current {
                    decoded.populate_output_media_type(store, cwav_fmt)
                } else {
                    decoded.populate_native_media_type(store)
                }
            }
            Self::CompressedAudio {
                subtype,
                channels,
                sample_rate,
                bits_per_sample,
                block_align,
                avg_bytes_per_sec,
                ..
            } => {
                for hr in [
                    store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                    store.set_guid(MF_MT_SUBTYPE, *subtype),
                    store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(*channels)),
                    store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, *sample_rate),
                    store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, u32::from(*bits_per_sample)),
                    store.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, u32::from(*block_align)),
                    store.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, *avg_bytes_per_sec),
                    store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 0),
                    store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
                    store.set_u32(MF_MT_COMPRESSED, 1),
                ] {
                    if hr != S_OK {
                        return hr;
                    }
                }
                S_OK
            }
        }
    }

    /// Validates a requested `SetCurrentMediaType` against this stream.
    pub fn validate_set_media_type(
        &self,
        store: &MfAttributesStore,
    ) -> Result<Option<CompressedWavOutputFormat>, i32> {
        match self {
            Self::CompressedWavAudio { decoded, .. } => {
                let fmt = CompressedWavOutputFormat::validate_media_type(
                    store,
                    decoded.channels,
                    decoded.sample_rate,
                )?;
                Ok(Some(fmt))
            }
            Self::Video {
                subtype,
                width,
                height,
                ..
            } => {
                if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
                    if major != MF_MEDIA_TYPE_VIDEO {
                        return Err(MF_E_INVALIDMEDIATYPE);
                    }
                }
                if let Ok(req_sub) = store.get_guid(MF_MT_SUBTYPE) {
                    if req_sub != *subtype {
                        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
                    }
                }
                if let Ok(sz) = store.get_u64(MF_MT_FRAME_SIZE) {
                    let expected = (u64::from(*width) << 32) | u64::from(*height);
                    if sz != expected {
                        return Err(MF_E_INVALIDMEDIATYPE);
                    }
                }
                Ok(None)
            }
            Self::PcmAudio {
                subtype,
                channels,
                sample_rate,
                bits_per_sample,
                ..
            }
            | Self::CompressedAudio {
                subtype,
                channels,
                sample_rate,
                bits_per_sample,
                ..
            } => {
                if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
                    if major != MF_MEDIA_TYPE_AUDIO {
                        return Err(MF_E_INVALIDMEDIATYPE);
                    }
                }
                if let Ok(req_sub) = store.get_guid(MF_MT_SUBTYPE) {
                    if req_sub != *subtype {
                        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
                    }
                }
                if let Ok(ch) = store.get_u32(MF_MT_AUDIO_NUM_CHANNELS) {
                    if ch != u32::from(*channels) {
                        return Err(MF_E_INVALIDMEDIATYPE);
                    }
                }
                if let Ok(rate) = store.get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND) {
                    if rate != *sample_rate {
                        return Err(MF_E_INVALIDMEDIATYPE);
                    }
                }
                if *bits_per_sample > 0 {
                    if let Ok(bits) = store.get_u32(MF_MT_AUDIO_BITS_PER_SAMPLE) {
                        if bits != u32::from(*bits_per_sample) {
                            return Err(MF_E_INVALIDMEDIATYPE);
                        }
                    }
                }
                Ok(None)
            }
        }
    }
}

/// Parsed RIFF/AVI container.
#[derive(Debug, Clone)]
pub struct ParsedAvi {
    pub data: Arc<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub duration_100ns: u64,
    pub streams: Vec<AviStreamInfo>,
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, i32> {
    let end = off.checked_add(2).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    bytes
        .get(off..end)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, i32> {
    let end = off.checked_add(4).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    bytes
        .get(off..end)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
}

fn read_i32_le(bytes: &[u8], off: usize) -> Result<i32, i32> {
    let end = off.checked_add(4).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    bytes
        .get(off..end)
        .map(|s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
}

fn read_fourcc(bytes: &[u8], off: usize) -> Result<[u8; 4], i32> {
    let end = off.checked_add(4).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    bytes
        .get(off..end)
        .map(|s| [s[0], s[1], s[2], s[3]])
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
}

fn parse_guid_le(slice: &[u8]) -> Guid {
    let data1 = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
    let data2 = u16::from_le_bytes([slice[4], slice[5]]);
    let data3 = u16::from_le_bytes([slice[6], slice[7]]);
    let mut data4 = [0u8; 8];
    data4.copy_from_slice(&slice[8..16]);
    Guid::new(data1, data2, data3, data4)
}

fn parse_hex_stream_id(ckid: [u8; 4]) -> Option<(usize, [u8; 2])> {
    let hi = (ckid[0] as char).to_digit(16)?;
    let lo = (ckid[1] as char).to_digit(16)?;
    let idx = ((hi << 4) | lo) as usize;
    if idx >= MAX_AVI_STREAMS {
        return None;
    }
    Some((idx, [ckid[2], ckid[3]]))
}

fn video_subtype_for_fourcc(fourcc: [u8; 4], bit_count: u16) -> (Guid, bool) {
    if fourcc == [0, 0, 0, 0] || fourcc == *b"RGB " || fourcc == [3, 0, 0, 0] {
        let sub = match bit_count {
            24 => MF_VIDEO_FORMAT_RGB24,
            _ => MF_VIDEO_FORMAT_RGB32,
        };
        return (sub, false);
    }
    let upper = [
        fourcc[0].to_ascii_uppercase(),
        fourcc[1].to_ascii_uppercase(),
        fourcc[2].to_ascii_uppercase(),
        fourcc[3].to_ascii_uppercase(),
    ];
    match &upper {
        b"H264" | b"X264" | b"AVC1" | b"DAVC" => (MF_VIDEO_FORMAT_H264, true),
        b"HEVC" | b"H265" | b"HVC1" | b"HEV1" => (MF_VIDEO_FORMAT_HEVC, true),
        b"VP80" => (MF_VIDEO_FORMAT_VP80, true),
        b"VP90" => (MF_VIDEO_FORMAT_VP90, true),
        b"AV01" => (MF_VIDEO_FORMAT_AV01, true),
        b"I420" | b"IYUV" => (MF_VIDEO_FORMAT_I420, false),
        b"NV12" => (MF_VIDEO_FORMAT_NV12, false),
        b"YUY2" | b"YV12" => (mf_fourcc_guid(upper), false),
        _ => (mf_fourcc_guid(fourcc), true),
    }
}

fn parse_avih(bytes: &[u8]) -> Result<AviMainHeader, i32> {
    if bytes.len() < 40 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    Ok(AviMainHeader {
        microsec_per_frame: read_u32_le(bytes, 0)?,
        total_frames: read_u32_le(bytes, 16)?,
        streams_declared: read_u32_le(bytes, 24)?,
        width: read_u32_le(bytes, 32)?,
        height: read_u32_le(bytes, 36)?,
    })
}

fn parse_strh(bytes: &[u8]) -> Result<AviStreamHeader, i32> {
    if bytes.len() < 48 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    Ok(AviStreamHeader {
        fcc_type: read_fourcc(bytes, 0)?,
        fcc_handler: read_fourcc(bytes, 4)?,
        scale: read_u32_le(bytes, 20)?,
        rate: read_u32_le(bytes, 24)?,
        length: read_u32_le(bytes, 32)?,
        sample_size: read_u32_le(bytes, 44)?,
    })
}

fn parse_strf(fcc_type: [u8; 4], bytes: &[u8]) -> Result<ParsedStrf, i32> {
    if &fcc_type == b"vids" {
        if bytes.len() < 40 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let width_raw = read_i32_le(bytes, 4)?;
        let height_raw = read_i32_le(bytes, 8)?;
        if width_raw <= 0 || height_raw == 0 {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        let bits_per_sample = read_u16_le(bytes, 14)?;
        let compression = read_fourcc(bytes, 16)?;
        Ok(ParsedStrf::Video {
            width: width_raw as u32,
            height: height_raw.unsigned_abs(),
            bits_per_sample,
            compression,
        })
    } else if &fcc_type == b"auds" {
        if bytes.len() < 16 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let format_tag = read_u16_le(bytes, 0)?;
        let channels = read_u16_le(bytes, 2)?;
        let sample_rate = read_u32_le(bytes, 4)?;
        let avg_bytes_per_sec = read_u32_le(bytes, 8)?;
        let block_align = read_u16_le(bytes, 12)?;
        let bits_per_sample = read_u16_le(bytes, 14)?;
        if channels == 0 || sample_rate == 0 {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        Ok(ParsedStrf::Audio {
            format_tag,
            channels,
            sample_rate,
            avg_bytes_per_sec,
            block_align,
            bits_per_sample,
            raw_fmt: bytes.to_vec(),
        })
    } else {
        Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
    }
}

fn parse_strl_list(bytes: &[u8], start: usize, end: usize) -> Result<Option<RawStreamDecl>, i32> {
    let mut pos = start;
    let mut header: Option<AviStreamHeader> = None;
    let mut strf_bytes: Option<&[u8]> = None;

    while pos.saturating_add(8) <= end {
        let id = read_fourcc(bytes, pos)?;
        let size = read_u32_le(bytes, pos + 4)? as usize;
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(size)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if data_end > end {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if &id == b"strh" {
            header = Some(parse_strh(&bytes[data_start..data_end])?);
        } else if &id == b"strf" {
            strf_bytes = Some(&bytes[data_start..data_end]);
        }
        let padded = size.saturating_add(size & 1);
        pos = data_start.checked_add(padded).unwrap_or(end).min(end);
    }

    let Some(hdr) = header else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    };
    if &hdr.fcc_type != b"vids" && &hdr.fcc_type != b"auds" {
        return Ok(None);
    }
    let Some(raw_strf) = strf_bytes else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    };
    let strf = parse_strf(hdr.fcc_type, raw_strf)?;
    Ok(Some(RawStreamDecl { header: hdr, strf }))
}

fn parse_hdrl_list(
    bytes: &[u8],
    start: usize,
    end: usize,
) -> Result<(AviMainHeader, Vec<Option<RawStreamDecl>>), i32> {
    let mut pos = start;
    let mut main_hdr: Option<AviMainHeader> = None;
    let mut streams: Vec<Option<RawStreamDecl>> = Vec::new();

    while pos.saturating_add(8) <= end {
        let id = read_fourcc(bytes, pos)?;
        let size = read_u32_le(bytes, pos + 4)? as usize;
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(size)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if data_end > end {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if &id == b"avih" {
            main_hdr = Some(parse_avih(&bytes[data_start..data_end])?);
        } else if &id == b"LIST" && size >= 4 {
            let list_type = read_fourcc(bytes, data_start)?;
            if &list_type == b"strl" {
                if streams.len() >= MAX_AVI_STREAMS {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                streams.push(parse_strl_list(bytes, data_start + 4, data_end)?);
            }
        }
        let padded = size.saturating_add(size & 1);
        pos = data_start.checked_add(padded).unwrap_or(end).min(end);
    }

    let Some(avih) = main_hdr else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    };
    if streams.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let _ = avih.streams_declared;
    Ok((avih, streams))
}

fn scan_movi_list(
    bytes: &[u8],
    start: usize,
    end: usize,
    depth: usize,
    records: &mut Vec<MoviChunkRecord>,
) -> Result<(), i32> {
    if depth > MAX_AVI_LIST_DEPTH {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut pos = start;
    while pos.saturating_add(8) <= end {
        if records.len() >= MAX_AVI_CHUNKS {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let id = read_fourcc(bytes, pos)?;
        let size = read_u32_le(bytes, pos + 4)? as usize;
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(size)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if data_end > end {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if &id == b"LIST" && size >= 4 {
            let list_type = read_fourcc(bytes, data_start)?;
            if &list_type == b"rec " {
                scan_movi_list(bytes, data_start + 4, data_end, depth + 1, records)?;
            }
        } else if let Some((stream_idx, kind)) = parse_hex_stream_id(id) {
            if matches!(&kind, b"dc" | b"db" | b"wb") {
                records.push(MoviChunkRecord {
                    chunk_header_offset: pos,
                    stream_idx,
                    kind,
                    payload_offset: data_start,
                    payload_size: size,
                });
            }
        }
        let padded = size.saturating_add(size & 1);
        pos = data_start.checked_add(padded).unwrap_or(end).min(end);
    }
    Ok(())
}

fn parse_idx1_keyframes(
    bytes: &[u8],
    idx_start: usize,
    idx_end: usize,
    movi_fourcc_offsets: &[usize],
) -> HashMap<usize, bool> {
    let mut map = HashMap::new();
    let mut pos = idx_start;
    let mut count = 0usize;
    while pos.saturating_add(16) <= idx_end && count < MAX_AVI_CHUNKS {
        count += 1;
        let Ok(ckid) = read_fourcc(bytes, pos) else {
            break;
        };
        let Ok(flags) = read_u32_le(bytes, pos + 4) else {
            break;
        };
        let Ok(rel_off) = read_u32_le(bytes, pos + 8) else {
            break;
        };
        let is_key = (flags & AVIIF_KEYFRAME) != 0;
        let off_usize = rel_off as usize;

        let mut matched_offset: Option<usize> = None;
        for &base in movi_fourcc_offsets {
            if let Some(abs) = base.checked_add(off_usize) {
                if let Some(abs_end) = abs.checked_add(4) {
                    if bytes.get(abs..abs_end) == Some(&ckid) {
                        matched_offset = Some(abs);
                        break;
                    }
                }
            }
        }
        if matched_offset.is_none() {
            if let Some(off_end) = off_usize.checked_add(4) {
                if bytes.get(off_usize..off_end) == Some(&ckid) {
                    matched_offset = Some(off_usize);
                }
            }
        }
        if let Some(abs) = matched_offset {
            map.insert(abs, is_key);
        }
        pos += 16;
    }
    map
}

fn resolve_video_fps(avih: &AviMainHeader, strh: &AviStreamHeader) -> (u32, u32) {
    if strh.scale > 0 && strh.rate > 0 {
        return (strh.rate, strh.scale);
    }
    if avih.microsec_per_frame > 0 {
        return (1_000_000, avih.microsec_per_frame);
    }
    (30, 1)
}

fn resolve_compressed_audio_tag(
    format_tag: u16,
    raw_fmt: &[u8],
) -> Result<(Option<u16>, Guid, bool), i32> {
    match format_tag {
        0x0001 => Ok((None, MF_AUDIO_FORMAT_PCM, false)),
        0x0003 => Ok((None, MF_AUDIO_FORMAT_FLOAT, false)),
        WAVE_FORMAT_MS_ADPCM | WAVE_FORMAT_ALAW | WAVE_FORMAT_MULAW | WAVE_FORMAT_IMA_ADPCM => {
            Ok((Some(format_tag), MF_AUDIO_FORMAT_PCM, false))
        }
        0x0055 => Ok((None, MF_AUDIO_FORMAT_MP3, true)),
        0x00FF | 0x1610 => Ok((None, MF_AUDIO_FORMAT_AAC, true)),
        0xFFFE => {
            if raw_fmt.len() < 40 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let sub = parse_guid_le(&raw_fmt[24..40]);
            if sub == MF_AUDIO_FORMAT_PCM {
                Ok((None, MF_AUDIO_FORMAT_PCM, false))
            } else if sub == MF_AUDIO_FORMAT_FLOAT {
                Ok((None, MF_AUDIO_FORMAT_FLOAT, false))
            } else if sub == MF_AUDIO_FORMAT_MS_ADPCM {
                Ok((Some(WAVE_FORMAT_MS_ADPCM), MF_AUDIO_FORMAT_PCM, false))
            } else if sub == MF_AUDIO_FORMAT_ALAW {
                Ok((Some(WAVE_FORMAT_ALAW), MF_AUDIO_FORMAT_PCM, false))
            } else if sub == MF_AUDIO_FORMAT_MULAW {
                Ok((Some(WAVE_FORMAT_MULAW), MF_AUDIO_FORMAT_PCM, false))
            } else if sub == MF_AUDIO_FORMAT_IMA_ADPCM {
                Ok((Some(WAVE_FORMAT_IMA_ADPCM), MF_AUDIO_FORMAT_PCM, false))
            } else {
                Ok((None, sub, true))
            }
        }
        other => Ok((
            None,
            mf_fourcc_guid([(other & 0xFF) as u8, (other >> 8) as u8, 0x00, 0x00]),
            true,
        )),
    }
}

/// Parses a RIFF/AVI (`.avi`) container into streams and sample tables.
pub fn parse_avi(bytes: &[u8]) -> Result<ParsedAvi, i32> {
    if bytes.len() > MF_MAX_BUFFER_BYTES {
        return Err(crate::d3d12_com::E_OUTOFMEMORY);
    }
    if !is_avi_bytes(bytes) {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut avih_opt: Option<AviMainHeader> = None;
    let mut raw_streams: Vec<Option<RawStreamDecl>> = Vec::new();
    let mut movi_records: Vec<MoviChunkRecord> = Vec::new();
    let mut movi_fourcc_offsets: Vec<usize> = Vec::new();
    let mut idx1_range: Option<(usize, usize)> = None;

    let mut top_pos = 0usize;
    while top_pos.saturating_add(12) <= bytes.len() {
        let riff_id = read_fourcc(bytes, top_pos)?;
        if &riff_id != b"RIFF" {
            break;
        }
        let riff_size = read_u32_le(bytes, top_pos + 4)? as usize;
        if riff_size < 4 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let riff_type = read_fourcc(bytes, top_pos + 8)?;
        if &riff_type != b"AVI " && &riff_type != b"AVIX" {
            break;
        }
        let riff_end = top_pos
            .checked_add(8)
            .and_then(|v| v.checked_add(riff_size))
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
            .min(bytes.len());

        let mut pos = top_pos + 12;
        while pos.saturating_add(8) <= riff_end {
            let id = read_fourcc(bytes, pos)?;
            let size = read_u32_le(bytes, pos + 4)? as usize;
            let data_start = pos + 8;
            let data_end = data_start
                .checked_add(size)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            if data_end > riff_end {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            if &id == b"LIST" && size >= 4 {
                let list_type = read_fourcc(bytes, data_start)?;
                if &list_type == b"hdrl" && avih_opt.is_none() {
                    let (avih, streams) = parse_hdrl_list(bytes, data_start + 4, data_end)?;
                    avih_opt = Some(avih);
                    raw_streams = streams;
                } else if &list_type == b"movi" {
                    if movi_fourcc_offsets.len() >= MAX_AVI_MOVI_LISTS {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    movi_fourcc_offsets.push(data_start);
                    scan_movi_list(bytes, data_start + 4, data_end, 0, &mut movi_records)?;
                }
            } else if &id == b"idx1" && idx1_range.is_none() {
                idx1_range = Some((data_start, data_end));
            }
            let padded = size.saturating_add(size & 1);
            pos = data_start
                .checked_add(padded)
                .unwrap_or(riff_end)
                .min(riff_end);
        }

        let top_padded = riff_size.saturating_add(riff_size & 1);
        top_pos = top_pos
            .checked_add(8)
            .and_then(|v| v.checked_add(top_padded))
            .unwrap_or(bytes.len());
    }

    let Some(avih) = avih_opt else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    };
    if raw_streams.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let idx1_keyframes = idx1_range
        .map(|(s, e)| parse_idx1_keyframes(bytes, s, e, &movi_fourcc_offsets))
        .unwrap_or_default();

    let mut per_stream_chunks: Vec<Vec<MoviChunkRecord>> = vec![Vec::new(); raw_streams.len()];
    for rec in movi_records {
        if let Some(bucket) = per_stream_chunks.get_mut(rec.stream_idx) {
            bucket.push(rec);
        }
    }

    let mut parsed_streams: Vec<AviStreamInfo> = Vec::with_capacity(raw_streams.len());
    let mut container_width = avih.width;
    let mut container_height = avih.height;
    let mut max_duration_100ns = 0u64;

    for (idx, decl_opt) in raw_streams.into_iter().enumerate() {
        let Some(decl) = decl_opt else {
            continue;
        };
        let chunks = &per_stream_chunks[idx];
        match decl.strf {
            ParsedStrf::Video {
                width,
                height,
                bits_per_sample,
                compression,
            } => {
                if container_width == 0 {
                    container_width = width;
                }
                if container_height == 0 {
                    container_height = height;
                }
                let effective_fourcc = if compression == [0, 0, 0, 0]
                    && decl.header.fcc_handler != [0, 0, 0, 0]
                    && decl.header.fcc_handler != *b"DIB "
                {
                    decl.header.fcc_handler
                } else {
                    compression
                };
                let (subtype, compressed) =
                    video_subtype_for_fourcc(effective_fourcc, bits_per_sample);
                let (fps_num, fps_den) = resolve_video_fps(&avih, &decl.header);
                let frame_dur = ((u128::from(fps_den) * 10_000_000u128) / u128::from(fps_num))
                    .min(i64::MAX as u128) as i64;
                let mut samples = Vec::with_capacity(chunks.len());
                for (i, ch) in chunks.iter().enumerate() {
                    if !matches!(&ch.kind, b"dc" | b"db") {
                        continue;
                    }
                    let ts = ((i as u128 * u128::from(fps_den) * 10_000_000u128)
                        / u128::from(fps_num))
                    .min(i64::MAX as u128) as i64;
                    let is_keyframe = idx1_keyframes
                        .get(&ch.chunk_header_offset)
                        .copied()
                        .unwrap_or(!compressed || i == 0);
                    samples.push(DemuxedSample {
                        offset: ch.payload_offset,
                        size: ch.payload_size,
                        timestamp_100ns: ts,
                        duration_100ns: frame_dur,
                        is_keyframe,
                    });
                }
                let dur = if !samples.is_empty() {
                    ((samples.len() as u128 * u128::from(fps_den) * 10_000_000u128)
                        / u128::from(fps_num))
                    .min(u64::MAX as u128) as u64
                } else {
                    let frames = decl.header.length.max(avih.total_frames);
                    ((u128::from(frames) * u128::from(fps_den) * 10_000_000u128)
                        / u128::from(fps_num))
                    .min(u64::MAX as u128) as u64
                };
                max_duration_100ns = max_duration_100ns.max(dur);
                parsed_streams.push(AviStreamInfo::Video {
                    codec_fourcc: effective_fourcc,
                    subtype,
                    compressed,
                    width,
                    height,
                    bits_per_sample,
                    fps_num,
                    fps_den,
                    duration_100ns: dur,
                    samples,
                });
            }
            ParsedStrf::Audio {
                format_tag,
                channels,
                sample_rate,
                avg_bytes_per_sec,
                block_align,
                bits_per_sample,
                raw_fmt,
            } => {
                let (cwav_tag, subtype, is_compressed) =
                    resolve_compressed_audio_tag(format_tag, &raw_fmt)?;
                if let Some(tag) = cwav_tag {
                    let total_audio_bytes: usize = chunks
                        .iter()
                        .filter(|c| &c.kind == b"wb")
                        .try_fold(0usize, |acc, c| acc.checked_add(c.payload_size))
                        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                    if total_audio_bytes > MF_MAX_BUFFER_BYTES {
                        return Err(crate::d3d12_com::E_OUTOFMEMORY);
                    }
                    let mut audio_buf = Vec::with_capacity(total_audio_bytes);
                    for ch in chunks.iter().filter(|c| &c.kind == b"wb") {
                        audio_buf.extend_from_slice(
                            &bytes[ch.payload_offset..ch.payload_offset + ch.payload_size],
                        );
                    }
                    let decoded =
                        ParsedCompressedWav::parse_chunks(tag, &raw_fmt, &audio_buf, None)?;
                    max_duration_100ns = max_duration_100ns.max(decoded.duration_100ns());
                    parsed_streams.push(AviStreamInfo::CompressedWavAudio {
                        format_tag: tag,
                        decoded,
                    });
                } else if !is_compressed {
                    if !(1..=8).contains(&channels) {
                        return Err(MF_E_INVALIDMEDIATYPE);
                    }
                    let valid_bits = if subtype == MF_AUDIO_FORMAT_FLOAT {
                        bits_per_sample == 32
                    } else {
                        matches!(bits_per_sample, 8 | 16 | 24 | 32)
                    };
                    if !valid_bits {
                        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
                    }
                    let expected_align = channels.saturating_mul(bits_per_sample / 8);
                    let effective_align = if block_align == 0 {
                        expected_align
                    } else if block_align != expected_align {
                        return Err(MF_E_INVALIDMEDIATYPE);
                    } else {
                        block_align
                    };
                    if effective_align == 0 {
                        return Err(MF_E_INVALIDMEDIATYPE);
                    }
                    let effective_avg = if avg_bytes_per_sec > 0 {
                        avg_bytes_per_sec
                    } else {
                        sample_rate.saturating_mul(u32::from(effective_align))
                    };
                    let mut samples = Vec::with_capacity(chunks.len());
                    let mut cum_frames = 0u64;
                    for ch in chunks.iter().filter(|c| &c.kind == b"wb") {
                        let aligned_len = (ch.payload_size / usize::from(effective_align))
                            * usize::from(effective_align);
                        if aligned_len == 0 {
                            continue;
                        }
                        let chunk_frames = (aligned_len / usize::from(effective_align)) as u64;
                        let ts = ((u128::from(cum_frames) * 10_000_000u128)
                            / u128::from(sample_rate))
                        .min(i64::MAX as u128) as i64;
                        let dur = ((u128::from(chunk_frames) * 10_000_000u128)
                            / u128::from(sample_rate))
                        .min(i64::MAX as u128) as i64;
                        cum_frames = cum_frames.saturating_add(chunk_frames);
                        samples.push(DemuxedSample {
                            offset: ch.payload_offset,
                            size: aligned_len,
                            timestamp_100ns: ts,
                            duration_100ns: dur,
                            is_keyframe: true,
                        });
                    }
                    let dur = ((u128::from(cum_frames) * 10_000_000u128) / u128::from(sample_rate))
                        .min(u64::MAX as u128) as u64;
                    max_duration_100ns = max_duration_100ns.max(dur);
                    parsed_streams.push(AviStreamInfo::PcmAudio {
                        subtype,
                        channels,
                        sample_rate,
                        bits_per_sample,
                        block_align: effective_align,
                        avg_bytes_per_sec: effective_avg,
                        duration_100ns: dur,
                        samples,
                    });
                } else {
                    let mut samples = Vec::with_capacity(chunks.len());
                    let mut cum_ts_100ns = 0i64;
                    let scale = decl.header.scale;
                    let rate = decl.header.rate;
                    for (i, ch) in chunks.iter().filter(|c| &c.kind == b"wb").enumerate() {
                        let dur = if decl.header.sample_size == 0 && scale > 0 && rate > 0 {
                            ((u128::from(scale) * 10_000_000u128) / u128::from(rate))
                                .min(i64::MAX as u128) as i64
                        } else if avg_bytes_per_sec > 0 {
                            ((ch.payload_size as u128 * 10_000_000u128)
                                / u128::from(avg_bytes_per_sec))
                            .min(i64::MAX as u128) as i64
                        } else if scale > 0 && rate > 0 {
                            ((u128::from(scale) * 10_000_000u128) / u128::from(rate))
                                .min(i64::MAX as u128) as i64
                        } else {
                            0
                        };
                        let is_keyframe = idx1_keyframes
                            .get(&ch.chunk_header_offset)
                            .copied()
                            .unwrap_or(i == 0 || decl.header.sample_size == 0);
                        samples.push(DemuxedSample {
                            offset: ch.payload_offset,
                            size: ch.payload_size,
                            timestamp_100ns: cum_ts_100ns,
                            duration_100ns: dur,
                            is_keyframe,
                        });
                        cum_ts_100ns = cum_ts_100ns.saturating_add(dur);
                    }
                    let dur = cum_ts_100ns.max(0) as u64;
                    max_duration_100ns = max_duration_100ns.max(dur);
                    parsed_streams.push(AviStreamInfo::CompressedAudio {
                        format_tag,
                        subtype,
                        channels,
                        sample_rate,
                        bits_per_sample,
                        block_align,
                        avg_bytes_per_sec,
                        duration_100ns: dur,
                        samples,
                    });
                }
            }
        }
    }

    if parsed_streams.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    Ok(ParsedAvi {
        data: Arc::new(bytes.to_vec()),
        width: container_width,
        height: container_height,
        duration_100ns: max_duration_100ns,
        streams: parsed_streams,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mfplat_adpcm::pcm16_to_mulaw;
    use crate::mfplat_com::{
        create_source_reader_from_url_with_platform, MfComObject, MfPlatformState,
        MF_MEDIA_TYPE_AUDIO, MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND,
        MF_MT_FRAME_SIZE, MF_MT_MAJOR_TYPE, MF_MT_SUBTYPE, MF_SAMPLE_EXTENSION_CLEAN_POINT,
        MF_SOURCE_READERF_ENDOFSTREAM, MF_SOURCE_READER_FIRST_AUDIO_STREAM,
        MF_SOURCE_READER_FIRST_VIDEO_STREAM,
    };
    use crate::vfs::VfsRouter;
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::atomic::AtomicU64;

    type FnRelease = unsafe extern "win64" fn(*mut MfComObject) -> u32;
    type FnGetGuid = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut Guid) -> i32;
    type FnSetGuid = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *const Guid) -> i32;
    type FnGetU32 = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut u32) -> i32;
    type FnGetU64 = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut u64) -> i32;
    type FnSrGetNativeMt =
        unsafe extern "win64" fn(*mut MfComObject, u32, u32, *mut *mut MfComObject) -> i32;
    type FnSrGetCurMt =
        unsafe extern "win64" fn(*mut MfComObject, u32, *mut *mut MfComObject) -> i32;
    type FnSrSetCurMt =
        unsafe extern "win64" fn(*mut MfComObject, u32, *mut u32, *mut MfComObject) -> i32;
    type FnSrSetCurPos = unsafe extern "win64" fn(
        *mut MfComObject,
        *const Guid,
        *const crate::mfplat_com::MfPropVariant,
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
    type FnSmpToContig = unsafe extern "win64" fn(*mut MfComObject, *mut *mut MfComObject) -> i32;

    unsafe fn vslot<T: Copy>(obj: *mut MfComObject, index: usize) -> T {
        let ptr = unsafe { *(*obj).lp_vtbl.add(index) };
        unsafe { std::mem::transmute_copy(&ptr) }
    }

    fn riff_chunk(id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + payload.len() + (payload.len() & 1));
        out.extend_from_slice(id);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        if (payload.len() & 1) != 0 {
            out.push(0);
        }
        out
    }

    fn riff_list(list_type: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut payload = Vec::with_capacity(4 + body.len());
        payload.extend_from_slice(list_type);
        payload.extend_from_slice(body);
        riff_chunk(b"LIST", &payload)
    }

    fn make_avih(
        width: u32,
        height: u32,
        us_per_frame: u32,
        total_frames: u32,
        streams: u32,
    ) -> Vec<u8> {
        let mut b = vec![0u8; 56];
        b[0..4].copy_from_slice(&us_per_frame.to_le_bytes());
        b[12..16].copy_from_slice(&0x10u32.to_le_bytes()); // AVIF_HASINDEX
        b[16..20].copy_from_slice(&total_frames.to_le_bytes());
        b[24..28].copy_from_slice(&streams.to_le_bytes());
        b[32..36].copy_from_slice(&width.to_le_bytes());
        b[36..40].copy_from_slice(&height.to_le_bytes());
        riff_chunk(b"avih", &b)
    }

    fn make_strh(
        fcc_type: &[u8; 4],
        fcc_handler: &[u8; 4],
        scale: u32,
        rate: u32,
        length: u32,
        sample_size: u32,
    ) -> Vec<u8> {
        let mut b = vec![0u8; 56];
        b[0..4].copy_from_slice(fcc_type);
        b[4..8].copy_from_slice(fcc_handler);
        b[20..24].copy_from_slice(&scale.to_le_bytes());
        b[24..28].copy_from_slice(&rate.to_le_bytes());
        b[32..36].copy_from_slice(&length.to_le_bytes());
        b[44..48].copy_from_slice(&sample_size.to_le_bytes());
        riff_chunk(b"strh", &b)
    }

    fn make_bitmap_info(width: i32, height: i32, bpp: u16, comp: &[u8; 4]) -> Vec<u8> {
        let mut b = vec![0u8; 40];
        b[0..4].copy_from_slice(&40u32.to_le_bytes());
        b[4..8].copy_from_slice(&width.to_le_bytes());
        b[8..12].copy_from_slice(&height.to_le_bytes());
        b[12..14].copy_from_slice(&1u16.to_le_bytes());
        b[14..16].copy_from_slice(&bpp.to_le_bytes());
        b[16..20].copy_from_slice(comp);
        riff_chunk(b"strf", &b)
    }

    fn make_waveformat(
        tag: u16,
        channels: u16,
        rate: u32,
        avg: u32,
        align: u16,
        bps: u16,
    ) -> Vec<u8> {
        let mut b = vec![0u8; 18];
        b[0..2].copy_from_slice(&tag.to_le_bytes());
        b[2..4].copy_from_slice(&channels.to_le_bytes());
        b[4..8].copy_from_slice(&rate.to_le_bytes());
        b[8..12].copy_from_slice(&avg.to_le_bytes());
        b[12..14].copy_from_slice(&align.to_le_bytes());
        b[14..16].copy_from_slice(&bps.to_le_bytes());
        riff_chunk(b"strf", &b)
    }

    #[test]
    fn avi_h264_and_pcm_demux_idx1_keyframe_seek_and_vfs() {
        // Build AVI with H.264 video (4 frames @ 10 fps -> 100ms each, keyframes at 0 and 2) + 16-bit mono PCM audio @ 8000 Hz.
        let mut strl0_body = make_strh(b"vids", b"H264", 1, 10, 4, 0);
        strl0_body.extend_from_slice(&make_bitmap_info(320, 240, 24, b"H264"));
        let mut strl1_body = make_strh(b"auds", &[0, 0, 0, 0], 1, 8000, 1600, 2);
        strl1_body.extend_from_slice(&make_waveformat(1, 1, 8000, 16000, 2, 16));

        let mut hdrl_body = make_avih(320, 240, 100_000, 4, 2);
        hdrl_body.extend_from_slice(&riff_list(b"strl", &strl0_body));
        hdrl_body.extend_from_slice(&riff_list(b"strl", &strl1_body));
        let hdrl = riff_list(b"hdrl", &hdrl_body);

        let mut movi_body = Vec::new();
        let mut idx_entries: Vec<([u8; 4], u32, usize, usize)> = Vec::new();
        let mut push_movi = |id: &[u8; 4], payload: &[u8], flags: u32| {
            let rel_to_movi_fourcc = 4 + movi_body.len();
            idx_entries.push((*id, flags, rel_to_movi_fourcc, payload.len()));
            movi_body.extend_from_slice(&riff_chunk(id, payload));
        };
        push_movi(b"00dc", b"\x00\x00\x00\x01\x65key0", AVIIF_KEYFRAME);
        push_movi(
            b"01wb",
            &[0x10, 0x00, 0x20, 0x00, 0x30, 0x00, 0x40, 0x00],
            AVIIF_KEYFRAME,
        );
        push_movi(b"00dc", b"\x00\x00\x00\x01\x41p1", 0);
        push_movi(b"00dc", b"\x00\x00\x00\x01\x65key2", AVIIF_KEYFRAME);
        push_movi(b"01wb", &[0x50, 0x00, 0x60, 0x00], AVIIF_KEYFRAME);
        push_movi(b"00dc", b"\x00\x00\x00\x01\x41p3", 0);

        let movi = riff_list(b"movi", &movi_body);
        let mut idx1_payload = Vec::new();
        for (id, flags, off, sz) in idx_entries {
            idx1_payload.extend_from_slice(&id);
            idx1_payload.extend_from_slice(&flags.to_le_bytes());
            idx1_payload.extend_from_slice(&(off as u32).to_le_bytes());
            idx1_payload.extend_from_slice(&(sz as u32).to_le_bytes());
        }
        let idx1 = riff_chunk(b"idx1", &idx1_payload);

        let mut body = hdrl;
        body.extend_from_slice(&movi);
        body.extend_from_slice(&idx1);
        let mut avi = Vec::new();
        avi.extend_from_slice(b"RIFF");
        avi.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
        avi.extend_from_slice(b"AVI ");
        avi.extend_from_slice(&body);

        let plat = MfPlatformState::new();
        let tmp_dir = std::env::temp_dir().join("al_avi_vfs_test");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");
        std::fs::write(tmp_dir.join("clip.avi"), &avi).expect("write avi");

        let vfs = VfsRouter::new(Arc::new(AtomicU64::new(0x9100)));
        vfs.mount_root("V:\\", &tmp_dir).expect("mount V:");
        let url: Vec<u16> = "V:\\clip.avi\0".encode_utf16().collect();

        unsafe {
            let mut sr_raw: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_source_reader_from_url_with_platform(
                    &plat,
                    Some(&vfs),
                    url.as_ptr(),
                    ptr::null_mut(),
                    &mut sr_raw,
                ),
                S_OK
            );
            let sr = sr_raw.cast::<MfComObject>();
            let get_native: FnSrGetNativeMt = vslot(sr, 5);
            let set_pos: FnSrSetCurPos = vslot(sr, 8);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let rel: FnRelease = vslot(sr, 2);

            let mut vmt: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                get_native(sr, MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, &mut vmt),
                S_OK
            );
            let get_guid: FnGetGuid = vslot(vmt, 10);
            let get_u64: FnGetU64 = vslot(vmt, 8);
            let rel_mt: FnRelease = vslot(vmt, 2);
            let mut sub = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(get_guid(vmt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_VIDEO_FORMAT_H264);
            let mut fsz = 0u64;
            assert_eq!(get_u64(vmt, &MF_MT_FRAME_SIZE, &mut fsz), S_OK);
            assert_eq!(fsz, (320u64 << 32) | 240);
            assert_eq!(rel_mt(vmt), 0);

            // Seek to 350ms (frame 3 is P-frame; keyframe-aware seek snaps back to frame 2 at 200ms).
            let mut pv = crate::mfplat_com::MfPropVariant::from_i64(3_500_000);
            assert_eq!(set_pos(sr, ptr::null(), &pv), S_OK);
            let mut flags = 0u32;
            let mut ts = 0i64;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(
                    sr,
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM,
                    0,
                    ptr::null_mut(),
                    &mut flags,
                    &mut ts,
                    &mut smp,
                ),
                S_OK
            );
            assert_eq!(flags, 0);
            assert_eq!(ts, 2_000_000);
            let get_u32: FnGetU32 = vslot(smp, 7);
            let mut clean = 0u32;
            assert_eq!(
                get_u32(smp, &MF_SAMPLE_EXTENSION_CLEAN_POINT, &mut clean),
                S_OK
            );
            assert_eq!(clean, 1);
            let to_contig: FnSmpToContig = vslot(smp, 41);
            let mut buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(to_contig(smp, &mut buf), S_OK);
            assert_eq!(
                (*buf).as_media_buffer().unwrap().read_bytes(),
                b"\x00\x00\x00\x01\x65key2"
            );
            let rel_buf: FnRelease = vslot(buf, 2);
            let rel_smp: FnRelease = vslot(smp, 2);
            assert_eq!(rel_buf(buf), 1);
            assert_eq!(rel_smp(smp), 0);

            // Seek back to 0 and read audio stream.
            pv.payload[0] = 0;
            assert_eq!(set_pos(sr, ptr::null(), &pv), S_OK);
            let mut amt: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                get_native(sr, MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, &mut amt),
                S_OK
            );
            let get_guid_a: FnGetGuid = vslot(amt, 10);
            let mut asub = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(get_guid_a(amt, &MF_MT_SUBTYPE, &mut asub), S_OK);
            assert_eq!(asub, MF_AUDIO_FORMAT_PCM);
            let rel_amt: FnRelease = vslot(amt, 2);
            assert_eq!(rel_amt(amt), 0);

            let mut asmp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(
                    sr,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    0,
                    ptr::null_mut(),
                    &mut flags,
                    &mut ts,
                    &mut asmp,
                ),
                S_OK
            );
            assert_eq!(ts, 0);
            let rel_asmp: FnRelease = vslot(asmp, 2);
            assert_eq!(rel_asmp(asmp), 0);

            assert_eq!(rel(sr), 0);
        }

        // Verify sandbox rejection for traversal path.
        let bad_url: Vec<u16> = "V:\\..\\escape.avi\0".encode_utf16().collect();
        unsafe {
            let mut bad_sr: *mut c_void = 1usize as *mut c_void;
            assert_eq!(
                create_source_reader_from_url_with_platform(
                    &plat,
                    Some(&vfs),
                    bad_url.as_ptr(),
                    ptr::null_mut(),
                    &mut bad_sr,
                ),
                MF_E_UNSUPPORTED_BYTESTREAM_TYPE
            );
            assert!(bad_sr.is_null());
        }

        assert_eq!(plat.active_object_count(), 0);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn avi_mulaw_audio_decodes_to_pcm16_and_float32() {
        let mut strl0_body = make_strh(b"auds", &[0, 0, 0, 0], 1, 8000, 4, 1);
        strl0_body.extend_from_slice(&make_waveformat(WAVE_FORMAT_MULAW, 1, 8000, 8000, 1, 8));
        let mut hdrl_body = make_avih(0, 0, 0, 0, 1);
        hdrl_body.extend_from_slice(&riff_list(b"strl", &strl0_body));
        let hdrl = riff_list(b"hdrl", &hdrl_body);

        let src_pcm = [0i16, 4000, -4000, 8000];
        let mulaw_bytes: Vec<u8> = src_pcm.iter().map(|&s| pcm16_to_mulaw(s)).collect();
        let movi = riff_list(b"movi", &riff_chunk(b"00wb", &mulaw_bytes));

        let mut body = hdrl;
        body.extend_from_slice(&movi);
        let mut avi = Vec::new();
        avi.extend_from_slice(b"RIFF");
        avi.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
        avi.extend_from_slice(b"AVI ");
        avi.extend_from_slice(&body);

        let plat = MfPlatformState::new();
        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(plat.create_source_reader_from_bytes(avi, &mut sr), S_OK);
            let get_cur: FnSrGetCurMt = vslot(sr, 6);
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let rel: FnRelease = vslot(sr, 2);

            // Default output is decoded PCM16.
            let mut cur_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(get_cur(sr, 0, &mut cur_mt), S_OK);
            let get_guid: FnGetGuid = vslot(cur_mt, 10);
            let get_u32: FnGetU32 = vslot(cur_mt, 7);
            let mut sub = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(get_guid(cur_mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_AUDIO_FORMAT_PCM);
            let mut ch = 0u32;
            let mut rate = 0u32;
            assert_eq!(get_u32(cur_mt, &MF_MT_AUDIO_NUM_CHANNELS, &mut ch), S_OK);
            assert_eq!(
                get_u32(cur_mt, &MF_MT_AUDIO_SAMPLES_PER_SECOND, &mut rate),
                S_OK
            );
            assert_eq!((ch, rate), (1, 8000));
            let rel_mt: FnRelease = vslot(cur_mt, 2);
            assert_eq!(rel_mt(cur_mt), 0);

            // Request IEEE Float32 output.
            let mut f32_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut f32_mt), S_OK);
            let set_guid: FnSetGuid = vslot(f32_mt, 24);
            assert_eq!(
                set_guid(f32_mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO),
                S_OK
            );
            assert_eq!(
                set_guid(f32_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_FLOAT),
                S_OK
            );
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), f32_mt), S_OK);
            let rel_fmt: FnRelease = vslot(f32_mt, 2);
            assert_eq!(rel_fmt(f32_mt), 0);

            let mut flags = 0u32;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(
                    sr,
                    0,
                    0,
                    ptr::null_mut(),
                    &mut flags,
                    ptr::null_mut(),
                    &mut smp
                ),
                S_OK
            );
            assert_eq!(flags, 0);
            let to_contig: FnSmpToContig = vslot(smp, 41);
            let mut buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(to_contig(smp, &mut buf), S_OK);
            let decoded_bytes = (*buf).as_media_buffer().unwrap().read_bytes();
            assert_eq!(decoded_bytes.len(), 16);
            let f1 = f32::from_le_bytes(decoded_bytes[4..8].try_into().unwrap());
            let f2 = f32::from_le_bytes(decoded_bytes[8..12].try_into().unwrap());
            assert!(
                f1 > 0.05 && f2 < -0.05,
                "expected signed mu-law float samples, got {f1}, {f2}"
            );
            let rel_buf: FnRelease = vslot(buf, 2);
            let rel_smp: FnRelease = vslot(smp, 2);
            assert_eq!(rel_buf(buf), 1);
            assert_eq!(rel_smp(smp), 0);

            let mut eos_smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(
                    sr,
                    0,
                    0,
                    ptr::null_mut(),
                    &mut flags,
                    ptr::null_mut(),
                    &mut eos_smp
                ),
                S_OK
            );
            assert_eq!(flags, MF_SOURCE_READERF_ENDOFSTREAM);
            assert!(eos_smp.is_null());
            assert_eq!(rel(sr), 0);
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    #[test]
    fn avi_malformed_and_truncated_headers_fail_safely() {
        for bad in [
            &b"RIFF\x04\x00\x00\x00AVI "[..],
            &b"RIFF\x20\x00\x00\x00AVI LIST\xFF\xFF\x00\x00hdrl"[..],
            &b"RIFF\x14\x00\x00\x00AVI LIST\x04\x00\x00\x00hdrl"[..],
        ] {
            assert_eq!(
                parse_avi(bad).unwrap_err(),
                MF_E_UNSUPPORTED_BYTESTREAM_TYPE
            );
        }

        // Negative seek_cursor must clamp to 0 instead of jumping to EOS.
        let s = AviStreamInfo::Video {
            codec_fourcc: *b"H264",
            subtype: MF_VIDEO_FORMAT_H264,
            compressed: true,
            width: 64,
            height: 64,
            bits_per_sample: 24,
            fps_num: 30,
            fps_den: 1,
            duration_100ns: 1_000_000,
            samples: vec![DemuxedSample {
                offset: 0,
                size: 4,
                timestamp_100ns: 0,
                duration_100ns: 333_333,
                is_keyframe: true,
            }],
        };
        assert_eq!(s.seek_cursor(-100), 0);
        assert_eq!(s.seek_cursor(0), 0);
        assert_eq!(s.seek_cursor(2_000_000), 1);

        // Odd-size zero/small chunks inside movi advance cleanly without looping.
        let mut odd_movi = riff_chunk(b"JUNK", &[0xAA]);
        odd_movi.extend_from_slice(&riff_chunk(b"00dc", &[0x01, 0x02, 0x03]));
        let mut recs = Vec::new();
        scan_movi_list(&odd_movi, 0, odd_movi.len(), 0, &mut recs).expect("odd chunk scan");
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].payload_size, 3);

        // Depth cap enforced on nested LIST rec.
        assert_eq!(
            scan_movi_list(
                &odd_movi,
                0,
                odd_movi.len(),
                MAX_AVI_LIST_DEPTH + 1,
                &mut recs
            )
            .unwrap_err(),
            MF_E_UNSUPPORTED_BYTESTREAM_TYPE
        );

        // idx1 with out-of-range offset does not panic or overflow.
        let mut idx1 = Vec::new();
        idx1.extend_from_slice(b"00dc");
        idx1.extend_from_slice(&AVIIF_KEYFRAME.to_le_bytes());
        idx1.extend_from_slice(&u32::MAX.to_le_bytes());
        idx1.extend_from_slice(&4u32.to_le_bytes());
        let map = parse_idx1_keyframes(&idx1, 0, idx1.len(), &[0usize, usize::MAX - 2]);
        assert!(map.is_empty());
    }

    #[test]
    fn avi_malformed_fuzz_1000_iterations_no_panic() {
        let mut strl0 = make_strh(b"vids", b"H264", 1, 10, 1, 0);
        strl0.extend_from_slice(&make_bitmap_info(64, 64, 24, b"H264"));
        let mut hdrl = make_avih(64, 64, 100_000, 1, 1);
        hdrl.extend_from_slice(&riff_list(b"strl", &strl0));
        let movi = riff_list(b"movi", &riff_chunk(b"00dc", b"\x00\x00\x00\x01\x65abc"));
        let mut body = riff_list(b"hdrl", &hdrl);
        body.extend_from_slice(&movi);
        let mut seed = Vec::new();
        seed.extend_from_slice(b"RIFF");
        seed.extend_from_slice(&((4 + body.len()) as u32).to_le_bytes());
        seed.extend_from_slice(b"AVI ");
        seed.extend_from_slice(&body);

        let mut state: u64 = 0x5EED_0702_A710_0003;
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
                let mut v = Vec::with_capacity(len + 12);
                v.extend_from_slice(b"RIFF");
                v.extend_from_slice(&((4 + len) as u32).to_le_bytes());
                v.extend_from_slice(b"AVI ");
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
            if i % 5 == 0 && buf.len() > 12 {
                let new_len = (next_u64() as usize) % buf.len();
                buf.truncate(new_len);
            }

            let _ = parse_avi(&buf);
        }
    }
}
