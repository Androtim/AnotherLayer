//! Pure-Rust Ogg page/packet demuxer and native FLAC lossless audio decoder
//! for Media Foundation `IMFSourceReader`.
//!
//! Written strictly from public specifications (RFC 3533 Ogg, RFC 7845 Opus,
//! Xiph Vorbis I, Xiph Theora I, and RFC 9639 / Xiph FLAC) using Rust `std` only.

use crate::d3d12_com::{Guid, E_OUTOFMEMORY, S_OK};
use crate::mfplat_com::{
    MfAttributesStore, MF_AUDIO_FORMAT_FLOAT, MF_AUDIO_FORMAT_PCM, MF_E_INVALIDMEDIATYPE,
    MF_E_TOPO_CODEC_NOT_FOUND, MF_E_UNSUPPORTED_BYTESTREAM_TYPE, MF_MAX_BUFFER_BYTES,
    MF_MEDIA_TYPE_AUDIO, MF_MEDIA_TYPE_VIDEO, MF_MT_ALL_SAMPLES_INDEPENDENT,
    MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_BLOCK_ALIGNMENT,
    MF_MT_AUDIO_CHANNEL_MASK, MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND,
    MF_MT_COMPRESSED, MF_MT_FIXED_SIZE_SAMPLES, MF_MT_FRAME_RATE, MF_MT_FRAME_SIZE,
    MF_MT_INTERLACE_MODE, MF_MT_MAJOR_TYPE, MF_MT_PIXEL_ASPECT_RATIO, MF_MT_SAMPLE_SIZE,
    MF_MT_SUBTYPE, MF_MT_USER_DATA,
};
use crate::mfplat_demux::DemuxedSample;
use crate::mfplat_ebml::MF_AUDIO_FORMAT_OPUS;
use crate::mfplat_vorbis::{
    pack_vorbis_xiph_headers, VorbisHeaders, VorbisOutputFormat, VorbisSampleIndex,
};
use std::collections::BTreeMap;
use std::sync::Arc;

const MAX_FLAC_METADATA_BLOCKS: usize = 1024;
const MAX_FLAC_FRAMES: usize = 2_000_000;
const MAX_FLAC_TOTAL_DECODED_BYTES: usize = MF_MAX_BUFFER_BYTES;
const MAX_OGG_PAGES: usize = 2_000_000;
const MAX_OGG_PACKETS: usize = 500_000;
const MAX_OGG_STREAMS: usize = 64;
const MAX_OGG_PACKET_BYTES: usize = 16 * 1024 * 1024;
const MF_VIDEO_INTERLACE_PROGRESSIVE: u32 = 2;

/// `MFVideoFormat_Theora` (`4f454854-0000-0010-8000-00aa00389b71`, FourCC `THEO`).
pub const MF_VIDEO_FORMAT_THEORA: Guid = Guid::new(
    0x4F45_4854,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

/// Requested uncompressed PCM / IEEE float output format for decoded FLAC streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlacOutputFormat {
    Pcm16,
    Pcm32,
    Float32,
}

impl FlacOutputFormat {
    /// Default output format matching native FLAC sample bit depth.
    #[must_use]
    pub const fn default_for_bps(bits_per_sample: u16) -> Self {
        if bits_per_sample <= 16 {
            Self::Pcm16
        } else {
            Self::Pcm32
        }
    }

    /// Output bits per sample (`16` or `32`).
    #[must_use]
    pub const fn bits_per_sample(self) -> u16 {
        match self {
            Self::Pcm16 => 16,
            Self::Pcm32 | Self::Float32 => 32,
        }
    }

    /// Media Foundation audio subtype GUID (`MFAudioFormat_PCM` or `MFAudioFormat_Float`).
    #[must_use]
    pub const fn subtype_guid(self) -> Guid {
        match self {
            Self::Pcm16 | Self::Pcm32 => MF_AUDIO_FORMAT_PCM,
            Self::Float32 => MF_AUDIO_FORMAT_FLOAT,
        }
    }

    /// Validates an incoming `SetCurrentMediaType` attribute store against this FLAC stream.
    pub fn validate_media_type(
        store: &MfAttributesStore,
        expected_channels: u16,
        expected_sample_rate: u32,
    ) -> Result<Self, i32> {
        if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
            if major != MF_MEDIA_TYPE_AUDIO {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        if let Ok(ch) = store.get_u32(MF_MT_AUDIO_NUM_CHANNELS) {
            if ch != u32::from(expected_channels) {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        if let Ok(rate) = store.get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND) {
            if rate != expected_sample_rate {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        let subtype = store.get_guid(MF_MT_SUBTYPE).unwrap_or(MF_AUDIO_FORMAT_PCM);
        let bits = store.get_u32(MF_MT_AUDIO_BITS_PER_SAMPLE).ok();
        if subtype == MF_AUDIO_FORMAT_PCM {
            match bits {
                None | Some(16) => Ok(Self::Pcm16),
                Some(32) => Ok(Self::Pcm32),
                Some(_) => Err(MF_E_TOPO_CODEC_NOT_FOUND),
            }
        } else if subtype == MF_AUDIO_FORMAT_FLOAT {
            match bits {
                None | Some(32) => Ok(Self::Float32),
                Some(_) => Err(MF_E_INVALIDMEDIATYPE),
            }
        } else {
            Err(MF_E_TOPO_CODEC_NOT_FOUND)
        }
    }
}

/// Parsed FLAC `STREAMINFO` metadata block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlacStreamInfo {
    pub min_block_size: u16,
    pub max_block_size: u16,
    pub min_frame_size: u32,
    pub max_frame_size: u32,
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub total_samples: u64,
}

/// Single decoded FLAC audio frame in interleaved sign-extended `i32` sample order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedFlacFrame {
    pub start_sample: u64,
    pub sample_count: usize,
    pub timestamp_100ns: i64,
    pub duration_100ns: i64,
    pub interleaved_i32: Vec<i32>,
}

/// Parsed native FLAC stream (all metadata parsed and all audio frames decoded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedFlac {
    pub info: FlacStreamInfo,
    pub frames: Vec<DecodedFlacFrame>,
    pub total_decoded_samples: u64,
    pub duration_100ns: u64,
}

impl ParsedFlac {
    /// Populates an `IMFMediaType` attribute store for decoded PCM or float output.
    pub fn populate_media_type(&self, store: &MfAttributesStore, fmt: FlacOutputFormat) -> i32 {
        let bps = fmt.bits_per_sample();
        let block_align = self.info.channels.saturating_mul(bps / 8);
        let avg_bytes_per_sec = self.info.sample_rate.saturating_mul(u32::from(block_align));
        let channel_mask: u32 = match self.info.channels {
            1 => 0x4,
            2 => 0x3,
            3 => 0x7,
            4 => 0x33,
            5 => 0x37,
            6 => 0x3F,
            7 => 0x13F,
            8 => 0x63F,
            _ => 0,
        };
        for result in [
            store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
            store.set_guid(MF_MT_SUBTYPE, fmt.subtype_guid()),
            store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(self.info.channels)),
            store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, self.info.sample_rate),
            store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, u32::from(bps)),
            store.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, u32::from(block_align)),
            store.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, avg_bytes_per_sec),
            store.set_u32(MF_MT_COMPRESSED, 0),
            store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
            store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 1),
            store.set_u32(MF_MT_SAMPLE_SIZE, u32::from(block_align)),
        ] {
            if result != S_OK {
                return result;
            }
        }
        if channel_mask != 0 {
            let hr = store.set_u32(MF_MT_AUDIO_CHANNEL_MASK, channel_mask);
            if hr != S_OK {
                return hr;
            }
        }
        S_OK
    }

    /// Encodes frame `frame_idx` into little-endian interleaved PCM16, PCM32, or Float32 bytes.
    #[must_use]
    pub fn encode_frame_bytes(&self, frame_idx: usize, fmt: FlacOutputFormat) -> Vec<u8> {
        let Some(frame) = self.frames.get(frame_idx) else {
            return Vec::new();
        };
        let src_bps = u32::from(self.info.bits_per_sample).clamp(1, 32);
        match fmt {
            FlacOutputFormat::Pcm16 => {
                let mut out = Vec::with_capacity(frame.interleaved_i32.len() * 2);
                for &s in &frame.interleaved_i32 {
                    let v16 = if src_bps < 16 {
                        (i64::from(s) << (16 - src_bps))
                            .clamp(i64::from(i16::MIN), i64::from(i16::MAX))
                            as i16
                    } else if src_bps > 16 {
                        (s >> (src_bps - 16)).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
                    } else {
                        s.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
                    };
                    out.extend_from_slice(&v16.to_le_bytes());
                }
                out
            }
            FlacOutputFormat::Pcm32 => {
                let mut out = Vec::with_capacity(frame.interleaved_i32.len() * 4);
                for &s in &frame.interleaved_i32 {
                    let v32 = if src_bps < 32 {
                        (i64::from(s) << (32 - src_bps))
                            .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                            as i32
                    } else {
                        s
                    };
                    out.extend_from_slice(&v32.to_le_bytes());
                }
                out
            }
            FlacOutputFormat::Float32 => {
                let mut out = Vec::with_capacity(frame.interleaved_i32.len() * 4);
                let denom = (1u64 << (src_bps - 1)) as f64;
                for &s in &frame.interleaved_i32 {
                    let f = ((f64::from(s) / denom) as f32).clamp(-1.0, 1.0);
                    out.extend_from_slice(&f.to_le_bytes());
                }
                out
            }
        }
    }

    /// Finds the frame index containing `pos_100ns` using sample-accurate block counting.
    #[must_use]
    pub fn seek_frame(&self, pos_100ns: i64) -> usize {
        if self.frames.is_empty() || self.info.sample_rate == 0 {
            return 0;
        }
        if pos_100ns <= 0 {
            return 0;
        }
        if (pos_100ns as u64) >= self.duration_100ns {
            return self.frames.len();
        }
        let target_sample =
            ((pos_100ns as u128) * u128::from(self.info.sample_rate) / 10_000_000u128) as u64;
        if target_sample >= self.total_decoded_samples {
            return self.frames.len();
        }
        let mut lo = 0usize;
        let mut hi = self.frames.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let frame = &self.frames[mid];
            let frame_end = frame.start_sample.saturating_add(frame.sample_count as u64);
            if frame_end <= target_sample {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo.min(self.frames.len())
    }
}

/// Logical stream inside an Ogg container (`.ogg`, `.oga`, `.ogv`, `.opus`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OggStreamInfo {
    CompressedAudio {
        serial_number: u32,
        codec_id: &'static str,
        subtype: Guid,
        channels: u16,
        sample_rate: u32,
        pre_skip: u16,
        header_data: Vec<u8>,
        duration_100ns: u64,
        samples: Vec<DemuxedSample>,
    },
    CompressedVideo {
        serial_number: u32,
        codec_id: &'static str,
        subtype: Guid,
        width: u32,
        height: u32,
        fps_num: u32,
        fps_den: u32,
        kfgshift: u8,
        header_data: Vec<u8>,
        duration_100ns: u64,
        samples: Vec<DemuxedSample>,
    },
    FlacAudio {
        serial_number: u32,
        flac: ParsedFlac,
    },
    VorbisAudio {
        serial_number: u32,
        headers: Arc<VorbisHeaders>,
        user_data: Vec<u8>,
        duration_100ns: u64,
        total_samples: u64,
        samples: Vec<VorbisSampleIndex>,
    },
}

/// Output format update returned by `OggStreamInfo::validate_set_media_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OggMediaTypeUpdate {
    None,
    Flac(FlacOutputFormat),
    Vorbis(VorbisOutputFormat),
}

impl OggStreamInfo {
    /// Returns `true` if this logical stream carries video samples.
    #[must_use]
    pub const fn is_video(&self) -> bool {
        matches!(self, Self::CompressedVideo { .. })
    }

    /// Returns `true` if this logical stream carries audio samples.
    #[must_use]
    pub const fn is_audio(&self) -> bool {
        matches!(
            self,
            Self::CompressedAudio { .. } | Self::FlacAudio { .. } | Self::VorbisAudio { .. }
        )
    }

    /// Major Media Foundation type GUID (`MFMediaType_Video` or `MFMediaType_Audio`).
    #[must_use]
    pub const fn major_type(&self) -> Guid {
        match self {
            Self::CompressedVideo { .. } => MF_MEDIA_TYPE_VIDEO,
            Self::CompressedAudio { .. } | Self::FlacAudio { .. } | Self::VorbisAudio { .. } => {
                MF_MEDIA_TYPE_AUDIO
            }
        }
    }

    /// Media Foundation subtype GUID for this stream.
    #[must_use]
    pub const fn subtype(&self) -> Guid {
        match self {
            Self::CompressedAudio { subtype, .. } | Self::CompressedVideo { subtype, .. } => {
                *subtype
            }
            Self::FlacAudio { .. } => MF_AUDIO_FORMAT_PCM,
            Self::VorbisAudio { .. } => crate::mfplat_ebml::MF_AUDIO_FORMAT_VORBIS,
        }
    }

    /// Stream duration in 100-nanosecond units.
    #[must_use]
    pub const fn duration_100ns(&self) -> u64 {
        match self {
            Self::CompressedAudio { duration_100ns, .. }
            | Self::CompressedVideo { duration_100ns, .. }
            | Self::VorbisAudio { duration_100ns, .. } => *duration_100ns,
            Self::FlacAudio { flac, .. } => flac.duration_100ns,
        }
    }

    /// Number of readable samples/frames in this stream.
    #[must_use]
    pub fn sample_count(&self) -> usize {
        match self {
            Self::CompressedAudio { samples, .. } | Self::CompressedVideo { samples, .. } => {
                samples.len()
            }
            Self::FlacAudio { flac, .. } => flac.frames.len(),
            Self::VorbisAudio { samples, .. } => samples.len(),
        }
    }

    /// Timestamp of sample `cursor` in 100-nanosecond units, or `None` at EOS.
    #[must_use]
    pub fn sample_timestamp_100ns(&self, cursor: usize) -> Option<i64> {
        match self {
            Self::CompressedAudio { samples, .. } | Self::CompressedVideo { samples, .. } => {
                samples.get(cursor).map(|s| s.timestamp_100ns)
            }
            Self::FlacAudio { flac, .. } => flac.frames.get(cursor).map(|f| f.timestamp_100ns),
            Self::VorbisAudio { samples, .. } => samples.get(cursor).map(|s| s.timestamp_100ns),
        }
    }

    /// Populates an `IMFMediaType` attribute store for this Ogg logical stream.
    pub fn populate_media_type(
        &self,
        store: &MfAttributesStore,
        flac_fmt: FlacOutputFormat,
        vorbis_fmt: VorbisOutputFormat,
    ) -> i32 {
        match self {
            Self::CompressedAudio {
                subtype,
                channels,
                sample_rate,
                header_data,
                ..
            } => {
                for result in [
                    store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                    store.set_guid(MF_MT_SUBTYPE, *subtype),
                    store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(*channels)),
                    store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, *sample_rate),
                    store.set_u32(MF_MT_COMPRESSED, 1),
                    store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
                    store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 0),
                ] {
                    if result != S_OK {
                        return result;
                    }
                }
                if !header_data.is_empty() {
                    let hr = store.set_blob(MF_MT_USER_DATA, header_data);
                    if hr != S_OK {
                        return hr;
                    }
                }
                S_OK
            }
            Self::CompressedVideo {
                subtype,
                width,
                height,
                fps_num,
                fps_den,
                header_data,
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
                    store.set_u32(MF_MT_COMPRESSED, 1),
                    store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 0),
                    store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 0),
                ] {
                    if result != S_OK {
                        return result;
                    }
                }
                if !header_data.is_empty() {
                    let hr = store.set_blob(MF_MT_USER_DATA, header_data);
                    if hr != S_OK {
                        return hr;
                    }
                }
                S_OK
            }
            Self::FlacAudio { flac, .. } => flac.populate_media_type(store, flac_fmt),
            Self::VorbisAudio {
                headers, user_data, ..
            } => headers.populate_media_type(store, vorbis_fmt, user_data),
        }
    }

    /// Validates `SetCurrentMediaType` against this stream and returns any updated output format.
    pub fn validate_set_media_type(
        &self,
        store: &MfAttributesStore,
    ) -> Result<OggMediaTypeUpdate, i32> {
        match self {
            Self::CompressedAudio {
                subtype,
                channels,
                sample_rate,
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
                Ok(OggMediaTypeUpdate::None)
            }
            Self::CompressedVideo {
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
                Ok(OggMediaTypeUpdate::None)
            }
            Self::FlacAudio { flac, .. } => FlacOutputFormat::validate_media_type(
                store,
                flac.info.channels,
                flac.info.sample_rate,
            )
            .map(OggMediaTypeUpdate::Flac),
            Self::VorbisAudio { headers, .. } => VorbisOutputFormat::validate_media_type(
                store,
                headers.id.channels,
                headers.id.sample_rate,
            )
            .map(OggMediaTypeUpdate::Vorbis),
        }
    }

    /// Finds the target sample cursor for `pos_100ns` in this Ogg stream.
    #[must_use]
    pub fn seek_cursor(&self, pos_100ns: i64) -> usize {
        match self {
            Self::CompressedAudio {
                duration_100ns,
                samples,
                ..
            }
            | Self::CompressedVideo {
                duration_100ns,
                samples,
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
            Self::FlacAudio { flac, .. } => flac.seek_frame(pos_100ns),
            Self::VorbisAudio {
                headers,
                duration_100ns,
                total_samples,
                samples,
                ..
            } => {
                if samples.is_empty() || headers.id.sample_rate == 0 {
                    return 0;
                }
                if pos_100ns <= 0 {
                    return 0;
                }
                if *duration_100ns > 0 && (pos_100ns as u64) >= *duration_100ns {
                    return samples.len();
                }
                let target_sample = ((pos_100ns as u128) * u128::from(headers.id.sample_rate)
                    / 10_000_000u128) as u64;
                if target_sample >= *total_samples {
                    return samples.len();
                }
                let mut lo = 0usize;
                let mut hi = samples.len();
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let smp = &samples[mid];
                    let end = smp.start_sample.saturating_add(smp.sample_count as u64);
                    if end <= target_sample {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                lo.min(samples.len())
            }
        }
    }
}

/// Parsed Ogg container ready for `IMFSourceReader`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedOgg {
    pub packet_arena: Arc<Vec<u8>>,
    pub duration_100ns: u64,
    pub streams: Vec<OggStreamInfo>,
}

/// Returns `true` if `bytes` starts with the native FLAC stream magic (`fLaC`).
#[must_use]
pub fn is_flac_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[0..4] == b"fLaC"
}

/// Returns `true` if `bytes` starts with the Ogg capture pattern (`OggS`).
#[must_use]
pub fn is_ogg_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[0..4] == b"OggS"
}

// ---- CRC Helpers ----

/// FLAC header CRC-8 (polynomial `0x07`, init 0).
#[must_use]
pub fn flac_crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &b in data {
        crc ^= b;
        for _ in 0..8 {
            crc = if (crc & 0x80) != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// FLAC frame CRC-16 (polynomial `0x8005`, init 0).
#[must_use]
pub fn flac_crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &b in data {
        crc ^= u16::from(b) << 8;
        for _ in 0..8 {
            crc = if (crc & 0x8000) != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// Ogg page CRC-32 (RFC 3533 polynomial `0x04C11DB7`, init 0, checksum field zeroed).
#[must_use]
pub fn ogg_page_crc32(page_bytes: &[u8]) -> u32 {
    let mut crc = 0u32;
    for (idx, &byte) in page_bytes.iter().enumerate() {
        let b = if (22..26).contains(&idx) { 0 } else { byte };
        crc ^= u32::from(b) << 24;
        for _ in 0..8 {
            crc = if (crc & 0x8000_0000) != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

// ---- FLAC Bitstream Reader & Frame Decoder ----

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8, // 0..8, bits already consumed from data[byte_pos]
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], start_byte: usize) -> Self {
        Self {
            data,
            byte_pos: start_byte,
            bit_pos: 0,
        }
    }

    fn remaining_bits(&self) -> usize {
        if self.byte_pos >= self.data.len() {
            0
        } else {
            (self.data.len() - self.byte_pos)
                .saturating_mul(8)
                .saturating_sub(usize::from(self.bit_pos))
        }
    }

    fn read_bits(&mut self, n: u32) -> Result<u64, i32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 56 || (n as usize) > self.remaining_bits() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut acc = 0u64;
        let mut rem = n;
        while rem > 0 {
            let cur = self.data[self.byte_pos];
            let avail = 8 - u32::from(self.bit_pos);
            let take = rem.min(avail);
            let shift = avail - take;
            let mask = ((1u16 << take) - 1) as u8;
            let chunk = (cur >> shift) & mask;
            acc = (acc << take) | u64::from(chunk);
            self.bit_pos += take as u8;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
            rem -= take;
        }
        Ok(acc)
    }

    fn read_signed(&mut self, n: u32) -> Result<i64, i32> {
        if n == 0 || n > 33 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let raw = self.read_bits(n)?;
        let shift = 64 - n;
        Ok(((raw << shift) as i64) >> shift)
    }

    fn read_unary(&mut self) -> Result<u32, i32> {
        let mut zeros = 0u32;
        while self.byte_pos < self.data.len() {
            let cur = self.data[self.byte_pos] << self.bit_pos;
            let avail = 8 - u32::from(self.bit_pos);
            let lz = cur.leading_zeros().min(avail);
            zeros = zeros
                .checked_add(lz)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            if zeros > 1_048_576 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            if lz < avail {
                self.bit_pos += (lz as u8) + 1;
                if self.bit_pos == 8 {
                    self.bit_pos = 0;
                    self.byte_pos += 1;
                }
                return Ok(zeros);
            }
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
    }

    fn align_to_byte(&mut self) -> usize {
        if self.bit_pos > 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        self.byte_pos
    }
}

/// Parses a 34-byte FLAC `STREAMINFO` metadata payload.
pub fn parse_flac_streaminfo(block: &[u8]) -> Result<FlacStreamInfo, i32> {
    if block.len() < 34 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let min_block_size = u16::from_be_bytes([block[0], block[1]]);
    let max_block_size = u16::from_be_bytes([block[2], block[3]]);
    if min_block_size < 16 || max_block_size < min_block_size {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let min_frame_size =
        (u32::from(block[4]) << 16) | (u32::from(block[5]) << 8) | u32::from(block[6]);
    let max_frame_size =
        (u32::from(block[7]) << 16) | (u32::from(block[8]) << 8) | u32::from(block[9]);

    let packed = u64::from_be_bytes([
        block[10], block[11], block[12], block[13], block[14], block[15], block[16], block[17],
    ]);
    let sample_rate = ((packed >> 44) & 0xF_FFFF) as u32;
    let channels = (((packed >> 41) & 0x7) as u16) + 1;
    let bits_per_sample = (((packed >> 36) & 0x1F) as u16) + 1;
    let total_samples = packed & 0xF_FFFF_FFFF;

    if sample_rate == 0 || !(1..=8).contains(&channels) || !(4..=32).contains(&bits_per_sample) {
        return Err(MF_E_INVALIDMEDIATYPE);
    }

    Ok(FlacStreamInfo {
        min_block_size,
        max_block_size,
        min_frame_size,
        max_frame_size,
        sample_rate,
        channels,
        bits_per_sample,
        total_samples,
    })
}

fn read_flac_utf8_uint(bytes: &[u8], pos: usize) -> Result<(u64, usize), i32> {
    let b0 = *bytes.get(pos).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let (len, init): (usize, u64) = if b0 < 0x80 {
        return Ok((u64::from(b0), 1));
    } else if (0xC0..=0xDF).contains(&b0) {
        (2, u64::from(b0 & 0x1F))
    } else if (0xE0..=0xEF).contains(&b0) {
        (3, u64::from(b0 & 0x0F))
    } else if (0xF0..=0xF7).contains(&b0) {
        (4, u64::from(b0 & 0x07))
    } else if (0xF8..=0xFB).contains(&b0) {
        (5, u64::from(b0 & 0x03))
    } else if (0xFC..=0xFD).contains(&b0) {
        (6, u64::from(b0 & 0x01))
    } else if b0 == 0xFE {
        (7, 0)
    } else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    };

    let end = pos
        .checked_add(len)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let slice = bytes
        .get(pos..end)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let mut val = init;
    for &cont in &slice[1..] {
        if (cont & 0xC0) != 0x80 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        val = (val << 6) | u64::from(cont & 0x3F);
    }
    Ok((val, len))
}

fn decode_rice_residuals(
    br: &mut BitReader<'_>,
    block_size: usize,
    predictor_order: usize,
) -> Result<Vec<i64>, i32> {
    let coding_method = br.read_bits(2)?;
    let (param_bits, escape_code) = match coding_method {
        0 => (4u32, 15u64),
        1 => (5u32, 31u64),
        _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    };
    let partition_order = br.read_bits(4)? as u32;
    let num_partitions = 1usize
        .checked_shl(partition_order)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if block_size % num_partitions != 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let part_samples_base = block_size / num_partitions;
    if part_samples_base < predictor_order {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let expected_residuals = block_size - predictor_order;
    let mut residuals = Vec::with_capacity(expected_residuals);
    for p in 0..num_partitions {
        let count = if p == 0 {
            part_samples_base - predictor_order
        } else {
            part_samples_base
        };
        let param = br.read_bits(param_bits)?;
        if param == escape_code {
            let raw_bits = br.read_bits(5)? as u32;
            if raw_bits == 0 {
                residuals.resize(residuals.len() + count, 0);
            } else {
                for _ in 0..count {
                    residuals.push(br.read_signed(raw_bits)?);
                }
            }
        } else {
            let k = param as u32;
            for _ in 0..count {
                let q = u64::from(br.read_unary()?);
                let rem = br.read_bits(k)?;
                let folded = q
                    .checked_shl(k)
                    .map(|hi| hi | rem)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let signed = if (folded & 1) == 0 {
                    (folded >> 1) as i64
                } else {
                    -((folded >> 1) as i64) - 1
                };
                residuals.push(signed);
            }
        }
    }
    Ok(residuals)
}

fn decode_flac_subframe(
    br: &mut BitReader<'_>,
    block_size: usize,
    subframe_bps: u32,
) -> Result<Vec<i64>, i32> {
    if br.read_bits(1)? != 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let subframe_type = br.read_bits(6)? as u8;
    let has_wasted = br.read_bits(1)? != 0;
    let wasted_bits = if has_wasted {
        br.read_unary()?
            .checked_add(1)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
    } else {
        0
    };
    if wasted_bits >= subframe_bps {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let eff_bps = subframe_bps - wasted_bits;

    let mut samples = match subframe_type {
        // CONSTANT
        0 => {
            let val = br.read_signed(eff_bps)?;
            vec![val; block_size]
        }
        // VERBATIM
        1 => {
            let mut out = Vec::with_capacity(block_size);
            for _ in 0..block_size {
                out.push(br.read_signed(eff_bps)?);
            }
            out
        }
        // FIXED (order 0..=4)
        8..=12 => {
            let order = usize::from(subframe_type - 8);
            if block_size < order {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let mut out = Vec::with_capacity(block_size);
            for _ in 0..order {
                out.push(br.read_signed(eff_bps)?);
            }
            let residuals = decode_rice_residuals(br, block_size, order)?;
            for (idx, r) in residuals.into_iter().enumerate() {
                let i = order + idx;
                let pred = match order {
                    0 => 0,
                    1 => out[i - 1],
                    2 => 2i64.wrapping_mul(out[i - 1]).wrapping_sub(out[i - 2]),
                    3 => 3i64
                        .wrapping_mul(out[i - 1].wrapping_sub(out[i - 2]))
                        .wrapping_add(out[i - 3]),
                    4 => 4i64
                        .wrapping_mul(out[i - 1])
                        .wrapping_sub(6i64.wrapping_mul(out[i - 2]))
                        .wrapping_add(4i64.wrapping_mul(out[i - 3]))
                        .wrapping_sub(out[i - 4]),
                    _ => unreachable!(),
                };
                out.push(pred.wrapping_add(r));
            }
            out
        }
        // LPC (order 1..=32)
        32..=63 => {
            let order = usize::from(subframe_type - 32) + 1;
            if block_size < order {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let mut out = Vec::with_capacity(block_size);
            for _ in 0..order {
                out.push(br.read_signed(eff_bps)?);
            }
            let qlp_prec_minus_1 = br.read_bits(4)? as u32;
            if qlp_prec_minus_1 == 15 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let qlp_prec = qlp_prec_minus_1 + 1;
            let quant_shift = br.read_signed(5)?;
            if quant_shift < 0 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let shift = quant_shift as u32;
            let mut coeffs = Vec::with_capacity(order);
            for _ in 0..order {
                coeffs.push(br.read_signed(qlp_prec)?);
            }
            let residuals = decode_rice_residuals(br, block_size, order)?;
            for (idx, r) in residuals.into_iter().enumerate() {
                let i = order + idx;
                let mut sum: i64 = 0;
                for (j, &c) in coeffs.iter().enumerate() {
                    sum = sum.wrapping_add(c.wrapping_mul(out[i - 1 - j]));
                }
                let pred = if shift < 64 { sum >> shift } else { 0 };
                out.push(pred.wrapping_add(r));
            }
            out
        }
        _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    };

    if wasted_bits > 0 {
        for s in &mut samples {
            *s = s.wrapping_shl(wasted_bits);
        }
    }
    Ok(samples)
}

/// Decodes one FLAC audio frame starting at `bytes[frame_start..]` and returns `(frame, bytes_consumed)`.
pub fn decode_flac_frame(
    bytes: &[u8],
    frame_start: usize,
    info: &FlacStreamInfo,
    running_sample_pos: u64,
) -> Result<(DecodedFlacFrame, usize), i32> {
    if info.sample_rate == 0
        || !(1..=8).contains(&info.channels)
        || !(4..=32).contains(&info.bits_per_sample)
    {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let hdr_end = frame_start
        .checked_add(4)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let hdr = bytes
        .get(frame_start..hdr_end)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let (b0, b1, b2, b3) = (hdr[0], hdr[1], hdr[2], hdr[3]);

    if b0 != 0xFF || (b1 & 0xFE) != 0xF8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    if (b3 & 0x01) != 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let block_size_code = (b2 >> 4) & 0x0F;
    let sample_rate_code = b2 & 0x0F;
    let channel_assign = (b3 >> 4) & 0x0F;
    let sample_size_code = (b3 >> 1) & 0x07;

    let mut pos = hdr_end;
    let (_coded_number, utf8_len) = read_flac_utf8_uint(bytes, pos)?;
    pos += utf8_len;

    let block_size: usize = match block_size_code {
        0 => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
        1 => 192,
        2..=5 => 576usize << (block_size_code - 2),
        6 => {
            let v = *bytes.get(pos).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            pos += 1;
            usize::from(v) + 1
        }
        7 => {
            let hi = *bytes.get(pos).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let lo = *bytes.get(pos + 1).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            pos += 2;
            usize::from(u16::from_be_bytes([hi, lo])) + 1
        }
        8..=15 => 256usize << (block_size_code - 8),
        _ => unreachable!(),
    };

    let frame_sample_rate: u32 = match sample_rate_code {
        0 => info.sample_rate,
        1 => 88_200,
        2 => 176_400,
        3 => 192_000,
        4 => 8_000,
        5 => 16_000,
        6 => 22_050,
        7 => 24_000,
        8 => 32_000,
        9 => 44_100,
        10 => 48_000,
        11 => 96_000,
        12 => {
            let v = *bytes.get(pos).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            pos += 1;
            u32::from(v) * 1000
        }
        13 => {
            let hi = *bytes.get(pos).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let lo = *bytes.get(pos + 1).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            pos += 2;
            u32::from(u16::from_be_bytes([hi, lo]))
        }
        14 => {
            let hi = *bytes.get(pos).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let lo = *bytes.get(pos + 1).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            pos += 2;
            u32::from(u16::from_be_bytes([hi, lo])) * 10
        }
        _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    };
    if frame_sample_rate == 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let expected_crc8 = *bytes.get(pos).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if flac_crc8(&bytes[frame_start..pos]) != expected_crc8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    pos += 1;

    let frame_channels: u16 = match channel_assign {
        0..=7 => u16::from(channel_assign) + 1,
        8..=10 => 2,
        _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    };
    if frame_channels != info.channels {
        return Err(MF_E_INVALIDMEDIATYPE);
    }

    let frame_bps: u32 = match sample_size_code {
        0 => u32::from(info.bits_per_sample),
        1 => 8,
        2 => 12,
        4 => 16,
        5 => 20,
        6 => 24,
        7 => 32,
        _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    };

    let mut br = BitReader::new(bytes, pos);
    let mut chan_bufs: Vec<Vec<i64>> = Vec::with_capacity(usize::from(frame_channels));
    for ch in 0..usize::from(frame_channels) {
        let is_side_extra = (channel_assign == 8 && ch == 1)
            || (channel_assign == 9 && ch == 0)
            || (channel_assign == 10 && ch == 1);
        let sub_bps = frame_bps + u32::from(is_side_extra);
        chan_bufs.push(decode_flac_subframe(&mut br, block_size, sub_bps)?);
    }

    let footer_pos = br.align_to_byte();
    let frame_end = footer_pos
        .checked_add(2)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let crc_bytes = bytes
        .get(footer_pos..frame_end)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let expected_crc16 = u16::from_be_bytes([crc_bytes[0], crc_bytes[1]]);
    if flac_crc16(&bytes[frame_start..footer_pos]) != expected_crc16 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    // Stereo channel decorrelation.
    if channel_assign == 8 {
        let (left_slice, side_slice) = chan_bufs.split_at_mut(1);
        for (l, s) in left_slice[0].iter().zip(side_slice[0].iter_mut()) {
            *s = l.wrapping_sub(*s);
        }
    } else if channel_assign == 9 {
        let (side_slice, right_slice) = chan_bufs.split_at_mut(1);
        for (s, r) in side_slice[0].iter_mut().zip(right_slice[0].iter()) {
            *s = r.wrapping_add(*s);
        }
    } else if channel_assign == 10 {
        let (mid_slice, side_slice) = chan_bufs.split_at_mut(1);
        for (m, s) in mid_slice[0].iter_mut().zip(side_slice[0].iter_mut()) {
            let side = i128::from(*s);
            let mid = (i128::from(*m) << 1) | (side & 1);
            *m = ((mid + side) >> 1).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
            *s = ((mid - side) >> 1).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        }
    }

    let total_scalars = block_size
        .checked_mul(usize::from(frame_channels))
        .ok_or(E_OUTOFMEMORY)?;
    let mut interleaved_i32 = Vec::with_capacity(total_scalars);
    for sample_idx in 0..block_size {
        for ch_buf in &chan_bufs {
            interleaved_i32
                .push(ch_buf[sample_idx].clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32);
        }
    }

    let timestamp_100ns = (((u128::from(running_sample_pos) * 10_000_000u128)
        / u128::from(info.sample_rate))
    .min(i64::MAX as u128)) as i64;
    let duration_100ns = (((u128::from(block_size as u64) * 10_000_000u128)
        / u128::from(info.sample_rate))
    .min(i64::MAX as u128)) as i64;

    Ok((
        DecodedFlacFrame {
            start_sample: running_sample_pos,
            sample_count: block_size,
            timestamp_100ns,
            duration_100ns,
            interleaved_i32,
        },
        frame_end - frame_start,
    ))
}

/// Parses and decodes a native `.flac` byte stream (`fLaC` magic).
pub fn parse_flac(bytes: &[u8]) -> Result<ParsedFlac, i32> {
    if bytes.len() > MF_MAX_BUFFER_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    if !is_flac_bytes(bytes) {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut pos = 4usize;
    let mut streaminfo: Option<FlacStreamInfo> = None;
    for block_idx in 0..MAX_FLAC_METADATA_BLOCKS {
        let hdr_end = pos.checked_add(4).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let hdr = bytes
            .get(pos..hdr_end)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let is_last = (hdr[0] & 0x80) != 0;
        let block_type = hdr[0] & 0x7F;
        if block_type == 127 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let block_len =
            (usize::from(hdr[1]) << 16) | (usize::from(hdr[2]) << 8) | usize::from(hdr[3]);
        pos += 4;
        let block_end = pos
            .checked_add(block_len)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let payload = bytes
            .get(pos..block_end)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if block_idx == 0 {
            if block_type != 0 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            streaminfo = Some(parse_flac_streaminfo(payload)?);
        }
        pos = block_end;
        if is_last {
            break;
        }
        if block_idx + 1 == MAX_FLAC_METADATA_BLOCKS {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
    }

    let info = streaminfo.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let mut frames = Vec::new();
    let mut running_samples = 0u64;
    let mut decoded_bytes = 0usize;

    while pos < bytes.len() {
        if frames.len() >= MAX_FLAC_FRAMES {
            return Err(E_OUTOFMEMORY);
        }
        let (frame, consumed) = decode_flac_frame(bytes, pos, &info, running_samples)?;
        if consumed == 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        decoded_bytes = decoded_bytes
            .checked_add(frame.interleaved_i32.len() * 4)
            .ok_or(E_OUTOFMEMORY)?;
        if decoded_bytes > MAX_FLAC_TOTAL_DECODED_BYTES {
            return Err(E_OUTOFMEMORY);
        }
        running_samples = running_samples.saturating_add(frame.sample_count as u64);
        frames.push(frame);
        pos += consumed;
    }

    if frames.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let total_samples = if info.total_samples > 0 {
        info.total_samples.max(running_samples)
    } else {
        running_samples
    };
    let duration_100ns = ((u128::from(total_samples) * 10_000_000u128)
        / u128::from(info.sample_rate))
    .min(u128::from(u64::MAX)) as u64;

    Ok(ParsedFlac {
        info,
        frames,
        total_decoded_samples: running_samples,
        duration_100ns,
    })
}

// ---- Ogg Page / Packet Demuxer ----

#[derive(Debug)]
struct OggLogicalAccum {
    serial_number: u32,
    eos_seen: bool,
    in_progress: Vec<u8>,
    completed_packets: Vec<(Vec<u8>, Option<u64>)>,
}

fn opus_packet_samples_48k(pkt: &[u8]) -> u64 {
    let Some(&toc) = pkt.first() else {
        return 960;
    };
    let config = toc >> 3;
    let frame_samples: u64 = match config {
        16 | 20 | 24 | 28 => 120,                       // 2.5 ms
        17 | 21 | 25 | 29 => 240,                       // 5 ms
        0 | 4 | 8 | 12 | 14 | 18 | 22 | 26 | 30 => 480, // 10 ms
        1 | 5 | 9 | 13 | 15 | 19 | 23 | 27 | 31 => 960, // 20 ms
        2 | 6 | 10 => 1920,                             // 40 ms
        3 | 7 | 11 => 2880,                             // 60 ms
        _ => 960,
    };
    let code = toc & 0x03;
    let frame_count: u64 = match code {
        0 => 1,
        1 | 2 => 2,
        3 => u64::from(pkt.get(1).copied().unwrap_or(1) & 0x3F).max(1),
        _ => 1,
    };
    frame_samples.saturating_mul(frame_count)
}

fn parse_ogg_flac_stream(
    serial_number: u32,
    packets: &[(Vec<u8>, Option<u64>)],
) -> Result<OggStreamInfo, i32> {
    let (id_pkt, _) = packets.first().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    // Mapping v1.0: "\x7fFLAC" (5) + maj (1) + min (1) + hdr_cnt (2) + "fLaC" (4) + block_hdr (4) + STREAMINFO (34)
    if id_pkt.len() < 51
        || &id_pkt[0..5] != b"\x7fFLAC"
        || id_pkt[5] != 1
        || &id_pkt[9..13] != b"fLaC"
    {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let declared_headers = u16::from_be_bytes([id_pkt[7], id_pkt[8]]) as usize;
    let first_hdr = &id_pkt[13..17];
    let mut is_last = (first_hdr[0] & 0x80) != 0;
    let first_type = first_hdr[0] & 0x7F;
    let first_len = (usize::from(first_hdr[1]) << 16)
        | (usize::from(first_hdr[2]) << 8)
        | usize::from(first_hdr[3]);
    if first_type != 0
        || first_len < 34
        || 17usize
            .checked_add(first_len)
            .map_or(true, |end| id_pkt.len() < end)
    {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let info = parse_flac_streaminfo(&id_pkt[17..17 + first_len])?;

    let mut pkt_idx = 1usize;
    let mut meta_blocks = 1usize;
    while !is_last && pkt_idx < packets.len() {
        if meta_blocks >= MAX_FLAC_METADATA_BLOCKS {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if declared_headers > 0 && pkt_idx > declared_headers {
            break;
        }
        let meta = &packets[pkt_idx].0;
        if meta.len() < 4 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        is_last = (meta[0] & 0x80) != 0;
        pkt_idx += 1;
        meta_blocks += 1;
    }

    let mut frames = Vec::new();
    let mut running_samples = 0u64;
    let mut decoded_bytes = 0usize;
    for (pkt, _) in &packets[pkt_idx..] {
        if pkt.is_empty() {
            continue;
        }
        if frames.len() >= MAX_FLAC_FRAMES {
            return Err(E_OUTOFMEMORY);
        }
        let (frame, consumed) = decode_flac_frame(pkt, 0, &info, running_samples)?;
        if consumed != pkt.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        decoded_bytes = decoded_bytes
            .checked_add(frame.interleaved_i32.len() * 4)
            .ok_or(E_OUTOFMEMORY)?;
        if decoded_bytes > MAX_FLAC_TOTAL_DECODED_BYTES {
            return Err(E_OUTOFMEMORY);
        }
        running_samples = running_samples.saturating_add(frame.sample_count as u64);
        frames.push(frame);
    }

    if frames.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let total_samples = if info.total_samples > 0 {
        info.total_samples.max(running_samples)
    } else {
        running_samples
    };
    let duration_100ns = ((u128::from(total_samples) * 10_000_000u128)
        / u128::from(info.sample_rate))
    .min(u128::from(u64::MAX)) as u64;

    Ok(OggStreamInfo::FlacAudio {
        serial_number,
        flac: ParsedFlac {
            info,
            frames,
            total_decoded_samples: running_samples,
            duration_100ns,
        },
    })
}

/// Parses an Ogg container (`.ogg`, `.oga`, `.ogv`, `.opus`) into logical streams and packet arena.
pub fn parse_ogg(bytes: &[u8]) -> Result<ParsedOgg, i32> {
    if bytes.len() > MF_MAX_BUFFER_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    if !is_ogg_bytes(bytes) {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut pos = 0usize;
    let mut page_count = 0usize;
    let mut total_packets = 0usize;
    let mut stream_order: Vec<u32> = Vec::new();
    let mut accum_map: BTreeMap<u32, OggLogicalAccum> = BTreeMap::new();

    while pos < bytes.len() {
        if page_count >= MAX_OGG_PAGES {
            return Err(E_OUTOFMEMORY);
        }
        page_count += 1;

        let hdr_end = pos
            .checked_add(27)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let hdr = bytes
            .get(pos..hdr_end)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if &hdr[0..4] != b"OggS" || hdr[4] != 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let flags = hdr[5];
        let is_continued = (flags & 0x01) != 0;
        let is_bos = (flags & 0x02) != 0;
        let is_eos = (flags & 0x04) != 0;
        let granule_raw = u64::from_le_bytes([
            hdr[6], hdr[7], hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13],
        ]);
        let serial = u32::from_le_bytes([hdr[14], hdr[15], hdr[16], hdr[17]]);
        let expected_crc = u32::from_le_bytes([hdr[22], hdr[23], hdr[24], hdr[25]]);
        let page_segments = usize::from(hdr[26]);

        let seg_start = pos + 27;
        let seg_end = seg_start
            .checked_add(page_segments)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let seg_table = bytes
            .get(seg_start..seg_end)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let body_len: usize = seg_table.iter().map(|&s| usize::from(s)).sum();
        let page_end = seg_end
            .checked_add(body_len)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if page_end > bytes.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if ogg_page_crc32(&bytes[pos..page_end]) != expected_crc {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        if !accum_map.contains_key(&serial) {
            if !is_bos || accum_map.len() >= MAX_OGG_STREAMS {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            stream_order.push(serial);
            accum_map.insert(
                serial,
                OggLogicalAccum {
                    serial_number: serial,
                    eos_seen: false,
                    in_progress: Vec::new(),
                    completed_packets: Vec::new(),
                },
            );
        }
        let accum = accum_map
            .get_mut(&serial)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if is_continued && accum.in_progress.is_empty() && accum.completed_packets.is_empty() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if !is_continued && !accum.in_progress.is_empty() {
            // Unterminated previous packet when next page isn't marked continued.
            accum.in_progress.clear();
        }

        let mut body_pos = seg_end;
        let start_completed = accum.completed_packets.len();
        for &seg_len in seg_table {
            let n = usize::from(seg_len);
            if accum.in_progress.len().saturating_add(n) > MAX_OGG_PACKET_BYTES {
                return Err(E_OUTOFMEMORY);
            }
            accum
                .in_progress
                .extend_from_slice(&bytes[body_pos..body_pos + n]);
            body_pos += n;
            if seg_len < 255 {
                if total_packets >= MAX_OGG_PACKETS {
                    return Err(E_OUTOFMEMORY);
                }
                total_packets += 1;
                let pkt = std::mem::take(&mut accum.in_progress);
                accum.completed_packets.push((pkt, None));
            }
        }
        if granule_raw != u64::MAX && accum.completed_packets.len() > start_completed {
            if let Some(last) = accum.completed_packets.last_mut() {
                last.1 = Some(granule_raw);
            }
        }
        if is_eos {
            accum.eos_seen = true;
        }
        pos = page_end;
    }

    if stream_order.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut packet_arena = Vec::new();
    let mut streams = Vec::with_capacity(stream_order.len());
    let mut max_duration_100ns = 0u64;

    for serial in stream_order {
        let accum = accum_map
            .remove(&serial)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let packets = accum.completed_packets;
        let (first_pkt, _) = packets.first().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;

        if first_pkt.starts_with(b"\x7fFLAC") {
            let stream = parse_ogg_flac_stream(accum.serial_number, &packets)?;
            max_duration_100ns = max_duration_100ns.max(stream.duration_100ns());
            streams.push(stream);
            continue;
        }

        if first_pkt.starts_with(b"OpusHead") {
            if first_pkt.len() < 19
                || (first_pkt[8] & 0xF0) != 0
                || first_pkt[9] == 0
                || first_pkt[9] > 8
            {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let channels = u16::from(first_pkt[9]);
            let pre_skip = u16::from_le_bytes([first_pkt[10], first_pkt[11]]);
            let sample_rate = 48_000u32;
            let header_data = first_pkt.clone();

            let mut idx = 1usize;
            if packets
                .get(idx)
                .is_some_and(|(p, _)| p.starts_with(b"OpusTags"))
            {
                idx += 1;
            }
            let audio_pkts = &packets[idx..];
            let mut running_48k = 0u64;
            let mut samples = Vec::with_capacity(audio_pkts.len());
            for (pkt, gran) in audio_pkts {
                let pkt_samples = opus_packet_samples_48k(pkt);
                let end_48k = gran.unwrap_or_else(|| running_48k.saturating_add(pkt_samples));
                let start_48k = end_48k.saturating_sub(pkt_samples).max(running_48k);
                let adj_start = start_48k.saturating_sub(u64::from(pre_skip));
                let ts = (((u128::from(adj_start) * 10_000_000u128) / 48_000u128)
                    .min(i64::MAX as u128)) as i64;
                let dur = (((u128::from(pkt_samples) * 10_000_000u128) / 48_000u128)
                    .min(i64::MAX as u128)) as i64;
                let offset = packet_arena.len();
                if offset.saturating_add(pkt.len()) > MF_MAX_BUFFER_BYTES {
                    return Err(E_OUTOFMEMORY);
                }
                packet_arena.extend_from_slice(pkt);
                samples.push(DemuxedSample {
                    offset,
                    size: pkt.len(),
                    timestamp_100ns: ts,
                    duration_100ns: dur,
                    is_keyframe: true,
                });
                running_48k = end_48k;
            }
            let effective_48k = running_48k.saturating_sub(u64::from(pre_skip));
            let duration_100ns = ((u128::from(effective_48k) * 10_000_000u128) / 48_000u128)
                .min(u128::from(u64::MAX)) as u64;
            max_duration_100ns = max_duration_100ns.max(duration_100ns);
            streams.push(OggStreamInfo::CompressedAudio {
                serial_number: accum.serial_number,
                codec_id: "A_OPUS",
                subtype: MF_AUDIO_FORMAT_OPUS,
                channels,
                sample_rate,
                pre_skip,
                header_data,
                duration_100ns,
                samples,
            });
            continue;
        }

        if first_pkt.starts_with(b"\x01vorbis") {
            if packets.len() < 3 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let headers = Arc::new(VorbisHeaders::parse(
                &packets[0].0,
                &packets[1].0,
                &packets[2].0,
            )?);
            let user_data = pack_vorbis_xiph_headers(&packets[0].0, &packets[1].0, &packets[2].0)?;
            let sample_rate = headers.id.sample_rate;
            let audio_pkts = &packets[3..];
            let mut running_samples = 0u64;
            let mut prev_n: Option<usize> = None;
            let mut samples = Vec::with_capacity(audio_pkts.len());
            for (pkt, gran) in audio_pkts {
                let cur_n = headers
                    .packet_blocksize(pkt)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let raw_count = match prev_n {
                    None => 0usize,
                    Some(pn) => pn / 4 + cur_n / 4,
                };
                let actual_count = if raw_count > 0 {
                    if let Some(g) = gran {
                        if *g >= running_samples {
                            (*g - running_samples).min(raw_count as u64) as usize
                        } else {
                            0
                        }
                    } else {
                        raw_count
                    }
                } else {
                    0
                };
                let ts = (((u128::from(running_samples) * 10_000_000u128)
                    / u128::from(sample_rate))
                .min(i64::MAX as u128)) as i64;
                let dur = (((u128::from(actual_count as u64) * 10_000_000u128)
                    / u128::from(sample_rate))
                .min(i64::MAX as u128)) as i64;
                let offset = packet_arena.len();
                if offset.saturating_add(pkt.len()) > MF_MAX_BUFFER_BYTES {
                    return Err(E_OUTOFMEMORY);
                }
                packet_arena.extend_from_slice(pkt);
                samples.push(VorbisSampleIndex {
                    offset,
                    size: pkt.len(),
                    start_sample: running_samples,
                    sample_count: actual_count,
                    timestamp_100ns: ts,
                    duration_100ns: dur,
                });
                running_samples = running_samples.saturating_add(actual_count as u64);
                prev_n = Some(cur_n);
            }
            let duration_100ns = (((u128::from(running_samples) * 10_000_000u128)
                / u128::from(sample_rate))
            .min(u64::MAX as u128)) as u64;
            max_duration_100ns = max_duration_100ns.max(duration_100ns);
            streams.push(OggStreamInfo::VorbisAudio {
                serial_number: accum.serial_number,
                headers,
                user_data,
                duration_100ns,
                total_samples: running_samples,
                samples,
            });
            continue;
        }

        if first_pkt.starts_with(b"\x80theora") {
            if first_pkt.len() < 42 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let pic_w = (u32::from(first_pkt[14]) << 16)
                | (u32::from(first_pkt[15]) << 8)
                | u32::from(first_pkt[16]);
            let pic_h = (u32::from(first_pkt[17]) << 16)
                | (u32::from(first_pkt[18]) << 8)
                | u32::from(first_pkt[19]);
            let fps_num =
                u32::from_be_bytes([first_pkt[22], first_pkt[23], first_pkt[24], first_pkt[25]]);
            let fps_den =
                u32::from_be_bytes([first_pkt[26], first_pkt[27], first_pkt[28], first_pkt[29]]);
            if pic_w == 0 || pic_h == 0 || fps_num == 0 || fps_den == 0 {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
            let kfgshift = ((first_pkt[40] & 0x03) << 3) | ((first_pkt[41] >> 5) & 0x07);
            let header_data = first_pkt.clone();
            let mut idx = 1usize;
            while idx < packets.len()
                && idx <= 2
                && (packets[idx].0.starts_with(b"\x81theora")
                    || packets[idx].0.starts_with(b"\x82theora"))
            {
                idx += 1;
            }
            let video_pkts = &packets[idx..];
            let frame_dur_100ns =
                ((u128::from(fps_den) * 10_000_000u128) / u128::from(fps_num)) as i64;
            let mut running_frames = 0u64;
            let mut samples = Vec::with_capacity(video_pkts.len());
            for (pkt, gran) in video_pkts {
                let is_keyframe = pkt
                    .first()
                    .is_some_and(|&b| (b & 0x80) == 0 && (b & 0x40) == 0);
                let frame_idx = if let Some(g) = gran {
                    let kf = g >> kfgshift;
                    let inter = g & ((1u64 << kfgshift) - 1);
                    kf.saturating_add(inter).saturating_sub(1)
                } else {
                    running_frames
                };
                let ts = (((u128::from(frame_idx) * u128::from(fps_den) * 10_000_000u128)
                    / u128::from(fps_num))
                .min(i64::MAX as u128)) as i64;
                let offset = packet_arena.len();
                if offset.saturating_add(pkt.len()) > MF_MAX_BUFFER_BYTES {
                    return Err(E_OUTOFMEMORY);
                }
                packet_arena.extend_from_slice(pkt);
                samples.push(DemuxedSample {
                    offset,
                    size: pkt.len(),
                    timestamp_100ns: ts,
                    duration_100ns: frame_dur_100ns,
                    is_keyframe,
                });
                running_frames = frame_idx.saturating_add(1);
            }
            let duration_100ns =
                (((u128::from(running_frames) * u128::from(fps_den) * 10_000_000u128)
                    / u128::from(fps_num))
                .min(u64::MAX as u128)) as u64;
            max_duration_100ns = max_duration_100ns.max(duration_100ns);
            streams.push(OggStreamInfo::CompressedVideo {
                serial_number: accum.serial_number,
                codec_id: "V_THEORA",
                subtype: MF_VIDEO_FORMAT_THEORA,
                width: pic_w,
                height: pic_h,
                fps_num,
                fps_den,
                kfgshift,
                header_data,
                duration_100ns,
                samples,
            });
            continue;
        }

        return Err(MF_E_TOPO_CODEC_NOT_FOUND);
    }

    Ok(ParsedOgg {
        packet_arena: Arc::new(packet_arena),
        duration_100ns: max_duration_100ns,
        streams,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct BitWriter {
        bytes: Vec<u8>,
        cur_byte: u8,
        bit_pos: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur_byte: 0,
                bit_pos: 0,
            }
        }

        fn write_bits(&mut self, val: u64, n: u32) {
            for i in (0..n).rev() {
                let bit = ((val >> i) & 1) as u8;
                self.cur_byte = (self.cur_byte << 1) | bit;
                self.bit_pos += 1;
                if self.bit_pos == 8 {
                    self.bytes.push(self.cur_byte);
                    self.cur_byte = 0;
                    self.bit_pos = 0;
                }
            }
        }

        fn write_signed(&mut self, val: i64, n: u32) {
            let mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
            self.write_bits((val as u64) & mask, n);
        }

        fn write_unary(&mut self, zeros: u32) {
            for _ in 0..zeros {
                self.write_bits(0, 1);
            }
            self.write_bits(1, 1);
        }

        fn write_rice(&mut self, residual: i64, k: u32) {
            let folded: u64 = if residual >= 0 {
                (residual as u64) << 1
            } else {
                (((-residual - 1) as u64) << 1) | 1
            };
            let q = (folded >> k) as u32;
            let rem = folded & ((1u64 << k) - 1);
            self.write_unary(q);
            self.write_bits(rem, k);
        }

        fn finish_aligned(mut self) -> Vec<u8> {
            if self.bit_pos > 0 {
                self.cur_byte <<= 8 - self.bit_pos;
                self.bytes.push(self.cur_byte);
            }
            self.bytes
        }
    }

    fn build_streaminfo_block(
        min_bs: u16,
        max_bs: u16,
        sample_rate: u32,
        channels: u16,
        bps: u16,
        total_samples: u64,
    ) -> Vec<u8> {
        let mut out = vec![0u8; 34];
        out[0..2].copy_from_slice(&min_bs.to_be_bytes());
        out[2..4].copy_from_slice(&max_bs.to_be_bytes());
        let packed = (u64::from(sample_rate) << 44)
            | (u64::from(channels - 1) << 41)
            | (u64::from(bps - 1) << 36)
            | (total_samples & 0xF_FFFF_FFFF);
        out[10..18].copy_from_slice(&packed.to_be_bytes());
        out
    }

    fn build_flac_frame_header(
        frame_num: u64,
        block_size: usize,
        sample_rate: u32,
        channel_assign: u8,
        bps: u16,
    ) -> Vec<u8> {
        let mut hdr = Vec::new();
        hdr.push(0xFF);
        hdr.push(0xF8);
        let bs_code: u8 = match block_size {
            192 => 1,
            576 => 2,
            1152 => 3,
            2304 => 4,
            4608 => 5,
            256 => 8,
            512 => 9,
            1024 => 10,
            2048 => 11,
            4096 => 12,
            8192 => 13,
            16384 => 14,
            32768 => 15,
            n if n <= 256 => 6,
            _ => 7,
        };
        let sr_code: u8 = match sample_rate {
            44_100 => 9,
            48_000 => 10,
            _ => 0,
        };
        hdr.push((bs_code << 4) | sr_code);
        let bps_code: u8 = match bps {
            8 => 1,
            12 => 2,
            16 => 4,
            20 => 5,
            24 => 6,
            32 => 7,
            _ => 0,
        };
        hdr.push((channel_assign << 4) | (bps_code << 1));
        assert!(
            frame_num < 128,
            "test helper supports single-byte frame number"
        );
        hdr.push(frame_num as u8);
        if bs_code == 6 {
            hdr.push((block_size - 1) as u8);
        } else if bs_code == 7 {
            hdr.extend_from_slice(&((block_size - 1) as u16).to_be_bytes());
        }
        let crc = flac_crc8(&hdr);
        hdr.push(crc);
        hdr
    }

    fn finalize_flac_frame(mut hdr: Vec<u8>, body_bits: BitWriter) -> Vec<u8> {
        hdr.extend_from_slice(&body_bits.finish_aligned());
        let crc16 = flac_crc16(&hdr);
        hdr.extend_from_slice(&crc16.to_be_bytes());
        hdr
    }

    fn build_ogg_page(
        flags: u8,
        granule: u64,
        serial: u32,
        seq: u32,
        packets: &[&[u8]],
    ) -> Vec<u8> {
        let mut segs = Vec::new();
        let mut body = Vec::new();
        for pkt in packets {
            let mut rem = pkt.len();
            while rem >= 255 {
                segs.push(255u8);
                rem -= 255;
            }
            segs.push(rem as u8);
            body.extend_from_slice(pkt);
        }
        let mut page = Vec::with_capacity(27 + segs.len() + body.len());
        page.extend_from_slice(b"OggS");
        page.push(0);
        page.push(flags);
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&serial.to_le_bytes());
        page.extend_from_slice(&seq.to_le_bytes());
        page.extend_from_slice(&0u32.to_le_bytes());
        page.push(segs.len() as u8);
        page.extend_from_slice(&segs);
        page.extend_from_slice(&body);
        let crc = ogg_page_crc32(&page);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        page
    }

    #[test]
    fn flac_decodes_constant_verbatim_fixed_lpc_and_stereo_modes() {
        let block_size = 16usize;
        let sample_rate = 48_000u32;
        let si = build_streaminfo_block(16, 16, sample_rate, 2, 16, 64);

        let mut flac = Vec::new();
        flac.extend_from_slice(b"fLaC");
        // Metadata block 0: STREAMINFO (not last)
        flac.push(0x00);
        flac.extend_from_slice(&[0x00, 0x00, 34]);
        flac.extend_from_slice(&si);
        // Metadata block 1: PADDING (last, 4 zero bytes)
        flac.push(0x81);
        flac.extend_from_slice(&[0x00, 0x00, 4]);
        flac.extend_from_slice(&[0u8; 4]);

        // Frame 0: CONSTANT (ch0=100, ch1=-200) independent stereo (channel_assign=1)
        {
            let hdr = build_flac_frame_header(0, block_size, sample_rate, 1, 16);
            let mut bw = BitWriter::new();
            bw.write_bits(0, 1);
            bw.write_bits(0, 6); // CONSTANT
            bw.write_bits(0, 1);
            bw.write_signed(100, 16);
            bw.write_bits(0, 1);
            bw.write_bits(0, 6);
            bw.write_bits(0, 1);
            bw.write_signed(-200, 16);
            flac.extend_from_slice(&finalize_flac_frame(hdr, bw));
        }

        // Frame 1: VERBATIM + MID-SIDE stereo (channel_assign=10)
        // Expected L = [10..26], R = [2..18] => mid=(L+R)>>1, side=L-R = 8
        let expected_f1_l: Vec<i32> = (10..26).collect();
        let expected_f1_r: Vec<i32> = (2..18).collect();
        {
            let hdr = build_flac_frame_header(1, block_size, sample_rate, 10, 16);
            let mut bw = BitWriter::new();
            // ch0 (mid): VERBATIM 16-bit
            bw.write_bits(0, 1);
            bw.write_bits(1, 6);
            bw.write_bits(0, 1);
            for i in 0..block_size {
                let m = (expected_f1_l[i] + expected_f1_r[i]) >> 1;
                bw.write_signed(i64::from(m), 16);
            }
            // ch1 (side): CONSTANT 17-bit (side = 8)
            bw.write_bits(0, 1);
            bw.write_bits(0, 6);
            bw.write_bits(0, 1);
            bw.write_signed(8, 17);
            flac.extend_from_slice(&finalize_flac_frame(hdr, bw));
        }

        // Frame 2: FIXED order 1 + LEFT-SIDE stereo (channel_assign=8)
        // L = [0, 10, 20, ...], side = L - R = 5 => R = [-5, 5, 15, ...]
        {
            let hdr = build_flac_frame_header(2, block_size, sample_rate, 8, 16);
            let mut bw = BitWriter::new();
            // ch0 (L): FIXED order 1 (type=9), warmup=0, residual=+10 for each step
            bw.write_bits(0, 1);
            bw.write_bits(9, 6);
            bw.write_bits(0, 1);
            bw.write_signed(0, 16);
            bw.write_bits(0, 2); // Rice 4-bit
            bw.write_bits(0, 4); // partition order 0
            bw.write_bits(3, 4); // Rice k=3
            for _ in 1..block_size {
                bw.write_rice(10, 3);
            }
            // ch1 (side): CONSTANT 17-bit (5)
            bw.write_bits(0, 1);
            bw.write_bits(0, 6);
            bw.write_bits(0, 1);
            bw.write_signed(5, 17);
            flac.extend_from_slice(&finalize_flac_frame(hdr, bw));
        }

        // Frame 3: LPC order 2 + RIGHT-SIDE stereo (channel_assign=9)
        // ch1 (R): LPC order 2 (type=33) with coeffs [2, -1], shift=0, warmup=[1, 2], residuals=0 -> [1, 2, 3, ..., 16]
        // ch0 (side): CONSTANT 17-bit (3) => L = R + 3 = [4, 5, ..., 19]
        {
            let hdr = build_flac_frame_header(3, block_size, sample_rate, 9, 16);
            let mut bw = BitWriter::new();
            // ch0 (side): CONSTANT 17-bit (3)
            bw.write_bits(0, 1);
            bw.write_bits(0, 6);
            bw.write_bits(0, 1);
            bw.write_signed(3, 17);
            // ch1 (R): LPC order 2 (32 + 2 - 1 = 33)
            bw.write_bits(0, 1);
            bw.write_bits(33, 6);
            bw.write_bits(0, 1);
            bw.write_signed(1, 16);
            bw.write_signed(2, 16);
            bw.write_bits(3, 4); // precision = 4 bits
            bw.write_signed(0, 5); // shift = 0
            bw.write_signed(2, 4); // coeff[0] = 2
            bw.write_signed(-1, 4); // coeff[1] = -1
            bw.write_bits(1, 2); // Rice2 5-bit
            bw.write_bits(0, 4); // partition order 0
            bw.write_bits(0, 5); // k=0
            for _ in 2..block_size {
                bw.write_rice(0, 0);
            }
            flac.extend_from_slice(&finalize_flac_frame(hdr, bw));
        }

        let parsed = parse_flac(&flac).expect("parse synthetic FLAC");
        assert_eq!(parsed.info.channels, 2);
        assert_eq!(parsed.info.sample_rate, 48_000);
        assert_eq!(parsed.info.bits_per_sample, 16);
        assert_eq!(parsed.frames.len(), 4);
        assert_eq!(parsed.total_decoded_samples, 64);

        // Verify frame 0 (CONSTANT)
        assert_eq!(
            parsed.frames[0].interleaved_i32[0..4],
            [100, -200, 100, -200]
        );
        // Verify frame 1 (VERBATIM + MID-SIDE)
        for i in 0..block_size {
            assert_eq!(parsed.frames[1].interleaved_i32[i * 2], expected_f1_l[i]);
            assert_eq!(
                parsed.frames[1].interleaved_i32[i * 2 + 1],
                expected_f1_r[i]
            );
        }
        // Verify frame 2 (FIXED + LEFT-SIDE)
        for i in 0..block_size {
            let l = (i as i32) * 10;
            let r = l - 5;
            assert_eq!(parsed.frames[2].interleaved_i32[i * 2], l);
            assert_eq!(parsed.frames[2].interleaved_i32[i * 2 + 1], r);
        }
        // Verify frame 3 (LPC + RIGHT-SIDE)
        for i in 0..block_size {
            let r = (i as i32) + 1;
            let l = r + 3;
            assert_eq!(parsed.frames[3].interleaved_i32[i * 2], l);
            assert_eq!(parsed.frames[3].interleaved_i32[i * 2 + 1], r);
        }

        // Verify PCM16, PCM32, and Float32 encoding
        let pcm16 = parsed.encode_frame_bytes(0, FlacOutputFormat::Pcm16);
        assert_eq!(pcm16[0..4], [100, 0, 0x38, 0xFF]);
        let pcm32 = parsed.encode_frame_bytes(0, FlacOutputFormat::Pcm32);
        assert_eq!(
            i32::from_le_bytes(pcm32[0..4].try_into().unwrap()),
            100i32 << 16
        );
        let f32_bytes = parsed.encode_frame_bytes(0, FlacOutputFormat::Float32);
        let f0 = f32::from_le_bytes(f32_bytes[0..4].try_into().unwrap());
        assert!((f0 - (100.0 / 32768.0)).abs() < 1e-6);

        // Verify 100ns timestamp seeking across block boundaries
        assert_eq!(parsed.seek_frame(0), 0);
        // Sample 16 at 48 kHz = 3333.33 100ns ticks -> sample 20 = 4166 ticks -> frame 1
        assert_eq!(parsed.seek_frame(4_166), 1);
        // Sample 48 at 48 kHz = 10_000 ticks -> frame 3
        assert_eq!(parsed.seek_frame(10_000), 3);
        // Past end -> EOS frame count
        assert_eq!(parsed.seek_frame(1_000_000), 4);
    }

    #[test]
    fn ogg_demuxes_opus_vorbis_and_ogg_flac() {
        // 1. Ogg Opus stream
        let mut opus_head = Vec::new();
        opus_head.extend_from_slice(b"OpusHead");
        opus_head.push(1); // version
        opus_head.push(2); // channels
        opus_head.extend_from_slice(&312u16.to_le_bytes()); // pre_skip
        opus_head.extend_from_slice(&48_000u32.to_le_bytes());
        opus_head.extend_from_slice(&0i16.to_le_bytes());
        opus_head.push(0);

        let opus_tags = b"OpusTags\x04\x00\x00\x00test\x00\x00\x00\x00";
        let opus_pkt0 = [0xF8u8, 0x01, 0x02, 0x03]; // TOC 0xF8 => 20 ms = 960 samples
        let opus_pkt1 = [0xF8u8, 0x04, 0x05, 0x06];

        let mut ogg_opus = Vec::new();
        ogg_opus.extend_from_slice(&build_ogg_page(0x02, 0, 0x1122_3344, 0, &[&opus_head]));
        ogg_opus.extend_from_slice(&build_ogg_page(0x00, 0, 0x1122_3344, 1, &[opus_tags]));
        ogg_opus.extend_from_slice(&build_ogg_page(
            0x04,
            312 + 1920,
            0x1122_3344,
            2,
            &[&opus_pkt0, &opus_pkt1],
        ));

        let parsed_opus = parse_ogg(&ogg_opus).expect("parse Ogg Opus");
        assert_eq!(parsed_opus.streams.len(), 1);
        match &parsed_opus.streams[0] {
            OggStreamInfo::CompressedAudio {
                codec_id,
                subtype,
                channels,
                sample_rate,
                pre_skip,
                samples,
                ..
            } => {
                assert_eq!(*codec_id, "A_OPUS");
                assert_eq!(*subtype, MF_AUDIO_FORMAT_OPUS);
                assert_eq!(*channels, 2);
                assert_eq!(*sample_rate, 48_000);
                assert_eq!(*pre_skip, 312);
                assert_eq!(samples.len(), 2);
            }
            other => panic!("unexpected stream {other:?}"),
        }

        // 2. Ogg Vorbis stream (3 valid headers + 2 audio packets)
        let (vorbis_id, vorbis_cmt, vorbis_setup) =
            crate::mfplat_vorbis::tests::build_test_vorbis_headers(2, 44_100, 6, 8, true);
        let vorbis_pkt0 = crate::mfplat_vorbis::tests::build_test_vorbis_audio_packet(
            false, false, false, 2, false,
        );
        let vorbis_pkt1 = crate::mfplat_vorbis::tests::build_test_vorbis_audio_packet(
            false, false, false, 2, false,
        );
        let mut ogg_vorbis = Vec::new();
        ogg_vorbis.extend_from_slice(&build_ogg_page(0x02, 0, 0x5566_7788, 0, &[&vorbis_id]));
        ogg_vorbis.extend_from_slice(&build_ogg_page(0x00, 0, 0x5566_7788, 1, &[&vorbis_cmt]));
        ogg_vorbis.extend_from_slice(&build_ogg_page(0x00, 0, 0x5566_7788, 2, &[&vorbis_setup]));
        ogg_vorbis.extend_from_slice(&build_ogg_page(0x00, 0, 0x5566_7788, 3, &[&vorbis_pkt0]));
        ogg_vorbis.extend_from_slice(&build_ogg_page(0x04, 32, 0x5566_7788, 4, &[&vorbis_pkt1]));
        let parsed_vorbis = parse_ogg(&ogg_vorbis).expect("parse Ogg Vorbis");
        match &parsed_vorbis.streams[0] {
            OggStreamInfo::VorbisAudio {
                headers,
                total_samples,
                samples,
                ..
            } => {
                assert_eq!(headers.id.channels, 2);
                assert_eq!(headers.id.sample_rate, 44_100);
                assert_eq!(*total_samples, 32);
                assert_eq!(samples.len(), 2);
            }
            other => panic!("unexpected stream {other:?}"),
        }

        // 3. Ogg Theora video stream
        let mut theora_id = vec![0u8; 42];
        theora_id[0..7].copy_from_slice(b"\x80theora");
        theora_id[7] = 3;
        theora_id[8] = 2;
        theora_id[10..12].copy_from_slice(&20u16.to_be_bytes());
        theora_id[12..14].copy_from_slice(&15u16.to_be_bytes());
        theora_id[14..17].copy_from_slice(&[0x00, 0x01, 0x40]); // 320
        theora_id[17..20].copy_from_slice(&[0x00, 0x00, 0xF0]); // 240
        theora_id[22..26].copy_from_slice(&30u32.to_be_bytes());
        theora_id[26..30].copy_from_slice(&1u32.to_be_bytes());
        theora_id[40] = 0x01; // kfgshift = 6 (bits 4..0 = 0b001_10)
        theora_id[41] = 0xC0;

        let theora_kf = [0x00u8, 0xAA, 0xBB]; // bit7=0, bit6=0 => keyframe
        let theora_pf = [0x40u8, 0xCC, 0xDD]; // bit7=0, bit6=1 => interframe
        let mut ogg_theora = Vec::new();
        ogg_theora.extend_from_slice(&build_ogg_page(0x02, 0, 0xABCD_0001, 0, &[&theora_id]));
        ogg_theora.extend_from_slice(&build_ogg_page(0x00, 0, 0xABCD_0001, 1, &[b"\x81theora"]));
        ogg_theora.extend_from_slice(&build_ogg_page(0x00, 0, 0xABCD_0001, 2, &[b"\x82theora"]));
        ogg_theora.extend_from_slice(&build_ogg_page(0x00, 1 << 6, 0xABCD_0001, 3, &[&theora_kf]));
        ogg_theora.extend_from_slice(&build_ogg_page(
            0x04,
            (1 << 6) + 1,
            0xABCD_0001,
            4,
            &[&theora_pf],
        ));
        let parsed_theora = parse_ogg(&ogg_theora).expect("parse Ogg Theora");
        match &parsed_theora.streams[0] {
            OggStreamInfo::CompressedVideo {
                codec_id,
                subtype,
                width,
                height,
                fps_num,
                fps_den,
                samples,
                ..
            } => {
                assert_eq!(*codec_id, "V_THEORA");
                assert_eq!(*subtype, MF_VIDEO_FORMAT_THEORA);
                assert_eq!((*width, *height), (320, 240));
                assert_eq!((*fps_num, *fps_den), (30, 1));
                assert_eq!(samples.len(), 2);
                assert!(samples[0].is_keyframe);
                assert!(!samples[1].is_keyframe);
            }
            other => panic!("unexpected stream {other:?}"),
        }

        // 4. Ogg-FLAC stream delegating to FLAC frame decoder
        let si = build_streaminfo_block(16, 16, 48_000, 1, 16, 16);
        let mut ogg_flac_id = Vec::new();
        ogg_flac_id.extend_from_slice(b"\x7fFLAC");
        ogg_flac_id.push(1);
        ogg_flac_id.push(0);
        ogg_flac_id.extend_from_slice(&0u16.to_be_bytes());
        ogg_flac_id.extend_from_slice(b"fLaC");
        ogg_flac_id.push(0x80); // last metadata block, STREAMINFO
        ogg_flac_id.extend_from_slice(&[0, 0, 34]);
        ogg_flac_id.extend_from_slice(&si);

        let hdr = build_flac_frame_header(0, 16, 48_000, 0, 16);
        let mut bw = BitWriter::new();
        bw.write_bits(0, 1);
        bw.write_bits(0, 6); // CONSTANT
        bw.write_bits(0, 1);
        bw.write_signed(777, 16);
        let flac_frame = finalize_flac_frame(hdr, bw);

        let mut ogg_flac = Vec::new();
        ogg_flac.extend_from_slice(&build_ogg_page(0x02, 0, 0x99AA_BBCC, 0, &[&ogg_flac_id]));
        ogg_flac.extend_from_slice(&build_ogg_page(0x04, 16, 0x99AA_BBCC, 1, &[&flac_frame]));
        let parsed_ogg_flac = parse_ogg(&ogg_flac).expect("parse Ogg FLAC");
        match &parsed_ogg_flac.streams[0] {
            OggStreamInfo::FlacAudio { flac, .. } => {
                assert_eq!(flac.frames.len(), 1);
                assert_eq!(flac.frames[0].interleaved_i32[0..3], [777, 777, 777]);
            }
            other => panic!("unexpected stream {other:?}"),
        }
    }

    #[test]
    fn malformed_and_truncated_flac_and_ogg_fail_safely() {
        assert_eq!(
            parse_flac(b"notflac"),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        assert_eq!(
            parse_flac(b"fLaC\x80\x00\x00\x10"),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        assert_eq!(parse_ogg(b"notogg"), Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE));
        assert_eq!(
            parse_ogg(b"OggS\x00\x02"),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );

        // Corrupt CRC-32 on Ogg page must fail safely.
        let mut opus_head = vec![0u8; 19];
        opus_head[0..8].copy_from_slice(b"OpusHead");
        opus_head[8] = 1;
        opus_head[9] = 2;
        let mut bad_ogg = build_ogg_page(0x02, 0, 1, 0, &[&opus_head]);
        bad_ogg[22] ^= 0xFF;
        assert_eq!(parse_ogg(&bad_ogg), Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE));
    }
}
