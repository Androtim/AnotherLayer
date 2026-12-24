//! Pure-Rust IETF RFC 6716 Opus audio decoder and RFC 7845 Ogg Opus header
//! parser for Media Foundation (`IMFSourceReader` and `IMFTransform`).
//!
//! Written strictly from public RFC 6716 and RFC 7845 specifications using
//! Rust `std` only (zero external crates).

#[path = "mfplat_opus_tables.rs"]
pub(crate) mod tables;

#[path = "mfplat_opus_celt.rs"]
mod celt;

#[path = "mfplat_opus_silk.rs"]
mod silk;

use crate::d3d12_com::{Guid, S_OK};
use crate::mfplat_com::{
    MfAttributesStore, MF_AUDIO_FORMAT_FLOAT, MF_AUDIO_FORMAT_PCM, MF_E_END_OF_STREAM,
    MF_E_INVALIDMEDIATYPE, MF_E_UNSUPPORTED_BYTESTREAM_TYPE, MF_MEDIA_TYPE_AUDIO,
    MF_MT_ALL_SAMPLES_INDEPENDENT, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_BITS_PER_SAMPLE,
    MF_MT_AUDIO_BLOCK_ALIGNMENT, MF_MT_AUDIO_CHANNEL_MASK, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_COMPRESSED, MF_MT_FIXED_SIZE_SAMPLES, MF_MT_MAJOR_TYPE,
    MF_MT_SAMPLE_SIZE, MF_MT_SUBTYPE, MF_MT_USER_DATA,
};
use crate::mfplat_demux::DemuxedSample;
use crate::mfplat_ebml::MF_AUDIO_FORMAT_OPUS;

/// Fixed output sampling rate for Opus decoding (RFC 6716 Section 2).
pub const OPUS_SAMPLE_RATE: u32 = 48_000;
/// Maximum Opus frame length in bytes (RFC 6716 Section 3.2.1).
pub const MAX_OPUS_FRAME_BYTES: usize = 1275;
/// Maximum Opus frames permitted in a single packet (120 ms / 2.5 ms).
pub const MAX_OPUS_FRAMES_PER_PACKET: usize = 48;
/// Maximum Opus packet length in bytes (guards Code-3 padding DoS).
pub const MAX_OPUS_PACKET_BYTES: usize = 128 * 1024;
/// Maximum channels supported by our decoder.
pub const MAX_OPUS_CHANNELS: u16 = 8;

/// Requested output format for Opus streams in `IMFSourceReader`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpusOutputFormat {
    #[default]
    Pcm16,
    Float32,
    NativeOpus,
}

impl OpusOutputFormat {
    /// Returns the Media Foundation subtype GUID for this output format.
    #[must_use]
    pub const fn subtype_guid(self) -> Guid {
        match self {
            Self::Pcm16 => MF_AUDIO_FORMAT_PCM,
            Self::Float32 => MF_AUDIO_FORMAT_FLOAT,
            Self::NativeOpus => MF_AUDIO_FORMAT_OPUS,
        }
    }

    /// Returns bits per sample for decoded PCM/Float formats (`0` for compressed passthrough).
    #[must_use]
    pub const fn bits_per_sample(self) -> u16 {
        match self {
            Self::Pcm16 => 16,
            Self::Float32 => 32,
            Self::NativeOpus => 0,
        }
    }

    /// Validates a requested `SetCurrentMediaType` against Opus stream parameters.
    pub fn validate_media_type(
        store: &MfAttributesStore,
        expected_channels: u16,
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
            if rate != OPUS_SAMPLE_RATE {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        let subtype = store.get_guid(MF_MT_SUBTYPE).unwrap_or(MF_AUDIO_FORMAT_PCM);
        let bits = store.get_u32(MF_MT_AUDIO_BITS_PER_SAMPLE).ok();
        if subtype == MF_AUDIO_FORMAT_OPUS {
            return Ok(Self::NativeOpus);
        }
        if subtype == MF_AUDIO_FORMAT_PCM {
            if let Some(b) = bits {
                if b != 16 {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
            }
            return Ok(Self::Pcm16);
        }
        if subtype == MF_AUDIO_FORMAT_FLOAT {
            if let Some(b) = bits {
                if b != 32 {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
            }
            return Ok(Self::Float32);
        }
        Err(MF_E_INVALIDMEDIATYPE)
    }

    /// Populates an `IMFMediaType` attribute store for this Opus output format.
    pub fn populate_media_type(
        self,
        store: &MfAttributesStore,
        channels: u16,
        user_data: &[u8],
    ) -> i32 {
        if self == Self::NativeOpus {
            for hr in [
                store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
                store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_OPUS),
                store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(channels)),
                store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, OPUS_SAMPLE_RATE),
                store.set_u32(MF_MT_COMPRESSED, 1),
                store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
                store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 0),
            ] {
                if hr != S_OK {
                    return hr;
                }
            }
            if !user_data.is_empty() {
                let hr = store.set_blob(MF_MT_USER_DATA, user_data);
                if hr != S_OK {
                    return hr;
                }
            }
            return S_OK;
        }
        let bps = self.bits_per_sample();
        let block_align = u32::from(channels) * u32::from(bps / 8);
        let avg_bytes = OPUS_SAMPLE_RATE * block_align;
        let ch_mask = match channels {
            1 => 0x4u32,
            2 => 0x3u32,
            6 => 0x3Fu32,
            8 => 0x63Fu32,
            _ => 0u32,
        };
        for hr in [
            store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
            store.set_guid(MF_MT_SUBTYPE, self.subtype_guid()),
            store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(channels)),
            store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, OPUS_SAMPLE_RATE),
            store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, u32::from(bps)),
            store.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, block_align),
            store.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, avg_bytes),
            store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 1),
            store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
            store.set_u32(MF_MT_COMPRESSED, 0),
            store.set_u32(MF_MT_SAMPLE_SIZE, block_align),
        ] {
            if hr != S_OK {
                return hr;
            }
        }
        if ch_mask != 0 {
            let hr = store.set_u32(MF_MT_AUDIO_CHANNEL_MASK, ch_mask);
            if hr != S_OK {
                return hr;
            }
        }
        S_OK
    }
}

/// Encodes interleaved `f32` PCM samples into little-endian `Pcm16` or `Float32` bytes.
#[must_use]
pub fn encode_opus_pcm(samples: &[f32], fmt: OpusOutputFormat) -> Vec<u8> {
    match fmt {
        OpusOutputFormat::Float32 => {
            let mut out = Vec::with_capacity(samples.len() * 4);
            for &s in samples {
                let v = if s.is_finite() { s } else { 0.0 };
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        OpusOutputFormat::Pcm16 | OpusOutputFormat::NativeOpus => {
            let mut out = Vec::with_capacity(samples.len() * 2);
            for &s in samples {
                let clamped = if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let q = (clamped * 32_767.0).round() as i16;
                out.extend_from_slice(&q.to_le_bytes());
            }
            out
        }
    }
}

// ---- RFC 7845 Ogg Opus Header Parsing ----

/// Parsed RFC 7845 `OpusHead` identification header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpusHead {
    pub version: u8,
    pub channels: u8,
    pub pre_skip: u16,
    pub input_sample_rate: u32,
    pub output_gain_q8: i16,
    pub channel_mapping_family: u8,
    pub stream_count: u8,
    pub coupled_count: u8,
    pub channel_mapping: Vec<u8>,
}

impl OpusHead {
    /// Returns the linear output gain multiplier `10^(output_gain_q8 / (20 * 256))`.
    #[allow(dead_code)]
    #[must_use]
    pub fn output_gain_linear(&self) -> f32 {
        if self.output_gain_q8 == 0 {
            1.0
        } else {
            10.0f32.powf(f32::from(self.output_gain_q8) / (20.0 * 256.0))
        }
    }
}

/// Parses an RFC 7845 `OpusHead` identification header packet.
pub fn parse_opus_head(data: &[u8]) -> Result<OpusHead, i32> {
    if data.len() < 19 || &data[0..8] != b"OpusHead" {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let version = data[8];
    if (version & 0xF0) != 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let channels = data[9];
    if channels == 0 || u16::from(channels) > MAX_OPUS_CHANNELS {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let pre_skip = u16::from_le_bytes([data[10], data[11]]);
    let input_sample_rate = u32::from_le_bytes([data[12], data[13], data[14], data[15]]);
    let output_gain_q8 = i16::from_le_bytes([data[16], data[17]]);
    let channel_mapping_family = data[18];

    if channel_mapping_family == 0 {
        if channels > 2 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        return Ok(OpusHead {
            version,
            channels,
            pre_skip,
            input_sample_rate,
            output_gain_q8,
            channel_mapping_family,
            stream_count: 1,
            coupled_count: u8::from(channels == 2),
            channel_mapping: if channels == 1 { vec![0] } else { vec![0, 1] },
        });
    }

    let table_len = 2 + usize::from(channels);
    if data.len() < 19 + table_len {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let stream_count = data[19];
    let coupled_count = data[20];
    let total_decoded = usize::from(stream_count) + usize::from(coupled_count);
    if stream_count == 0 || coupled_count > stream_count || total_decoded > 255 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let channel_mapping = data[21..21 + usize::from(channels)].to_vec();
    if channel_mapping
        .iter()
        .any(|&m| m != 255 && usize::from(m) >= total_decoded)
    {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    Ok(OpusHead {
        version,
        channels,
        pre_skip,
        input_sample_rate,
        output_gain_q8,
        channel_mapping_family,
        stream_count,
        coupled_count,
        channel_mapping,
    })
}

/// Parsed RFC 7845 `OpusTags` metadata header.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpusTags {
    pub vendor: String,
    pub comments: Vec<String>,
}

/// Parses an RFC 7845 `OpusTags` comment header packet.
#[allow(dead_code)]
pub fn parse_opus_tags(data: &[u8]) -> Result<OpusTags, i32> {
    if data.len() < 16 || &data[0..8] != b"OpusTags" {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let vendor_len = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
    const MAX_OPUS_TAGS_BYTES: usize = 1024 * 1024;
    if vendor_len > MAX_OPUS_TAGS_BYTES {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut pos = 12usize;
    let vendor_end = pos
        .checked_add(vendor_len)
        .filter(|&e| e.checked_add(4).is_some_and(|e4| e4 <= data.len()))
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let vendor = String::from_utf8_lossy(&data[pos..vendor_end]).into_owned();
    pos = vendor_end;
    let count =
        u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
    pos += 4;
    let capped = count.min(4096);
    let mut comments = Vec::with_capacity(capped.min(32));
    let mut total_bytes = vendor_len;
    for _ in 0..capped {
        if data.len() - pos < 4 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let len =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 4;
        total_bytes = total_bytes
            .checked_add(len)
            .filter(|&t| t <= MAX_OPUS_TAGS_BYTES)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let end = pos
            .checked_add(len)
            .filter(|&e| e <= data.len())
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        comments.push(String::from_utf8_lossy(&data[pos..end]).into_owned());
        pos = end;
    }
    Ok(OpusTags { vendor, comments })
}

// ---- RFC 6716 Section 3 Packet & TOC Parsing ----

/// Opus operating mode (RFC 6716 Table 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpusMode {
    SilkOnly,
    Hybrid,
    CeltOnly,
}

/// Opus audio bandwidth (RFC 6716 Table 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpusBandwidth {
    Narrowband,
    Mediumband,
    Wideband,
    SuperWideband,
    Fullband,
}

impl OpusBandwidth {
    /// Internal SILK sample rate in Hz (`8000`, `12000`, or `16000`).
    #[must_use]
    pub const fn silk_sample_rate(self) -> u32 {
        match self {
            Self::Narrowband => 8_000,
            Self::Mediumband => 12_000,
            Self::Wideband | Self::SuperWideband | Self::Fullband => 16_000,
        }
    }

    /// CELT upper band index (exclusive, RFC 6716 Table 55 / Section 4.3).
    #[must_use]
    pub const fn celt_end_band(self) -> usize {
        match self {
            Self::Narrowband => 13,
            Self::Mediumband | Self::Wideband => 17,
            Self::SuperWideband => 19,
            Self::Fullband => 21,
        }
    }
}

/// Parsed Opus TOC byte (RFC 6716 Section 3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpusToc {
    pub raw: u8,
    pub config: u8,
    pub stereo: bool,
    pub code: u8,
    pub mode: OpusMode,
    pub bandwidth: OpusBandwidth,
    /// Frame duration in 48 kHz samples (`120, 240, 480, 960, 1920, 2880`).
    pub frame_samples_48k: usize,
}

impl OpusToc {
    /// Parses a single Opus TOC byte into mode, bandwidth, frame duration, and channel flags.
    #[must_use]
    pub const fn parse(toc: u8) -> Self {
        let config = toc >> 3;
        let stereo = (toc & 0x04) != 0;
        let code = toc & 0x03;
        let (mode, bandwidth, frame_samples_48k) = match config {
            0..=3 => (
                OpusMode::SilkOnly,
                OpusBandwidth::Narrowband,
                silk_frame_samples(config),
            ),
            4..=7 => (
                OpusMode::SilkOnly,
                OpusBandwidth::Mediumband,
                silk_frame_samples(config - 4),
            ),
            8..=11 => (
                OpusMode::SilkOnly,
                OpusBandwidth::Wideband,
                silk_frame_samples(config - 8),
            ),
            12..=13 => (
                OpusMode::Hybrid,
                OpusBandwidth::SuperWideband,
                if config == 12 { 480 } else { 960 },
            ),
            14..=15 => (
                OpusMode::Hybrid,
                OpusBandwidth::Fullband,
                if config == 14 { 480 } else { 960 },
            ),
            16..=19 => (
                OpusMode::CeltOnly,
                OpusBandwidth::Narrowband,
                celt_frame_samples(config - 16),
            ),
            20..=23 => (
                OpusMode::CeltOnly,
                OpusBandwidth::Wideband,
                celt_frame_samples(config - 20),
            ),
            24..=27 => (
                OpusMode::CeltOnly,
                OpusBandwidth::SuperWideband,
                celt_frame_samples(config - 24),
            ),
            _ => (
                OpusMode::CeltOnly,
                OpusBandwidth::Fullband,
                celt_frame_samples(config - 28),
            ),
        };
        Self {
            raw: toc,
            config,
            stereo,
            code,
            mode,
            bandwidth,
            frame_samples_48k,
        }
    }

    /// Encoded channel count (`1` for mono, `2` for stereo).
    #[must_use]
    pub const fn encoded_channels(self) -> usize {
        if self.stereo {
            2
        } else {
            1
        }
    }

    /// Log2 frame size shift for CELT (`0=2.5ms, 1=5ms, 2=10ms, 3=20ms`).
    #[allow(dead_code)]
    #[must_use]
    pub const fn celt_lm(self) -> usize {
        match self.frame_samples_48k {
            120 => 0,
            240 => 1,
            480 => 2,
            _ => 3,
        }
    }
}

const fn silk_frame_samples(idx: u8) -> usize {
    match idx {
        0 => 480,
        1 => 960,
        2 => 1920,
        _ => 2880,
    }
}

const fn celt_frame_samples(idx: u8) -> usize {
    match idx {
        0 => 120,
        1 => 240,
        2 => 480,
        _ => 960,
    }
}

fn parse_frame_len(data: &[u8], pos: &mut usize) -> Result<usize, i32> {
    if *pos >= data.len() {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let b0 = data[*pos] as usize;
    *pos += 1;
    if b0 < 252 {
        Ok(b0)
    } else {
        if *pos >= data.len() {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        let b1 = data[*pos] as usize;
        *pos += 1;
        Ok(b1 * 4 + b0)
    }
}

/// Splits an Opus packet into its TOC byte and individual compressed frame slices
/// (RFC 6716 Section 3.2, codes 0, 1, 2, and 3 with VBR/CBR and Opus padding).
pub fn parse_packet_frames(packet: &[u8]) -> Result<(OpusToc, Vec<&[u8]>), i32> {
    if packet.is_empty() || packet.len() > MAX_OPUS_PACKET_BYTES {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let toc = OpusToc::parse(packet[0]);
    let mut frames = Vec::new();
    match toc.code {
        0 => {
            if packet.len() - 1 > MAX_OPUS_FRAME_BYTES {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
            frames.push(&packet[1..]);
        }
        1 => {
            let payload = packet.len() - 1;
            if (payload & 1) != 0 {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
            let sz = payload / 2;
            if sz > MAX_OPUS_FRAME_BYTES {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
            frames.push(&packet[1..1 + sz]);
            frames.push(&packet[1 + sz..]);
        }
        2 => {
            let mut pos = 1usize;
            let sz0 = parse_frame_len(packet, &mut pos)?;
            if sz0 > packet.len() - pos || sz0 > MAX_OPUS_FRAME_BYTES {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
            let sz1 = packet.len() - pos - sz0;
            if sz1 > MAX_OPUS_FRAME_BYTES {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
            frames.push(&packet[pos..pos + sz0]);
            frames.push(&packet[pos + sz0..]);
        }
        _ => {
            if packet.len() < 2 {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
            let count_byte = packet[1];
            let vbr = (count_byte & 0x80) != 0;
            let pad = (count_byte & 0x40) != 0;
            let count = (count_byte & 0x3F) as usize;
            if count == 0 || count > MAX_OPUS_FRAMES_PER_PACKET {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
            if count * toc.frame_samples_48k > 5760 {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
            let mut pos = 2usize;
            let mut end = packet.len();
            if pad {
                let mut pad_total = 0usize;
                loop {
                    if pos >= end {
                        return Err(MF_E_INVALIDMEDIATYPE);
                    }
                    let p = packet[pos] as usize;
                    pos += 1;
                    let add = if p == 255 { 254 } else { p };
                    pad_total = pad_total.checked_add(add).ok_or(MF_E_INVALIDMEDIATYPE)?;
                    if pad_total > end - pos {
                        return Err(MF_E_INVALIDMEDIATYPE);
                    }
                    if p != 255 {
                        break;
                    }
                }
                end -= pad_total;
            }
            if vbr {
                let mut sizes = Vec::with_capacity(count);
                for _ in 0..count - 1 {
                    let sz = parse_frame_len(&packet[..end], &mut pos)?;
                    if sz > end - pos || sz > MAX_OPUS_FRAME_BYTES {
                        return Err(MF_E_INVALIDMEDIATYPE);
                    }
                    sizes.push(sz);
                }
                let mut sum = 0usize;
                for sz in &sizes {
                    sum = sum.checked_add(*sz).ok_or(MF_E_INVALIDMEDIATYPE)?;
                }
                if sum > end - pos {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                let last_sz = (end - pos) - sum;
                if last_sz > MAX_OPUS_FRAME_BYTES {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                for sz in sizes {
                    frames.push(&packet[pos..pos + sz]);
                    pos += sz;
                }
                frames.push(&packet[pos..pos + last_sz]);
            } else {
                let avail = end - pos;
                if avail % count != 0 {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                let sz = avail / count;
                if sz > MAX_OPUS_FRAME_BYTES {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                for _ in 0..count {
                    frames.push(&packet[pos..pos + sz]);
                    pos += sz;
                }
            }
        }
    }
    Ok((toc, frames))
}

// ---- RFC 6716 Section 4.1 Range Decoder ----

/// Integer binary logarithm `ilog(n)` = floor(log2(n)) + 1 for `n > 0`, `0` for `n == 0`.
#[inline]
#[must_use]
pub const fn ilog(n: u32) -> u32 {
    32 - n.leading_zeros()
}

/// Bit-exact RFC 6716 Section 4.1 range decoder supporting both forward
/// range-coded symbols and backward raw bits packed from frame end.
#[derive(Debug, Clone)]
pub struct EcDec<'a> {
    buf: &'a [u8],
    storage: usize,
    offs: usize,
    end_offs: usize,
    end_window: u64,
    nend_bits: u32,
    nbits_total: i32,
    rem: i32,
    val: u32,
    rng: u32,
    ext: u32,
    pub error: bool,
}

impl<'a> EcDec<'a> {
    /// Initializes a range decoder over a single compressed Opus frame.
    #[must_use]
    pub fn new(buf: &'a [u8]) -> Self {
        let mut dec = Self {
            buf,
            storage: buf.len(),
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: 9,
            rem: 0,
            val: 0,
            rng: 128,
            ext: 0,
            error: false,
        };
        let b0 = dec.read_byte() as i32;
        dec.rem = b0;
        dec.val = (127 - (b0 >> 1)) as u32;
        dec.rng = 128;
        dec.normalize();
        dec
    }

    #[inline]
    fn read_byte(&mut self) -> u8 {
        if self.offs < self.storage {
            let b = self.buf[self.offs];
            self.offs += 1;
            b
        } else {
            0
        }
    }

    #[inline]
    fn read_byte_from_end(&mut self) -> u8 {
        if self.end_offs < self.storage {
            self.end_offs += 1;
            self.buf[self.storage - self.end_offs]
        } else {
            0
        }
    }

    /// Renormalizes `rng` so that `rng > 2^23` (RFC 6716 Section 4.1.2.1).
    #[inline]
    fn normalize(&mut self) {
        if self.rng == 0 {
            self.error = true;
            self.rng = 1u32 << 24;
            return;
        }
        while self.rng <= (1u32 << 23) {
            self.rng <<= 8;
            let mut sym = (self.rem << 7) & 0xFF;
            self.rem = self.read_byte() as i32;
            sym |= self.rem >> 1;
            self.val = ((self.val << 8) + ((255 - sym) as u32)) & 0x7FFF_FFFF;
            self.nbits_total = self.nbits_total.saturating_add(8);
        }
    }

    /// Frame size in bytes.
    #[inline]
    #[must_use]
    pub const fn storage(&self) -> usize {
        self.storage
    }

    /// Shrinks the readable storage end by `bytes` (used when trailing redundancy bytes
    /// are carved off the end of a SILK/Hybrid frame per RFC 6716 Section 4.5.1).
    #[inline]
    pub fn shrink_end(&mut self, bytes: usize) {
        self.storage = self.storage.saturating_sub(bytes);
    }

    /// Whole-bit upper bound on bits consumed so far (RFC 6716 Section 4.1.6.1).
    #[inline]
    #[must_use]
    pub const fn tell(&self) -> i32 {
        self.nbits_total - ilog(self.rng) as i32
    }

    /// Fractional 1/8-bit upper bound on bits consumed so far (RFC 6716 Section 4.1.6.2).
    #[inline]
    #[must_use]
    pub fn tell_frac(&self) -> i32 {
        let nbits = self.nbits_total.saturating_mul(8);
        let mut l = ilog(self.rng) as i32;
        if l < 16 {
            return nbits.saturating_sub(l << 3);
        }
        let mut r = self.rng >> (l - 16);
        for _ in 0..3 {
            r = (r.wrapping_mul(r)) >> 15;
            let b = r >> 16;
            l = (l << 1) | (b as i32);
            r >>= b;
        }
        nbits.saturating_sub(l)
    }

    /// Computes cumulative frequency `fs` in `[0, ft)` (RFC 6716 Section 4.1.2).
    #[inline]
    pub fn decode(&mut self, ft: u32) -> u32 {
        if ft == 0 {
            self.error = true;
            self.ext = 1;
            return 0;
        }
        let ext = self.rng / ft;
        if ext == 0 {
            self.error = true;
            self.ext = 1;
            return 0;
        }
        self.ext = ext;
        let s = (self.val / ext).saturating_add(1);
        ft - s.min(ft)
    }

    /// Computes cumulative frequency `fs` in `[0, 1 << ftb)` (RFC 6716 Section 4.1.3.1).
    #[inline]
    pub fn decode_bin(&mut self, ftb: u32) -> u32 {
        if ftb >= 31 {
            self.error = true;
            self.ext = 1;
            return 0;
        }
        let ext = self.rng >> ftb;
        if ext == 0 {
            self.error = true;
            self.ext = 1;
            return 0;
        }
        self.ext = ext;
        let s = (self.val / ext).saturating_add(1);
        let ft = 1u32 << ftb;
        ft - s.min(ft)
    }

    /// Updates decoder state after symbol selection (RFC 6716 Section 4.1.2).
    #[inline]
    pub fn dec_update(&mut self, fl: u32, fh: u32, ft: u32) {
        let fh = fh.min(ft);
        let fl = fl.min(fh);
        let s = self.ext.wrapping_mul(ft - fh);
        self.val = self.val.wrapping_sub(s);
        if fl > 0 {
            self.rng = self.ext.wrapping_mul(fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(s);
        }
        self.normalize();
    }

    /// Decodes a single binary symbol where `P(1) = 2^(-logp)` (RFC 6716 Section 4.1.3.2).
    #[inline]
    pub fn dec_bit_logp(&mut self, logp: u32) -> i32 {
        if logp >= 32 {
            self.error = true;
            return 0;
        }
        let r = self.rng;
        let d = self.val;
        let s = r >> logp;
        if s == 0 {
            self.error = true;
            return 0;
        }
        let ret = if d >= s {
            self.val = d - s;
            self.rng = r - s;
            0
        } else {
            self.rng = s;
            1
        };
        self.normalize();
        ret
    }

    /// Decodes a symbol from an inverse CDF table with `ft = 1 << ftb` (RFC 6716 Section 4.1.3.3).
    #[inline]
    pub fn dec_icdf(&mut self, icdf: &[u8], ftb: u32) -> usize {
        if icdf.is_empty() || ftb >= 32 {
            self.error = true;
            return 0;
        }
        let mut s = self.rng;
        let d = self.val;
        let r = s >> ftb;
        let mut ret = 0usize;
        let mut v: u32;
        loop {
            let t = s;
            let c = if ret < icdf.len() {
                u32::from(icdf[ret])
            } else {
                0
            };
            v = r.wrapping_mul(c);
            ret += 1;
            if d >= v || ret >= icdf.len() {
                self.val = d.wrapping_sub(v);
                self.rng = t.wrapping_sub(v);
                break;
            }
            s = v;
        }
        self.normalize();
        ret - 1
    }

    /// Decodes `bits` raw bits packed backwards from the end of the frame (RFC 6716 Section 4.1.4).
    #[inline]
    pub fn dec_bits(&mut self, bits: u32) -> u32 {
        if bits == 0 {
            return 0;
        }
        if bits > 32 {
            self.error = true;
            return 0;
        }
        let mut window = self.end_window;
        let mut available = self.nend_bits;
        while available < bits {
            if available > 56 {
                self.error = true;
                break;
            }
            window |= u64::from(self.read_byte_from_end()) << available;
            available += 8;
        }
        let mask = if bits == 32 {
            u64::from(u32::MAX)
        } else {
            (1u64 << bits) - 1
        };
        let ret = (window & mask) as u32;
        self.end_window = window >> bits;
        self.nend_bits = available.saturating_sub(bits);
        self.nbits_total = self.nbits_total.saturating_add(bits as i32);
        ret
    }

    /// Decodes a uniformly distributed integer in `[0, ft)` (RFC 6716 Section 4.1.5).
    #[inline]
    pub fn dec_uint(&mut self, ft: u32) -> u32 {
        if ft <= 1 {
            return 0;
        }
        let ftb = ilog(ft - 1);
        if ftb <= 8 {
            let t = self.decode(ft);
            self.dec_update(t, t + 1, ft);
            t
        } else {
            let rem_bits = ftb - 8;
            let top_ft = ((ft - 1) >> rem_bits) + 1;
            let mut t = self.decode(top_ft);
            self.dec_update(t, t + 1, top_ft);
            t = (t << rem_bits) | self.dec_bits(rem_bits);
            if t >= ft {
                self.error = true;
                ft - 1
            } else {
                t
            }
        }
    }

    /// Decodes a signed Laplace-distributed integer (RFC 6716 Section 4.3.2.1).
    pub fn dec_laplace(&mut self, mut fs: u32, decay: u32) -> i32 {
        fs = fs.min(32_768);
        let mut val = 0i32;
        let fm = self.decode_bin(15);
        let mut fl = 0u32;
        if fm >= fs {
            val += 1;
            fl = fs;
            // Geometric initial frequency reserving 2*LAPLACE_NMIN=32 tail units.
            fs = (((32_768u32.saturating_sub(32).saturating_sub(fs))
                .wrapping_mul(32_768u32.saturating_sub(decay)))
                >> 16)
                .saturating_add(1);
            // Search for the symbol bucket where fl <= fm < fl + 2 * fs
            while fs > 1 && fm >= fl.saturating_add(fs.saturating_mul(2)) {
                val = val.saturating_add(1);
                fl = fl.saturating_add(fs.saturating_mul(2));
                fs = (((fs - 1).wrapping_mul(decay)) >> 15).saturating_add(1);
            }
            if fs <= 1 {
                let di = fm.saturating_sub(fl) >> 1;
                val = val.saturating_add(di as i32);
                fl = fl.saturating_add(di.saturating_mul(2));
            }
            if fm >= fl.saturating_add(fs) {
                fl = fl.saturating_add(fs);
            } else {
                val = -val;
            }
        }
        let fl = fl.min(32_768);
        let fh = fl.saturating_add(fs).min(32_768);
        self.dec_update(fl, fh, 32_768);
        val
    }
}

// ---- Top-Level Opus Decoder (RFC 6716) ----

/// Pure-Rust stateful Opus decoder supporting SILK, Hybrid, and CELT modes at 48 kHz.
#[derive(Debug, Clone)]
pub struct OpusDecoder {
    pub channels: u16,
    pub gain_linear: f32,
    pub pre_skip: u16,
    celt: celt::CeltDecoder,
    silk: silk::SilkDecoder,
    prev_mode: Option<OpusMode>,
    prev_bandwidth: Option<OpusBandwidth>,
    prev_celt_redundancy_end: bool,
}

impl OpusDecoder {
    /// Creates a new Opus decoder for `1` or `2` channels at 48 kHz.
    #[must_use]
    pub fn new(channels: u16, pre_skip: u16, output_gain_q8: i16) -> Self {
        let ch = channels.clamp(1, 2) as usize;
        let gain_linear = if output_gain_q8 == 0 {
            1.0
        } else {
            10.0f32.powf(f32::from(output_gain_q8) / (20.0 * 256.0))
        };
        Self {
            channels: ch as u16,
            gain_linear,
            pre_skip,
            celt: celt::CeltDecoder::new(ch),
            silk: silk::SilkDecoder::new(ch),
            prev_mode: None,
            prev_bandwidth: None,
            prev_celt_redundancy_end: false,
        }
    }

    /// Constructs a decoder from an RFC 7845 `OpusHead` header packet (if present).
    pub fn from_opus_head(head_bytes: &[u8]) -> Result<Self, i32> {
        let head = parse_opus_head(head_bytes)?;
        Ok(Self::new(
            u16::from(head.channels),
            head.pre_skip,
            head.output_gain_q8,
        ))
    }

    /// Resets all internal decoder state (used on seek or stream flush).
    pub fn reset(&mut self) {
        self.celt.reset();
        self.silk.reset();
        self.prev_mode = None;
        self.prev_bandwidth = None;
        self.prev_celt_redundancy_end = false;
    }

    /// Decodes a single Opus packet into interleaved 48 kHz `f32` PCM samples.
    pub fn decode_packet(&mut self, packet: &[u8]) -> Result<Vec<f32>, i32> {
        let (toc, frames) = parse_packet_frames(packet)?;
        let out_ch = self.channels as usize;
        let enc_ch = toc.encoded_channels();
        let mut out = Vec::with_capacity(frames.len() * toc.frame_samples_48k * out_ch);

        for frame in frames {
            let n = toc.frame_samples_48k;
            if frame.is_empty() {
                // DTX / lost frame: emit concealed silence matching frame duration.
                out.resize(out.len() + n * out_ch, 0.0);
                continue;
            }
            if let Some(prev) = self.prev_mode {
                if prev != toc.mode {
                    if toc.mode == OpusMode::CeltOnly && !self.prev_celt_redundancy_end {
                        self.celt.reset();
                    } else if prev == OpusMode::CeltOnly {
                        self.silk.reset();
                    }
                }
            }
            let mut this_celt_redundancy_end = false;

            let mut ec = EcDec::new(frame);
            let mut frame_pcm = vec![0.0f32; n * out_ch];
            match toc.mode {
                OpusMode::CeltOnly => {
                    let end_band = toc.bandwidth.celt_end_band();
                    self.celt.decode_frame(
                        &mut ec,
                        n,
                        0,
                        end_band,
                        enc_ch,
                        out_ch,
                        false,
                        &mut frame_pcm,
                    );
                }
                OpusMode::SilkOnly | OpusMode::Hybrid => {
                    let silk_bw = if toc.mode == OpusMode::Hybrid {
                        OpusBandwidth::Wideband
                    } else {
                        toc.bandwidth
                    };
                    let mut silk_pcm = vec![0.0f32; n * out_ch];
                    self.silk
                        .decode_frame(&mut ec, silk_bw, n, enc_ch, out_ch, &mut silk_pcm);
                    // RFC 6716 Section 4.5.1: Optional 5 ms CELT redundancy frame after SILK.
                    // `celt_to_silk == true` (bit=1): CELT -> SILK/Hybrid transition (redundancy at start).
                    // `celt_to_silk == false` (bit=0): SILK/Hybrid -> CELT transition (redundancy at end).
                    let mut redundant_bytes = 0usize;
                    let mut celt_redundancy = false;
                    let mut celt_to_silk = false;
                    let told = ec.tell();
                    let frame_bits = (frame.len() as i32).saturating_mul(8);
                    if told.saturating_add(17) <= frame_bits {
                        let red = ec.dec_bit_logp(12) != 0;
                        if red {
                            celt_redundancy = true;
                            celt_to_silk = ec.dec_bit_logp(1) != 0;
                            let rb = (ec.dec_uint(256) + 2) as usize;
                            let avail = frame.len().saturating_sub(
                                ((ec.tell().saturating_add(7)).max(0) / 8) as usize,
                            );
                            if rb <= avail {
                                redundant_bytes = rb;
                                ec.shrink_end(redundant_bytes);
                            } else {
                                celt_redundancy = false;
                            }
                        }
                    }

                    // If redundancy is at the start (CELT -> SILK/Hybrid), decode before CELT reset.
                    let mut red_pcm = Vec::new();
                    if celt_redundancy && celt_to_silk && redundant_bytes > 0 {
                        let red_slice = &frame[frame.len() - redundant_bytes..];
                        let mut red_ec = EcDec::new(red_slice);
                        red_pcm.resize(240 * out_ch, 0.0);
                        self.celt.decode_frame(
                            &mut red_ec,
                            240,
                            0,
                            toc.bandwidth.celt_end_band(),
                            enc_ch,
                            out_ch,
                            false,
                            &mut red_pcm,
                        );
                    }

                    if toc.mode == OpusMode::Hybrid {
                        let end_band = toc.bandwidth.celt_end_band();
                        let mut celt_pcm = vec![0.0f32; n * out_ch];
                        self.celt.decode_frame(
                            &mut ec,
                            n,
                            17,
                            end_band,
                            enc_ch,
                            out_ch,
                            true,
                            &mut celt_pcm,
                        );
                        for i in 0..frame_pcm.len() {
                            frame_pcm[i] = silk_pcm[i] + celt_pcm[i];
                        }
                    } else {
                        frame_pcm.copy_from_slice(&silk_pcm);
                    }

                    if celt_redundancy && redundant_bytes > 0 {
                        if celt_to_silk {
                            // Crossfade 5 ms CELT redundancy at start of frame (samples 0..120)
                            let fade = 120usize.min(n);
                            for i in 0..fade {
                                let w = tables::WINDOW120[i] * tables::WINDOW120[i];
                                for ch in 0..out_ch {
                                    let idx = i * out_ch + ch;
                                    frame_pcm[idx] = (1.0 - w) * red_pcm[idx] + w * frame_pcm[idx];
                                }
                            }
                        } else {
                            // Transition SILK/Hybrid -> CELT: reset CELT for fullband 5 ms redundancy
                            // frame so the next CeltOnly frame inherits exact energy/overlap/deemph state.
                            self.celt.reset();
                            let red_slice = &frame[frame.len() - redundant_bytes..];
                            let mut red_ec = EcDec::new(red_slice);
                            let mut red_end = vec![0.0f32; 240 * out_ch];
                            self.celt.decode_frame(
                                &mut red_ec,
                                240,
                                0,
                                toc.bandwidth.celt_end_band(),
                                enc_ch,
                                out_ch,
                                false,
                                &mut red_end,
                            );
                            // Crossfade last 240 samples: first 120 fade SILK/Hybrid -> CELT, last 120 pure CELT.
                            if n >= 240 {
                                let base = n - 240;
                                for i in 0..120 {
                                    let w = tables::WINDOW120[i] * tables::WINDOW120[i];
                                    for ch in 0..out_ch {
                                        let dst = (base + i) * out_ch + ch;
                                        let src = i * out_ch + ch;
                                        frame_pcm[dst] =
                                            (1.0 - w) * frame_pcm[dst] + w * red_end[src];
                                    }
                                }
                                for i in 120..240 {
                                    for ch in 0..out_ch {
                                        frame_pcm[(base + i) * out_ch + ch] =
                                            red_end[i * out_ch + ch];
                                    }
                                }
                            }
                            this_celt_redundancy_end = true;
                        }
                    }
                }
            }
            self.prev_celt_redundancy_end = this_celt_redundancy_end;

            if self.gain_linear != 1.0 {
                for s in &mut frame_pcm {
                    let v = *s * self.gain_linear;
                    *s = if v.is_finite() { v } else { 0.0 };
                }
            } else {
                for s in &mut frame_pcm {
                    if !s.is_finite() {
                        *s = 0.0;
                    }
                }
            }
            out.extend_from_slice(&frame_pcm);
            self.prev_mode = Some(toc.mode);
            self.prev_bandwidth = Some(toc.bandwidth);
        }
        Ok(out)
    }
}

/// Converts an Ogg Opus `duration_100ns` (floor-divided from `granule_position - pre_skip`)
/// back to the exact 48 kHz sample count per RFC 7845 Section 4.
#[must_use]
pub const fn ogg_duration_100ns_to_samples_48k(duration_100ns: u64) -> u64 {
    if duration_100ns == 0 {
        0
    } else {
        (duration_100ns as u128 * (OPUS_SAMPLE_RATE as u128)).div_ceil(10_000_000u128) as u64
    }
}

/// Converts a Matroska `DiscardPadding` value (signed nanoseconds) to signed 48 kHz
/// sample count, rounding half away from zero.
#[must_use]
pub const fn discard_padding_ns_to_samples_48k(discard_ns: i64) -> i64 {
    if discard_ns == 0 {
        return 0;
    }
    let mag = (discard_ns as i128).unsigned_abs();
    let samples = (mag * (OPUS_SAMPLE_RATE as u128) + 500_000_000u128) / 1_000_000_000u128;
    let clamped = if samples > i64::MAX as u128 {
        i64::MAX
    } else {
        samples as i64
    };
    if discard_ns < 0 {
        -clamped
    } else {
        clamped
    }
}

/// Converts a Matroska `CodecDelay` value (unsigned nanoseconds) to 48 kHz `pre_skip` samples.
#[must_use]
pub const fn codec_delay_ns_to_pre_skip_u16(delay_ns: u64) -> u16 {
    if delay_ns == 0 {
        return 0;
    }
    let samples =
        (delay_ns as u128 * (OPUS_SAMPLE_RATE as u128) + 500_000_000u128) / 1_000_000_000u128;
    if samples > u16::MAX as u128 {
        u16::MAX
    } else {
        samples as u16
    }
}

/// Cursor-tracking decoder wrapper used by `IMFSourceReader` for Ogg Opus and WebM `A_OPUS`.
#[derive(Debug, Clone)]
pub struct OpusDecoderState {
    pub decoder: OpusDecoder,
    pub pre_skip_remaining: usize,
    pub max_output_frames: Option<u64>,
    pub emitted_frames: u64,
    pub last_cursor: Option<usize>,
}

impl OpusDecoderState {
    /// Creates a new cursor-tracking state from an `OpusHead` blob or fallback channel count.
    #[must_use]
    pub fn from_header_or_channels(header_data: &[u8], channels: u16, pre_skip_hint: u16) -> Self {
        let mut decoder = OpusDecoder::from_opus_head(header_data)
            .unwrap_or_else(|_| OpusDecoder::new(channels, pre_skip_hint, 0));
        if decoder.pre_skip == 0 && pre_skip_hint > 0 {
            decoder.pre_skip = pre_skip_hint;
        }
        let pre_skip_remaining = usize::from(decoder.pre_skip);
        Self {
            decoder,
            pre_skip_remaining,
            max_output_frames: None,
            emitted_frames: 0,
            last_cursor: None,
        }
    }

    /// Sets the RFC 7845 Section 4 container EOF limit (in 48 kHz samples per channel,
    /// after `pre_skip` removal) derived from the final Ogg page `granule_position`.
    pub fn set_max_output_frames(&mut self, max_frames: Option<u64>) {
        self.max_output_frames = max_frames;
    }

    /// Resets decoder state, pre-skip tracking, and emitted frame counter (called on seek or format change).
    pub fn reset(&mut self) {
        self.decoder.reset();
        self.pre_skip_remaining = usize::from(self.decoder.pre_skip);
        self.emitted_frames = 0;
        self.last_cursor = None;
    }

    /// Decodes a packet and trims any remaining RFC 7845 `pre_skip` samples and
    /// trailing samples beyond `max_output_frames` cleanly.
    #[allow(dead_code)]
    pub fn decode_next_packet(
        &mut self,
        cursor: usize,
        packet: &[u8],
        out_fmt: OpusOutputFormat,
    ) -> Result<(Vec<u8>, usize), i32> {
        self.decode_next_packet_with_discard(cursor, packet, 0, out_fmt)
    }

    /// Decodes a packet, applying `pre_skip`, optional Matroska `DiscardPadding`
    /// (positive trims from end, negative trims from start), and `max_output_frames`.
    pub fn decode_next_packet_with_discard(
        &mut self,
        cursor: usize,
        packet: &[u8],
        discard_padding_ns: i64,
        out_fmt: OpusOutputFormat,
    ) -> Result<(Vec<u8>, usize), i32> {
        if out_fmt == OpusOutputFormat::NativeOpus {
            self.last_cursor = Some(cursor);
            return Ok((packet.to_vec(), 0));
        }
        if self.last_cursor != Some(cursor.wrapping_sub(1)) && cursor == 0 {
            self.reset();
        } else if let Some(prev) = self.last_cursor {
            if Some(cursor) != prev.checked_add(1) {
                self.decoder.reset();
                self.pre_skip_remaining = 0;
            }
        }
        let pcm = self.decoder.decode_packet(packet)?;
        self.last_cursor = Some(cursor);
        let ch = self.decoder.channels as usize;
        let total_frames = pcm.len() / ch;
        let skip = self.pre_skip_remaining.min(total_frames);
        self.pre_skip_remaining -= skip;
        let mut sliced = &pcm[skip * ch..];

        let discard_frames = discard_padding_ns_to_samples_48k(discard_padding_ns);
        let avail_frames = sliced.len() / ch;
        if discard_frames > 0 {
            let trim = usize::try_from(discard_frames)
                .unwrap_or(usize::MAX)
                .min(avail_frames);
            sliced = &sliced[..(avail_frames - trim) * ch];
        } else if discard_frames < 0 {
            let trim = usize::try_from(discard_frames.unsigned_abs())
                .unwrap_or(usize::MAX)
                .min(avail_frames);
            sliced = &sliced[trim * ch..];
        }

        if let Some(limit) = self.max_output_frames {
            let remaining =
                usize::try_from(limit.saturating_sub(self.emitted_frames)).unwrap_or(usize::MAX);
            let keep = (sliced.len() / ch).min(remaining);
            sliced = &sliced[..keep * ch];
            self.emitted_frames = self.emitted_frames.saturating_add(keep as u64);
        } else {
            self.emitted_frames = self
                .emitted_frames
                .saturating_add((sliced.len() / ch) as u64);
        }
        let encoded = encode_opus_pcm(sliced, out_fmt);
        Ok((encoded, skip))
    }
}

/// Convenience helper for `IMFSourceReader` decoding a demuxed Opus sample at `cursor`.
#[allow(clippy::too_many_arguments)]
pub fn decode_demuxed_opus_sample(
    packet_source: &[u8],
    samples: &[DemuxedSample],
    cursor: usize,
    header_data: &[u8],
    channels: u16,
    pre_skip_hint: u16,
    max_output_frames: Option<u64>,
    out_fmt: OpusOutputFormat,
    state: &mut Option<OpusDecoderState>,
) -> Result<(Vec<u8>, i64, i64, usize), i32> {
    decode_demuxed_opus_sample_with_discard(
        packet_source,
        samples,
        &[],
        cursor,
        header_data,
        channels,
        pre_skip_hint,
        max_output_frames,
        out_fmt,
        state,
    )
}

/// Convenience helper for `IMFSourceReader` decoding a demuxed Opus sample with optional
/// per-sample Matroska `DiscardPadding` values (signed nanoseconds).
#[allow(clippy::too_many_arguments)]
pub fn decode_demuxed_opus_sample_with_discard(
    packet_source: &[u8],
    samples: &[DemuxedSample],
    sample_discard_padding_ns: &[i64],
    mut cursor: usize,
    header_data: &[u8],
    channels: u16,
    pre_skip_hint: u16,
    max_output_frames: Option<u64>,
    out_fmt: OpusOutputFormat,
    state: &mut Option<OpusDecoderState>,
) -> Result<(Vec<u8>, i64, i64, usize), i32> {
    if cursor >= samples.len() {
        return Err(MF_E_END_OF_STREAM);
    }
    if out_fmt == OpusOutputFormat::NativeOpus {
        let smp = samples[cursor];
        let pkt_end = smp
            .offset
            .checked_add(smp.size)
            .ok_or(MF_E_INVALIDMEDIATYPE)?;
        let pkt = packet_source
            .get(smp.offset..pkt_end)
            .ok_or(MF_E_INVALIDMEDIATYPE)?;
        return Ok((
            pkt.to_vec(),
            smp.timestamp_100ns,
            smp.duration_100ns,
            cursor + 1,
        ));
    }
    let st = state.get_or_insert_with(|| {
        OpusDecoderState::from_header_or_channels(header_data, channels, pre_skip_hint)
    });
    st.set_max_output_frames(max_output_frames);
    let ch = st.decoder.channels as usize;
    let bps = out_fmt.bits_per_sample() as usize / 8;
    let frame_bytes = ch.saturating_mul(bps);
    if frame_bytes == 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    while cursor < samples.len() {
        let smp = samples[cursor];
        // On non-sequential seeks into the middle of an Ogg stream, realign emitted_frames
        // to the packet timestamp so granule end-trimming remains accurate.
        if cursor > 0
            && st
                .last_cursor
                .is_some_and(|prev| Some(cursor) != prev.checked_add(1))
        {
            st.emitted_frames =
                ogg_duration_100ns_to_samples_48k(smp.timestamp_100ns.max(0) as u64);
        }
        let pkt_end = smp
            .offset
            .checked_add(smp.size)
            .ok_or(MF_E_INVALIDMEDIATYPE)?;
        let pkt = packet_source
            .get(smp.offset..pkt_end)
            .ok_or(MF_E_INVALIDMEDIATYPE)?;
        let discard_ns = sample_discard_padding_ns.get(cursor).copied().unwrap_or(0);
        let (bytes, skipped) =
            st.decode_next_packet_with_discard(cursor, pkt, discard_ns, out_fmt)?;
        if !bytes.is_empty() {
            let emitted_frames = bytes.len() / frame_bytes;
            let dur =
                ((emitted_frames as u128 * 10_000_000u128) / u128::from(OPUS_SAMPLE_RATE)) as i64;
            let ts = if skipped > 0 { 0 } else { smp.timestamp_100ns };
            return Ok((bytes, ts, dur, cursor + 1));
        }
        cursor += 1;
    }
    Err(MF_E_END_OF_STREAM)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const SILK_WB_OPUS: &[u8] = &[
        0x4f, 0x67, 0x67, 0x53, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7b,
        0xd7, 0xd1, 0x31, 0x00, 0x00, 0x00, 0x00, 0xe7, 0x0e, 0x08, 0x91, 0x01, 0x13, 0x4f, 0x70,
        0x75, 0x73, 0x48, 0x65, 0x61, 0x64, 0x01, 0x01, 0x38, 0x01, 0x80, 0xbb, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x4f, 0x67, 0x67, 0x53, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x7b, 0xd7, 0xd1, 0x31, 0x01, 0x00, 0x00, 0x00, 0xe4, 0xc4, 0xa4, 0xc1, 0x01, 0x3d,
        0x4f, 0x70, 0x75, 0x73, 0x54, 0x61, 0x67, 0x73, 0x0c, 0x00, 0x00, 0x00, 0x4c, 0x61, 0x76,
        0x66, 0x36, 0x32, 0x2e, 0x33, 0x2e, 0x31, 0x30, 0x30, 0x01, 0x00, 0x00, 0x00, 0x1d, 0x00,
        0x00, 0x00, 0x65, 0x6e, 0x63, 0x6f, 0x64, 0x65, 0x72, 0x3d, 0x4c, 0x61, 0x76, 0x63, 0x36,
        0x32, 0x2e, 0x31, 0x31, 0x2e, 0x31, 0x30, 0x30, 0x20, 0x6c, 0x69, 0x62, 0x6f, 0x70, 0x75,
        0x73, 0x4f, 0x67, 0x67, 0x53, 0x00, 0x04, 0x38, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x7b, 0xd7, 0xd1, 0x31, 0x02, 0x00, 0x00, 0x00, 0xba, 0xa6, 0x2c, 0x94, 0x05, 0x37, 0x23,
        0x23, 0x1e, 0x15, 0x48, 0x81, 0x7c, 0xe8, 0x10, 0xec, 0xd1, 0x9a, 0x04, 0x80, 0x54, 0x0f,
        0x0d, 0x04, 0x9d, 0x14, 0x36, 0x04, 0xf1, 0x1d, 0x49, 0x0e, 0x6c, 0x25, 0x9b, 0x3e, 0x47,
        0x4a, 0xfe, 0x82, 0x7e, 0x7e, 0xcd, 0xc6, 0x44, 0xf4, 0x9f, 0x62, 0xfa, 0x31, 0xb7, 0x57,
        0x00, 0x10, 0xb0, 0x59, 0xa6, 0x2a, 0x04, 0xc9, 0xa6, 0x47, 0xf3, 0x27, 0xe0, 0x48, 0xa7,
        0x19, 0x04, 0x20, 0x7a, 0xd2, 0xe8, 0x6f, 0xf7, 0x52, 0xb9, 0xf1, 0x0d, 0xff, 0x47, 0x34,
        0x6e, 0xfb, 0xba, 0x41, 0x39, 0xbb, 0xdf, 0xc5, 0xb4, 0xe3, 0xbb, 0xb1, 0x38, 0xd3, 0x30,
        0x9e, 0x10, 0x38, 0x48, 0x9b, 0xa3, 0x03, 0xab, 0x45, 0xc1, 0xb8, 0xa5, 0x8e, 0x51, 0x36,
        0x96, 0xd9, 0x7f, 0xd7, 0xe0, 0x90, 0x86, 0xd6, 0xc5, 0x31, 0xff, 0x12, 0xef, 0x99, 0xfe,
        0xe9, 0xcc, 0x94, 0xcf, 0x88, 0x2b, 0xd4, 0xa0, 0x48, 0x9b, 0xa3, 0x03, 0xab, 0x45, 0xbc,
        0xca, 0x94, 0x56, 0xb1, 0x9b, 0x3d, 0xe5, 0x89, 0xc4, 0x09, 0x3f, 0xcd, 0xf8, 0xbe, 0x51,
        0x36, 0x47, 0xb4, 0x00, 0x8a, 0xc3, 0x29, 0xa3, 0x48, 0x06, 0x4d, 0xa6, 0x83, 0xcf, 0xd4,
        0xa5, 0x69, 0x60, 0xd0, 0x1a, 0x53, 0x61, 0xba, 0xd3, 0x0c, 0xff, 0x12, 0xb8, 0x26,
    ];

    pub(crate) const HYBRID_FB_OPUS: &[u8] = &[
        0x4f, 0x67, 0x67, 0x53, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xce,
        0x68, 0x1a, 0x3b, 0x00, 0x00, 0x00, 0x00, 0x94, 0xaf, 0x44, 0x4f, 0x01, 0x13, 0x4f, 0x70,
        0x75, 0x73, 0x48, 0x65, 0x61, 0x64, 0x01, 0x01, 0x38, 0x01, 0x80, 0xbb, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x4f, 0x67, 0x67, 0x53, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0xce, 0x68, 0x1a, 0x3b, 0x01, 0x00, 0x00, 0x00, 0xcb, 0x6f, 0x69, 0xf9, 0x01, 0x3d,
        0x4f, 0x70, 0x75, 0x73, 0x54, 0x61, 0x67, 0x73, 0x0c, 0x00, 0x00, 0x00, 0x4c, 0x61, 0x76,
        0x66, 0x36, 0x32, 0x2e, 0x33, 0x2e, 0x31, 0x30, 0x30, 0x01, 0x00, 0x00, 0x00, 0x1d, 0x00,
        0x00, 0x00, 0x65, 0x6e, 0x63, 0x6f, 0x64, 0x65, 0x72, 0x3d, 0x4c, 0x61, 0x76, 0x63, 0x36,
        0x32, 0x2e, 0x31, 0x31, 0x2e, 0x31, 0x30, 0x30, 0x20, 0x6c, 0x69, 0x62, 0x6f, 0x70, 0x75,
        0x73, 0x4f, 0x67, 0x67, 0x53, 0x00, 0x04, 0x78, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0xce, 0x68, 0x1a, 0x3b, 0x02, 0x00, 0x00, 0x00, 0x79, 0x27, 0x4d, 0xec, 0x04, 0x73, 0x49,
        0x4d, 0x37, 0x78, 0x81, 0x7b, 0xc6, 0x11, 0x76, 0xf4, 0x75, 0x00, 0x00, 0x07, 0x8e, 0xca,
        0x69, 0xdb, 0xbb, 0xcc, 0x48, 0xdc, 0x16, 0xbd, 0x9b, 0xd3, 0x58, 0x27, 0x78, 0x93, 0xbc,
        0x37, 0x44, 0x5e, 0xcf, 0x2d, 0x97, 0x00, 0x69, 0x80, 0x11, 0x80, 0x2c, 0x03, 0x38, 0xab,
        0x45, 0x61, 0xfd, 0x89, 0xb7, 0x7e, 0x0d, 0x17, 0xbf, 0x20, 0xa5, 0x2b, 0xb5, 0xea, 0x2b,
        0x5e, 0xd3, 0xa7, 0x48, 0xd1, 0x18, 0xf2, 0x0b, 0x5c, 0x01, 0x4f, 0x5f, 0xa1, 0x96, 0x21,
        0xae, 0xde, 0xe0, 0x53, 0x00, 0xd6, 0x65, 0x65, 0x3f, 0x1f, 0xa6, 0xcb, 0xb9, 0x77, 0xbf,
        0x97, 0x62, 0xc1, 0x12, 0xcf, 0x8d, 0xc2, 0x7d, 0xfd, 0x00, 0x80, 0xff, 0xfa, 0xc6, 0x88,
        0xb6, 0xde, 0x10, 0xb8, 0x4f, 0xc6, 0x23, 0x6b, 0xea, 0x87, 0xc9, 0x05, 0x78, 0x9e, 0x1e,
        0xa1, 0xe7, 0xfc, 0x95, 0x4d, 0x4e, 0xaa, 0x18, 0x0a, 0xca, 0x5d, 0x07, 0x64, 0x44, 0x34,
        0x94, 0x45, 0x3e, 0x66, 0x66, 0xca, 0x44, 0xed, 0x1f, 0x0d, 0x44, 0x6b, 0xf3, 0x4f, 0xcc,
        0xa5, 0x55, 0x45, 0x41, 0x9e, 0xb4, 0xf3, 0xfc, 0x13, 0x38, 0x65, 0x79, 0xed, 0x99, 0xf0,
        0x1b, 0x7f, 0xbd, 0x3c, 0x92, 0x73, 0xd5, 0xee, 0x8f, 0xeb, 0xab, 0x76, 0x32, 0xa5, 0xf4,
        0xa1, 0x0c, 0x35, 0xbe, 0xab, 0xbb, 0x61, 0x99, 0xbf, 0xbd, 0x78, 0x99, 0xc2, 0x5f, 0x75,
        0x9c, 0xfc, 0x4b, 0x3a, 0x45, 0xab, 0x5a, 0x7e, 0x7d, 0x7b, 0x37, 0x7c, 0x02, 0xb4, 0x4a,
        0x61, 0xf0, 0x89, 0x27, 0x87, 0xce, 0x50, 0xfb, 0xe3, 0xc3, 0x04, 0xcb, 0xaf, 0x99, 0x64,
        0x7c, 0x17, 0x1a, 0x33, 0x8d, 0xeb, 0xae, 0xba, 0x19, 0x9b, 0xdb, 0xe1, 0xd7, 0x19, 0xb5,
        0xc8, 0xa1, 0x79, 0xd6, 0x1c, 0xb3, 0x68, 0xe5, 0x2b, 0x25, 0x98, 0x0c, 0x5c, 0xbd, 0x64,
        0x08, 0x11, 0xbb, 0x14, 0xd0, 0xbb, 0x08, 0x0d, 0xf9, 0xff, 0xdb, 0x05, 0x78, 0x06, 0x30,
        0x66, 0x81, 0x73, 0xc6, 0xc0, 0x49, 0xb8, 0xcb, 0xca, 0x44, 0x98, 0x89, 0x1e, 0x7a, 0xb4,
        0x28, 0xd1, 0xd0, 0x02, 0x42, 0xb9, 0x24, 0x40, 0x87, 0xf4, 0x96, 0x19, 0x70, 0x95, 0x5b,
        0xad, 0xb9, 0x80, 0x86, 0xa8, 0x04, 0xcd, 0x4f, 0xd5, 0x87, 0x8a, 0x4c, 0x37, 0x5e, 0x14,
        0xdd, 0x81, 0x84, 0xcd, 0x65, 0x75, 0x21,
    ];

    pub(crate) const CELT_FB_OPUS: &[u8] = &[
        0x4f, 0x67, 0x67, 0x53, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x81,
        0x8d, 0x02, 0x1f, 0x00, 0x00, 0x00, 0x00, 0xbd, 0x97, 0x61, 0xf5, 0x01, 0x13, 0x4f, 0x70,
        0x75, 0x73, 0x48, 0x65, 0x61, 0x64, 0x01, 0x01, 0x38, 0x01, 0x80, 0xbb, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x4f, 0x67, 0x67, 0x53, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x81, 0x8d, 0x02, 0x1f, 0x01, 0x00, 0x00, 0x00, 0x78, 0x1d, 0xfc, 0x41, 0x01, 0x3d,
        0x4f, 0x70, 0x75, 0x73, 0x54, 0x61, 0x67, 0x73, 0x0c, 0x00, 0x00, 0x00, 0x4c, 0x61, 0x76,
        0x66, 0x36, 0x32, 0x2e, 0x33, 0x2e, 0x31, 0x30, 0x30, 0x01, 0x00, 0x00, 0x00, 0x1d, 0x00,
        0x00, 0x00, 0x65, 0x6e, 0x63, 0x6f, 0x64, 0x65, 0x72, 0x3d, 0x4c, 0x61, 0x76, 0x63, 0x36,
        0x32, 0x2e, 0x31, 0x31, 0x2e, 0x31, 0x30, 0x30, 0x20, 0x6c, 0x69, 0x62, 0x6f, 0x70, 0x75,
        0x73, 0x4f, 0x67, 0x67, 0x53, 0x00, 0x04, 0xb8, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x81, 0x8d, 0x02, 0x1f, 0x02, 0x00, 0x00, 0x00, 0xbe, 0x00, 0x76, 0x6f, 0x06, 0xff, 0xcf,
        0xff, 0x1a, 0xff, 0xda, 0xf8, 0x72, 0x49, 0x47, 0x27, 0x10, 0xe4, 0xc8, 0x5b, 0x78, 0x27,
        0x8b, 0x96, 0xe3, 0x73, 0xb2, 0x69, 0xf4, 0xd2, 0xc2, 0x55, 0xf4, 0x01, 0x65, 0x53, 0x6b,
        0xab, 0x53, 0xae, 0xba, 0x8e, 0x0c, 0x8d, 0xa2, 0xa2, 0x3b, 0x98, 0x2b, 0x35, 0x4e, 0x18,
        0xe5, 0x5d, 0x14, 0x1b, 0xe7, 0xec, 0x3e, 0xa0, 0x62, 0x51, 0x27, 0xf6, 0x7b, 0x78, 0xa8,
        0xc7, 0x70, 0xb6, 0xbb, 0x8a, 0x0f, 0x5c, 0x6f, 0x6c, 0x83, 0xf1, 0xad, 0x51, 0x91, 0xf5,
        0xa6, 0x10, 0x57, 0x53, 0x2a, 0xe2, 0xdb, 0x5f, 0x40, 0xd8, 0xe8, 0xed, 0x6a, 0x98, 0x11,
        0x46, 0x8c, 0x87, 0x36, 0x79, 0x88, 0x64, 0xc5, 0x97, 0x96, 0xb5, 0x5d, 0x88, 0x6e, 0xfb,
        0xa0, 0x38, 0xc5, 0xcd, 0x04, 0x16, 0x60, 0xea, 0xf8, 0x53, 0xcf, 0x41, 0xb4, 0x7e, 0x08,
        0xaa, 0x32, 0x28, 0x82, 0xdb, 0xd3, 0x56, 0xab, 0x4a, 0xd0, 0x0e, 0xf1, 0x62, 0x73, 0xd9,
        0x72, 0xb7, 0x1f, 0x89, 0xaf, 0xb9, 0x70, 0xfe, 0x9e, 0x5f, 0x02, 0x36, 0x5b, 0x64, 0x22,
        0x2d, 0x4e, 0x9b, 0xf1, 0x8f, 0x85, 0x89, 0xfc, 0xf8, 0x10, 0xca, 0x63, 0xc8, 0x3a, 0xd5,
        0x3b, 0x57, 0x6a, 0xfe, 0xcf, 0x76, 0xbb, 0x09, 0x2c, 0x00, 0x57, 0xa2, 0x17, 0x40, 0x0e,
        0xb8, 0xe9, 0x53, 0x3e, 0x80, 0xa5, 0xa3, 0x1e, 0xa9, 0x82, 0x11, 0x4c, 0x08, 0xdd, 0x3d,
        0x73, 0x67, 0x37, 0xb5, 0x3e, 0xea, 0x20, 0x2b, 0xd5, 0x7b, 0x70, 0x4b, 0x7e, 0x38, 0x73,
        0x63, 0x3f, 0x20, 0xd4, 0x69, 0x29, 0xed, 0x4c, 0x19, 0x1a, 0x22, 0x93, 0xdd, 0x07, 0x04,
        0x12, 0x82, 0xdb, 0xec, 0x70, 0x46, 0xf8, 0x50, 0x35, 0xae, 0xf6, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x04, 0x43, 0xf4, 0x98, 0x12, 0xc9, 0xde, 0x4a, 0xed, 0x54, 0x06, 0x76, 0x0c, 0x89,
        0x0d, 0x45, 0x1d, 0x4e, 0xa6, 0xae, 0x01, 0x33, 0xc2, 0xd7, 0x24, 0xee, 0xec, 0x09, 0x6c,
        0xab, 0x3e, 0x99, 0x60, 0xdd, 0x3d, 0x7e, 0xd7, 0x50, 0xe5, 0x93, 0xa6, 0x25, 0xcb, 0xa8,
        0x72, 0xd6, 0xd3, 0x14, 0x1a, 0x76, 0xe4, 0xf0, 0xde, 0xe4, 0x4d, 0xbc, 0x69, 0xe4, 0x0a,
        0xcb, 0xcc, 0xe6, 0xa9, 0x8c, 0x19, 0x99, 0xdc, 0x44, 0x16, 0xd1, 0x76, 0x0c, 0xb5, 0xd9,
        0x8a, 0xaf, 0x61, 0xec, 0x82, 0x21, 0xcf, 0xa3, 0x44, 0xc5, 0xbd, 0x10, 0xe7, 0xd1, 0x1b,
        0x24, 0x67, 0x49, 0xdf, 0x3d, 0x7b, 0x4e, 0x52, 0x1f, 0x55, 0xea, 0x91, 0x29, 0x48, 0xf6,
        0x82, 0x60, 0x33, 0x06, 0xbe, 0x2b, 0xf9, 0x54, 0xec, 0x98, 0xdb, 0x07, 0xa4, 0xa5, 0x88,
        0x29, 0x8b, 0xe0, 0xa9, 0x1c, 0x9f, 0xb1, 0xca, 0x43, 0x24, 0x32, 0x09, 0xe4, 0x6f, 0xec,
        0xbc, 0xab, 0xef, 0x12, 0x74, 0x9a, 0x7d, 0xa0, 0x4e, 0x27, 0xe3, 0x9a, 0x0e, 0x68, 0x98,
        0x91, 0x5c, 0x73, 0x5c, 0x25, 0x8b, 0x2b, 0xfa, 0x03, 0xc1, 0x6f, 0x4f, 0x84, 0xf0, 0x4a,
        0xc5, 0x75, 0x6d, 0x5c, 0x3b, 0x0e, 0xf0, 0x05, 0x32, 0xae, 0x70, 0xda, 0xc4, 0xc3, 0x0a,
        0x21, 0xfc, 0x25, 0x63, 0xae, 0x67, 0xa7, 0x31, 0x78, 0xdc, 0x7e, 0x8a, 0xed, 0xc6, 0x91,
        0x45, 0xdf, 0x44, 0x9b, 0x0c, 0x88, 0xc2, 0xb3, 0x56, 0x88, 0x13, 0xbc, 0x80, 0x09, 0x80,
        0xed, 0xdf, 0x80, 0x78, 0x8f, 0x57, 0xfa, 0x66, 0x48, 0x1a, 0x0d, 0xa3, 0xe4, 0xc1, 0x98,
        0x8a, 0xf8, 0xaf, 0xe9, 0x1d, 0xed, 0xda, 0xc7, 0x6e, 0x48, 0x40, 0x44, 0x60, 0x0f, 0x27,
        0x30, 0x6e, 0xde, 0xd4, 0xe5, 0xe9, 0xe1, 0x0b, 0xe9, 0x16, 0xf4, 0x9c, 0xad, 0xdb, 0xe8,
        0x20, 0xb4, 0x27, 0x2c, 0x52, 0xf1, 0x9c, 0xe4, 0x61, 0x65, 0x49, 0xd8, 0xa6, 0x4e, 0x74,
        0x0e, 0xd0, 0xd6, 0x68, 0x4c, 0x24, 0xc6, 0x7f, 0x67, 0x76, 0xd0, 0xe9, 0xc2, 0xa0, 0xe9,
        0x1e, 0x89, 0x65, 0xdc, 0x27, 0x64, 0x30, 0x3b, 0xe8, 0x05, 0xca, 0xc0, 0x10, 0xba, 0x2c,
        0x3e, 0xe8, 0x7b, 0x09, 0x41, 0x16, 0x5d, 0x9a, 0x5f, 0x2d, 0x7a, 0x7e, 0xae, 0xc5, 0x78,
        0x24, 0x81, 0x35, 0xa6, 0x8a, 0xf2, 0x04, 0x1a, 0xe1, 0x51, 0x9f, 0x5b, 0x17, 0xef, 0xe1,
        0x12, 0x56, 0x10, 0xb6, 0x88, 0xbe, 0xd9, 0x58, 0x6c, 0x49, 0x9a, 0x09, 0x36, 0x85, 0x77,
        0x6f, 0x72, 0xa5, 0x4c, 0xf9, 0xce, 0x9b, 0x0f, 0xdc, 0x2a, 0x84, 0x6d, 0x16, 0x5f, 0x25,
        0x16, 0xfe, 0x55, 0xb9, 0x16, 0x75, 0xa9, 0x8a, 0x4e, 0xe9, 0xdb, 0x08, 0x5d, 0xe4, 0xce,
        0x1e, 0xb4, 0xe2, 0xc7, 0x24, 0x24, 0xef, 0x08, 0xc9, 0x08, 0xc9, 0x69, 0x73, 0xf9, 0x1d,
        0x54, 0xdf, 0x20, 0xb1, 0x3a, 0xdc, 0x70, 0x16, 0xac, 0xce, 0x08, 0x3b, 0x45, 0xeb, 0xba,
        0x65, 0x4b, 0x86, 0x9a, 0x49, 0x12, 0x0c, 0x60, 0xa2, 0x57, 0x29, 0x0c, 0xd0, 0xd8, 0xa7,
        0x45, 0x4c, 0x69, 0x2f, 0x3e, 0x6b, 0xc6, 0x21, 0x63, 0xbe, 0xcf, 0xc0, 0x66, 0x95, 0x66,
        0x00, 0x1f, 0x4d, 0xa2, 0xeb, 0xfc, 0xac, 0x79, 0xae, 0xf0, 0x48, 0x7f, 0x29, 0x20, 0x4d,
        0xc4, 0x1f, 0xe9, 0x04, 0x48, 0xde, 0x0d, 0x82, 0x07, 0x70, 0x72, 0x0d, 0x49, 0xdb, 0x03,
        0x50, 0xb5, 0x5a, 0x6f, 0x1e, 0x3a, 0x63, 0x06, 0xb0, 0xb1, 0xb5, 0x9d, 0x11, 0xad, 0x38,
        0xff, 0x2b, 0x6b, 0x69, 0x3c, 0x80, 0xcc, 0x84, 0xad, 0x66, 0x22, 0x24, 0x17, 0x82, 0xa4,
        0xfb, 0xfe, 0x01, 0xed, 0x9e, 0x7d, 0x01, 0xef, 0x1b, 0x3e, 0x15, 0xee, 0xf8, 0x7b, 0x02,
        0x97, 0xe5, 0x71, 0xfd, 0xc7, 0x8c, 0x73, 0x19, 0x70, 0x5d, 0x63, 0x02, 0x1a, 0xb2, 0x4d,
        0xfe, 0xe0, 0xf9, 0xa4, 0x92, 0x02, 0x40, 0x9c, 0xa1, 0xb1, 0xfd, 0x5f, 0x4a, 0x0d, 0x85,
        0xa1, 0x8a, 0x46, 0x7c, 0x1a, 0xb6, 0xa6, 0xe6, 0x72, 0xdc, 0xa2, 0x71, 0x85, 0x82, 0xfa,
        0xab, 0x9d, 0xdc, 0x78, 0x47, 0x43, 0x86, 0x33, 0x12, 0xff, 0x17, 0xbb, 0x57, 0xa2, 0x7a,
        0xcb, 0x2d, 0x7e, 0x17, 0xbc, 0x67, 0x32, 0x79, 0x29, 0xad, 0xbc, 0x20, 0x89, 0x9d, 0xee,
        0x46, 0x8c, 0x29, 0xa5, 0x07, 0x26, 0x56, 0x07, 0xa6, 0x91, 0x15, 0xf9, 0x94, 0x8a, 0xfd,
        0xe9, 0x84, 0xfd, 0x06, 0x70, 0x27, 0x95, 0x70, 0xe3, 0xc7, 0x5f, 0x85, 0x30, 0x12, 0x82,
        0x5a, 0xd8, 0x23, 0x0c, 0x88, 0xb8, 0x40, 0x87, 0x43, 0xd7, 0x41, 0x04, 0x4e, 0x4e, 0x31,
        0x42, 0x9e, 0x51, 0xc4, 0x27, 0x51, 0xb5, 0x2e, 0x59, 0xd9, 0x47, 0xdb, 0x6d, 0xe1, 0x35,
        0xeb, 0x71, 0xda, 0xb2, 0x97, 0x26, 0x4a, 0x27, 0xec, 0x2c, 0x99, 0xa0, 0xa6, 0xb8, 0xec,
        0x03, 0xdf, 0x9f, 0x67, 0x31, 0xa3, 0x4a, 0x7c, 0xbf, 0xeb, 0xd5, 0x93, 0x5d, 0x18, 0xee,
        0x2b, 0x74, 0x24, 0x06, 0x26, 0x25, 0x6f, 0xac, 0x4c, 0x97, 0xf7, 0x59, 0x6b, 0x0a, 0xe1,
        0xe8, 0x48, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x01, 0xf0, 0xd9, 0xee, 0x4f, 0x9e, 0xb0, 0xc0, 0x96, 0x4d, 0x88,
        0x1a, 0xbe, 0x7d, 0x32, 0xc1, 0xdc, 0x4a, 0x4a, 0x7f, 0x3a, 0xbe, 0x82, 0x65, 0x4d, 0x4d,
        0xf7, 0xc9, 0xe4, 0x3b, 0x0f, 0x64, 0x00, 0x4e, 0x48, 0x80, 0x27, 0x24, 0x41, 0xa5, 0x6d,
        0xea, 0x8a, 0x2b, 0xbd, 0x1b, 0x68, 0x44, 0x6b, 0xe9, 0x92, 0xd0, 0xd0, 0xd7, 0xa0, 0x7a,
        0xec, 0xf5, 0x08, 0xa4, 0x5f, 0x1f, 0xd9, 0xa0, 0x7d, 0x0b, 0x30, 0x7e, 0x1f, 0x02, 0x07,
        0x85, 0x12, 0xc9, 0x78, 0x40, 0xc4, 0x11, 0x01, 0xa3, 0xd4, 0x27, 0x50, 0x15, 0x80, 0x52,
        0x9c, 0x48, 0x9c, 0x68, 0xd3, 0xb2, 0xad, 0xc3, 0x48, 0x50, 0xc9, 0xd3, 0x60, 0x20, 0xff,
        0x19, 0xef, 0x14, 0xd8, 0xb5,
    ];

    pub(crate) const WEBM_A_OPUS: &[u8] = &[
        0x1a, 0x45, 0xdf, 0xa3, 0x9f, 0x42, 0x86, 0x81, 0x01, 0x42, 0xf7, 0x81, 0x01, 0x42, 0xf2,
        0x81, 0x04, 0x42, 0xf3, 0x81, 0x08, 0x42, 0x82, 0x84, 0x77, 0x65, 0x62, 0x6d, 0x42, 0x87,
        0x81, 0x04, 0x42, 0x85, 0x81, 0x02, 0x18, 0x53, 0x80, 0x67, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x03, 0x41, 0x11, 0x4d, 0x9b, 0x74, 0xba, 0x4d, 0xbb, 0x8b, 0x53, 0xab, 0x84, 0x15,
        0x49, 0xa9, 0x66, 0x53, 0xac, 0x81, 0xa1, 0x4d, 0xbb, 0x8b, 0x53, 0xab, 0x84, 0x16, 0x54,
        0xae, 0x6b, 0x53, 0xac, 0x81, 0xd6, 0x4d, 0xbb, 0x8c, 0x53, 0xab, 0x84, 0x12, 0x54, 0xc3,
        0x67, 0x53, 0xac, 0x82, 0x01, 0x40, 0x4d, 0xbb, 0x8c, 0x53, 0xab, 0x84, 0x1c, 0x53, 0xbb,
        0x6b, 0x53, 0xac, 0x82, 0x03, 0x2b, 0xec, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x59,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x15,
        0x49, 0xa9, 0x66, 0xb0, 0x2a, 0xd7, 0xb1, 0x83, 0x0f, 0x42, 0x40, 0x4d, 0x80, 0x8c, 0x4c,
        0x61, 0x76, 0x66, 0x36, 0x32, 0x2e, 0x33, 0x2e, 0x31, 0x30, 0x30, 0x57, 0x41, 0x8c, 0x4c,
        0x61, 0x76, 0x66, 0x36, 0x32, 0x2e, 0x33, 0x2e, 0x31, 0x30, 0x30, 0x44, 0x89, 0x88, 0x40,
        0x51, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x16, 0x54, 0xae, 0x6b, 0xe5, 0xae, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x5c, 0xd7, 0x81, 0x01, 0x73, 0xc5, 0x88, 0x50, 0x5f, 0xc0,
        0x43, 0x59, 0xf4, 0x24, 0x03, 0x9c, 0x81, 0x00, 0x22, 0xb5, 0x9c, 0x83, 0x75, 0x6e, 0x64,
        0x88, 0x81, 0x00, 0x86, 0x86, 0x41, 0x5f, 0x4f, 0x50, 0x55, 0x53, 0x56, 0xaa, 0x83, 0x63,
        0x2e, 0xa0, 0x56, 0xbb, 0x84, 0x04, 0xc4, 0xb4, 0x00, 0x83, 0x81, 0x02, 0xe1, 0x91, 0x9f,
        0x81, 0x01, 0xb5, 0x88, 0x40, 0xe7, 0x70, 0x00, 0x00, 0x00, 0x00, 0x00, 0x62, 0x64, 0x81,
        0x10, 0x63, 0xa2, 0x93, 0x4f, 0x70, 0x75, 0x73, 0x48, 0x65, 0x61, 0x64, 0x01, 0x01, 0x38,
        0x01, 0x80, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x00, 0x12, 0x54, 0xc3, 0x67, 0xfc, 0x73, 0x73,
        0x9f, 0x63, 0xc0, 0x80, 0x67, 0xc8, 0x99, 0x45, 0xa3, 0x87, 0x45, 0x4e, 0x43, 0x4f, 0x44,
        0x45, 0x52, 0x44, 0x87, 0x8c, 0x4c, 0x61, 0x76, 0x66, 0x36, 0x32, 0x2e, 0x33, 0x2e, 0x31,
        0x30, 0x30, 0x73, 0x73, 0xd7, 0x63, 0xc0, 0x8b, 0x63, 0xc5, 0x88, 0x50, 0x5f, 0xc0, 0x43,
        0x59, 0xf4, 0x24, 0x03, 0x67, 0xc8, 0xa2, 0x45, 0xa3, 0x87, 0x45, 0x4e, 0x43, 0x4f, 0x44,
        0x45, 0x52, 0x44, 0x87, 0x95, 0x4c, 0x61, 0x76, 0x63, 0x36, 0x32, 0x2e, 0x31, 0x31, 0x2e,
        0x31, 0x30, 0x30, 0x20, 0x6c, 0x69, 0x62, 0x6f, 0x70, 0x75, 0x73, 0x67, 0xc8, 0xa1, 0x45,
        0xa3, 0x88, 0x44, 0x55, 0x52, 0x41, 0x54, 0x49, 0x4f, 0x4e, 0x44, 0x87, 0x93, 0x30, 0x30,
        0x3a, 0x30, 0x30, 0x3a, 0x30, 0x30, 0x2e, 0x30, 0x36, 0x38, 0x30, 0x30, 0x30, 0x30, 0x30,
        0x30, 0x00, 0x1f, 0x43, 0xb6, 0x75, 0x41, 0x64, 0xe7, 0x81, 0x00, 0xa3, 0xf7, 0x81, 0x00,
        0x00, 0x80, 0x78, 0x81, 0x7b, 0xc6, 0x11, 0x76, 0xf4, 0x75, 0x00, 0x00, 0x07, 0x8e, 0xca,
        0x69, 0xdb, 0xbb, 0xcc, 0x48, 0xdc, 0x16, 0xbd, 0x9b, 0xd3, 0x58, 0x27, 0x78, 0x93, 0xbc,
        0x37, 0x44, 0x5e, 0xcf, 0x2d, 0x97, 0x00, 0x69, 0x80, 0x11, 0x80, 0x2c, 0x03, 0x38, 0xab,
        0x45, 0x61, 0xfd, 0x89, 0xb7, 0x7e, 0x0d, 0x17, 0xbf, 0x20, 0xa5, 0x2b, 0xb5, 0xea, 0x2b,
        0x5e, 0xd3, 0xa7, 0x48, 0xd1, 0x18, 0xf2, 0x0b, 0x5c, 0x01, 0x4f, 0x5f, 0xa1, 0x96, 0x21,
        0xae, 0xde, 0xe0, 0x53, 0x00, 0xd6, 0x65, 0x65, 0x3f, 0x1f, 0xa6, 0xcb, 0xb9, 0x77, 0xbf,
        0x97, 0x62, 0xc1, 0x12, 0xcf, 0x8d, 0xc2, 0x7d, 0xfd, 0x00, 0x80, 0xff, 0xfa, 0xc6, 0x88,
        0xb6, 0xde, 0x10, 0xb8, 0x4f, 0xc6, 0x23, 0x6b, 0xea, 0x87, 0xc9, 0x05, 0xa3, 0xcd, 0x81,
        0x00, 0x15, 0x80, 0x78, 0x9e, 0x1e, 0xa1, 0xe7, 0xfc, 0x95, 0x4d, 0x4e, 0xaa, 0x18, 0x0a,
        0xca, 0x5d, 0x07, 0x64, 0x44, 0x34, 0x94, 0x45, 0x3e, 0x66, 0x66, 0xca, 0x44, 0xed, 0x1f,
        0x0d, 0x44, 0x6b, 0xf3, 0x4f, 0xcc, 0xa5, 0x55, 0x45, 0x41, 0x9e, 0xb4, 0xf3, 0xfc, 0x13,
        0x38, 0x65, 0x79, 0xed, 0x99, 0xf0, 0x1b, 0x7f, 0xbd, 0x3c, 0x92, 0x73, 0xd5, 0xee, 0x8f,
        0xeb, 0xab, 0x76, 0x32, 0xa5, 0xf4, 0xa1, 0x0c, 0x35, 0xbe, 0xab, 0xbb, 0x61, 0x99, 0xbf,
        0xbd, 0xa3, 0xd1, 0x81, 0x00, 0x29, 0x80, 0x78, 0x99, 0xc2, 0x5f, 0x75, 0x9c, 0xfc, 0x4b,
        0x3a, 0x45, 0xab, 0x5a, 0x7e, 0x7d, 0x7b, 0x37, 0x7c, 0x02, 0xb4, 0x4a, 0x61, 0xf0, 0x89,
        0x27, 0x87, 0xce, 0x50, 0xfb, 0xe3, 0xc3, 0x04, 0xcb, 0xaf, 0x99, 0x64, 0x7c, 0x17, 0x1a,
        0x33, 0x8d, 0xeb, 0xae, 0xba, 0x19, 0x9b, 0xdb, 0xe1, 0xd7, 0x19, 0xb5, 0xc8, 0xa1, 0x79,
        0xd6, 0x1c, 0xb3, 0x68, 0xe5, 0x2b, 0x25, 0x98, 0x0c, 0x5c, 0xbd, 0x64, 0x08, 0x11, 0xbb,
        0x14, 0xd0, 0xbb, 0x08, 0x0d, 0xf9, 0xff, 0xdb, 0x05, 0xa0, 0xc4, 0xa1, 0xbb, 0x81, 0x00,
        0x3d, 0x00, 0x78, 0x06, 0x30, 0x66, 0x81, 0x73, 0xc6, 0xc0, 0x49, 0xb8, 0xcb, 0xca, 0x44,
        0x98, 0x89, 0x1e, 0x7a, 0xb4, 0x28, 0xd1, 0xd0, 0x02, 0x42, 0xb9, 0x24, 0x40, 0x87, 0xf4,
        0x96, 0x19, 0x70, 0x95, 0x5b, 0xad, 0xb9, 0x80, 0x86, 0xa8, 0x04, 0xcd, 0x4f, 0xd5, 0x87,
        0x8a, 0x4c, 0x37, 0x5e, 0x14, 0xdd, 0x81, 0x84, 0xcd, 0x65, 0x75, 0x21, 0x75, 0xa2, 0x84,
        0x00, 0xcd, 0xfe, 0x60, 0x1c, 0x53, 0xbb, 0x6b, 0x91, 0xbb, 0x8f, 0xb3, 0x81, 0x00, 0xb7,
        0x8a, 0xf7, 0x81, 0x01, 0xf1, 0x82, 0x01, 0xc1, 0xf0, 0x81, 0x03,
    ];

    #[test]
    fn opus_head_tags_and_toc_parsing() {
        let parsed = crate::mfplat_ogg_flac::parse_ogg(SILK_WB_OPUS).unwrap();
        match &parsed.streams[0] {
            crate::mfplat_ogg_flac::OggStreamInfo::CompressedAudio {
                header_data,
                channels,
                pre_skip,
                ..
            } => {
                let head = parse_opus_head(header_data).unwrap();
                assert_eq!(head.channels, *channels as u8);
                assert_eq!(head.pre_skip, *pre_skip);
                assert_eq!(head.output_gain_q8, 0);
                assert!((head.output_gain_linear() - 1.0).abs() < 1e-6);
            }
            _ => panic!("expected compressed Opus audio stream"),
        }

        // Verify OpusHead output gain Q7.8 (+6 dB ~ 1.995x)
        let mut head_bytes: [u8; 19] = [
            b'O', b'p', b'u', b's', b'H', b'e', b'a', b'd', 1, 2, 0x38, 0x01, 0x80, 0xbb, 0, 0, 0,
            6, 0,
        ];
        let gain_head = parse_opus_head(&head_bytes).unwrap();
        assert!((gain_head.output_gain_linear() - 1.99526).abs() < 1e-3);
        head_bytes[9] = 0; // invalid channel count
        assert!(parse_opus_head(&head_bytes).is_err());

        // Verify OpusTags parsing (RFC 7845 Section 5.2)
        let mut tags_bytes = Vec::new();
        tags_bytes.extend_from_slice(b"OpusTags");
        tags_bytes.extend_from_slice(&4u32.to_le_bytes());
        tags_bytes.extend_from_slice(b"test");
        tags_bytes.extend_from_slice(&1u32.to_le_bytes());
        tags_bytes.extend_from_slice(&7u32.to_le_bytes());
        tags_bytes.extend_from_slice(b"k=value");
        let tags = parse_opus_tags(&tags_bytes).unwrap();
        assert_eq!(tags.vendor, "test");
        assert_eq!(tags.comments, vec!["k=value"]);

        // Verify all 32 TOC configs and celt_lm mapping
        for cfg in 0..32u8 {
            let toc = OpusToc::parse(cfg << 3);
            assert_eq!(toc.config, cfg);
            assert_eq!(toc.encoded_channels(), 1);
            let toc_st = OpusToc::parse((cfg << 3) | 0x04);
            assert_eq!(toc_st.encoded_channels(), 2);
            if cfg >= 16 {
                assert!(toc.celt_lm() <= 3);
            }
        }
    }

    #[test]
    fn opus_packet_framing_codes_0_1_2_3() {
        // Code 0: single frame
        let (toc0, f0) = parse_packet_frames(&[0xf8, 0xaa, 0xbb]).unwrap();
        assert_eq!(toc0.code, 0);
        assert_eq!(f0, vec![&[0xaa, 0xbb][..]]);

        // Code 1: two equal CBR frames
        let (toc1, f1) = parse_packet_frames(&[0xf9, 1, 2, 3, 4]).unwrap();
        assert_eq!(toc1.code, 1);
        assert_eq!(f1, vec![&[1, 2][..], &[3, 4][..]]);

        // Code 2: two VBR frames
        let (toc2, f2) = parse_packet_frames(&[0xfa, 2, 10, 11, 20, 21, 22]).unwrap();
        assert_eq!(toc2.code, 2);
        assert_eq!(f2, vec![&[10, 11][..], &[20, 21, 22][..]]);

        // Code 3: CBR with 2 frames + padding
        let (toc3, f3) = parse_packet_frames(&[0xfb, 0x42, 0x01, 5, 6, 7, 8, 0]).unwrap();
        assert_eq!(toc3.code, 3);
        assert_eq!(f3, vec![&[5, 6][..], &[7, 8][..]]);

        // Code 3: VBR with 2 frames
        let (toc3v, f3v) = parse_packet_frames(&[0xfb, 0x82, 2, 1, 2, 3, 4, 5]).unwrap();
        assert_eq!(toc3v.code, 3);
        assert_eq!(f3v, vec![&[1, 2][..], &[3, 4, 5][..]]);
    }

    #[test]
    fn ec_dec_shrink_end_slices_trailing_redundancy_bytes() {
        let buf = [0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0];
        let mut ec = EcDec::new(&buf);
        assert_eq!(ec.storage(), 8);
        let _ = ec.dec_bit_logp(1);
        let tell_before = ec.tell();
        ec.shrink_end(3);
        assert_eq!(ec.storage(), 5);
        assert_eq!(ec.tell(), tell_before);
        // Raw bits after shrinking must read from the new tail byte (buf[4] = 0x9A, low nibble = 0xA).
        assert_eq!(ec.dec_bits(4), 0xA);
    }

    fn decode_ogg_all(bytes: &[u8], fmt: OpusOutputFormat) -> (Vec<u8>, usize) {
        let parsed = crate::mfplat_ogg_flac::parse_ogg(bytes).unwrap();
        match &parsed.streams[0] {
            crate::mfplat_ogg_flac::OggStreamInfo::CompressedAudio {
                channels,
                pre_skip,
                header_data,
                samples,
                ..
            } => {
                let mut dec =
                    OpusDecoderState::from_header_or_channels(header_data, *channels, *pre_skip);
                let mut out = Vec::new();
                let mut total_skipped = 0usize;
                for (i, s) in samples.iter().enumerate() {
                    let pkt = &parsed.packet_arena[s.offset..s.offset + s.size];
                    let (pcm, skipped) = dec.decode_next_packet(i, pkt, fmt).unwrap();
                    total_skipped += skipped;
                    out.extend_from_slice(&pcm);
                }
                // Seek reset check: decoding packet 0 again must re-apply pre_skip.
                let s0 = samples[0];
                let pkt0 = &parsed.packet_arena[s0.offset..s0.offset + s0.size];
                let (_, skipped_after_seek) = dec.decode_next_packet(0, pkt0, fmt).unwrap();
                assert_eq!(skipped_after_seek, *pre_skip as usize);
                (out, total_skipped)
            }
            _ => panic!("expected Opus Ogg audio stream"),
        }
    }

    #[test]
    fn embedded_silk_hybrid_celt_and_webm_decode_cleanly() {
        for (label, data) in [
            ("SILK WB", SILK_WB_OPUS),
            ("Hybrid FB", HYBRID_FB_OPUS),
            ("CELT FB", CELT_FB_OPUS),
        ] {
            let (f32_bytes, skipped) = decode_ogg_all(data, OpusOutputFormat::Float32);
            assert_eq!(skipped, 312, "{label}: pre_skip mismatch");
            assert!(!f32_bytes.is_empty(), "{label}: empty Float32 output");
            let samples: Vec<f32> = f32_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let rms = (samples.iter().map(|&v| v * v).sum::<f32>() / samples.len() as f32).sqrt();
            assert!(
                samples.iter().all(|v| v.is_finite() && v.abs() <= 1.0),
                "{label}: non-finite or clipped sample"
            );
            assert!(rms > 0.01, "{label}: unexpectedly quiet rms={rms}");

            let (i16_bytes, _) = decode_ogg_all(data, OpusOutputFormat::Pcm16);
            assert_eq!(i16_bytes.len(), samples.len() * 2, "{label}: PCM16 length");
        }

        // Verify WebM A_OPUS container decode
        let parsed = crate::mfplat_ebml::parse_ebml(WEBM_A_OPUS).unwrap();
        match &parsed.streams[0] {
            crate::mfplat_ebml::EbmlStreamInfo::Audio {
                channels,
                codec_private,
                samples,
                ..
            } => {
                let mut state = None;
                let (bytes, _ts, _dur, next) = decode_demuxed_opus_sample(
                    &parsed.data,
                    samples,
                    0,
                    codec_private,
                    *channels,
                    0,
                    None,
                    OpusOutputFormat::Float32,
                    &mut state,
                )
                .unwrap();
                assert_eq!(next, 1);
                assert!(!bytes.is_empty());
                let f32s: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                assert!(f32s.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
                assert!(f32s.iter().any(|&v| v.abs() > 0.01));
            }
            _ => panic!("expected WebM A_OPUS audio stream"),
        }
    }

    #[test]
    fn ogg_granule_position_end_trim_exact() {
        assert_eq!(ogg_duration_100ns_to_samples_48k(0), 0);
        assert_eq!(ogg_duration_100ns_to_samples_48k(5_000_000), 24_000);
        assert_eq!(ogg_duration_100ns_to_samples_48k(4_000_000), 19_200);
        assert_eq!(ogg_duration_100ns_to_samples_48k(8_000_000), 38_400);
        assert_eq!(ogg_duration_100ns_to_samples_48k(10_000_000), 48_000);

        for (label, data) in [
            ("SILK WB", SILK_WB_OPUS),
            ("Hybrid FB", HYBRID_FB_OPUS),
            ("CELT FB", CELT_FB_OPUS),
        ] {
            let parsed = crate::mfplat_ogg_flac::parse_ogg(data).unwrap();
            match &parsed.streams[0] {
                crate::mfplat_ogg_flac::OggStreamInfo::CompressedAudio {
                    channels,
                    pre_skip,
                    header_data,
                    samples,
                    duration_100ns,
                    ..
                } => {
                    let expected_frames = ogg_duration_100ns_to_samples_48k(*duration_100ns);
                    let mut state = None;
                    let mut total_frames = 0u64;
                    for i in 0..samples.len() {
                        let (bytes, _ts, _dur, _next) = decode_demuxed_opus_sample(
                            &parsed.packet_arena,
                            samples,
                            i,
                            header_data,
                            *channels,
                            *pre_skip,
                            (expected_frames > 0).then_some(expected_frames),
                            OpusOutputFormat::Float32,
                            &mut state,
                        )
                        .unwrap();
                        total_frames += (bytes.len() / (4 * (*channels as usize))) as u64;
                    }
                    assert!(expected_frames > 0, "{label}: expected non-zero duration");
                    assert_eq!(
                        total_frames, expected_frames,
                        "{label}: Ogg granule_position trim mismatch"
                    );
                }
                _ => panic!("expected Opus Ogg audio stream"),
            }
        }
    }

    #[test]
    fn webm_discard_padding_and_codec_delay_exact() {
        // Exact nanosecond -> 48 kHz sample conversions (Matroska CodecDelay & DiscardPadding).
        assert_eq!(codec_delay_ns_to_pre_skip_u16(0), 0);
        assert_eq!(codec_delay_ns_to_pre_skip_u16(2_500_000), 120);
        assert_eq!(codec_delay_ns_to_pre_skip_u16(6_500_000), 312);
        assert_eq!(discard_padding_ns_to_samples_48k(0), 0);
        assert_eq!(discard_padding_ns_to_samples_48k(17_500_000), 840);
        assert_eq!(discard_padding_ns_to_samples_48k(-2_500_000), -120);
        assert_eq!(discard_padding_ns_to_samples_48k(13_500_000), 648);

        // Verify positive DiscardPadding trims trailing samples and negative trims leading samples.
        let parsed = crate::mfplat_ebml::parse_ebml(WEBM_A_OPUS).unwrap();
        match &parsed.streams[0] {
            crate::mfplat_ebml::EbmlStreamInfo::Audio {
                channels,
                codec_private,
                samples,
                ..
            } => {
                let s0 = samples[0];
                let pkt0 = &parsed.data[s0.offset..s0.offset + s0.size];
                let mut dec_full =
                    OpusDecoderState::from_header_or_channels(codec_private, *channels, 0);
                let (full_bytes, _) = dec_full
                    .decode_next_packet_with_discard(0, pkt0, 0, OpusOutputFormat::Float32)
                    .unwrap();
                let bps = (*channels as usize) * 4;
                let full_frames = full_bytes.len() / bps;
                assert!(
                    full_frames >= 240,
                    "expected >= 240 frames, got {full_frames}"
                );

                // Positive DiscardPadding trims from end (120 frames = 2.5 ms).
                let mut dec_pos =
                    OpusDecoderState::from_header_or_channels(codec_private, *channels, 0);
                let (pos_bytes, _) = dec_pos
                    .decode_next_packet_with_discard(0, pkt0, 2_500_000, OpusOutputFormat::Float32)
                    .unwrap();
                assert_eq!(pos_bytes.len() / bps, full_frames - 120);
                assert_eq!(&pos_bytes[..], &full_bytes[..(full_frames - 120) * bps]);

                // Negative DiscardPadding trims from start (120 frames = 2.5 ms).
                let mut dec_neg =
                    OpusDecoderState::from_header_or_channels(codec_private, *channels, 0);
                let (neg_bytes, _) = dec_neg
                    .decode_next_packet_with_discard(0, pkt0, -2_500_000, OpusOutputFormat::Float32)
                    .unwrap();
                assert_eq!(neg_bytes.len() / bps, full_frames - 120);
                assert_eq!(&neg_bytes[..], &full_bytes[120 * bps..]);

                // pre_skip_hint applies when OpusHead.pre_skip is zero (no double-skip).
                let mut zero_head = codec_private.clone();
                if zero_head.len() >= 12 {
                    zero_head[10] = 0;
                    zero_head[11] = 0;
                }
                let mut dec_raw =
                    OpusDecoderState::from_header_or_channels(&zero_head, *channels, 0);
                let (raw_bytes, raw_skipped) = dec_raw
                    .decode_next_packet_with_discard(0, pkt0, 0, OpusOutputFormat::Float32)
                    .unwrap();
                assert_eq!(raw_skipped, 0);
                let raw_frames = raw_bytes.len() / bps;
                let mut dec_hint =
                    OpusDecoderState::from_header_or_channels(&zero_head, *channels, 120);
                let (hint_bytes, skipped) = dec_hint
                    .decode_next_packet_with_discard(0, pkt0, 0, OpusOutputFormat::Float32)
                    .unwrap();
                assert_eq!(skipped, 120);
                assert_eq!(hint_bytes.len() / bps, raw_frames - 120);
                assert_eq!(&hint_bytes[..], &raw_bytes[120 * bps..]);
            }
            _ => panic!("expected WebM A_OPUS audio stream"),
        }
    }

    #[test]
    #[ignore = "requires OPUS_ORACLE_DIR black-box ffmpeg fixtures"]
    fn opus_oracle_sweep() {
        let Ok(dir) = std::env::var("OPUS_ORACLE_DIR") else {
            return;
        };
        let mut entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                matches!(
                    p.extension().and_then(|s| s.to_str()),
                    Some("opus" | "webm")
                )
            })
            .collect();
        entries.sort();

        let filter = std::env::var("OPUS_FILTER").ok();
        for path in entries {
            if let Some(ref f) = filter {
                if !path
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .contains(f.as_str())
                {
                    continue;
                }
            }
            let ref_path = format!("{}.ref.f32", path.display());
            let Ok(ref_bytes) = std::fs::read(&ref_path) else {
                continue;
            };
            let ref_pcm: Vec<f32> = ref_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let raw = std::fs::read(&path).unwrap();
            let ext = path.extension().and_then(|s| s.to_str()).unwrap();
            let mut got_pcm = Vec::<f32>::new();
            let mut mode_summary = String::new();
            let channels;

            if ext == "opus" {
                let parsed = crate::mfplat_ogg_flac::parse_ogg(&raw).unwrap();
                match &parsed.streams[0] {
                    crate::mfplat_ogg_flac::OggStreamInfo::CompressedAudio {
                        channels: ch,
                        pre_skip,
                        header_data,
                        samples,
                        duration_100ns,
                        ..
                    } => {
                        channels = *ch as usize;
                        if let Some(s0) = samples.first() {
                            let pkt0 = &parsed.packet_arena[s0.offset..s0.offset + s0.size];
                            if let Ok((toc, frames)) = parse_packet_frames(pkt0) {
                                mode_summary = format!(
                                    "{:?}/{:?}/{}ms/{}ch/f={}",
                                    toc.mode,
                                    toc.bandwidth,
                                    toc.frame_samples_48k / 48,
                                    toc.encoded_channels(),
                                    frames.len()
                                );
                            }
                        }
                        let max_frames = (*duration_100ns > 0)
                            .then(|| ogg_duration_100ns_to_samples_48k(*duration_100ns));
                        let mut state = None;
                        let mut i = 0usize;
                        while i < samples.len() {
                            match decode_demuxed_opus_sample(
                                &parsed.packet_arena,
                                samples,
                                i,
                                header_data,
                                *ch,
                                *pre_skip,
                                max_frames,
                                OpusOutputFormat::Float32,
                                &mut state,
                            ) {
                                Ok((bytes, _ts, _dur, next)) => {
                                    for c in bytes.chunks_exact(4) {
                                        got_pcm.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                                    }
                                    i = next;
                                }
                                Err(_) => break,
                            }
                        }
                    }
                    _ => continue,
                }
            } else {
                let parsed = crate::mfplat_ebml::parse_ebml(&raw).unwrap();
                match &parsed.streams[0] {
                    crate::mfplat_ebml::EbmlStreamInfo::Audio {
                        channels: ch,
                        codec_private,
                        codec_delay_ns,
                        sample_discard_padding_ns,
                        samples,
                        ..
                    } => {
                        channels = *ch as usize;
                        mode_summary = format!("webm/{}ch", ch);
                        let pre_skip_hint = codec_delay_ns_to_pre_skip_u16(*codec_delay_ns);
                        let mut state = None;
                        let mut i = 0usize;
                        while i < samples.len() {
                            match decode_demuxed_opus_sample_with_discard(
                                &parsed.data,
                                samples,
                                sample_discard_padding_ns,
                                i,
                                codec_private,
                                *ch,
                                pre_skip_hint,
                                None,
                                OpusOutputFormat::Float32,
                                &mut state,
                            ) {
                                Ok((bytes, _ts, _dur, next)) => {
                                    for c in bytes.chunks_exact(4) {
                                        got_pcm.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                                    }
                                    i = next;
                                }
                                Err(_) => break,
                            }
                        }
                    }
                    _ => continue,
                }
            }

            let metrics = |lag_frames: isize| -> (f64, f64) {
                let n_f = (got_pcm.len() / channels).min(ref_pcm.len() / channels) as isize;
                let mut sg = 0.0f64;
                let mut sr = 0.0f64;
                let mut sgr = 0.0f64;
                let mut se = 0.0f64;
                let mut cnt = 0usize;
                for f in 0..n_f {
                    let rf = f + lag_frames;
                    if rf < 0 || rf >= n_f {
                        continue;
                    }
                    for c in 0..channels {
                        let g = f64::from(got_pcm[f as usize * channels + c]);
                        let r = f64::from(ref_pcm[rf as usize * channels + c]);
                        sg += g * g;
                        sr += r * r;
                        sgr += g * r;
                        let e = g - r;
                        se += e * e;
                        cnt += 1;
                    }
                }
                if cnt == 0 || sg < 1e-18 || sr < 1e-18 {
                    return (0.0, -99.0);
                }
                let corr = sgr / (sg * sr).sqrt();
                let snr = 10.0 * (sr / se.max(1e-18)).log10();
                (corr, snr)
            };

            let rms_g = (got_pcm
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / got_pcm.len().max(1) as f64)
                .sqrt();
            let rms_r = (ref_pcm
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / ref_pcm.len().max(1) as f64)
                .sqrt();
            let (r0, snr0) = metrics(0);
            let mut best_lag = 0isize;
            let mut best_r = r0;
            let mut best_snr = snr0;
            for lag in -240..=240 {
                let (rr, ss) = metrics(lag);
                if rr > best_r {
                    best_r = rr;
                    best_snr = ss;
                    best_lag = lag;
                }
            }
            let name = path.file_name().unwrap().to_string_lossy();
            println!(
                "{name:<28} [{mode_summary:<26}] got={:>5} want={:>5} rms={rms_g:.4}/{rms_r:.4} lag0(r={r0:+.4}, snr={snr0:+6.2}dB) best(lag={best_lag:+4}, r={best_r:+.4}, snr={best_snr:+6.2}dB)",
                got_pcm.len(),
                ref_pcm.len()
            );
        }
    }

    #[test]
    fn entry746_opus_internal_hardening_regressions() {
        // Code 3 VBR + padding underflow regression.
        let vbr_pad_underflow = [0x03u8, 0xC2, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00];
        assert!(parse_packet_frames(&vbr_pad_underflow).is_err());

        // EcDec degenerate calls must never panic or infinite-loop.
        let mut ec = EcDec::new(&[]);
        assert_eq!(ec.decode(0), 0);
        assert!(ec.error);
        let _ = ec.decode(u32::MAX);
        let _ = ec.decode_bin(31);
        let _ = ec.decode_bin(32);
        ec.dec_update(10, 5, 8);
        ec.dec_update(0, 0, 100);
        let _ = ec.dec_bit_logp(31);
        let _ = ec.dec_bit_logp(32);
        let _ = ec.dec_icdf(&[], 8);
        let _ = ec.dec_icdf(&[0], 32);
        let _ = ec.dec_bits(32);
        let _ = ec.dec_bits(64);
        let _ = ec.dec_uint(0);
        let _ = ec.dec_uint(u32::MAX);
        let _ = ec.dec_laplace(40_000, 32_768);
        let _ = ec.tell_frac();

        // parse_opus_tags overflow regression.
        let mut bad_tags = Vec::from(&b"OpusTags"[..]);
        bad_tags.extend_from_slice(&(u32::MAX - 2).to_le_bytes());
        bad_tags.extend_from_slice(&[0u8; 8]);
        assert!(parse_opus_tags(&bad_tags).is_err());

        // OpusDecoderState extreme cursor & discard padding.
        let mut st = OpusDecoderState::from_header_or_channels(&[], 2, 312);
        st.set_max_output_frames(Some(0));
        let pkt = [0xFCu8, 0x00, 0x01, 0x02];
        let _ =
            st.decode_next_packet_with_discard(usize::MAX, &pkt, i64::MIN, OpusOutputFormat::Pcm16);
        let _ = st.decode_next_packet_with_discard(
            usize::MAX,
            &pkt,
            i64::MAX,
            OpusOutputFormat::Float32,
        );

        // decode_demuxed_opus_sample_with_discard OOB slice regression.
        let samples = [DemuxedSample {
            offset: usize::MAX - 4,
            size: 16,
            timestamp_100ns: 0,
            duration_100ns: 200_000,
            is_keyframe: true,
        }];
        let mut dec_state = None;
        assert!(decode_demuxed_opus_sample_with_discard(
            &[0u8; 8],
            &samples,
            &[0],
            0,
            &[],
            2,
            0,
            None,
            OpusOutputFormat::Pcm16,
            &mut dec_state,
        )
        .is_err());

        // CeltDecoder::decode_frame with invalid frame_size, band range, and short output slice.
        let mut celt = celt::CeltDecoder::new(2);
        let mut ec2 = EcDec::new(&[0u8; 16]);
        let mut short_out = [1.0f32; 4];
        celt.decode_frame(&mut ec2, 77, 0, 21, 2, 2, false, &mut short_out);
        celt.decode_frame(&mut ec2, 960, 25, 30, 2, 2, false, &mut short_out);
        celt.decode_frame(&mut ec2, 960, 0, 21, 2, 2, false, &mut short_out);
    }

    #[test]
    fn entry810_opus_mapping_packet_cap_and_ec_dec_bits_hardening() {
        // 1. parse_opus_head rejects invalid channel mapping entries & stream_count+coupled_count > 255.
        let mut bad_map = Vec::from(&b"OpusHead"[..]);
        bad_map.extend_from_slice(&[1, 2, 0, 0, 0x80, 0xBB, 0, 0, 0, 0, 1]);
        bad_map.extend_from_slice(&[1, 0, 0, 5]);
        assert!(parse_opus_head(&bad_map).is_err());

        let mut overflow_streams = Vec::from(&b"OpusHead"[..]);
        overflow_streams.extend_from_slice(&[1, 2, 0, 0, 0x80, 0xBB, 0, 0, 0, 0, 1]);
        overflow_streams.extend_from_slice(&[200, 100, 0, 1]);
        assert!(parse_opus_head(&overflow_streams).is_err());

        // 2. parse_packet_frames rejects oversized Code-3 padding DoS payloads in O(1).
        let mut huge_pkt = vec![0xFFu8; MAX_OPUS_PACKET_BYTES + 1];
        huge_pkt[0] = 0xFB;
        huge_pkt[1] = 0x41;
        assert!(parse_packet_frames(&huge_pkt).is_err());

        // 3. EcDec::dec_bits handles 25..=32-bit reads without premature truncation and flags >32.
        let raw = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let mut ec = EcDec::new(&raw);
        let _ = ec.dec_bits(1);
        let _ = ec.dec_bits(25);
        assert!(!ec.error);
        let _ = ec.dec_bits(33);
        assert!(ec.error);
    }
}
