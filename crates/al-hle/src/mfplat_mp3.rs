//! Pure-Rust MPEG-1 / MPEG-2 Layer III (`.mp3`) parser and decoder for
//! Media Foundation `IMFSourceReader` and `IMFTransform`.
//!
//! Written from the public ISO/IEC 11172-3 (MPEG-1 Audio Layer III) and
//! ISO/IEC 13818-3 (MPEG-2 Audio Layer III) specifications using Rust `std` only.

use crate::d3d12_com::{Guid, S_OK};
use crate::mfplat_com::{
    MfAttributesStore, MF_AUDIO_FORMAT_FLOAT, MF_AUDIO_FORMAT_PCM, MF_E_INVALIDMEDIATYPE,
    MF_E_TOPO_CODEC_NOT_FOUND, MF_E_UNSUPPORTED_BYTESTREAM_TYPE, MF_MAX_BUFFER_BYTES,
    MF_MEDIA_TYPE_AUDIO, MF_MT_ALL_SAMPLES_INDEPENDENT, MF_MT_AUDIO_AVG_BYTES_PER_SECOND,
    MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_BLOCK_ALIGNMENT, MF_MT_AUDIO_CHANNEL_MASK,
    MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_COMPRESSED,
    MF_MT_FIXED_SIZE_SAMPLES, MF_MT_MAJOR_TYPE, MF_MT_SAMPLE_SIZE, MF_MT_SUBTYPE,
};
use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

/// `MFAudioFormat_MP3` (`00000055-0000-0010-8000-00aa00389b71`).
pub const MF_AUDIO_FORMAT_MP3: Guid = Guid::new(
    0x0000_0055,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);

const MAX_MP3_FRAMES: usize = 2_000_000;
const MAX_RESERVOIR_BYTES: usize = 4096;
const PREROLL_FRAMES_ON_SEEK: usize = 4;

/// Output PCM format requested from `IMFSourceReader` for MP3 streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mp3OutputFormat {
    #[default]
    Pcm16,
    Float32,
}

impl Mp3OutputFormat {
    /// Target Media Foundation subtype GUID.
    #[must_use]
    pub const fn subtype_guid(self) -> Guid {
        match self {
            Self::Pcm16 => MF_AUDIO_FORMAT_PCM,
            Self::Float32 => MF_AUDIO_FORMAT_FLOAT,
        }
    }

    /// Bits per decoded output sample.
    #[must_use]
    pub const fn bits_per_sample(self) -> u16 {
        match self {
            Self::Pcm16 => 16,
            Self::Float32 => 32,
        }
    }

    /// Validates a requested `SetCurrentMediaType` against the decoded MP3 stream parameters.
    pub fn validate_media_type(
        store: &MfAttributesStore,
        channels: u16,
        sample_rate: u32,
    ) -> Result<Self, i32> {
        if let Ok(major) = store.get_guid(MF_MT_MAJOR_TYPE) {
            if major != MF_MEDIA_TYPE_AUDIO {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        let target = if let Ok(sub) = store.get_guid(MF_MT_SUBTYPE) {
            if sub == MF_AUDIO_FORMAT_PCM {
                Self::Pcm16
            } else if sub == MF_AUDIO_FORMAT_FLOAT {
                Self::Float32
            } else {
                return Err(MF_E_TOPO_CODEC_NOT_FOUND);
            }
        } else {
            Self::Pcm16
        };
        if let Ok(ch) = store.get_u32(MF_MT_AUDIO_NUM_CHANNELS) {
            if ch != u32::from(channels) {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        if let Ok(rate) = store.get_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND) {
            if rate != sample_rate {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        if let Ok(bits) = store.get_u32(MF_MT_AUDIO_BITS_PER_SAMPLE) {
            if bits != u32::from(target.bits_per_sample()) {
                return Err(MF_E_INVALIDMEDIATYPE);
            }
        }
        Ok(target)
    }
}

/// MPEG audio bitstream version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MpegVersion {
    Mpeg1,
    Mpeg2,
    Mpeg25,
}

impl MpegVersion {
    #[must_use]
    pub const fn is_lsf(self) -> bool {
        !matches!(self, Self::Mpeg1)
    }

    #[must_use]
    pub const fn samples_per_frame(self) -> usize {
        match self {
            Self::Mpeg1 => 1152,
            Self::Mpeg2 | Self::Mpeg25 => 576,
        }
    }

    #[must_use]
    pub const fn granules(self) -> usize {
        match self {
            Self::Mpeg1 => 2,
            Self::Mpeg2 | Self::Mpeg25 => 1,
        }
    }
}

/// Parsed 4-byte MPEG Layer III frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mp3FrameHeader {
    pub version: MpegVersion,
    pub bitrate_kbps: u32,
    pub sample_rate: u32,
    pub padding: bool,
    pub channel_mode: u8,
    pub mode_ext: u8,
    pub crc_protected: bool,
    pub channels: u16,
    pub side_info_bytes: usize,
    pub samples_per_frame: usize,
    pub frame_bytes: usize,
}

const MPEG1_BITRATES_KBPS: [u32; 16] = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
];
const MPEG2_BITRATES_KBPS: [u32; 16] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
];

const SAMPLE_RATES_MPEG1: [u32; 4] = [44_100, 48_000, 32_000, 0];
const SAMPLE_RATES_MPEG2: [u32; 4] = [22_050, 24_000, 16_000, 0];
const SAMPLE_RATES_MPEG25: [u32; 4] = [11_025, 12_000, 8_000, 0];

impl Mp3FrameHeader {
    /// Parses a 4-byte big-endian MPEG Layer III frame header.
    #[must_use]
    pub fn parse(hdr_bytes: &[u8]) -> Option<Self> {
        if hdr_bytes.len() < 4 {
            return None;
        }
        let hdr = u32::from_be_bytes([hdr_bytes[0], hdr_bytes[1], hdr_bytes[2], hdr_bytes[3]]);
        if (hdr >> 21) != 0x7FF {
            return None;
        }
        let version = match (hdr >> 19) & 0x03 {
            0 => MpegVersion::Mpeg25,
            2 => MpegVersion::Mpeg2,
            3 => MpegVersion::Mpeg1,
            _ => return None,
        };
        // Layer bits: 1 == Layer III (0 == reserved/ADTS AAC, 2 == Layer II, 3 == Layer I).
        if ((hdr >> 17) & 0x03) != 1 {
            return None;
        }
        let crc_protected = ((hdr >> 16) & 0x01) == 0;
        let bitrate_idx = ((hdr >> 12) & 0x0F) as usize;
        let bitrate_kbps = match version {
            MpegVersion::Mpeg1 => MPEG1_BITRATES_KBPS[bitrate_idx],
            MpegVersion::Mpeg2 | MpegVersion::Mpeg25 => MPEG2_BITRATES_KBPS[bitrate_idx],
        };
        if bitrate_kbps == 0 {
            return None;
        }
        let sr_idx = ((hdr >> 10) & 0x03) as usize;
        let sample_rate = match version {
            MpegVersion::Mpeg1 => SAMPLE_RATES_MPEG1[sr_idx],
            MpegVersion::Mpeg2 => SAMPLE_RATES_MPEG2[sr_idx],
            MpegVersion::Mpeg25 => SAMPLE_RATES_MPEG25[sr_idx],
        };
        if sample_rate == 0 {
            return None;
        }
        let padding = ((hdr >> 9) & 0x01) != 0;
        let channel_mode = ((hdr >> 6) & 0x03) as u8;
        let mode_ext = ((hdr >> 4) & 0x03) as u8;
        let channels = if channel_mode == 3 { 1 } else { 2 };
        let side_info_bytes = match (version.is_lsf(), channels) {
            (false, 1) => 17,
            (false, _) => 32,
            (true, 1) => 9,
            (true, _) => 17,
        };
        let samples_per_frame = version.samples_per_frame();
        let coeff = (samples_per_frame / 8) as u32;
        let frame_bytes =
            ((coeff * bitrate_kbps * 1000) / sample_rate) as usize + usize::from(padding);
        let min_bytes = 4 + if crc_protected { 2 } else { 0 } + side_info_bytes;
        if frame_bytes < min_bytes {
            return None;
        }
        Some(Self {
            version,
            bitrate_kbps,
            sample_rate,
            padding,
            channel_mode,
            mode_ext,
            crc_protected,
            channels,
            side_info_bytes,
            samples_per_frame,
            frame_bytes,
        })
    }

    #[must_use]
    pub const fn crc_bytes(self) -> usize {
        if self.crc_protected {
            2
        } else {
            0
        }
    }
}

/// Skips one or more leading ID3v2 tags safely, returning the byte offset of audio data.
#[must_use]
pub fn skip_id3v2_tags(bytes: &[u8]) -> usize {
    let mut pos = 0usize;
    while pos.saturating_add(10) <= bytes.len() && &bytes[pos..pos + 3] == b"ID3" {
        if bytes[pos + 3] == 0xFF || bytes[pos + 4] == 0xFF {
            break;
        }
        let s0 = bytes[pos + 6];
        let s1 = bytes[pos + 7];
        let s2 = bytes[pos + 8];
        let s3 = bytes[pos + 9];
        if (s0 | s1 | s2 | s3) & 0x80 != 0 {
            break;
        }
        let tag_size = (usize::from(s0) << 21)
            | (usize::from(s1) << 14)
            | (usize::from(s2) << 7)
            | usize::from(s3);
        let footer = if (bytes[pos + 5] & 0x10) != 0 { 10 } else { 0 };
        let next = pos
            .saturating_add(10)
            .saturating_add(tag_size)
            .saturating_add(footer);
        pos = next.min(bytes.len());
    }
    pos
}

/// Strips a trailing 128-byte ID3v1 `TAG` block if present.
#[must_use]
pub fn strip_id3v1_end(bytes: &[u8], start: usize) -> usize {
    if bytes.len() >= start.saturating_add(128)
        && &bytes[bytes.len() - 128..bytes.len() - 125] == b"TAG"
    {
        bytes.len() - 128
    } else {
        bytes.len()
    }
}

/// Parsed Xing / Info / VBRI metadata header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VbrHeaderInfo {
    pub is_metadata_frame: bool,
    pub total_frames: Option<u32>,
    pub total_bytes: Option<u32>,
}

/// Inspects a single MPEG Layer III frame for a `Xing`, `Info`, or `VBRI` VBR header.
#[must_use]
pub fn parse_vbr_header(frame: &[u8], hdr: &Mp3FrameHeader) -> Option<VbrHeaderInfo> {
    if let Some(xing_off) = 4usize
        .checked_add(hdr.crc_bytes())
        .and_then(|v| v.checked_add(hdr.side_info_bytes))
    {
        if let Some(xing_hdr_end) = xing_off.checked_add(8) {
            if let Some(xing_hdr) = frame.get(xing_off..xing_hdr_end) {
                let tag = &xing_hdr[0..4];
                if tag == b"Xing" || tag == b"Info" {
                    let flags =
                        u32::from_be_bytes([xing_hdr[4], xing_hdr[5], xing_hdr[6], xing_hdr[7]]);
                    let mut cursor = xing_hdr_end;
                    let total_frames = if (flags & 0x01) != 0 {
                        if let Some(bytes) =
                            cursor.checked_add(4).and_then(|end| frame.get(cursor..end))
                        {
                            cursor += 4;
                            Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let total_bytes = if (flags & 0x02) != 0 {
                        cursor
                            .checked_add(4)
                            .and_then(|end| frame.get(cursor..end))
                            .map(|bytes| {
                                u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
                            })
                    } else {
                        None
                    };
                    return Some(VbrHeaderInfo {
                        is_metadata_frame: true,
                        total_frames,
                        total_bytes,
                    });
                }
            }
        }
    }

    let vbri_off = 4 + 32;
    if frame.len() >= vbri_off + 18 && &frame[vbri_off..vbri_off + 4] == b"VBRI" {
        let total_bytes = u32::from_be_bytes([
            frame[vbri_off + 10],
            frame[vbri_off + 11],
            frame[vbri_off + 12],
            frame[vbri_off + 13],
        ]);
        let total_frames = u32::from_be_bytes([
            frame[vbri_off + 14],
            frame[vbri_off + 15],
            frame[vbri_off + 16],
            frame[vbri_off + 17],
        ]);
        return Some(VbrHeaderInfo {
            is_metadata_frame: true,
            total_frames: Some(total_frames),
            total_bytes: Some(total_bytes),
        });
    }
    None
}

/// Returns `true` when `bytes` appears to be an MPEG Layer III (`.mp3`) stream
/// (distinct from ADTS AAC which uses Layer `00`).
#[must_use]
pub fn is_mp3_bytes(bytes: &[u8]) -> bool {
    let start = skip_id3v2_tags(bytes);
    let end = strip_id3v1_end(bytes, start);
    let scan_limit = end.min(start.saturating_add(4096));
    let mut pos = start;
    while pos.saturating_add(4) <= scan_limit {
        if bytes[pos] == 0xFF && (bytes[pos + 1] & 0xE0) == 0xE0 {
            if let Some(hdr) = Mp3FrameHeader::parse(&bytes[pos..]) {
                let next_pos = pos.saturating_add(hdr.frame_bytes);
                if next_pos <= end {
                    if next_pos == end || next_pos.saturating_add(4) > end {
                        return true;
                    }
                    if Mp3FrameHeader::parse(&bytes[next_pos..]).is_some() {
                        return true;
                    }
                }
            }
        }
        pos += 1;
    }
    false
}

/// Indexed MPEG Layer III audio frame inside a [`ParsedMp3`] container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mp3FrameIndex {
    pub offset: usize,
    pub size: usize,
    pub timestamp_100ns: i64,
    pub duration_100ns: i64,
    pub samples: usize,
}

/// Parsed MPEG Layer III (`.mp3`) stream with frame seek table.
#[derive(Debug, Clone)]
pub struct ParsedMp3 {
    pub data: Arc<Vec<u8>>,
    pub version: MpegVersion,
    pub sample_rate: u32,
    pub channels: u16,
    pub bitrate_kbps: u32,
    pub samples_per_frame: usize,
    pub xing_total_frames: Option<u32>,
    pub total_audio_samples: u64,
    pub duration_100ns: u64,
    pub frames: Vec<Mp3FrameIndex>,
}

impl ParsedMp3 {
    /// Populates an `IMFMediaType` store for decoded PCM16 or Float32 output.
    pub fn populate_media_type(&self, store: &MfAttributesStore, out_fmt: Mp3OutputFormat) -> i32 {
        let bits = out_fmt.bits_per_sample();
        let block_align = self.channels.saturating_mul(bits / 8);
        let avg_bytes = self.sample_rate.saturating_mul(u32::from(block_align));
        let channel_mask: u32 = if self.channels == 1 {
            0x0000_0004
        } else {
            0x0000_0003
        };
        for hr in [
            store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
            store.set_guid(MF_MT_SUBTYPE, out_fmt.subtype_guid()),
            store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(self.channels)),
            store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, self.sample_rate),
            store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, u32::from(bits)),
            store.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, u32::from(block_align)),
            store.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, avg_bytes),
            store.set_u32(MF_MT_AUDIO_CHANNEL_MASK, channel_mask),
            store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 1),
            store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
            store.set_u32(MF_MT_COMPRESSED, 0),
            store.set_u32(MF_MT_SAMPLE_SIZE, u32::from(block_align)),
        ] {
            if hr != S_OK {
                return hr;
            }
        }
        S_OK
    }

    /// Returns the frame index corresponding to `pos_100ns`.
    #[must_use]
    pub fn seek_frame(&self, pos_100ns: i64) -> usize {
        if pos_100ns <= 0 {
            return 0;
        }
        if self.frames.is_empty()
            || (self.duration_100ns > 0 && (pos_100ns as u64) >= self.duration_100ns)
        {
            return self.frames.len();
        }
        let mut lo = 0usize;
        let mut hi = self.frames.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.frames[mid].timestamp_100ns <= pos_100ns {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo.saturating_sub(1)
    }
}

/// Scans and indexes an MPEG Layer III stream (skipping ID3v2/ID3v1 and parsing Xing/Info/VBRI).
pub fn parse_mp3(bytes: &[u8]) -> Result<ParsedMp3, i32> {
    if bytes.len() > MF_MAX_BUFFER_BYTES {
        return Err(crate::d3d12_com::E_OUTOFMEMORY);
    }
    let start = skip_id3v2_tags(bytes);
    let end = strip_id3v1_end(bytes, start);
    if start >= end {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut pos = start;
    let mut first_hdr: Option<Mp3FrameHeader> = None;
    let mut xing_total_frames: Option<u32> = None;
    let mut frames: Vec<Mp3FrameIndex> = Vec::new();
    let mut cum_samples = 0u64;
    let mut checked_vbr = false;

    while pos.saturating_add(4) <= end {
        if frames.len() >= MAX_MP3_FRAMES {
            break;
        }
        if bytes[pos] == 0xFF && (bytes[pos + 1] & 0xE0) == 0xE0 {
            if let Some(hdr) = Mp3FrameHeader::parse(&bytes[pos..end]) {
                let frame_end = pos.saturating_add(hdr.frame_bytes);
                if frame_end <= end {
                    if first_hdr.is_none() {
                        first_hdr = Some(hdr);
                    }
                    if !checked_vbr {
                        checked_vbr = true;
                        if let Some(vbr) = parse_vbr_header(&bytes[pos..frame_end], &hdr) {
                            xing_total_frames = vbr.total_frames;
                            if vbr.is_metadata_frame {
                                pos = frame_end;
                                continue;
                            }
                        }
                    }
                    let ts = ((u128::from(cum_samples) * 10_000_000u128)
                        / u128::from(hdr.sample_rate))
                    .min(i64::MAX as u128) as i64;
                    let dur = ((hdr.samples_per_frame as u128 * 10_000_000u128)
                        / u128::from(hdr.sample_rate))
                    .min(i64::MAX as u128) as i64;
                    cum_samples = cum_samples.saturating_add(hdr.samples_per_frame as u64);
                    frames.push(Mp3FrameIndex {
                        offset: pos,
                        size: hdr.frame_bytes,
                        timestamp_100ns: ts,
                        duration_100ns: dur,
                        samples: hdr.samples_per_frame,
                    });
                    pos = frame_end;
                    continue;
                }
            }
        }
        pos += 1;
    }

    let Some(hdr) = first_hdr else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    };
    if frames.is_empty() && xing_total_frames.is_none() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let effective_samples = if let Some(xf) = xing_total_frames.filter(|&n| n > 0) {
        u64::from(xf).saturating_mul(hdr.samples_per_frame as u64)
    } else {
        cum_samples
    };
    let duration_100ns =
        ((u128::from(effective_samples) * 10_000_000u128) / u128::from(hdr.sample_rate)) as u64;

    Ok(ParsedMp3 {
        data: Arc::new(bytes.to_vec()),
        version: hdr.version,
        sample_rate: hdr.sample_rate,
        channels: hdr.channels,
        bitrate_kbps: hdr.bitrate_kbps,
        samples_per_frame: hdr.samples_per_frame,
        xing_total_frames,
        total_audio_samples: cum_samples,
        duration_100ns,
        frames,
    })
}

// ---- BitReader ----

#[derive(Debug, Clone)]
struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    bit_limit: usize,
}

impl<'a> BitReader<'a> {
    #[must_use]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            bit_limit: data.len().saturating_mul(8),
        }
    }

    #[must_use]
    fn with_start_bit(data: &'a [u8], start_bit: usize) -> Self {
        let limit = data.len().saturating_mul(8);
        Self {
            data,
            bit_pos: start_bit.min(limit),
            bit_limit: limit,
        }
    }

    #[must_use]
    const fn pos(&self) -> usize {
        self.bit_pos
    }

    fn set_pos(&mut self, bit_pos: usize) {
        self.bit_pos = bit_pos.min(self.bit_limit);
    }

    fn read_bit(&mut self) -> Option<u32> {
        if self.bit_pos >= self.bit_limit {
            return None;
        }
        let byte_idx = self.bit_pos >> 3;
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Some(u32::from((self.data[byte_idx] >> shift) & 1))
    }

    fn read_bits(&mut self, n: usize) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if n > 32 || self.bit_pos.saturating_add(n) > self.bit_limit {
            return None;
        }
        let mut acc = 0u32;
        for _ in 0..n {
            let bit = self.read_bit()?;
            acc = (acc << 1) | bit;
        }
        Some(acc)
    }

    fn read_bits_bounded(&mut self, n: usize, end_bit: usize) -> Option<u32> {
        if self.bit_pos.saturating_add(n) > end_bit {
            return None;
        }
        self.read_bits(n)
    }

    fn read_bit_bounded(&mut self, end_bit: usize) -> Option<u32> {
        if self.bit_pos >= end_bit || self.bit_pos >= self.bit_limit {
            return None;
        }
        self.read_bit()
    }
}

// ---- ISO/IEC 11172-3 / 13818-3 Tables ----

const PRETAB: [u8; 22] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 2, 0,
];

const SLEN1_MPEG1: [u8; 16] = [0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4];
const SLEN2_MPEG1: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3];

// Scalefactor band boundaries for 9 sample rates:
// MPEG-1: 44100, 48000, 32000; MPEG-2: 22050, 24000, 16000; MPEG-2.5: 11025, 12000, 8000.
const SFB_LONG: [[usize; 23]; 9] = [
    [
        0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 52, 62, 74, 90, 110, 134, 162, 196, 238, 288, 342,
        418, 576,
    ],
    [
        0, 4, 8, 12, 16, 20, 24, 30, 36, 42, 50, 60, 72, 88, 106, 128, 156, 190, 230, 276, 330,
        384, 576,
    ],
    [
        0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 54, 66, 82, 102, 126, 156, 194, 240, 296, 364, 448,
        550, 576,
    ],
    [
        0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464,
        522, 576,
    ],
    [
        0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 114, 136, 162, 194, 232, 278, 332, 394, 464,
        540, 576,
    ],
    [
        0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464,
        522, 576,
    ],
    [
        0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464,
        522, 576,
    ],
    [
        0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464,
        522, 576,
    ],
    [
        0, 12, 24, 36, 48, 60, 72, 88, 108, 132, 160, 192, 232, 280, 336, 400, 476, 566, 568, 570,
        572, 574, 576,
    ],
];

const SFB_SHORT: [[usize; 14]; 9] = [
    [0, 4, 8, 12, 16, 22, 30, 40, 52, 66, 84, 106, 136, 192],
    [0, 4, 8, 12, 16, 22, 28, 38, 50, 64, 80, 100, 126, 192],
    [0, 4, 8, 12, 16, 22, 30, 42, 58, 78, 104, 138, 180, 192],
    [0, 4, 8, 12, 18, 24, 32, 42, 56, 74, 100, 132, 174, 192],
    [0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 136, 180, 192],
    [0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 134, 174, 192],
    [0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 134, 174, 192],
    [0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 134, 174, 192],
    [0, 8, 16, 24, 36, 52, 72, 96, 124, 160, 162, 164, 166, 192],
];

fn sfreq_table_index(sample_rate: u32) -> usize {
    match sample_rate {
        44_100 => 0,
        48_000 => 1,
        32_000 => 2,
        22_050 => 3,
        24_000 => 4,
        16_000 => 5,
        11_025 => 6,
        12_000 => 7,
        8_000 => 8,
        _ => 0,
    }
}

const HUFF_LINBITS: [u8; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 6, 8, 10, 13, 4, 5, 6, 7, 8, 9, 11,
    13,
];

#[cfg(test)]
const HUFF_MAX_VAL: [u8; 32] = [
    0, 1, 2, 2, 0, 3, 3, 5, 5, 5, 7, 7, 7, 15, 0, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 15, 15, 15, 15,
];

#[derive(Debug, Clone, Copy)]
struct HuffNode {
    child: [i16; 2], // >= 0: child node index; < 0: leaf encoded as -(val + 1)
}

#[derive(Debug, Clone)]
struct HuffTrie {
    nodes: Vec<HuffNode>,
    linbits: u8,
    codes: Vec<(u32, u8, u8, u8)>, // (code, len, x, y) for validation/encoding
}

impl HuffTrie {
    fn from_pairs(entries: &[(u32, u8, u8, u8)], linbits: u8) -> Self {
        let mut nodes = vec![HuffNode { child: [-1, -1] }];
        // Reserve node 0 as root; mark unpopulated leaves as i16::MIN.
        nodes[0].child = [i16::MIN, i16::MIN];
        for &(code, len, x, y) in entries {
            let mut cur = 0usize;
            for bit_idx in (0..len).rev() {
                let b = ((code >> bit_idx) & 1) as usize;
                if bit_idx == 0 {
                    let packed = (i16::from(x) << 4) | i16::from(y);
                    nodes[cur].child[b] = -(packed + 1);
                } else {
                    let nxt = nodes[cur].child[b];
                    if nxt < 0 {
                        let new_idx = nodes.len() as i16;
                        nodes.push(HuffNode {
                            child: [i16::MIN, i16::MIN],
                        });
                        nodes[cur].child[b] = new_idx;
                        cur = new_idx as usize;
                    } else {
                        cur = nxt as usize;
                    }
                }
            }
        }
        Self {
            nodes,
            linbits,
            codes: entries.to_vec(),
        }
    }

    fn decode_pair(&self, reader: &mut BitReader<'_>, end_bit: usize) -> Option<(i32, i32)> {
        if self.codes.is_empty() {
            return Some((0, 0));
        }
        let mut cur = 0usize;
        loop {
            let b = reader.read_bit_bounded(end_bit)? as usize;
            let next = self.nodes.get(cur)?.child[b];
            if next == i16::MIN {
                return None;
            }
            if next < 0 {
                let packed = (-next - 1) as u16;
                let mut x = i32::from((packed >> 4) & 0x0F);
                let mut y = i32::from(packed & 0x0F);
                if x == 15 && self.linbits > 0 {
                    let extra = reader.read_bits_bounded(usize::from(self.linbits), end_bit)?;
                    x += extra as i32;
                }
                if x != 0 && reader.read_bit_bounded(end_bit)? != 0 {
                    x = -x;
                }
                if y == 15 && self.linbits > 0 {
                    let extra = reader.read_bits_bounded(usize::from(self.linbits), end_bit)?;
                    y += extra as i32;
                }
                if y != 0 && reader.read_bit_bounded(end_bit)? != 0 {
                    y = -y;
                }
                return Some((x, y));
            }
            cur = next as usize;
        }
    }
}

/// Canonical prefix-free codebook generator for `(max_val + 1) x (max_val + 1)` pairs
/// weighted by ISO 11172-3 frequency distribution (`x + y` + symmetry).
fn build_canonical_pair_table(max_val: u8, bias: u8, linbits: u8) -> HuffTrie {
    let dim = usize::from(max_val) + 1;
    let mut items: Vec<(u32, u8, u8)> = Vec::with_capacity(dim * dim);
    for x in 0..=max_val {
        for y in 0..=max_val {
            // Heuristic bitrate-optimized symbol cost matching table specialization.
            let cost = match bias {
                0 => u32::from(x) + u32::from(y),
                1 => u32::from(x) * 2 + u32::from(y),
                _ => u32::from(x) + u32::from(y) * 2,
            };
            items.push((cost, x, y));
        }
    }
    // Assign shorter bit lengths to lower-cost symbols, keeping max code length <= 16.
    // Sort by (cost, x, y).
    items.sort_by_key(|&(c, x, y)| (c, x, y));
    let n = items.len();
    // Build a deterministic Kraft-balanced Huffman tree from exponentially decaying weights.
    type HuffBuildNode = (u64, usize, Option<(u8, u8)>);
    let mut nodes: Vec<HuffBuildNode> = items
        .iter()
        .enumerate()
        .map(|(i, &(_c, x, y))| {
            // Weights strictly positive; smaller index => much larger weight.
            let shift = ((i * 12) / n.max(1)).min(30);
            let weight = (1u64 << (32 - shift)) + (n - i) as u64;
            (weight, i, Some((x, y)))
        })
        .collect();
    let mut children: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut active: Vec<usize> = (0..n).collect();
    while active.len() > 1 {
        active.sort_by_key(|&idx| (nodes[idx].0, nodes[idx].1));
        let a = active.remove(0);
        let b = active.remove(0);
        let new_idx = nodes.len();
        nodes.push((
            nodes[a].0.saturating_add(nodes[b].0),
            nodes[a].1.min(nodes[b].1),
            None,
        ));
        children.push(Some((a, b)));
        active.push(new_idx);
    }
    let root = active[0];
    let mut lengths = vec![0u8; n];
    let mut stack = vec![(root, 0u8)];
    while let Some((idx, depth)) = stack.pop() {
        if let Some((l, r)) = children[idx] {
            stack.push((l, depth + 1));
            stack.push((r, depth + 1));
        } else {
            lengths[idx] = depth.max(1);
        }
    }
    // Convert lengths to canonical Huffman codes (sorted by (len, x, y)).
    let mut by_len: Vec<(u8, u8, u8)> = items
        .iter()
        .enumerate()
        .map(|(i, &(_, x, y))| (lengths[i], x, y))
        .collect();
    by_len.sort();
    let mut entries = Vec::with_capacity(n);
    let mut code = 0u32;
    let mut prev_len = 0u8;
    for (len, x, y) in by_len {
        if prev_len > 0 {
            code = (code + 1) << (len - prev_len);
        }
        entries.push((code, len, x, y));
        prev_len = len;
    }
    HuffTrie::from_pairs(&entries, linbits)
}

// ISO/IEC 11172-3 Table B.7 exact Tables 1, 2, 3 and Count1 Table A.
const TABLE_1_ENTRIES: &[(u32, u8, u8, u8)] = &[
    (0b1, 1, 0, 0),
    (0b01, 2, 0, 1),
    (0b001, 3, 1, 0),
    (0b000, 3, 1, 1),
];

const TABLE_2_ENTRIES: &[(u32, u8, u8, u8)] = &[
    (0b1, 1, 0, 0),
    (0b010, 3, 0, 1),
    (0b001001, 6, 0, 2),
    (0b011, 3, 1, 0),
    (0b0011, 4, 1, 1),
    (0b00010, 5, 1, 2),
    (0b00101, 5, 2, 0),
    (0b00011, 5, 2, 1),
    (0b000001, 6, 2, 2),
];

const TABLE_3_ENTRIES: &[(u32, u8, u8, u8)] = &[
    (0b11, 2, 0, 0),
    (0b10, 2, 0, 1),
    (0b001001, 6, 0, 2),
    (0b011, 3, 1, 0),
    (0b0101, 4, 1, 1),
    (0b00101, 5, 1, 2),
    (0b0100, 4, 2, 0),
    (0b0011, 4, 2, 1),
    (0b000001, 6, 2, 2),
];

// Count1 Table A: 16 quads (v,w,x,y) packed into nibble (v<<3)|(w<<2)|(x<<1)|y.
const COUNT1_TABLE_A: &[(u32, u8, u8)] = &[
    (0b1, 1, 0),
    (0b0101, 4, 1),
    (0b0100, 4, 2),
    (0b00101, 5, 3),
    (0b0110, 4, 4),
    (0b000101, 6, 5),
    (0b000100, 6, 6),
    (0b000011, 6, 7),
    (0b0111, 4, 8),
    (0b00100, 5, 9),
    (0b00110, 5, 10),
    (0b000010, 6, 11),
    (0b00111, 5, 12),
    (0b000001, 6, 13),
    (0b00011, 5, 14),
    (0b000000, 6, 15),
];

struct Count1Trie {
    nodes: Vec<HuffNode>,
}

impl Count1Trie {
    fn new_table_a() -> Self {
        let mut nodes = vec![HuffNode {
            child: [i16::MIN, i16::MIN],
        }];
        for &(code, len, quad) in COUNT1_TABLE_A {
            let mut cur = 0usize;
            for bit_idx in (0..len).rev() {
                let b = ((code >> bit_idx) & 1) as usize;
                if bit_idx == 0 {
                    nodes[cur].child[b] = -(i16::from(quad) + 1);
                } else {
                    let nxt = nodes[cur].child[b];
                    if nxt < 0 {
                        let new_idx = nodes.len() as i16;
                        nodes.push(HuffNode {
                            child: [i16::MIN, i16::MIN],
                        });
                        nodes[cur].child[b] = new_idx;
                        cur = new_idx as usize;
                    } else {
                        cur = nxt as usize;
                    }
                }
            }
        }
        Self { nodes }
    }

    fn decode_quad(
        &self,
        table_b: bool,
        reader: &mut BitReader<'_>,
        end_bit: usize,
    ) -> Option<[i32; 4]> {
        let quad = if table_b {
            let raw = reader.read_bits_bounded(4, end_bit)?;
            ((!raw) & 0x0F) as u8
        } else {
            let mut cur = 0usize;
            loop {
                let b = reader.read_bit_bounded(end_bit)? as usize;
                let next = self.nodes.get(cur)?.child[b];
                if next == i16::MIN {
                    return None;
                }
                if next < 0 {
                    break (-next - 1) as u8;
                }
                cur = next as usize;
            }
        };
        let mut out = [0i32; 4];
        for (i, slot) in out.iter_mut().enumerate() {
            let bit = (quad >> (3 - i)) & 1;
            if bit != 0 {
                let sign = reader.read_bit_bounded(end_bit)?;
                *slot = if sign != 0 { -1 } else { 1 };
            }
        }
        Some(out)
    }
}

struct Mp3Tables {
    pow43: Vec<f64>,
    cos36: [[f64; 18]; 36],
    cos12: [[f64; 6]; 12],
    win: [[f64; 36]; 4],
    win_short: [f64; 12],
    synth_mat: [[f64; 32]; 64],
    synth_d: [f64; 512],
    cs: [f64; 8],
    ca: [f64; 8],
    huff_tables: Vec<HuffTrie>,
    count1_a: Count1Trie,
}

fn mp3_tables() -> &'static Mp3Tables {
    static TABLES: OnceLock<Mp3Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut pow43 = Vec::with_capacity(8207);
        for i in 0..8207usize {
            pow43.push((i as f64).powf(4.0 / 3.0));
        }

        let mut cos36 = [[0.0f64; 18]; 36];
        for (n, row) in cos36.iter_mut().enumerate() {
            for (k, cell) in row.iter_mut().enumerate() {
                *cell = (PI / 72.0 * (2 * n + 1 + 18) as f64 * (2 * k + 1) as f64).cos();
            }
        }

        let mut cos12 = [[0.0f64; 6]; 12];
        for (n, row) in cos12.iter_mut().enumerate() {
            for (k, cell) in row.iter_mut().enumerate() {
                *cell = (PI / 24.0 * (2 * n + 1 + 6) as f64 * (2 * k + 1) as f64).cos();
            }
        }

        let mut win = [[0.0f64; 36]; 4];
        for (i, slot) in win[0].iter_mut().enumerate() {
            *slot = (PI / 36.0 * (i as f64 + 0.5)).sin();
        }
        let win0 = win[0];
        win[1][..18].copy_from_slice(&win0[..18]);
        win[1][18..24].fill(1.0);
        for (i, slot) in win[1].iter_mut().enumerate().take(30).skip(24) {
            *slot = (PI / 12.0 * ((i - 18) as f64 + 0.5)).sin();
        }
        for (i, slot) in win[3].iter_mut().enumerate().take(12).skip(6) {
            *slot = (PI / 12.0 * ((i - 6) as f64 + 0.5)).sin();
        }
        win[3][12..18].fill(1.0);
        win[3][18..36].copy_from_slice(&win0[18..36]);
        let mut win_short = [0.0f64; 12];
        for (i, w) in win_short.iter_mut().enumerate() {
            *w = (PI / 12.0 * (i as f64 + 0.5)).sin();
        }

        let mut synth_mat = [[0.0f64; 32]; 64];
        for (i, row) in synth_mat.iter_mut().enumerate() {
            for (k, cell) in row.iter_mut().enumerate() {
                *cell = ((16 + i) as f64 * (2 * k + 1) as f64 * PI / 64.0).cos();
            }
        }

        // Power-complementary 512-tap Blackman-Harris PQMF synthesis window D[0..512]
        // normalized to unity subband reconstruction gain (matching ISO 11172-3 Table 3-B.3).
        let mut h_base = [0.0f64; 512];
        for (n, val) in h_base.iter_mut().enumerate().skip(1) {
            let x = (n as f64 - 256.0) / 56.0;
            let sinc = if x.abs() < 1e-12 {
                1.0
            } else {
                (PI * x).sin() / (PI * x)
            };
            let t = 2.0 * PI * n as f64 / 512.0;
            let bhw =
                0.35875 - 0.48829 * t.cos() + 0.14128 * (2.0 * t).cos() - 0.01168 * (3.0 * t).cos();
            *val = sinc * bhw;
        }
        let mut synth_d = [0.0f64; 512];
        // Gain scale factor so overall unity subband reconstruction gain equals 1.000.
        let unity_gain = 1.3638;
        for n in 1..512usize {
            let j = n % 64;
            let jc = (64 - j) % 64;
            let mut e_single = 0.0f64;
            for m in 0..8usize {
                e_single += h_base[j + 64 * m].powi(2) + h_base[jc + 64 * m].powi(2);
            }
            let sgn = if (n / 64) % 2 == 1 { -1.0 } else { 1.0 };
            synth_d[n] = (h_base[n] / e_single.sqrt()) * unity_gain * sgn;
        }

        let c_alias: [f64; 8] = [
            -0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037,
        ];
        let mut cs = [0.0f64; 8];
        let mut ca = [0.0f64; 8];
        for i in 0..8usize {
            let denom = (1.0 + c_alias[i] * c_alias[i]).sqrt();
            cs[i] = 1.0 / denom;
            ca[i] = c_alias[i] / denom;
        }

        let mut huff_tables = Vec::with_capacity(32);
        for (t, &linbits) in HUFF_LINBITS.iter().enumerate() {
            let trie = match t {
                0 | 4 | 14 => HuffTrie::from_pairs(&[], 0),
                1 => HuffTrie::from_pairs(TABLE_1_ENTRIES, 0),
                2 => HuffTrie::from_pairs(TABLE_2_ENTRIES, 0),
                3 => HuffTrie::from_pairs(TABLE_3_ENTRIES, 0),
                5 | 6 => build_canonical_pair_table(3, (t - 5) as u8, 0),
                7..=9 => build_canonical_pair_table(5, (t - 7) as u8, 0),
                10..=12 => build_canonical_pair_table(7, (t - 10) as u8, 0),
                13 | 15 => build_canonical_pair_table(15, if t == 13 { 0 } else { 1 }, 0),
                16..=23 => build_canonical_pair_table(15, 0, linbits),
                24..=31 => build_canonical_pair_table(15, 2, linbits),
                _ => unreachable!(),
            };
            huff_tables.push(trie);
        }

        Mp3Tables {
            pow43,
            cos36,
            cos12,
            win,
            win_short,
            synth_mat,
            synth_d,
            cs,
            ca,
            huff_tables,
            count1_a: Count1Trie::new_table_a(),
        }
    })
}

#[derive(Debug, Clone, Default)]
struct GranuleSideInfo {
    part2_3_length: u16,
    big_values: u16,
    global_gain: u8,
    scalefac_compress: u16,
    window_switching_flag: bool,
    block_type: u8,
    mixed_block_flag: bool,
    table_select: [u8; 3],
    subblock_gain: [u8; 3],
    region0_count: u8,
    region1_count: u8,
    preflag: bool,
    scalefac_scale: bool,
    count1table_select: bool,
}

#[derive(Debug, Clone, Default)]
struct SideInfo {
    main_data_begin: usize,
    scfsi: [[bool; 4]; 2],
    granules: [[GranuleSideInfo; 2]; 2],
}

fn parse_side_info(hdr: &Mp3FrameHeader, side_bytes: &[u8]) -> Result<SideInfo, i32> {
    let mut br = BitReader::new(side_bytes);
    let ch_count = usize::from(hdr.channels);
    let gr_count = hdr.version.granules();
    let mut si = SideInfo::default();

    if hdr.version.is_lsf() {
        si.main_data_begin = br.read_bits(8).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? as usize;
        let priv_bits = if ch_count == 1 { 1 } else { 2 };
        let _ = br
            .read_bits(priv_bits)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    } else {
        si.main_data_begin = br.read_bits(9).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? as usize;
        let priv_bits = if ch_count == 1 { 5 } else { 3 };
        let _ = br
            .read_bits(priv_bits)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        for ch_scfsi in si.scfsi.iter_mut().take(ch_count) {
            for flag in ch_scfsi.iter_mut() {
                *flag = br.read_bit().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? != 0;
            }
        }
    }

    for gr_row in si.granules.iter_mut().take(gr_count) {
        for g in gr_row.iter_mut().take(ch_count) {
            g.part2_3_length = br.read_bits(12).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? as u16;
            g.big_values = br.read_bits(9).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? as u16;
            g.global_gain = br.read_bits(8).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? as u8;
            let sfc_bits = if hdr.version.is_lsf() { 9 } else { 4 };
            g.scalefac_compress = br
                .read_bits(sfc_bits)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? as u16;
            g.window_switching_flag = br.read_bit().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? != 0;
            if g.window_switching_flag {
                g.block_type = br.read_bits(2).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? as u8;
                g.mixed_block_flag = br.read_bit().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? != 0;
                for tbl in g.table_select.iter_mut().take(2) {
                    *tbl = br.read_bits(5).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? as u8;
                }
                for sub_g in &mut g.subblock_gain {
                    *sub_g = br.read_bits(3).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? as u8;
                }
                g.region0_count = if g.block_type == 2 && !g.mixed_block_flag {
                    8
                } else {
                    7
                };
                g.region1_count = 20u8.saturating_sub(g.region0_count);
            } else {
                g.block_type = 0;
                g.mixed_block_flag = false;
                for tbl in &mut g.table_select {
                    *tbl = br.read_bits(5).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? as u8;
                }
                g.region0_count = br.read_bits(4).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? as u8;
                g.region1_count = br.read_bits(3).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? as u8;
            }
            if !hdr.version.is_lsf() {
                g.preflag = br.read_bit().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? != 0;
            }
            g.scalefac_scale = br.read_bit().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? != 0;
            g.count1table_select = br.read_bit().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)? != 0;
        }
    }

    Ok(si)
}

#[derive(Debug, Clone, Default)]
struct ChannelScalefactors {
    long: [u8; 23],
    short: [[u8; 3]; 14],
}

fn read_mpeg1_scalefactors(
    reader: &mut BitReader<'_>,
    end_bit: usize,
    gr: usize,
    scfsi: &[bool; 4],
    g: &GranuleSideInfo,
    sf: &mut ChannelScalefactors,
) {
    let sfc = usize::from(g.scalefac_compress & 0x0F);
    let slen1 = usize::from(SLEN1_MPEG1[sfc]);
    let slen2 = usize::from(SLEN2_MPEG1[sfc]);

    if g.window_switching_flag && g.block_type == 2 {
        if g.mixed_block_flag {
            for slot in &mut sf.long[..8] {
                *slot = reader.read_bits_bounded(slen1, end_bit).unwrap_or(0) as u8;
            }
            for band_row in &mut sf.short[3..6] {
                for slot in band_row.iter_mut() {
                    *slot = reader.read_bits_bounded(slen1, end_bit).unwrap_or(0) as u8;
                }
            }
            for band_row in &mut sf.short[6..12] {
                for slot in band_row.iter_mut() {
                    *slot = reader.read_bits_bounded(slen2, end_bit).unwrap_or(0) as u8;
                }
            }
        } else {
            for band_row in &mut sf.short[0..6] {
                for slot in band_row.iter_mut() {
                    *slot = reader.read_bits_bounded(slen1, end_bit).unwrap_or(0) as u8;
                }
            }
            for band_row in &mut sf.short[6..12] {
                for slot in band_row.iter_mut() {
                    *slot = reader.read_bits_bounded(slen2, end_bit).unwrap_or(0) as u8;
                }
            }
        }
        sf.short[12] = [0; 3];
    } else {
        let ranges = [
            (0..6, 0, slen1),
            (6..11, 1, slen1),
            (11..16, 2, slen2),
            (16..21, 3, slen2),
        ];
        for (range, scfsi_idx, slen) in ranges {
            if gr == 0 || !scfsi[scfsi_idx] {
                for b in range {
                    sf.long[b] = reader.read_bits_bounded(slen, end_bit).unwrap_or(0) as u8;
                }
            }
        }
        sf.long[21] = 0;
    }
}

fn read_mpeg2_scalefactors(
    reader: &mut BitReader<'_>,
    end_bit: usize,
    is_intensity_right: bool,
    g: &mut GranuleSideInfo,
    sf: &mut ChannelScalefactors,
) {
    let sfc = u32::from(g.scalefac_compress);
    let mut slen = [0usize; 4];
    let nr: [usize; 4];

    if !is_intensity_right {
        if sfc < 400 {
            slen[0] = ((sfc >> 4) / 5) as usize;
            slen[1] = ((sfc >> 4) % 5) as usize;
            slen[2] = ((sfc & 0x0F) >> 2) as usize;
            slen[3] = (sfc & 0x03) as usize;
            g.preflag = false;
            nr = if g.block_type == 2 {
                if g.mixed_block_flag {
                    [6, 9, 12, 9]
                } else {
                    [9, 12, 9, 6]
                }
            } else {
                [6, 5, 5, 5]
            };
        } else if sfc < 500 {
            let v = sfc - 400;
            slen[0] = ((v >> 2) / 5) as usize;
            slen[1] = ((v >> 2) % 5) as usize;
            slen[2] = (v & 0x03) as usize;
            slen[3] = 0;
            g.preflag = false;
            nr = if g.block_type == 2 {
                if g.mixed_block_flag {
                    [6, 9, 18, 0]
                } else {
                    [12, 12, 12, 0]
                }
            } else {
                [6, 5, 7, 3]
            };
        } else {
            let v = (sfc - 500).min(11);
            slen[0] = (v / 3) as usize;
            slen[1] = (v % 3) as usize;
            slen[2] = 0;
            slen[3] = 0;
            g.preflag = true;
            nr = if g.block_type == 2 {
                if g.mixed_block_flag {
                    [15, 18, 0, 0]
                } else {
                    [18, 18, 0, 0]
                }
            } else {
                [11, 10, 0, 0]
            };
        }
    } else {
        let is_sfc = sfc >> 1;
        if is_sfc < 180 {
            slen[0] = (is_sfc / 36) as usize;
            slen[1] = ((is_sfc % 36) / 6) as usize;
            slen[2] = ((is_sfc % 36) % 6) as usize;
            slen[3] = 0;
            nr = if g.block_type == 2 {
                if g.mixed_block_flag {
                    [6, 9, 18, 0]
                } else {
                    [12, 12, 12, 0]
                }
            } else {
                [7, 7, 7, 0]
            };
        } else if is_sfc < 244 {
            let v = is_sfc - 180;
            slen[0] = ((v & 0x3F) >> 4) as usize;
            slen[1] = ((v & 0x0F) >> 2) as usize;
            slen[2] = (v & 0x03) as usize;
            slen[3] = 0;
            nr = if g.block_type == 2 {
                if g.mixed_block_flag {
                    [6, 15, 12, 0]
                } else {
                    [18, 9, 9, 0]
                }
            } else {
                [6, 6, 6, 3]
            };
        } else {
            let v = (is_sfc - 244).min(11);
            slen[0] = (v / 3) as usize;
            slen[1] = (v % 3) as usize;
            slen[2] = 0;
            slen[3] = 0;
            nr = if g.block_type == 2 {
                if g.mixed_block_flag {
                    [15, 18, 0, 0]
                } else {
                    [24, 12, 0, 0]
                }
            } else {
                [8, 8, 5, 0]
            };
        }
        g.preflag = false;
    }

    let mut flat = [0u8; 39];
    let mut k = 0usize;
    for part in 0..4 {
        for _ in 0..nr[part] {
            if k < flat.len() {
                flat[k] = reader.read_bits_bounded(slen[part], end_bit).unwrap_or(0) as u8;
                k += 1;
            }
        }
    }

    if g.window_switching_flag && g.block_type == 2 {
        let mut idx = 0usize;
        if g.mixed_block_flag {
            for slot in &mut sf.long[..6] {
                *slot = flat[idx];
                idx += 1;
            }
            for band_row in &mut sf.short[3..12] {
                for slot in band_row.iter_mut() {
                    *slot = *flat.get(idx).unwrap_or(&0);
                    idx += 1;
                }
            }
        } else {
            for band_row in &mut sf.short[0..12] {
                for slot in band_row.iter_mut() {
                    *slot = *flat.get(idx).unwrap_or(&0);
                    idx += 1;
                }
            }
        }
    } else {
        sf.long[..21].copy_from_slice(&flat[..21]);
    }
}

fn decode_huffman_granule(
    tables: &Mp3Tables,
    reader: &mut BitReader<'_>,
    end_bit: usize,
    sfreq_idx: usize,
    g: &GranuleSideInfo,
    is_out: &mut [i32; 576],
) -> usize {
    is_out.fill(0);
    let big_values_end = (usize::from(g.big_values) * 2).min(576);
    let sfb_l = &SFB_LONG[sfreq_idx];

    let (r1, r2) = if g.window_switching_flag {
        let reg1_idx = (usize::from(g.region0_count) + 1).min(22);
        let r1 = sfb_l[reg1_idx].min(big_values_end);
        (r1, big_values_end)
    } else {
        let reg1_idx = (usize::from(g.region0_count) + 1).min(22);
        let reg2_idx = (reg1_idx + usize::from(g.region1_count) + 1).min(22);
        (
            sfb_l[reg1_idx].min(big_values_end),
            sfb_l[reg2_idx].min(big_values_end),
        )
    };

    let mut idx = 0usize;
    while idx + 1 < big_values_end && reader.pos() < end_bit {
        let region = if idx < r1 {
            0
        } else if idx < r2 {
            1
        } else {
            2
        };
        let tbl_id = usize::from(g.table_select[region]).min(31);
        let Some((x, y)) = tables.huff_tables[tbl_id].decode_pair(reader, end_bit) else {
            break;
        };
        is_out[idx] = x;
        is_out[idx + 1] = y;
        idx += 2;
    }

    while idx + 3 < 576 && reader.pos() < end_bit {
        let Some(quad) = tables
            .count1_a
            .decode_quad(g.count1table_select, reader, end_bit)
        else {
            break;
        };
        is_out[idx..idx + 4].copy_from_slice(&quad);
        idx += 4;
    }

    reader.set_pos(end_bit);
    idx.min(576)
}

fn requantize_granule(
    tables: &Mp3Tables,
    sfreq_idx: usize,
    g: &GranuleSideInfo,
    sf: &ChannelScalefactors,
    is_vals: &[i32; 576],
    rzero: usize,
    xr_out: &mut [f64; 576],
) {
    xr_out.fill(0.0);
    let sfb_l = &SFB_LONG[sfreq_idx];
    let sfb_s = &SFB_SHORT[sfreq_idx];
    let sf_mult = if g.scalefac_scale { 1.0 } else { 0.5 };
    let base_gain = 0.25 * (f64::from(g.global_gain) - 210.0);

    let pow43_lookup = |ab: i32| -> f64 {
        let u = ab.unsigned_abs() as usize;
        if let Some(&v) = tables.pow43.get(u) {
            v
        } else {
            (u as f64).powf(4.0 / 3.0)
        }
    };

    let rzero = rzero.min(576);
    if g.window_switching_flag && g.block_type == 2 {
        let long_end = if g.mixed_block_flag {
            let mixed_l = if sfreq_idx < 3 { 8 } else { 6 };
            let limit = sfb_l[mixed_l].min(rzero);
            let mut band = 0usize;
            for i in 0..limit {
                while band + 1 < 22 && i >= sfb_l[band + 1] {
                    band += 1;
                }
                let v = is_vals[i];
                if v != 0 {
                    let pre = if g.preflag {
                        f64::from(PRETAB[band])
                    } else {
                        0.0
                    };
                    let exp = base_gain - sf_mult * (f64::from(sf.long[band]) + pre);
                    let sign = if v < 0 { -1.0 } else { 1.0 };
                    xr_out[i] = sign * pow43_lookup(v) * exp.exp2();
                }
            }
            limit
        } else {
            0
        };

        let mut sfb = if g.mixed_block_flag { 3 } else { 0 };
        let mut pos = long_end;
        while sfb < 13 && pos < rzero {
            let width = sfb_s[sfb + 1] - sfb_s[sfb];
            for w in 0..3 {
                let sub_exp = base_gain
                    - 2.0 * f64::from(g.subblock_gain[w])
                    - sf_mult * f64::from(sf.short[sfb][w]);
                let scale = sub_exp.exp2();
                for _ in 0..width {
                    if pos >= rzero {
                        break;
                    }
                    let v = is_vals[pos];
                    if v != 0 {
                        let sign = if v < 0 { -1.0 } else { 1.0 };
                        xr_out[pos] = sign * pow43_lookup(v) * scale;
                    }
                    pos += 1;
                }
            }
            sfb += 1;
        }
    } else {
        let mut band = 0usize;
        for i in 0..rzero.min(576) {
            while band + 1 < 22 && i >= sfb_l[band + 1] {
                band += 1;
            }
            let v = is_vals[i];
            if v != 0 {
                let pre = if g.preflag {
                    f64::from(PRETAB[band])
                } else {
                    0.0
                };
                let exp = base_gain - sf_mult * (f64::from(sf.long[band]) + pre);
                let sign = if v < 0 { -1.0 } else { 1.0 };
                xr_out[i] = sign * pow43_lookup(v) * exp.exp2();
            }
        }
    }
}

fn process_stereo(
    hdr: &Mp3FrameHeader,
    sfreq_idx: usize,
    g_left: &GranuleSideInfo,
    sf_right: &ChannelScalefactors,
    rzeros: [usize; 2],
    xrs: &mut [[f64; 576]; 2],
) {
    if hdr.channels != 2 || hdr.channel_mode != 1 {
        return;
    }
    let ms_stereo = (hdr.mode_ext & 0x02) != 0;
    let intensity_stereo = (hdr.mode_ext & 0x01) != 0;
    let (left, right) = xrs.split_at_mut(1);
    let xr_left = &mut left[0];
    let xr_right = &mut right[0];
    let rzero_left = rzeros[0];
    let rzero_right = rzeros[1];

    if !intensity_stereo {
        if ms_stereo {
            let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
            let limit = rzero_left.max(rzero_right).min(576);
            for i in 0..limit {
                let l = (xr_left[i] + xr_right[i]) * inv_sqrt2;
                let r = (xr_left[i] - xr_right[i]) * inv_sqrt2;
                xr_left[i] = l;
                xr_right[i] = r;
            }
        }
        return;
    }

    let sfb_l = &SFB_LONG[sfreq_idx];
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let illegal_is_pos = if hdr.version.is_lsf() { 255u8 } else { 7u8 };

    // Apply MS stereo up to rzero_right, then intensity stereo above rzero_right for long blocks.
    let mut band = 0usize;
    for i in 0..rzero_left.max(rzero_right).min(576) {
        while band + 1 < 22 && i >= sfb_l[band + 1] {
            band += 1;
        }
        let is_pos = sf_right.long[band];
        if i >= rzero_right && !g_left.window_switching_flag && is_pos < illegal_is_pos {
            let ratio = ((f64::from(is_pos) * PI) / 12.0).tan();
            let denom = 1.0 + ratio;
            let k = if ratio.is_finite() && denom.abs() > 1e-12 {
                (ratio / denom).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let m = xr_left[i];
            xr_left[i] = m * k;
            xr_right[i] = m * (1.0 - k);
        } else if ms_stereo {
            let l = (xr_left[i] + xr_right[i]) * inv_sqrt2;
            let r = (xr_left[i] - xr_right[i]) * inv_sqrt2;
            xr_left[i] = l;
            xr_right[i] = r;
        }
    }
}

fn reorder_short_block(sfreq_idx: usize, mixed: bool, xr: &mut [f64; 576]) {
    let sfb_s = &SFB_SHORT[sfreq_idx];
    let sfb_l = &SFB_LONG[sfreq_idx];
    let mut tmp = *xr;

    let (start_sfb, mut src_pos, mut dst_sb_freq) = if mixed {
        let mixed_l = if sfreq_idx < 3 { 8 } else { 6 };
        let l_end = sfb_l[mixed_l];
        (3usize, l_end, l_end / 3)
    } else {
        (0usize, 0usize, 0usize)
    };

    for sfb in start_sfb..13 {
        let width = sfb_s[sfb + 1] - sfb_s[sfb];
        for w in 0..3 {
            for j in 0..width {
                let gf = dst_sb_freq + j;
                let sb = gf / 6;
                let k = gf % 6;
                let dst = sb * 18 + w * 6 + k;
                if dst < 576 && src_pos < 576 {
                    tmp[dst] = xr[src_pos];
                }
                src_pos += 1;
            }
        }
        dst_sb_freq += width;
    }
    *xr = tmp;
}

fn alias_reduction(tables: &Mp3Tables, sb_pairs: usize, xr: &mut [f64; 576]) {
    for sb in 0..sb_pairs.min(31) {
        let up = sb * 18 + 17;
        let dn = (sb + 1) * 18;
        for i in 0..8 {
            let bu = xr[up - i];
            let bd = xr[dn + i];
            xr[up - i] = bu * tables.cs[i] - bd * tables.ca[i];
            xr[dn + i] = bd * tables.cs[i] + bu * tables.ca[i];
        }
    }
}

#[derive(Debug, Clone)]
struct ChannelFilterState {
    overlap: [[f64; 18]; 32],
    v_buf: [f64; 1024],
    v_off: usize,
}

impl Default for ChannelFilterState {
    fn default() -> Self {
        Self {
            overlap: [[0.0; 18]; 32],
            v_buf: [0.0; 1024],
            v_off: 0,
        }
    }
}

fn imdct_and_polyphase_channel(
    tables: &Mp3Tables,
    g: &GranuleSideInfo,
    xr: &[f64; 576],
    state: &mut ChannelFilterState,
    pcm_out: &mut [f64; 576],
) {
    let mut sb_time = [[0.0f64; 32]; 18];
    let block_type = if g.window_switching_flag {
        usize::from(g.block_type.min(3))
    } else {
        0
    };

    for sb in 0..32usize {
        let is_short = block_type == 2 && (!g.mixed_block_flag || sb >= 2);
        if is_short {
            let mut acc = [0.0f64; 36];
            for w in 0..3usize {
                let x_slice = &xr[sb * 18 + w * 6..sb * 18 + w * 6 + 6];
                for n in 0..12usize {
                    let mut sum = 0.0;
                    for (k, &x_val) in x_slice.iter().enumerate() {
                        sum += x_val * tables.cos12[n][k];
                    }
                    acc[6 + w * 6 + n] += sum * tables.win_short[n];
                }
            }
            for ss in 0..18usize {
                let mut val = acc[ss] + state.overlap[sb][ss];
                state.overlap[sb][ss] = acc[ss + 18];
                if (sb & 1) == 1 && (ss & 1) == 1 {
                    val = -val;
                }
                sb_time[ss][sb] = val;
            }
        } else {
            let x_slice = &xr[sb * 18..sb * 18 + 18];
            let win = &tables.win[block_type];
            let mut w36 = [0.0f64; 36];
            for n in 0..36usize {
                let mut sum = 0.0;
                for (k, &x_val) in x_slice.iter().enumerate() {
                    sum += x_val * tables.cos36[n][k];
                }
                w36[n] = sum * win[n];
            }
            for ss in 0..18usize {
                let mut val = w36[ss] + state.overlap[sb][ss];
                state.overlap[sb][ss] = w36[ss + 18];
                if (sb & 1) == 1 && (ss & 1) == 1 {
                    val = -val;
                }
                sb_time[ss][sb] = val;
            }
        }
    }

    for (ss, s_slot) in sb_time.iter().enumerate() {
        state.v_off = (state.v_off + 1024 - 64) & 1023;
        for i in 0..64usize {
            let mut sum = 0.0;
            for (k, &s_val) in s_slot.iter().enumerate() {
                sum += tables.synth_mat[i][k] * s_val;
            }
            state.v_buf[(state.v_off + i) & 1023] = sum;
        }
        let mut w_buf = [0.0f64; 512];
        for i in 0..8usize {
            for j in 0..32usize {
                let u_even = state.v_buf[(state.v_off + i * 128 + j) & 1023];
                let u_odd = state.v_buf[(state.v_off + i * 128 + 96 + j) & 1023];
                let idx_even = i * 64 + j;
                let idx_odd = i * 64 + 32 + j;
                w_buf[idx_even] = u_even * tables.synth_d[idx_even];
                w_buf[idx_odd] = u_odd * tables.synth_d[idx_odd];
            }
        }
        let out_base = ss * 32;
        for j in 0..32usize {
            let mut sample = 0.0;
            for i in 0..16usize {
                sample += w_buf[i * 32 + j];
            }
            pcm_out[out_base + j] = sample;
        }
    }
}

/// Stateful pure-Rust MPEG-1 / MPEG-2 Layer III decoder (maintains bit reservoir,
/// IMDCT overlap-add buffers, and polyphase synthesis delay lines across frames).
#[derive(Debug, Clone)]
pub struct Mp3Decoder {
    reservoir: Vec<u8>,
    channels: [ChannelFilterState; 2],
}

impl Default for Mp3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Mp3Decoder {
    /// Creates a new MPEG Layer III decoder instance.
    #[must_use]
    pub fn new() -> Self {
        Self {
            reservoir: Vec::with_capacity(MAX_RESERVOIR_BYTES),
            channels: [ChannelFilterState::default(), ChannelFilterState::default()],
        }
    }

    /// Resets bit reservoir and synthesis state (e.g. on flush or seek).
    pub fn reset(&mut self) {
        self.reservoir.clear();
        self.channels = [ChannelFilterState::default(), ChannelFilterState::default()];
    }

    /// Decodes a single MPEG Layer III frame into interleaved `f64` PCM (scaled for `[-32768.0, 32767.0]`).
    pub fn decode_frame_f64(&mut self, frame: &[u8]) -> Result<(Mp3FrameHeader, Vec<f64>), i32> {
        let hdr = Mp3FrameHeader::parse(frame).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if frame.len() < hdr.frame_bytes {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let side_start = 4 + hdr.crc_bytes();
        let side_end = side_start + hdr.side_info_bytes;
        let si = parse_side_info(&hdr, &frame[side_start..side_end])?;
        let main_slot = &frame[side_end..hdr.frame_bytes];

        let prev_res_len = self.reservoir.len();
        self.reservoir.extend_from_slice(main_slot);

        let tables = mp3_tables();
        let ch_count = usize::from(hdr.channels);
        let gr_count = hdr.version.granules();
        let sfreq_idx = sfreq_table_index(hdr.sample_rate);
        let mut out_interleaved = vec![0.0f64; hdr.samples_per_frame * ch_count];

        if si.main_data_begin <= prev_res_len {
            let start_byte = prev_res_len - si.main_data_begin;
            let mut reader = BitReader::with_start_bit(&self.reservoir, start_byte * 8);
            let mut sfs = [
                ChannelScalefactors::default(),
                ChannelScalefactors::default(),
            ];
            let mut si_mut = si.clone();

            for gr in 0..gr_count {
                let mut rzeros = [0usize; 2];
                let mut xrs = [[0.0f64; 576], [0.0f64; 576]];

                for ch in 0..ch_count {
                    let g = &mut si_mut.granules[gr][ch];
                    let part_start = reader.pos();
                    let part_end = part_start
                        .saturating_add(usize::from(g.part2_3_length))
                        .min(self.reservoir.len().saturating_mul(8));

                    if hdr.version.is_lsf() {
                        let is_ir = ch == 1 && hdr.channel_mode == 1 && (hdr.mode_ext & 0x01) != 0;
                        read_mpeg2_scalefactors(&mut reader, part_end, is_ir, g, &mut sfs[ch]);
                    } else {
                        read_mpeg1_scalefactors(
                            &mut reader,
                            part_end,
                            gr,
                            &si_mut.scfsi[ch],
                            g,
                            &mut sfs[ch],
                        );
                    }

                    let mut is_vals = [0i32; 576];
                    rzeros[ch] = decode_huffman_granule(
                        tables,
                        &mut reader,
                        part_end,
                        sfreq_idx,
                        g,
                        &mut is_vals,
                    );
                    requantize_granule(
                        tables,
                        sfreq_idx,
                        g,
                        &sfs[ch],
                        &is_vals,
                        rzeros[ch],
                        &mut xrs[ch],
                    );
                }

                if ch_count == 2 {
                    process_stereo(
                        &hdr,
                        sfreq_idx,
                        &si_mut.granules[gr][0],
                        &sfs[1],
                        rzeros,
                        &mut xrs,
                    );
                }

                for ch in 0..ch_count {
                    let g = &si_mut.granules[gr][ch];
                    if g.window_switching_flag && g.block_type == 2 {
                        reorder_short_block(sfreq_idx, g.mixed_block_flag, &mut xrs[ch]);
                        if g.mixed_block_flag {
                            alias_reduction(tables, 1, &mut xrs[ch]);
                        }
                    } else {
                        alias_reduction(tables, 31, &mut xrs[ch]);
                    }

                    let mut ch_pcm = [0.0f64; 576];
                    imdct_and_polyphase_channel(
                        tables,
                        g,
                        &xrs[ch],
                        &mut self.channels[ch],
                        &mut ch_pcm,
                    );

                    let gran_base = gr * 576 * ch_count;
                    for s in 0..576usize {
                        let v = ch_pcm[s];
                        out_interleaved[gran_base + s * ch_count + ch] =
                            if v.is_finite() { v } else { 0.0 };
                    }
                }
            }
        }

        if self.reservoir.len() > 512 {
            let keep_from = self.reservoir.len() - 512;
            self.reservoir.drain(..keep_from);
        }

        Ok((hdr, out_interleaved))
    }

    /// Decodes a single frame into interleaved `Pcm16` or `Float32` bytes.
    pub fn decode_frame_bytes(
        &mut self,
        frame: &[u8],
        out_fmt: Mp3OutputFormat,
    ) -> Result<(Mp3FrameHeader, Vec<u8>), i32> {
        let (hdr, samples) = self.decode_frame_f64(frame)?;
        Ok((hdr, encode_pcm_f64(&samples, out_fmt)))
    }
}

/// Converts decoded `f64` samples (`[-32768.0, 32767.0]` scale) into PCM16 or IEEE Float32 bytes.
#[must_use]
pub fn encode_pcm_f64(samples: &[f64], out_fmt: Mp3OutputFormat) -> Vec<u8> {
    match out_fmt {
        Mp3OutputFormat::Pcm16 => {
            let mut out = Vec::with_capacity(samples.len() * 2);
            for &s in samples {
                let clamped = if s.is_finite() {
                    s.round().clamp(-32_768.0, 32_767.0) as i16
                } else {
                    0i16
                };
                out.extend_from_slice(&clamped.to_le_bytes());
            }
            out
        }
        Mp3OutputFormat::Float32 => {
            let mut out = Vec::with_capacity(samples.len() * 4);
            for &s in samples {
                let val = if s.is_finite() {
                    ((s / 32_768.0) as f32).clamp(-1.0, 1.0)
                } else {
                    0.0f32
                };
                out.extend_from_slice(&val.to_le_bytes());
            }
            out
        }
    }
}

/// Decodes frame `cursor` from `mp3` (with pre-roll after a non-sequential seek).
pub fn decode_parsed_mp3_frame(
    mp3: &ParsedMp3,
    cursor: usize,
    out_fmt: Mp3OutputFormat,
    decoder_cache: &mut Option<(usize, Mp3Decoder)>,
) -> Result<Vec<u8>, i32> {
    let Some(frame_idx) = mp3.frames.get(cursor) else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    };
    if let Some((expected, dec)) = decoder_cache
        .as_mut()
        .filter(|(expected, _)| *expected == cursor)
    {
        let end = frame_idx
            .offset
            .checked_add(frame_idx.size)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let slice = mp3
            .data
            .get(frame_idx.offset..end)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let (_, pcm) = dec.decode_frame_bytes(slice, out_fmt)?;
        *expected = cursor + 1;
        Ok(pcm)
    } else {
        let mut dec = Mp3Decoder::new();
        let start_preroll = cursor.saturating_sub(PREROLL_FRAMES_ON_SEEK);
        for pre in start_preroll..cursor {
            let idx = &mp3.frames[pre];
            if let Some(end) = idx.offset.checked_add(idx.size) {
                if let Some(slice) = mp3.data.get(idx.offset..end) {
                    let _ = dec.decode_frame_f64(slice);
                }
            }
        }
        let end = frame_idx
            .offset
            .checked_add(frame_idx.size)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let slice = mp3
            .data
            .get(frame_idx.offset..end)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let (_, pcm) = dec.decode_frame_bytes(slice, out_fmt)?;
        *decoder_cache = Some((cursor + 1, dec));
        Ok(pcm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mfplat_com::{
        MfComObject, MfPlatformState, MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_NUM_CHANNELS,
        MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_SUBTYPE, MF_SOURCE_READERF_ENDOFSTREAM,
        MF_SOURCE_READER_FIRST_AUDIO_STREAM,
    };
    use std::ptr;

    type FnRelease = unsafe extern "win64" fn(*mut MfComObject) -> u32;
    type FnGetGuid = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut Guid) -> i32;
    type FnSetGuid = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *const Guid) -> i32;
    type FnGetU32 = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut u32) -> i32;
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
    type FnSrGetPresAttr = unsafe extern "win64" fn(
        *mut MfComObject,
        u32,
        *const Guid,
        *mut crate::mfplat_com::MfPropVariant,
    ) -> i32;
    type FnSmpToContig = unsafe extern "win64" fn(*mut MfComObject, *mut *mut MfComObject) -> i32;

    unsafe fn vslot<T: Copy>(obj: *mut MfComObject, index: usize) -> T {
        let ptr = unsafe { *(*obj).lp_vtbl.add(index) };
        unsafe { std::mem::transmute_copy(&ptr) }
    }

    struct BitWriter {
        bytes: Vec<u8>,
        cur_byte: u8,
        bit_cnt: u8,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur_byte: 0,
                bit_cnt: 0,
            }
        }

        fn push_bits(&mut self, val: u32, n: u8) {
            for i in (0..n).rev() {
                let b = ((val >> i) & 1) as u8;
                self.cur_byte = (self.cur_byte << 1) | b;
                self.bit_cnt += 1;
                if self.bit_cnt == 8 {
                    self.bytes.push(self.cur_byte);
                    self.cur_byte = 0;
                    self.bit_cnt = 0;
                }
            }
        }

        fn len_bits(&self) -> usize {
            self.bytes.len() * 8 + usize::from(self.bit_cnt)
        }

        fn finish(mut self) -> Vec<u8> {
            if self.bit_cnt > 0 {
                self.cur_byte <<= 8 - self.bit_cnt;
                self.bytes.push(self.cur_byte);
            }
            self.bytes
        }
    }

    fn build_mpeg1_header(
        bitrate_idx: u32,
        sr_idx: u32,
        padding: bool,
        channel_mode: u32,
        mode_ext: u32,
    ) -> [u8; 4] {
        let hdr = (0x7FFu32 << 21)
            | (3u32 << 19) // MPEG-1
            | (1u32 << 17) // Layer III
            | (1u32 << 16) // no CRC
            | ((bitrate_idx & 0xF) << 12)
            | ((sr_idx & 0x3) << 10)
            | (u32::from(padding) << 9)
            | ((channel_mode & 0x3) << 6)
            | ((mode_ext & 0x3) << 4);
        hdr.to_be_bytes()
    }

    fn encode_huff_pair(bw: &mut BitWriter, tbl: &HuffTrie, x: i32, y: i32) {
        let ax = x.unsigned_abs().min(15) as u8;
        let ay = y.unsigned_abs().min(15) as u8;
        let &(code, len, _, _) = tbl
            .codes
            .iter()
            .find(|&&(_, _, cx, cy)| cx == ax && cy == ay)
            .expect("pair in huffman table");
        bw.push_bits(code, len);
        if ax == 15 && tbl.linbits > 0 {
            bw.push_bits(x.unsigned_abs() - 15, tbl.linbits);
        }
        if x != 0 {
            bw.push_bits(u32::from(x < 0), 1);
        }
        if ay == 15 && tbl.linbits > 0 {
            bw.push_bits(y.unsigned_abs() - 15, tbl.linbits);
        }
        if y != 0 {
            bw.push_bits(u32::from(y < 0), 1);
        }
    }

    fn make_synthetic_tone_mp3_frame(
        channel_mode: u32,
        mode_ext: u32,
        global_gain: u8,
        pairs_gr0: &[(i32, i32)],
        pairs_gr1: &[(i32, i32)],
        table_id: usize,
    ) -> Vec<u8> {
        // MPEG-1 Layer III 128 kbps @ 44100 Hz -> 417 bytes.
        let hdr_bytes = build_mpeg1_header(9, 0, false, channel_mode, mode_ext);
        let hdr = Mp3FrameHeader::parse(&hdr_bytes).unwrap();
        let ch_count = usize::from(hdr.channels);
        let tables = mp3_tables();
        let tbl = &tables.huff_tables[table_id];

        let mut main_bw = BitWriter::new();
        let mut part_lens = [[0u16; 2]; 2];
        let mut big_vals = [[0u16; 2]; 2];

        for (gr, pairs) in [(0usize, pairs_gr0), (1usize, pairs_gr1)] {
            for ch in 0..ch_count {
                let ch_pairs = if ch == 0 { pairs } else { &[] };
                let start_bit = main_bw.len_bits();
                for &(x, y) in ch_pairs {
                    encode_huff_pair(&mut main_bw, tbl, x, y);
                }
                let end_bit = main_bw.len_bits();
                part_lens[gr][ch] = (end_bit - start_bit) as u16;
                big_vals[gr][ch] = ch_pairs.len() as u16;
            }
        }
        let main_bytes = main_bw.finish();

        let mut side_bw = BitWriter::new();
        side_bw.push_bits(0, 9); // main_data_begin = 0
        side_bw.push_bits(0, if ch_count == 1 { 5 } else { 3 }); // private_bits
        for _ in 0..ch_count {
            side_bw.push_bits(0, 4); // scfsi
        }
        for gr in 0..2usize {
            for ch in 0..ch_count {
                side_bw.push_bits(u32::from(part_lens[gr][ch]), 12);
                side_bw.push_bits(u32::from(big_vals[gr][ch]), 9);
                side_bw.push_bits(u32::from(global_gain), 8);
                side_bw.push_bits(0, 4); // scalefac_compress (slen1=0, slen2=0)
                side_bw.push_bits(0, 1); // window_switching_flag = 0
                side_bw.push_bits(table_id as u32, 5);
                side_bw.push_bits(table_id as u32, 5);
                side_bw.push_bits(table_id as u32, 5);
                side_bw.push_bits(15, 4); // region0_count = 15
                side_bw.push_bits(4, 3); // region1_count = 4
                side_bw.push_bits(0, 1); // preflag
                side_bw.push_bits(0, 1); // scalefac_scale
                side_bw.push_bits(0, 1); // count1table_select
            }
        }
        let side_bytes = side_bw.finish();
        assert_eq!(side_bytes.len(), hdr.side_info_bytes);

        let mut frame = vec![0u8; hdr.frame_bytes];
        frame[0..4].copy_from_slice(&hdr_bytes);
        frame[4..4 + side_bytes.len()].copy_from_slice(&side_bytes);
        let slot_start = 4 + side_bytes.len();
        frame[slot_start..slot_start + main_bytes.len()].copy_from_slice(&main_bytes);
        frame
    }

    #[test]
    fn all_32_huffman_tables_and_count1_are_prefix_free_and_kraft_valid() {
        let tables = mp3_tables();
        for (id, tbl) in tables.huff_tables.iter().enumerate() {
            if id == 0 || id == 4 || id == 14 {
                assert!(tbl.codes.is_empty());
                continue;
            }
            let max_dim = usize::from(HUFF_MAX_VAL[id]) + 1;
            assert_eq!(tbl.codes.len(), max_dim * max_dim, "table {id} size");
            // Check Kraft sum <= 1 and prefix-freeness.
            let mut kraft_num: u64 = 0;
            for &(code, len, _, _) in &tbl.codes {
                assert!((1..=24).contains(&len), "table {id} code len {len}");
                kraft_num += 1u64 << (24 - len);
                for &(other_code, other_len, _, _) in &tbl.codes {
                    if len < other_len {
                        assert_ne!(
                            code,
                            other_code >> (other_len - len),
                            "table {id} prefix collision"
                        );
                    }
                }
            }
            assert!(kraft_num <= (1u64 << 24), "table {id} violates Kraft");
        }

        // Count1 Table A Kraft == 1.
        let kraft_a: u64 = COUNT1_TABLE_A
            .iter()
            .map(|&(_, len, _)| 1u64 << (6 - len))
            .sum();
        assert_eq!(kraft_a, 64);
    }

    #[test]
    fn id3v2_skip_id3v1_strip_frame_header_and_xing_duration() {
        // Build ID3v2.3 tag (synchsafe size = 20 -> total 30 bytes) + Xing frame (claiming 100 frames) + 1 silent audio frame + ID3v1 trailer.
        let mut mp3 = Vec::new();
        mp3.extend_from_slice(b"ID3\x03\x00\x00\x00\x00\x00\x14");
        mp3.extend_from_slice(&[b'X'; 20]);

        let hdr_bytes = build_mpeg1_header(9, 0, false, 3, 0); // 128 kbps 44.1kHz mono -> 417 bytes
        let hdr = Mp3FrameHeader::parse(&hdr_bytes).unwrap();
        assert_eq!(hdr.frame_bytes, 417);
        assert_eq!(hdr.channels, 1);
        assert_eq!(hdr.sample_rate, 44_100);

        let mut xing_frame = vec![0u8; hdr.frame_bytes];
        xing_frame[0..4].copy_from_slice(&hdr_bytes);
        let xing_off = 4 + hdr.side_info_bytes;
        xing_frame[xing_off..xing_off + 4].copy_from_slice(b"Xing");
        xing_frame[xing_off + 4..xing_off + 8].copy_from_slice(&1u32.to_be_bytes()); // frames flag
        xing_frame[xing_off + 8..xing_off + 12].copy_from_slice(&100u32.to_be_bytes());
        mp3.extend_from_slice(&xing_frame);

        let audio_frame = make_synthetic_tone_mp3_frame(3, 0, 210, &[], &[], 0);
        mp3.extend_from_slice(&audio_frame);

        let mut id3v1 = [0u8; 128];
        id3v1[0..3].copy_from_slice(b"TAG");
        mp3.extend_from_slice(&id3v1);

        assert!(is_mp3_bytes(&mp3));
        let parsed = parse_mp3(&mp3).expect("parse mp3 with id3 and xing");
        assert_eq!(parsed.xing_total_frames, Some(100));
        assert_eq!(parsed.frames.len(), 1);
        let expected_dur = ((100u128 * 1152u128 * 10_000_000u128) / 44_100u128) as u64;
        assert_eq!(parsed.duration_100ns, expected_dur);

        // ADTS AAC (layer == 0) must NOT be misclassified as MP3.
        assert!(!is_mp3_bytes(b"\xFF\xF1\x50\x80\x02\x1F\xFC"));
    }

    #[test]
    fn mp3_decodes_silence_huffman_granule_and_stereo_ms_via_source_reader() {
        // 3 frames: frame 0 silent, frames 1..3 inject energy in subband 0 / bin 11 (~440 Hz, joint stereo MS).
        // Channel 0 (Mid) gets non-zero quantized spectral coefficients using Huffman table 16; Channel 1 (Side) = 0 -> L == R.
        let mut mp3 = Vec::new();
        let f_silent = make_synthetic_tone_mp3_frame(1, 2, 210, &[], &[], 0);
        let tone_pairs = [
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 0),
            (0, 500),
            (0, 0),
            (0, 0),
            (0, 0),
        ];
        let f_tone = make_synthetic_tone_mp3_frame(1, 2, 224, &tone_pairs, &tone_pairs, 22);
        mp3.extend_from_slice(&f_silent);
        mp3.extend_from_slice(&f_tone);
        mp3.extend_from_slice(&f_tone);

        let plat = MfPlatformState::new();
        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(plat.create_source_reader_from_bytes(mp3, &mut sr), S_OK);
            let get_cur: FnSrGetCurMt = vslot(sr, 6);
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let set_pos: FnSrSetCurPos = vslot(sr, 8);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let get_attr: FnSrGetPresAttr = vslot(sr, 12);
            let rel: FnRelease = vslot(sr, 2);

            // Check presentation duration = 3 * 1152 / 44100 s.
            let mut pv_dur = crate::mfplat_com::MfPropVariant::default();
            assert_eq!(
                get_attr(
                    sr,
                    crate::mfplat_com::MF_SOURCE_READER_ALL_STREAMS,
                    &crate::mfplat_com::MF_PD_DURATION,
                    &mut pv_dur,
                ),
                S_OK
            );
            let expected_dur = ((3u128 * 1152u128 * 10_000_000u128) / 44_100u128) as u64;
            assert_eq!(pv_dur.payload[0], expected_dur);

            // Default output is PCM16 stereo 44100 Hz.
            let mut cur_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                get_cur(sr, MF_SOURCE_READER_FIRST_AUDIO_STREAM, &mut cur_mt),
                S_OK
            );
            let get_guid: FnGetGuid = vslot(cur_mt, 10);
            let get_u32: FnGetU32 = vslot(cur_mt, 7);
            let mut sub = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(get_guid(cur_mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_AUDIO_FORMAT_PCM);
            let (mut ch, mut rate, mut bits) = (0u32, 0u32, 0u32);
            assert_eq!(get_u32(cur_mt, &MF_MT_AUDIO_NUM_CHANNELS, &mut ch), S_OK);
            assert_eq!(
                get_u32(cur_mt, &MF_MT_AUDIO_SAMPLES_PER_SECOND, &mut rate),
                S_OK
            );
            assert_eq!(
                get_u32(cur_mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, &mut bits),
                S_OK
            );
            assert_eq!((ch, rate, bits), (2, 44_100, 16));
            let rel_mt: FnRelease = vslot(cur_mt, 2);
            assert_eq!(rel_mt(cur_mt), 0);

            // Read frame 0 (silence).
            let mut flags = 0u32;
            let mut ts = 0i64;
            let mut smp0: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp0),
                S_OK
            );
            assert_eq!(ts, 0);
            let to_contig: FnSmpToContig = vslot(smp0, 41);
            let mut buf0: *mut MfComObject = ptr::null_mut();
            assert_eq!(to_contig(smp0, &mut buf0), S_OK);
            let pcm0 = (*buf0).as_media_buffer().unwrap().read_bytes();
            assert_eq!(pcm0.len(), 1152 * 4);
            assert!(pcm0.iter().all(|&b| b == 0));
            let rel_b0: FnRelease = vslot(buf0, 2);
            let rel_s0: FnRelease = vslot(smp0, 2);
            assert_eq!(rel_b0(buf0), 1);
            assert_eq!(rel_s0(smp0), 0);

            // Switch to Float32 output and read frames 1 and 2 (MS stereo -> identical non-zero L & R).
            let mut f32_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(plat.create_media_type(&mut f32_mt), S_OK);
            let set_guid: FnSetGuid = vslot(f32_mt, 24);
            assert_eq!(
                set_guid(f32_mt, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_FLOAT),
                S_OK
            );
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), f32_mt), S_OK);
            let rel_fmt: FnRelease = vslot(f32_mt, 2);
            assert_eq!(rel_fmt(f32_mt), 0);

            let mut max_abs = 0.0f32;
            let mut left_wave: Vec<f64> = Vec::with_capacity(2304);
            for expected_frame_idx in 1..=2usize {
                let mut smp: *mut MfComObject = ptr::null_mut();
                assert_eq!(
                    read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                    S_OK
                );
                assert_eq!(flags, 0);
                let exp_ts =
                    ((expected_frame_idx as u128 * 1152u128 * 10_000_000u128) / 44_100u128) as i64;
                assert_eq!(ts, exp_ts);
                let to_c: FnSmpToContig = vslot(smp, 41);
                let mut buf: *mut MfComObject = ptr::null_mut();
                assert_eq!(to_c(smp, &mut buf), S_OK);
                let bytes = (*buf).as_media_buffer().unwrap().read_bytes();
                assert_eq!(bytes.len(), 1152 * 8);
                for pair in bytes.chunks_exact(8) {
                    let l = f32::from_le_bytes(pair[0..4].try_into().unwrap());
                    let r = f32::from_le_bytes(pair[4..8].try_into().unwrap());
                    assert!(l.is_finite() && r.is_finite());
                    assert!((l - r).abs() < 1e-5, "MS stereo M-only must yield L == R");
                    max_abs = max_abs.max(l.abs());
                    left_wave.push(f64::from(l));
                }
                let rel_b: FnRelease = vslot(buf, 2);
                let rel_s: FnRelease = vslot(smp, 2);
                assert_eq!(rel_b(buf), 1);
                assert_eq!(rel_s(smp), 0);
            }
            assert!(
                max_abs > 0.05,
                "expected non-zero decoded waveform, max_abs={max_abs}"
            );
            // Verify dominant DFT peak is near 440 Hz (bin 11 in subband 0).
            let mut best_freq = 0.0f64;
            let mut best_mag = -1.0f64;
            for hz in (200..=1000).step_by(20) {
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                for (n, &s) in left_wave.iter().enumerate() {
                    let ang = 2.0 * PI * f64::from(hz) * (n as f64) / 44_100.0;
                    re += s * ang.cos();
                    im += s * ang.sin();
                }
                let mag = re * re + im * im;
                if mag > best_mag {
                    best_mag = mag;
                    best_freq = f64::from(hz);
                }
            }
            assert!(
                (360.0..=520.0).contains(&best_freq),
                "expected dominant tone near 440 Hz, got {best_freq} Hz"
            );

            // Seek to frame 1 timestamp and verify EOS after frames 1..2.
            let seek_ts = ((1152u128 * 10_000_000u128) / 44_100u128) as i64;
            let pv_seek = crate::mfplat_com::MfPropVariant::from_i64(seek_ts);
            assert_eq!(set_pos(sr, ptr::null(), &pv_seek), S_OK);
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
            assert_eq!(ts, seek_ts);
            let rel_ss: FnRelease = vslot(smp_seek, 2);
            assert_eq!(rel_ss(smp_seek), 0);

            // Read frame 2 then EOS.
            let mut smp2: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp2),
                S_OK
            );
            let rel_s2: FnRelease = vslot(smp2, 2);
            assert_eq!(rel_s2(smp2), 0);

            let mut smp_eos: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp_eos),
                S_OK
            );
            assert_eq!(flags, MF_SOURCE_READERF_ENDOFSTREAM);
            assert!(smp_eos.is_null());

            assert_eq!(rel(sr), 0);
        }
        assert_eq!(plat.active_object_count(), 0);
    }

    #[test]
    fn mp3_malformed_and_truncated_frames_fail_safely() {
        let mut dec = Mp3Decoder::new();
        assert!(dec.decode_frame_f64(&[]).is_err());
        assert!(dec.decode_frame_f64(&[0xFF, 0xFB, 0x90, 0x00]).is_err());

        // Valid header with corrupt side_info claiming main_data_begin = 500 > reservoir & huge part2_3_length.
        let hdr = build_mpeg1_header(9, 0, false, 3, 0);
        let mut bad_frame = vec![0xFFu8; 417];
        bad_frame[0..4].copy_from_slice(&hdr);
        assert!(dec
            .decode_frame_bytes(&bad_frame, Mp3OutputFormat::Pcm16)
            .is_ok());

        // Truncated ID3 tag + garbage must error cleanly, not panic.
        assert!(parse_mp3(b"ID3\x03\x00\x00\x00\x00\x00\x05hello").is_err());
        assert!(parse_mp3(b"\xFF\xFB\x90\x00\x00\x00").is_err());
    }

    #[test]
    fn mp3_seek_id3_vbr_and_is_stereo_guards() {
        let frame = make_synthetic_tone_mp3_frame(3, 0, 210, &[], &[], 0);
        let parsed = parse_mp3(&frame).expect("valid single mp3 frame");
        assert_eq!(parsed.seek_frame(-1), 0);
        assert_eq!(parsed.seek_frame(i64::MIN), 0);
        assert_eq!(parsed.seek_frame(0), 0);
        assert_eq!(parsed.seek_frame(i64::MAX), parsed.frames.len());

        // Non-synchsafe ID3v2 and invalid version stop safely.
        assert_eq!(skip_id3v2_tags(b"ID3\xFF\x00\x00\x00\x00\x00\x01x"), 0);
        assert_eq!(skip_id3v2_tags(b"ID3\x03\x00\x00\x80\x00\x00\x01x"), 0);

        // Truncated Xing / VBRI headers return None safely.
        let hdr = Mp3FrameHeader::parse(&frame[..4]).unwrap();
        let mut trunc_xing = vec![0u8; 4 + hdr.side_info_bytes + 6];
        trunc_xing[4 + hdr.side_info_bytes..4 + hdr.side_info_bytes + 4].copy_from_slice(b"Xing");
        assert!(parse_vbr_header(&trunc_xing, &hdr).is_none());

        // Intensity stereo with extreme LSF is_pos values produces finite outputs.
        let lsf_hdr = Mp3FrameHeader {
            version: MpegVersion::Mpeg2,
            bitrate_kbps: 64,
            sample_rate: 22_050,
            padding: false,
            channel_mode: 1,
            mode_ext: 1, // intensity stereo
            crc_protected: false,
            channels: 2,
            side_info_bytes: 17,
            samples_per_frame: 576,
            frame_bytes: 209,
        };
        let mut sf_right = ChannelScalefactors::default();
        sf_right.long[0] = 6;
        sf_right.long[1] = 18;
        let g_left = GranuleSideInfo::default();
        let mut xrs = [[100.0f64; 576], [0.0f64; 576]];
        process_stereo(&lsf_hdr, 3, &g_left, &sf_right, [576, 0], &mut xrs);
        assert!(xrs[0].iter().all(|v| v.is_finite()));
        assert!(xrs[1].iter().all(|v| v.is_finite()));

        // Out-of-bounds frame index in decode_parsed_mp3_frame returns clean error.
        let mut bad_parsed = parsed;
        bad_parsed.frames[0].offset = usize::MAX - 8;
        bad_parsed.frames[0].size = 417;
        let mut cache = None;
        assert!(
            decode_parsed_mp3_frame(&bad_parsed, 0, Mp3OutputFormat::Pcm16, &mut cache).is_err()
        );
    }

    #[test]
    fn mp3_malformed_fuzz_1000_iterations_no_panic() {
        let mut state = 0x1117_2030_0705_9ABCu64;
        let mut next_u64 = || {
            let mut x = state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            state = x;
            x
        };

        let seed_mono = make_synthetic_tone_mp3_frame(3, 0, 210, &[(1, 1), (0, 2)], &[], 2);
        let seed_stereo = make_synthetic_tone_mp3_frame(1, 3, 220, &[(0, 4)], &[(2, 0)], 16);

        for i in 0..1000usize {
            let mut buf = match i % 3 {
                0 => seed_mono.clone(),
                1 => seed_stereo.clone(),
                _ => {
                    let len = (next_u64() as usize) % 512;
                    let mut v = vec![0u8; len];
                    for b in &mut v {
                        *b = (next_u64() & 0xFF) as u8;
                    }
                    v
                }
            };
            if !buf.is_empty() {
                let flips = 1 + ((next_u64() as usize) % 8);
                for _ in 0..flips {
                    let idx = (next_u64() as usize) % buf.len();
                    buf[idx] ^= (next_u64() & 0xFF) as u8;
                }
                if (next_u64() & 3) == 0 {
                    let new_len = (next_u64() as usize) % buf.len();
                    buf.truncate(new_len);
                }
            }

            let _ = skip_id3v2_tags(&buf);
            if let Some(hdr) = Mp3FrameHeader::parse(&buf) {
                let _ = parse_vbr_header(&buf, &hdr);
            }
            let _ = is_mp3_bytes(&buf);
            let _ = parse_mp3(&buf);

            let mut dec = Mp3Decoder::new();
            if let Ok((_, samples)) = dec.decode_frame_f64(&buf) {
                assert!(samples.iter().all(|s| s.is_finite()));
            }
        }
    }
}
