//! Pure-Rust ISO/IEC 14496-3 AAC-LC audio decoder for Media Foundation
//! (`IMFSourceReader` and `IMFTransform`).
//!
//! Written strictly from the public ISO/IEC 14496-3 (MPEG-4 Audio)
//! specification using Rust `std` only (zero external crates).

use crate::d3d12_com::{Guid, E_OUTOFMEMORY, S_OK};
use crate::mfplat_com::{
    MfAttributesStore, MF_AUDIO_FORMAT_AAC, MF_AUDIO_FORMAT_FLOAT, MF_AUDIO_FORMAT_PCM,
    MF_E_END_OF_STREAM, MF_E_INVALIDMEDIATYPE, MF_E_TOPO_CODEC_NOT_FOUND,
    MF_E_UNSUPPORTED_BYTESTREAM_TYPE, MF_MAX_BUFFER_BYTES, MF_MEDIA_TYPE_AUDIO,
    MF_MT_ALL_SAMPLES_INDEPENDENT, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, MF_MT_AUDIO_BITS_PER_SAMPLE,
    MF_MT_AUDIO_BLOCK_ALIGNMENT, MF_MT_AUDIO_CHANNEL_MASK, MF_MT_AUDIO_NUM_CHANNELS,
    MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_COMPRESSED, MF_MT_FIXED_SIZE_SAMPLES, MF_MT_MAJOR_TYPE,
    MF_MT_SAMPLE_SIZE, MF_MT_SUBTYPE, MF_MT_USER_DATA,
};
use crate::mfplat_demux::DemuxedSample;
use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

/// `MEDIASUBTYPE_RAW_AAC1` (`000000FF-0000-0010-8000-00aa00389b71`).
pub const MF_AUDIO_FORMAT_RAW_AAC1: Guid = Guid::new(
    0x0000_00FF,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);

const MAX_ADTS_FRAMES: usize = 2_000_000;
const MAX_AAC_CHANNELS: u16 = 6;
const MAX_AAC_FRAME_BYTES: usize = 65_536;
const MAX_DSE_FIL_BYTES: usize = 8_192;
const PREROLL_FRAMES_ON_SEEK: usize = 2;

const ZERO_HCB: u8 = 0;
const NOISE_HCB: u8 = 13;
const INTENSITY_HCB2: u8 = 14;
const INTENSITY_HCB: u8 = 15;

const ONLY_LONG_SEQUENCE: u8 = 0;
const LONG_START_SEQUENCE: u8 = 1;
const EIGHT_SHORT_SEQUENCE: u8 = 2;
const LONG_STOP_SEQUENCE: u8 = 3;

const ID_SCE: u8 = 0;
const ID_CPE: u8 = 1;
const ID_CCE: u8 = 2;
const ID_LFE: u8 = 3;
const ID_DSE: u8 = 4;
const ID_PCE: u8 = 5;
const ID_FIL: u8 = 6;
const ID_END: u8 = 7;

/// Standard ISO/IEC 14496-3 sampling frequencies for indices `0..=12`.
pub const AAC_SAMPLE_RATES: [u32; 13] = [
    96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000,
    7_350,
];

/// Requested output format for AAC-LC streams in `IMFSourceReader`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AacOutputFormat {
    #[default]
    Pcm16,
    Float32,
    NativeAac,
}

impl AacOutputFormat {
    /// Returns the Media Foundation subtype GUID for this output format.
    #[must_use]
    pub const fn subtype_guid(self) -> Guid {
        match self {
            Self::Pcm16 => MF_AUDIO_FORMAT_PCM,
            Self::Float32 => MF_AUDIO_FORMAT_FLOAT,
            Self::NativeAac => MF_AUDIO_FORMAT_AAC,
        }
    }

    /// Returns bits per sample for decoded PCM/Float formats (`0` for compressed passthrough).
    #[must_use]
    pub const fn bits_per_sample(self) -> u16 {
        match self {
            Self::Pcm16 => 16,
            Self::Float32 => 32,
            Self::NativeAac => 0,
        }
    }

    /// Validates a requested `SetCurrentMediaType` against the AAC stream parameters.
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
        if subtype == MF_AUDIO_FORMAT_AAC || subtype == MF_AUDIO_FORMAT_RAW_AAC1 {
            Ok(Self::NativeAac)
        } else if subtype == MF_AUDIO_FORMAT_PCM {
            match bits {
                None | Some(16) => Ok(Self::Pcm16),
                Some(_) => Err(MF_E_INVALIDMEDIATYPE),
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

/// Returns the standard Windows speaker channel mask for `1..=6` channels.
#[must_use]
pub const fn aac_channel_mask(channels: u16) -> u32 {
    match channels {
        1 => 0x0000_0004, // FC
        2 => 0x0000_0003, // FL | FR
        3 => 0x0000_0007, // FL | FR | FC
        4 => 0x0000_0107, // FL | FR | FC | BC
        5 => 0x0000_0037, // FL | FR | FC | BL | BR
        6 => 0x0000_003F, // FL | FR | FC | LFE | BL | BR
        _ => 0,
    }
}

/// Populates an `IMFAttributes` / `IMFMediaType` store for decoded or native AAC.
pub fn populate_aac_output_media_type(
    store: &MfAttributesStore,
    channels: u16,
    sample_rate: u32,
    out_fmt: AacOutputFormat,
    user_data: Option<&[u8]>,
) -> i32 {
    if out_fmt == AacOutputFormat::NativeAac {
        for hr in [
            store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
            store.set_guid(MF_MT_SUBTYPE, MF_AUDIO_FORMAT_AAC),
            store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(channels)),
            store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate),
            store.set_u32(MF_MT_COMPRESSED, 1),
            store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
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

    let bits = out_fmt.bits_per_sample();
    let block_align = channels.saturating_mul(bits / 8);
    let avg_bytes = sample_rate.saturating_mul(u32::from(block_align));
    let mask = aac_channel_mask(channels);
    for hr in [
        store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
        store.set_guid(MF_MT_SUBTYPE, out_fmt.subtype_guid()),
        store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(channels)),
        store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate),
        store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, u32::from(bits)),
        store.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, u32::from(block_align)),
        store.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, avg_bytes),
        store.set_u32(MF_MT_AUDIO_CHANNEL_MASK, mask),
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

// ---- Strict MSB-First Bitstream Reader ----

/// Strict bounds-checked MSB-first AAC bitstream reader.
#[derive(Debug, Clone)]
pub struct AacBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> AacBitReader<'a> {
    /// Creates a new MSB-first reader over `data`.
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    /// Total unread bits remaining in the buffer.
    #[must_use]
    pub const fn bits_remaining(&self) -> usize {
        if self.byte_pos >= self.data.len() {
            0
        } else {
            (self.data.len() - self.byte_pos)
                .saturating_mul(8)
                .saturating_sub(self.bit_pos as usize)
        }
    }

    /// Total bits consumed so far.
    #[must_use]
    pub const fn bits_read(&self) -> usize {
        self.byte_pos
            .saturating_mul(8)
            .saturating_add(self.bit_pos as usize)
    }

    /// Reads a single bit (MSB-first), returning an error on truncation.
    pub fn read_bit(&mut self) -> Result<u32, i32> {
        let byte = *self
            .data
            .get(self.byte_pos)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let bit = u32::from((byte >> (7 - self.bit_pos)) & 1);
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(bit)
    }

    /// Reads `n` bits (`0..=32`) in MSB-first order.
    pub fn read_bits(&mut self, n: u8) -> Result<u32, i32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 || self.bits_remaining() < usize::from(n) {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut acc = 0u32;
        let mut rem = n;
        while rem > 0 {
            let avail = 8 - self.bit_pos;
            let take = rem.min(avail);
            let byte = self.data[self.byte_pos];
            let shift = avail - take;
            let mask = ((1u16 << take) - 1) as u8;
            let chunk = u32::from((byte >> shift) & mask);
            acc = (acc << take) | chunk;
            self.bit_pos += take;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
            rem -= take;
        }
        Ok(acc)
    }

    /// Skips `n` bits cleanly without overflow.
    pub fn skip_bits(&mut self, n: usize) -> Result<(), i32> {
        if self.bits_remaining() < n {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let total = usize::from(self.bit_pos).saturating_add(n);
        self.byte_pos += total / 8;
        self.bit_pos = (total % 8) as u8;
        Ok(())
    }

    /// Advances to the next byte boundary if not already byte-aligned.
    pub fn byte_align(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos = (self.byte_pos + 1).min(self.data.len());
        }
    }
}

// ---- AudioSpecificConfig & HEAACWAVEINFO / ESDS Parsers ----

/// Parsed ISO/IEC 14496-3 `AudioSpecificConfig` for AAC-LC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioSpecificConfig {
    pub audio_object_type: u8,
    pub sampling_frequency_index: u8,
    pub sample_rate: u32,
    pub channel_configuration: u8,
    pub channels: u16,
    pub frame_length: usize,
    pub depends_on_core_coder: bool,
    pub core_coder_delay: u16,
    pub extension_flag: bool,
    pub raw_asc: Vec<u8>,
}

impl AudioSpecificConfig {
    /// Parses a raw `AudioSpecificConfig` payload (`esds` DecoderSpecificInfo).
    pub fn parse(bytes: &[u8]) -> Result<Self, i32> {
        if bytes.len() < 2 || bytes.len() > 1024 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut br = AacBitReader::new(bytes);
        let aot_raw = br.read_bits(5)? as u8;
        let audio_object_type = if aot_raw == 31 {
            let ext = br.read_bits(6)? as u8;
            32u8.saturating_add(ext)
        } else {
            aot_raw
        };
        if audio_object_type != 2 {
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        }

        let sampling_frequency_index = br.read_bits(4)? as u8;
        let sample_rate = if sampling_frequency_index == 0x0F {
            let explicit = br.read_bits(24)?;
            if explicit == 0 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            explicit
        } else if let Some(&rate) = AAC_SAMPLE_RATES.get(usize::from(sampling_frequency_index)) {
            rate
        } else {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        };

        let channel_configuration = br.read_bits(4)? as u8;
        if !(1..=6).contains(&channel_configuration) {
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        }

        // GASpecificConfig (ISO/IEC 14496-3 Table 4.1)
        let frame_length_flag = br.read_bit()? != 0;
        if frame_length_flag {
            // 960-sample transform is not supported by standard 1024-sample AAC-LC path.
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        }
        let depends_on_core_coder = br.read_bit()? != 0;
        let core_coder_delay = if depends_on_core_coder {
            br.read_bits(14)? as u16
        } else {
            0
        };
        let extension_flag = br.read_bit()? != 0;

        Ok(Self {
            audio_object_type,
            sampling_frequency_index,
            sample_rate,
            channel_configuration,
            channels: u16::from(channel_configuration),
            frame_length: 1024,
            depends_on_core_coder,
            core_coder_delay,
            extension_flag,
            raw_asc: bytes.to_vec(),
        })
    }

    /// Synthesizes a 2-byte AAC-LC `AudioSpecificConfig` from `(sample_rate, channels)`.
    pub fn from_params(sample_rate: u32, channels: u16) -> Result<Self, i32> {
        if !(1..=MAX_AAC_CHANNELS).contains(&channels)
            || sample_rate == 0
            || sample_rate > 0x00FF_FFFF
        {
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        }
        let sr_idx = AAC_SAMPLE_RATES
            .iter()
            .position(|&r| r == sample_rate)
            .map_or(0x0F, |i| i as u8);
        let ch_cfg = channels as u8;
        let raw_asc = if sr_idx == 0x0F {
            // 5 bits AOT(2) + 4 bits 0xF + 24 bits rate + 4 bits ch + 3 bits GA(0) = 40 bits (5 bytes)
            let bits: u64 = (2u64 << 35)
                | (0x0Fu64 << 31)
                | (u64::from(sample_rate & 0x00FF_FFFF) << 7)
                | (u64::from(ch_cfg) << 3);
            bits.to_be_bytes()[3..8].to_vec()
        } else {
            let b0 = (2u8 << 3) | (sr_idx >> 1);
            let b1 = ((sr_idx & 1) << 7) | (ch_cfg << 3);
            vec![b0, b1]
        };
        Self::parse(&raw_asc)
    }

    /// Returns the scale-factor band table index (`0..=11`) per ISO/IEC 14496-3 Table 4.111.
    #[must_use]
    pub fn sfb_rate_index(&self) -> usize {
        if self.sampling_frequency_index <= 12 {
            usize::from(self.sampling_frequency_index)
        } else {
            sfb_index_for_sample_rate(self.sample_rate)
        }
    }
}

/// Maps any explicit sample rate to its ISO/IEC 14496-3 Table 4.111 SFB index (`0..=12`).
#[must_use]
pub const fn sfb_index_for_sample_rate(sample_rate: u32) -> usize {
    if sample_rate >= 92_017 {
        0 // 96000
    } else if sample_rate >= 75_132 {
        1 // 88200
    } else if sample_rate >= 55_426 {
        2 // 64000
    } else if sample_rate >= 46_009 {
        3 // 48000
    } else if sample_rate >= 37_566 {
        4 // 44100
    } else if sample_rate >= 27_713 {
        5 // 32000
    } else if sample_rate >= 23_004 {
        6 // 24000
    } else if sample_rate >= 18_783 {
        7 // 22050
    } else if sample_rate >= 13_856 {
        8 // 16000
    } else if sample_rate >= 11_502 {
        9 // 12000
    } else if sample_rate >= 9_391 {
        10 // 11025
    } else {
        11 // 8000 / 7350
    }
}

/// Parses `MF_MT_USER_DATA` for `MFAudioFormat_AAC` / `MEDIASUBTYPE_RAW_AAC1`.
///
/// Accepts both the 12-byte Windows `HEAACWAVEINFO` prefix (`wPayloadType`,
/// `wAudioProfileLevelIndication`, `wStructType`, `wReserved1`, `dwReserved2`) +
/// `AudioSpecificConfig` and a raw `AudioSpecificConfig`.
/// Returns `(payload_type, AudioSpecificConfig)`.
pub fn parse_aac_user_data(blob: &[u8]) -> Result<(u16, AudioSpecificConfig), i32> {
    if blob.len() >= 14 {
        let payload_type = u16::from_le_bytes([blob[0], blob[1]]);
        let struct_type = u16::from_le_bytes([blob[4], blob[5]]);
        let reserved1 = u16::from_le_bytes([blob[6], blob[7]]);
        let reserved2 = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]);
        if payload_type <= 3 && struct_type == 0 && reserved1 == 0 && reserved2 == 0 {
            let asc = AudioSpecificConfig::parse(&blob[12..])?;
            return Ok((payload_type, asc));
        }
    }
    let asc = AudioSpecificConfig::parse(blob)?;
    Ok((0, asc))
}

/// Parses MP4/ISO BMFF `moov` -> `trak` -> `stsd` -> `mp4a` -> `esds` to extract raw
/// `AudioSpecificConfig` bytes for each track in a `ParsedMp4` stream list.
#[must_use]
pub fn extract_mp4_aac_configs(mp4_bytes: &[u8]) -> Vec<Option<Vec<u8>>> {
    fn read_u32_be(s: &[u8], off: usize) -> Option<u32> {
        let end = off.checked_add(4)?;
        let b = s.get(off..end)?;
        Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn iter_boxes(data: &[u8]) -> Vec<([u8; 4], &[u8])> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos.saturating_add(8) <= data.len() {
            let sz32 = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
            let tag = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
            let (hdr, total) = if sz32 == 1 {
                if pos.saturating_add(16) > data.len() {
                    break;
                }
                let sz64 = u64::from_be_bytes(data[pos + 8..pos + 16].try_into().unwrap_or([0; 8]));
                let Ok(sz) = usize::try_from(sz64) else {
                    break;
                };
                (16usize, sz)
            } else if sz32 == 0 {
                (8usize, data.len() - pos)
            } else {
                (8usize, sz32 as usize)
            };
            let Some(end) = pos.checked_add(total) else {
                break;
            };
            if total < hdr || end > data.len() {
                break;
            }
            out.push((tag, &data[pos + hdr..end]));
            pos = end;
        }
        out
    }
    fn read_descr_len(s: &[u8], pos: &mut usize) -> Option<usize> {
        let mut val = 0usize;
        for _ in 0..4 {
            let b = *s.get(*pos)?;
            *pos += 1;
            val = (val << 7) | usize::from(b & 0x7F);
            if (b & 0x80) == 0 {
                return Some(val);
            }
        }
        Some(val)
    }
    fn parse_esds_payload(payload: &[u8]) -> Option<Vec<u8>> {
        // FullBox: 4 bytes version+flags
        let mut pos = 4usize;
        let tag = *payload.get(pos)?;
        pos += 1;
        if tag != 0x03 {
            return None;
        }
        let es_len = read_descr_len(payload, &mut pos)?;
        let es_end = pos.checked_add(es_len)?.min(payload.len());
        let es_slice = payload.get(..es_end)?;
        // ES_ID (2 bytes) + flags (1 byte)
        let flags = *es_slice.get(pos.checked_add(2)?)?;
        pos = pos.checked_add(3)?;
        if (flags & 0x80) != 0 {
            pos = pos.checked_add(2)?;
        }
        if (flags & 0x40) != 0 {
            let url_len = usize::from(*es_slice.get(pos)?);
            pos = pos.checked_add(1)?.checked_add(url_len)?;
        }
        if (flags & 0x20) != 0 {
            pos = pos.checked_add(2)?;
        }
        while pos < es_end {
            let sub_tag = *es_slice.get(pos)?;
            pos += 1;
            let sub_len = read_descr_len(es_slice, &mut pos)?;
            let sub_end = pos.checked_add(sub_len)?.min(es_end);
            let sub_slice = es_slice.get(..sub_end)?;
            if sub_tag == 0x04 {
                // DecoderConfigDescriptor: 13 bytes fixed header, then DecoderSpecificInfo (tag 0x05)
                let mut dpos = pos.checked_add(13)?;
                while dpos < sub_end {
                    let dtag = *sub_slice.get(dpos)?;
                    dpos += 1;
                    let dlen = read_descr_len(sub_slice, &mut dpos)?;
                    let dend = dpos.checked_add(dlen)?;
                    if dend > sub_end {
                        return None;
                    }
                    if dtag == 0x05 {
                        return sub_slice.get(dpos..dend).map(<[u8]>::to_vec);
                    }
                    dpos = dend;
                }
            }
            pos = sub_end;
        }
        None
    }

    let top = iter_boxes(mp4_bytes);
    let Some((_, moov)) = top.into_iter().find(|(t, _)| t == b"moov") else {
        return Vec::new();
    };
    let mut result = Vec::new();
    for (tag, trak) in iter_boxes(moov) {
        if &tag != b"trak" {
            continue;
        }
        let trak_boxes = iter_boxes(trak);
        let Some((_, mdia)) = trak_boxes.iter().find(|(t, _)| t == b"mdia") else {
            continue;
        };
        let mdia_boxes = iter_boxes(mdia);
        let Some((_, hdlr)) = mdia_boxes.iter().find(|(t, _)| t == b"hdlr") else {
            continue;
        };
        let Some(handler) = hdlr.get(8..12) else {
            continue;
        };
        if handler != b"vide" && handler != b"soun" {
            continue;
        }
        let mut asc = None;
        if handler == b"soun" {
            if let Some((_, minf)) = mdia_boxes.iter().find(|(t, _)| t == b"minf") {
                if let Some((_, stbl)) = iter_boxes(minf).into_iter().find(|(t, _)| t == b"stbl") {
                    if let Some((_, stsd)) =
                        iter_boxes(stbl).into_iter().find(|(t, _)| t == b"stsd")
                    {
                        if stsd.len() >= 16 && read_u32_be(stsd, 4).unwrap_or(0) >= 1 {
                            for (etag, entry) in iter_boxes(&stsd[8..]) {
                                if &etag == b"mp4a" && entry.len() > 28 {
                                    // AudioSampleEntry v0 has 28 bytes before child boxes; v1 adds 16 bytes.
                                    let ver = u16::from_be_bytes([entry[8], entry[9]]);
                                    let child_off = match ver {
                                        0 => 28,
                                        1 => 44,
                                        2 => 64,
                                        _ => 28,
                                    };
                                    if child_off < entry.len() {
                                        for (ctag, cpayload) in iter_boxes(&entry[child_off..]) {
                                            if &ctag == b"esds" {
                                                asc = parse_esds_payload(cpayload);
                                                if asc.is_some() {
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        result.push(asc);
    }
    result
}

// ---- ADTS Frame Header & Raw `.aac` Stream Probing ----

/// Parsed 7-byte or 9-byte ADTS frame header (ISO/IEC 14496-3 Section 1.A.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdtsFrameHeader {
    pub mpeg_id: u8,
    pub protection_absent: bool,
    pub profile: u8,
    pub audio_object_type: u8,
    pub sampling_frequency_index: u8,
    pub sample_rate: u32,
    pub channel_configuration: u8,
    pub frame_length: usize,
    pub header_bytes: usize,
    pub buffer_fullness: u16,
    pub num_raw_data_blocks: u8,
}

impl AdtsFrameHeader {
    /// Parses an ADTS header from the start of `bytes` (7 bytes without CRC, 9 with CRC).
    pub fn parse(bytes: &[u8]) -> Result<Self, i32> {
        if bytes.len() < 7 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if bytes[0] != 0xFF || (bytes[1] & 0xF0) != 0xF0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let layer = (bytes[1] >> 1) & 0x03;
        if layer != 0 {
            // Layer != 0 means MPEG Audio (MP1/MP2/MP3), not ADTS AAC.
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mpeg_id = (bytes[1] >> 3) & 0x01;
        let protection_absent = (bytes[1] & 0x01) != 0;
        let profile = (bytes[2] >> 6) & 0x03;
        let audio_object_type = profile + 1;
        if audio_object_type != 2 {
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        }
        let sampling_frequency_index = (bytes[2] >> 2) & 0x0F;
        let Some(&sample_rate) = AAC_SAMPLE_RATES.get(usize::from(sampling_frequency_index)) else {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        };
        let channel_configuration = ((bytes[2] & 0x01) << 2) | ((bytes[3] >> 6) & 0x03);
        if !(1..=6).contains(&channel_configuration) {
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        }
        let frame_length = ((usize::from(bytes[3] & 0x03)) << 11)
            | (usize::from(bytes[4]) << 3)
            | (usize::from(bytes[5] >> 5) & 0x07);
        let buffer_fullness = (u16::from(bytes[5] & 0x1F) << 6) | u16::from((bytes[6] >> 2) & 0x3F);
        let num_raw_data_blocks = bytes[6] & 0x03;
        let header_bytes = if protection_absent { 7 } else { 9 };
        if frame_length < header_bytes || frame_length > MAX_AAC_FRAME_BYTES {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if bytes.len() < header_bytes {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        Ok(Self {
            mpeg_id,
            protection_absent,
            profile,
            audio_object_type,
            sampling_frequency_index,
            sample_rate,
            channel_configuration,
            frame_length,
            header_bytes,
            buffer_fullness,
            num_raw_data_blocks,
        })
    }

    /// Converts this ADTS header into an equivalent `AudioSpecificConfig`.
    pub fn to_audio_specific_config(&self) -> Result<AudioSpecificConfig, i32> {
        AudioSpecificConfig::from_params(self.sample_rate, u16::from(self.channel_configuration))
    }
}

fn skip_id3v2_prefix(bytes: &[u8]) -> usize {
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
        let Some(next) = pos
            .checked_add(10)
            .and_then(|v| v.checked_add(tag_size))
            .and_then(|v| v.checked_add(footer))
        else {
            break;
        };
        if next > bytes.len() {
            break;
        }
        pos = next;
    }
    pos
}

/// Returns `true` when `bytes` begins with one or more complete ADTS AAC frames.
#[must_use]
pub fn is_adts_aac_bytes(bytes: &[u8]) -> bool {
    let start = skip_id3v2_prefix(bytes);
    let mut end = bytes.len();
    if end >= start + 128 && &bytes[end - 128..end - 125] == b"TAG" {
        end -= 128;
    }
    let scan_limit = end.min(start.saturating_add(4096));
    let mut pos = start;
    while pos + 7 <= scan_limit {
        if bytes[pos] == 0xFF && (bytes[pos + 1] & 0xF6) == 0xF0 {
            if let Ok(hdr) = AdtsFrameHeader::parse(&bytes[pos..end]) {
                let next_pos = pos.saturating_add(hdr.frame_length);
                if next_pos <= end {
                    if next_pos == end || next_pos + 7 > end {
                        return true;
                    }
                    if AdtsFrameHeader::parse(&bytes[next_pos..end]).is_ok() {
                        return true;
                    }
                }
            }
        }
        pos += 1;
    }
    false
}

/// Indexed ADTS AAC frame inside a [`ParsedAdtsAac`] stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdtsFrameIndex {
    pub offset: usize,
    pub size: usize,
    pub raw_offset: usize,
    pub raw_size: usize,
    pub timestamp_100ns: i64,
    pub duration_100ns: i64,
}

/// Probed raw `.aac` (ADTS) stream with per-frame byte ranges and timestamps.
#[derive(Debug, Clone)]
pub struct ParsedAdtsAac {
    pub data: Arc<Vec<u8>>,
    pub config: AudioSpecificConfig,
    pub frames: Vec<AdtsFrameIndex>,
    pub duration_100ns: u64,
}

impl ParsedAdtsAac {
    /// Populates an `IMFAttributes` / `IMFMediaType` store for this ADTS stream.
    pub fn populate_media_type(&self, store: &MfAttributesStore, out_fmt: AacOutputFormat) -> i32 {
        populate_aac_output_media_type(
            store,
            self.config.channels,
            self.config.sample_rate,
            out_fmt,
            Some(&self.config.raw_asc),
        )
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

/// Probes and indexes an ADTS `.aac` byte stream.
pub fn parse_adts_aac(bytes: &[u8]) -> Result<ParsedAdtsAac, i32> {
    if bytes.len() > MF_MAX_BUFFER_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    let start = skip_id3v2_prefix(bytes);
    let mut end = bytes.len();
    if end >= start + 128 && &bytes[end - 128..end - 125] == b"TAG" {
        end -= 128;
    }
    if start >= end {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut pos = start;
    let mut first_cfg: Option<AudioSpecificConfig> = None;
    let mut frames = Vec::new();
    let mut cum_samples = 0u64;

    while pos + 7 <= end {
        if frames.len() >= MAX_ADTS_FRAMES {
            break;
        }
        if bytes[pos] == 0xFF && (bytes[pos + 1] & 0xF6) == 0xF0 {
            match AdtsFrameHeader::parse(&bytes[pos..end]) {
                Ok(hdr) => {
                    let frame_end = pos.saturating_add(hdr.frame_length);
                    if frame_end <= end {
                        if first_cfg.is_none() {
                            first_cfg = Some(hdr.to_audio_specific_config()?);
                        }
                        let rate = first_cfg
                            .as_ref()
                            .map_or(hdr.sample_rate, |c| c.sample_rate);
                        let samples_in_frame =
                            1024usize.saturating_mul(usize::from(hdr.num_raw_data_blocks) + 1);
                        let ts = ((u128::from(cum_samples) * 10_000_000u128) / u128::from(rate))
                            .min(i64::MAX as u128) as i64;
                        let dur = ((samples_in_frame as u128 * 10_000_000u128) / u128::from(rate))
                            .min(i64::MAX as u128) as i64;
                        let raw_offset = pos + hdr.header_bytes;
                        let raw_size = frame_end - raw_offset;
                        frames.push(AdtsFrameIndex {
                            offset: pos,
                            size: hdr.frame_length,
                            raw_offset,
                            raw_size,
                            timestamp_100ns: ts,
                            duration_100ns: dur,
                        });
                        cum_samples = cum_samples.saturating_add(samples_in_frame as u64);
                        pos = frame_end;
                        continue;
                    }
                }
                Err(hr) if hr == MF_E_TOPO_CODEC_NOT_FOUND && frames.is_empty() => {
                    return Err(MF_E_TOPO_CODEC_NOT_FOUND);
                }
                Err(_) => {}
            }
        }
        pos += 1;
    }

    let Some(config) = first_cfg else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    };
    if frames.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let duration_100ns =
        ((u128::from(cum_samples) * 10_000_000u128) / u128::from(config.sample_rate)) as u64;

    Ok(ParsedAdtsAac {
        data: Arc::new(bytes.to_vec()),
        config,
        frames,
        duration_100ns,
    })
}

// ---- Scale Factor Band Offset Tables (ISO/IEC 14496-3 Tables 4.112..4.119) ----

const SFB_LONG_96K_88K: [u16; 42] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 108, 120, 132,
    144, 156, 172, 188, 212, 240, 276, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024,
];
const SFB_SHORT_96K_88K_64K: [u16; 13] = [0, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 92, 128];

const SFB_LONG_64K: [u16; 48] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 100, 112, 124, 140,
    156, 172, 192, 216, 240, 268, 304, 344, 384, 424, 464, 504, 544, 584, 624, 664, 704, 744, 784,
    824, 864, 904, 944, 984, 1024,
];

const SFB_LONG_48K_44K: [u16; 50] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160,
    176, 196, 216, 240, 264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704,
    736, 768, 800, 832, 864, 896, 928, 1024,
];
const SFB_SHORT_48K_44K_32K: [u16; 15] =
    [0, 4, 8, 12, 16, 20, 28, 36, 44, 56, 68, 80, 96, 112, 128];

const SFB_LONG_32K: [u16; 52] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 108, 120, 132, 144, 160,
    176, 196, 216, 240, 264, 292, 320, 352, 384, 416, 448, 480, 512, 544, 576, 608, 640, 672, 704,
    736, 768, 800, 832, 864, 896, 928, 960, 992, 1024,
];

const SFB_LONG_24K_22K: [u16; 48] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 52, 60, 68, 76, 84, 92, 100, 108, 116, 124, 136,
    148, 160, 172, 188, 204, 220, 240, 260, 284, 308, 336, 364, 396, 432, 468, 508, 552, 600, 652,
    704, 768, 832, 896, 960, 1024,
];
const SFB_SHORT_24K_22K: [u16; 16] = [
    0, 4, 8, 12, 16, 20, 24, 28, 36, 44, 52, 64, 76, 92, 108, 128,
];

const SFB_LONG_16K_12K_11K: [u16; 44] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 100, 112, 124, 136, 148, 160, 172, 184, 196, 212,
    228, 244, 260, 280, 300, 320, 344, 368, 396, 424, 456, 492, 532, 572, 616, 664, 716, 772, 832,
    896, 960, 1024,
];
const SFB_SHORT_16K_12K_11K: [u16; 16] = [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 60, 72, 88, 108, 128,
];

const SFB_LONG_8K_7K: [u16; 41] = [
    0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132, 144, 156, 172, 188, 204, 220, 236, 252, 268,
    288, 308, 328, 348, 372, 396, 420, 448, 476, 508, 544, 580, 620, 664, 712, 764, 820, 880, 944,
    1024,
];
const SFB_SHORT_8K_7K: [u16; 16] = [
    0, 4, 8, 12, 16, 20, 24, 28, 36, 44, 52, 60, 72, 88, 108, 128,
];

/// Returns `(long_offsets, short_offsets)` for a given `sampling_frequency_index` (`0..=12`).
#[must_use]
pub fn sfb_offsets_for_index(sr_index: usize) -> (&'static [u16], &'static [u16]) {
    match sr_index {
        0 | 1 => (&SFB_LONG_96K_88K, &SFB_SHORT_96K_88K_64K),
        2 => (&SFB_LONG_64K, &SFB_SHORT_96K_88K_64K),
        3 | 4 => (&SFB_LONG_48K_44K, &SFB_SHORT_48K_44K_32K),
        5 => (&SFB_LONG_32K, &SFB_SHORT_48K_44K_32K),
        6 | 7 => (&SFB_LONG_24K_22K, &SFB_SHORT_24K_22K),
        8..=10 => (&SFB_LONG_16K_12K_11K, &SFB_SHORT_16K_12K_11K),
        _ => (&SFB_LONG_8K_7K, &SFB_SHORT_8K_7K),
    }
}

/// Returns `tns_max_bands` (`long`, `short`) for AAC-LC (ISO/IEC 14496-3 Table 4.131).
#[must_use]
pub const fn tns_max_bands(sr_index: usize) -> (usize, usize) {
    match sr_index {
        0 | 1 => (31, 9),
        2 => (34, 10),
        3 | 4 => (40, 14),
        5 => (42, 14),
        6 | 7 => (45, 14),
        8 => (43, 14),
        9 | 10 => (43, 14),
        _ => (40, 14),
    }
}

// ---- Huffman Codebooks (HCB_SF and HCB 1..=11) ----

#[derive(Debug, Clone, Copy)]
struct HuffNode {
    child: [i16; 2], // >= 0: child index, < 0: leaf symbol (-val - 1)
}

#[derive(Debug, Clone)]
struct AacHuffmanTable {
    nodes: Vec<HuffNode>,
    #[cfg_attr(not(test), allow(dead_code))]
    codewords: Vec<(u32, u8)>, // (cw, len) indexed by symbol for test encoding & Kraft checks
    #[cfg_attr(not(test), allow(dead_code))]
    max_len: u8,
}

impl AacHuffmanTable {
    fn from_codewords(entries: &[(u32, u8)]) -> Self {
        let mut nodes = vec![HuffNode { child: [-1, -1] }];
        let mut max_len = 0u8;
        for (sym, &(cw, len)) in entries.iter().enumerate() {
            max_len = max_len.max(len);
            let mut cur = 0usize;
            for bit_idx in (0..len).rev() {
                let b = ((cw >> bit_idx) & 1) as usize;
                if bit_idx == 0 {
                    nodes[cur].child[b] = -(sym as i16) - 1;
                } else {
                    if nodes[cur].child[b] < 0 {
                        let next = nodes.len();
                        nodes.push(HuffNode { child: [-1, -1] });
                        nodes[cur].child[b] = next as i16;
                    }
                    cur = nodes[cur].child[b] as usize;
                }
            }
        }
        Self {
            nodes,
            codewords: entries.to_vec(),
            max_len,
        }
    }

    #[inline]
    fn decode(&self, br: &mut AacBitReader<'_>) -> Result<usize, i32> {
        let mut cur = 0usize;
        loop {
            let bit = br.read_bit()? as usize;
            let node = self
                .nodes
                .get(cur)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let next = node.child[bit];
            if next < 0 {
                return Ok((-next - 1) as usize);
            }
            cur = next as usize;
        }
    }

    #[cfg(test)]
    fn encode_symbol(&self, sym: usize, out_bits: &mut Vec<u8>) {
        let (cw, len) = self.codewords[sym];
        for i in (0..len).rev() {
            out_bits.push(((cw >> i) & 1) as u8);
        }
    }
}

/// ISO/IEC 14496-3 Subpart 4 Annex A, Table A.1 (HCB_SF, 121 entries, max len 19).
const HCB_SF_TABLE: [(u32, u8); 121] = [
    (0x3ffe8, 18),
    (0x3ffe6, 18),
    (0x3ffe7, 18),
    (0x3ffe5, 18),
    (0x7fff5, 19),
    (0x7fff1, 19),
    (0x7ffed, 19),
    (0x7fff6, 19),
    (0x7ffee, 19),
    (0x7ffef, 19),
    (0x7fff0, 19),
    (0x7fffc, 19),
    (0x7fffd, 19),
    (0x7ffff, 19),
    (0x7fffe, 19),
    (0x7fff7, 19),
    (0x7fff8, 19),
    (0x7fffb, 19),
    (0x7fff9, 19),
    (0x3ffe4, 18),
    (0x7fffa, 19),
    (0x3ffe3, 18),
    (0x1ffef, 17),
    (0x1fff0, 17),
    (0xfff5, 16),
    (0x1ffee, 17),
    (0xfff2, 16),
    (0xfff3, 16),
    (0xfff4, 16),
    (0xfff1, 16),
    (0x7ff6, 15),
    (0x7ff7, 15),
    (0x3ff9, 14),
    (0x3ff5, 14),
    (0x3ff7, 14),
    (0x3ff3, 14),
    (0x3ff6, 14),
    (0x3ff2, 14),
    (0x1ff7, 13),
    (0x1ff5, 13),
    (0xff9, 12),
    (0xff7, 12),
    (0xff6, 12),
    (0x7f9, 11),
    (0xff4, 12),
    (0x7f8, 11),
    (0x3f9, 10),
    (0x3f7, 10),
    (0x3f5, 10),
    (0x1f8, 9),
    (0x1f7, 9),
    (0xfa, 8),
    (0xf8, 8),
    (0xf6, 8),
    (0x79, 7),
    (0x3a, 6),
    (0x38, 6),
    (0x1a, 5),
    (0xb, 4),
    (0x4, 3),
    (0x0, 1),
    (0xa, 4),
    (0xc, 4),
    (0x1b, 5),
    (0x39, 6),
    (0x3b, 6),
    (0x78, 7),
    (0x7a, 7),
    (0xf7, 8),
    (0xf9, 8),
    (0x1f6, 9),
    (0x1f9, 9),
    (0x3f4, 10),
    (0x3f6, 10),
    (0x3f8, 10),
    (0x7f5, 11),
    (0x7f4, 11),
    (0x7f6, 11),
    (0x7f7, 11),
    (0xff5, 12),
    (0xff8, 12),
    (0x1ff4, 13),
    (0x1ff6, 13),
    (0x1ff8, 13),
    (0x3ff8, 14),
    (0x3ff4, 14),
    (0xfff0, 16),
    (0x7ff4, 15),
    (0xfff6, 16),
    (0x7ff5, 15),
    (0x3ffe2, 18),
    (0x7ffd9, 19),
    (0x7ffda, 19),
    (0x7ffdb, 19),
    (0x7ffdc, 19),
    (0x7ffdd, 19),
    (0x7ffde, 19),
    (0x7ffd8, 19),
    (0x7ffd2, 19),
    (0x7ffd3, 19),
    (0x7ffd4, 19),
    (0x7ffd5, 19),
    (0x7ffd6, 19),
    (0x7fff2, 19),
    (0x7ffdf, 19),
    (0x7ffe7, 19),
    (0x7ffe8, 19),
    (0x7ffe9, 19),
    (0x7ffea, 19),
    (0x7ffeb, 19),
    (0x7ffe6, 19),
    (0x7ffe0, 19),
    (0x7ffe1, 19),
    (0x7ffe2, 19),
    (0x7ffe3, 19),
    (0x7ffe4, 19),
    (0x7ffe5, 19),
    (0x7ffd7, 19),
    (0x7ffec, 19),
    (0x7fff4, 19),
    (0x7fff3, 19),
];

/// ISO/IEC 14496-3 Subpart 4 Annex A, Table A.2 (HCB 1, 81 entries, 4-tuple signed, LAV=1, max len 11).
const HCB_1_TABLE: [(u32, u8); 81] = [
    (0x7f8, 11),
    (0x1f1, 9),
    (0x7fd, 11),
    (0x3f5, 10),
    (0x68, 7),
    (0x3f0, 10),
    (0x7f7, 11),
    (0x1ec, 9),
    (0x7f5, 11),
    (0x3f1, 10),
    (0x72, 7),
    (0x3f4, 10),
    (0x74, 7),
    (0x11, 5),
    (0x76, 7),
    (0x1eb, 9),
    (0x6c, 7),
    (0x3f6, 10),
    (0x7fc, 11),
    (0x1e1, 9),
    (0x7f1, 11),
    (0x1f0, 9),
    (0x61, 7),
    (0x1f6, 9),
    (0x7f2, 11),
    (0x1ea, 9),
    (0x7fb, 11),
    (0x1f2, 9),
    (0x69, 7),
    (0x1ed, 9),
    (0x77, 7),
    (0x17, 5),
    (0x6f, 7),
    (0x1e6, 9),
    (0x64, 7),
    (0x1e5, 9),
    (0x67, 7),
    (0x15, 5),
    (0x62, 7),
    (0x12, 5),
    (0x0, 1),
    (0x14, 5),
    (0x65, 7),
    (0x16, 5),
    (0x6d, 7),
    (0x1e9, 9),
    (0x63, 7),
    (0x1e4, 9),
    (0x6b, 7),
    (0x13, 5),
    (0x71, 7),
    (0x1e3, 9),
    (0x70, 7),
    (0x1f3, 9),
    (0x7fe, 11),
    (0x1e7, 9),
    (0x7f3, 11),
    (0x1ef, 9),
    (0x60, 7),
    (0x1ee, 9),
    (0x7f0, 11),
    (0x1e2, 9),
    (0x7fa, 11),
    (0x3f3, 10),
    (0x6a, 7),
    (0x1e8, 9),
    (0x75, 7),
    (0x10, 5),
    (0x73, 7),
    (0x1f4, 9),
    (0x6e, 7),
    (0x3f7, 10),
    (0x7f6, 11),
    (0x1e0, 9),
    (0x7f9, 11),
    (0x3f2, 10),
    (0x66, 7),
    (0x1f5, 9),
    (0x7ff, 11),
    (0x1f7, 9),
    (0x7f4, 11),
];

/// ISO/IEC 14496-3 Subpart 4 Annex A, Table A.3 (HCB 2, 81 entries, 4-tuple signed, LAV=1, max len 9).
const HCB_2_TABLE: [(u32, u8); 81] = [
    (0x1f3, 9),
    (0x6f, 7),
    (0x1fd, 9),
    (0xeb, 8),
    (0x23, 6),
    (0xea, 8),
    (0x1f7, 9),
    (0xe8, 8),
    (0x1fa, 9),
    (0xf2, 8),
    (0x2d, 6),
    (0x70, 7),
    (0x20, 6),
    (0x6, 5),
    (0x2b, 6),
    (0x6e, 7),
    (0x28, 6),
    (0xe9, 8),
    (0x1f9, 9),
    (0x66, 7),
    (0xf8, 8),
    (0xe7, 8),
    (0x1b, 6),
    (0xf1, 8),
    (0x1f4, 9),
    (0x6b, 7),
    (0x1f5, 9),
    (0xec, 8),
    (0x2a, 6),
    (0x6c, 7),
    (0x2c, 6),
    (0xa, 5),
    (0x27, 6),
    (0x67, 7),
    (0x1a, 6),
    (0xf5, 8),
    (0x24, 6),
    (0x8, 5),
    (0x1f, 6),
    (0x9, 5),
    (0x0, 3),
    (0x7, 5),
    (0x1d, 6),
    (0xb, 5),
    (0x30, 6),
    (0xef, 8),
    (0x1c, 6),
    (0x64, 7),
    (0x1e, 6),
    (0xc, 5),
    (0x29, 6),
    (0xf3, 8),
    (0x2f, 6),
    (0xf0, 8),
    (0x1fc, 9),
    (0x71, 7),
    (0x1f2, 9),
    (0xf4, 8),
    (0x21, 6),
    (0xe6, 8),
    (0xf7, 8),
    (0x68, 7),
    (0x1f8, 9),
    (0xee, 8),
    (0x22, 6),
    (0x65, 7),
    (0x31, 6),
    (0x2, 4),
    (0x26, 6),
    (0xed, 8),
    (0x25, 6),
    (0x6a, 7),
    (0x1fb, 9),
    (0x72, 7),
    (0x1fe, 9),
    (0x69, 7),
    (0x2e, 6),
    (0xf6, 8),
    (0x1ff, 9),
    (0x6d, 7),
    (0x1f6, 9),
];

/// ISO/IEC 14496-3 Subpart 4 Annex A, Table A.4 (HCB 3, 81 entries, 4-tuple unsigned, LAV=2, max len 16).
const HCB_3_TABLE: [(u32, u8); 81] = [
    (0x0, 1),
    (0x9, 4),
    (0xef, 8),
    (0xb, 4),
    (0x19, 5),
    (0xf0, 8),
    (0x1eb, 9),
    (0x1e6, 9),
    (0x3f2, 10),
    (0xa, 4),
    (0x35, 6),
    (0x1ef, 9),
    (0x34, 6),
    (0x37, 6),
    (0x1e9, 9),
    (0x1ed, 9),
    (0x1e7, 9),
    (0x3f3, 10),
    (0x1ee, 9),
    (0x3ed, 10),
    (0x1ffa, 13),
    (0x1ec, 9),
    (0x1f2, 9),
    (0x7f9, 11),
    (0x7f8, 11),
    (0x3f8, 10),
    (0xff8, 12),
    (0x8, 4),
    (0x38, 6),
    (0x3f6, 10),
    (0x36, 6),
    (0x75, 7),
    (0x3f1, 10),
    (0x3eb, 10),
    (0x3ec, 10),
    (0xff4, 12),
    (0x18, 5),
    (0x76, 7),
    (0x7f4, 11),
    (0x39, 6),
    (0x74, 7),
    (0x3ef, 10),
    (0x1f3, 9),
    (0x1f4, 9),
    (0x7f6, 11),
    (0x1e8, 9),
    (0x3ea, 10),
    (0x1ffc, 13),
    (0xf2, 8),
    (0x1f1, 9),
    (0xffb, 12),
    (0x3f5, 10),
    (0x7f3, 11),
    (0xffc, 12),
    (0xee, 8),
    (0x3f7, 10),
    (0x7ffe, 15),
    (0x1f0, 9),
    (0x7f5, 11),
    (0x7ffd, 15),
    (0x1ffb, 13),
    (0x3ffa, 14),
    (0xffff, 16),
    (0xf1, 8),
    (0x3f0, 10),
    (0x3ffc, 14),
    (0x1ea, 9),
    (0x3ee, 10),
    (0x3ffb, 14),
    (0xff6, 12),
    (0xffa, 12),
    (0x7ffc, 15),
    (0x7f2, 11),
    (0xff5, 12),
    (0xfffe, 16),
    (0x3f4, 10),
    (0x7f7, 11),
    (0x7ffb, 15),
    (0xff7, 12),
    (0xff9, 12),
    (0x7ffa, 15),
];

/// ISO/IEC 14496-3 Subpart 4 Annex A, Table A.5 (HCB 4, 81 entries, 4-tuple unsigned, LAV=2, max len 12).
const HCB_4_TABLE: [(u32, u8); 81] = [
    (0x7, 4),
    (0x16, 5),
    (0xf6, 8),
    (0x18, 5),
    (0x8, 4),
    (0xef, 8),
    (0x1ef, 9),
    (0xf3, 8),
    (0x7f8, 11),
    (0x19, 5),
    (0x17, 5),
    (0xed, 8),
    (0x15, 5),
    (0x1, 4),
    (0xe2, 8),
    (0xf0, 8),
    (0x70, 7),
    (0x3f0, 10),
    (0x1ee, 9),
    (0xf1, 8),
    (0x7fa, 11),
    (0xee, 8),
    (0xe4, 8),
    (0x3f2, 10),
    (0x7f6, 11),
    (0x3ef, 10),
    (0x7fd, 11),
    (0x5, 4),
    (0x14, 5),
    (0xf2, 8),
    (0x9, 4),
    (0x4, 4),
    (0xe5, 8),
    (0xf4, 8),
    (0xe8, 8),
    (0x3f4, 10),
    (0x6, 4),
    (0x2, 4),
    (0xe7, 8),
    (0x3, 4),
    (0x0, 4),
    (0x6b, 7),
    (0xe3, 8),
    (0x69, 7),
    (0x1f3, 9),
    (0xeb, 8),
    (0xe6, 8),
    (0x3f6, 10),
    (0x6e, 7),
    (0x6a, 7),
    (0x1f4, 9),
    (0x3ec, 10),
    (0x1f0, 9),
    (0x3f9, 10),
    (0xf5, 8),
    (0xec, 8),
    (0x7fb, 11),
    (0xea, 8),
    (0x6f, 7),
    (0x3f7, 10),
    (0x7f9, 11),
    (0x3f3, 10),
    (0xfff, 12),
    (0xe9, 8),
    (0x6d, 7),
    (0x3f8, 10),
    (0x6c, 7),
    (0x68, 7),
    (0x1f5, 9),
    (0x3ee, 10),
    (0x1f2, 9),
    (0x7f4, 11),
    (0x7f7, 11),
    (0x3f1, 10),
    (0xffe, 12),
    (0x3ed, 10),
    (0x1f1, 9),
    (0x7f5, 11),
    (0x7fe, 11),
    (0x3f5, 10),
    (0x7fc, 11),
];

/// ISO/IEC 14496-3 Subpart 4 Annex A, Table A.6 (HCB 5, 81 entries, 2-tuple signed, LAV=4, max len 13).
const HCB_5_TABLE: [(u32, u8); 81] = [
    (0x1fff, 13),
    (0xff7, 12),
    (0x7f4, 11),
    (0x7e8, 11),
    (0x3f1, 10),
    (0x7ee, 11),
    (0x7f9, 11),
    (0xff8, 12),
    (0x1ffd, 13),
    (0xffd, 12),
    (0x7f1, 11),
    (0x3e8, 10),
    (0x1e8, 9),
    (0xf0, 8),
    (0x1ec, 9),
    (0x3ee, 10),
    (0x7f2, 11),
    (0xffa, 12),
    (0xff4, 12),
    (0x3ef, 10),
    (0x1f2, 9),
    (0xe8, 8),
    (0x70, 7),
    (0xec, 8),
    (0x1f0, 9),
    (0x3ea, 10),
    (0x7f3, 11),
    (0x7eb, 11),
    (0x1eb, 9),
    (0xea, 8),
    (0x1a, 5),
    (0x8, 4),
    (0x19, 5),
    (0xee, 8),
    (0x1ef, 9),
    (0x7ed, 11),
    (0x3f0, 10),
    (0xf2, 8),
    (0x73, 7),
    (0xb, 4),
    (0x0, 1),
    (0xa, 4),
    (0x71, 7),
    (0xf3, 8),
    (0x7e9, 11),
    (0x7ef, 11),
    (0x1ee, 9),
    (0xef, 8),
    (0x18, 5),
    (0x9, 4),
    (0x1b, 5),
    (0xeb, 8),
    (0x1e9, 9),
    (0x7ec, 11),
    (0x7f6, 11),
    (0x3eb, 10),
    (0x1f3, 9),
    (0xed, 8),
    (0x72, 7),
    (0xe9, 8),
    (0x1f1, 9),
    (0x3ed, 10),
    (0x7f7, 11),
    (0xff6, 12),
    (0x7f0, 11),
    (0x3e9, 10),
    (0x1ed, 9),
    (0xf1, 8),
    (0x1ea, 9),
    (0x3ec, 10),
    (0x7f8, 11),
    (0xff9, 12),
    (0x1ffc, 13),
    (0xffc, 12),
    (0xff5, 12),
    (0x7ea, 11),
    (0x3f3, 10),
    (0x3f2, 10),
    (0x7f5, 11),
    (0xffb, 12),
    (0x1ffe, 13),
];

/// ISO/IEC 14496-3 Subpart 4 Annex A, Table A.7 (HCB 6, 81 entries, 2-tuple signed, LAV=4, max len 11).
const HCB_6_TABLE: [(u32, u8); 81] = [
    (0x7fe, 11),
    (0x3fd, 10),
    (0x1f1, 9),
    (0x1eb, 9),
    (0x1f4, 9),
    (0x1ea, 9),
    (0x1f0, 9),
    (0x3fc, 10),
    (0x7fd, 11),
    (0x3f6, 10),
    (0x1e5, 9),
    (0xea, 8),
    (0x6c, 7),
    (0x71, 7),
    (0x68, 7),
    (0xf0, 8),
    (0x1e6, 9),
    (0x3f7, 10),
    (0x1f3, 9),
    (0xef, 8),
    (0x32, 6),
    (0x27, 6),
    (0x28, 6),
    (0x26, 6),
    (0x31, 6),
    (0xeb, 8),
    (0x1f7, 9),
    (0x1e8, 9),
    (0x6f, 7),
    (0x2e, 6),
    (0x8, 4),
    (0x4, 4),
    (0x6, 4),
    (0x29, 6),
    (0x6b, 7),
    (0x1ee, 9),
    (0x1ef, 9),
    (0x72, 7),
    (0x2d, 6),
    (0x2, 4),
    (0x0, 4),
    (0x3, 4),
    (0x2f, 6),
    (0x73, 7),
    (0x1fa, 9),
    (0x1e7, 9),
    (0x6e, 7),
    (0x2b, 6),
    (0x7, 4),
    (0x1, 4),
    (0x5, 4),
    (0x2c, 6),
    (0x6d, 7),
    (0x1ec, 9),
    (0x1f9, 9),
    (0xee, 8),
    (0x30, 6),
    (0x24, 6),
    (0x2a, 6),
    (0x25, 6),
    (0x33, 6),
    (0xec, 8),
    (0x1f2, 9),
    (0x3f8, 10),
    (0x1e4, 9),
    (0xed, 8),
    (0x6a, 7),
    (0x70, 7),
    (0x69, 7),
    (0x74, 7),
    (0xf1, 8),
    (0x3fa, 10),
    (0x7ff, 11),
    (0x3f9, 10),
    (0x1f6, 9),
    (0x1ed, 9),
    (0x1f8, 9),
    (0x1e9, 9),
    (0x1f5, 9),
    (0x3fb, 10),
    (0x7fc, 11),
];

/// ISO/IEC 14496-3 Subpart 4 Annex A, Table A.8 (HCB 7, 64 entries, 2-tuple unsigned, LAV=7, max len 12).
const HCB_7_TABLE: [(u32, u8); 64] = [
    (0x0, 1),
    (0x5, 3),
    (0x37, 6),
    (0x74, 7),
    (0xf2, 8),
    (0x1eb, 9),
    (0x3ed, 10),
    (0x7f7, 11),
    (0x4, 3),
    (0xc, 4),
    (0x35, 6),
    (0x71, 7),
    (0xec, 8),
    (0xee, 8),
    (0x1ee, 9),
    (0x1f5, 9),
    (0x36, 6),
    (0x34, 6),
    (0x72, 7),
    (0xea, 8),
    (0xf1, 8),
    (0x1e9, 9),
    (0x1f3, 9),
    (0x3f5, 10),
    (0x73, 7),
    (0x70, 7),
    (0xeb, 8),
    (0xf0, 8),
    (0x1f1, 9),
    (0x1f0, 9),
    (0x3ec, 10),
    (0x3fa, 10),
    (0xf3, 8),
    (0xed, 8),
    (0x1e8, 9),
    (0x1ef, 9),
    (0x3ef, 10),
    (0x3f1, 10),
    (0x3f9, 10),
    (0x7fb, 11),
    (0x1ed, 9),
    (0xef, 8),
    (0x1ea, 9),
    (0x1f2, 9),
    (0x3f3, 10),
    (0x3f8, 10),
    (0x7f9, 11),
    (0x7fc, 11),
    (0x3ee, 10),
    (0x1ec, 9),
    (0x1f4, 9),
    (0x3f4, 10),
    (0x3f7, 10),
    (0x7f8, 11),
    (0xffd, 12),
    (0xffe, 12),
    (0x7f6, 11),
    (0x3f0, 10),
    (0x3f2, 10),
    (0x3f6, 10),
    (0x7fa, 11),
    (0x7fd, 11),
    (0xffc, 12),
    (0xfff, 12),
];

/// ISO/IEC 14496-3 Subpart 4 Annex A, Table A.9 (HCB 8, 64 entries, 2-tuple unsigned, LAV=7, max len 10).
const HCB_8_TABLE: [(u32, u8); 64] = [
    (0xe, 5),
    (0x5, 4),
    (0x10, 5),
    (0x30, 6),
    (0x6f, 7),
    (0xf1, 8),
    (0x1fa, 9),
    (0x3fe, 10),
    (0x3, 4),
    (0x0, 3),
    (0x4, 4),
    (0x12, 5),
    (0x2c, 6),
    (0x6a, 7),
    (0x75, 7),
    (0xf8, 8),
    (0xf, 5),
    (0x2, 4),
    (0x6, 4),
    (0x14, 5),
    (0x2e, 6),
    (0x69, 7),
    (0x72, 7),
    (0xf5, 8),
    (0x2f, 6),
    (0x11, 5),
    (0x13, 5),
    (0x2a, 6),
    (0x32, 6),
    (0x6c, 7),
    (0xec, 8),
    (0xfa, 8),
    (0x71, 7),
    (0x2b, 6),
    (0x2d, 6),
    (0x31, 6),
    (0x6d, 7),
    (0x70, 7),
    (0xf2, 8),
    (0x1f9, 9),
    (0xef, 8),
    (0x68, 7),
    (0x33, 6),
    (0x6b, 7),
    (0x6e, 7),
    (0xee, 8),
    (0xf9, 8),
    (0x3fc, 10),
    (0x1f8, 9),
    (0x74, 7),
    (0x73, 7),
    (0xed, 8),
    (0xf0, 8),
    (0xf6, 8),
    (0x1f6, 9),
    (0x1fd, 9),
    (0x3fd, 10),
    (0xf3, 8),
    (0xf4, 8),
    (0xf7, 8),
    (0x1f7, 9),
    (0x1fb, 9),
    (0x1fc, 9),
    (0x3ff, 10),
];

/// ISO/IEC 14496-3 Subpart 4 Annex A, Table A.10 (HCB 9, 169 entries, 2-tuple unsigned, LAV=12, max len 15).
const HCB_9_TABLE: [(u32, u8); 169] = [
    (0x0, 1),
    (0x5, 3),
    (0x37, 6),
    (0xe7, 8),
    (0x1de, 9),
    (0x3ce, 10),
    (0x3d9, 10),
    (0x7c8, 11),
    (0x7cd, 11),
    (0xfc8, 12),
    (0xfdd, 12),
    (0x1fe4, 13),
    (0x1fec, 13),
    (0x4, 3),
    (0xc, 4),
    (0x35, 6),
    (0x72, 7),
    (0xea, 8),
    (0xed, 8),
    (0x1e2, 9),
    (0x3d1, 10),
    (0x3d3, 10),
    (0x3e0, 10),
    (0x7d8, 11),
    (0xfcf, 12),
    (0xfd5, 12),
    (0x36, 6),
    (0x34, 6),
    (0x71, 7),
    (0xe8, 8),
    (0xec, 8),
    (0x1e1, 9),
    (0x3cf, 10),
    (0x3dd, 10),
    (0x3db, 10),
    (0x7d0, 11),
    (0xfc7, 12),
    (0xfd4, 12),
    (0xfe4, 12),
    (0xe6, 8),
    (0x70, 7),
    (0xe9, 8),
    (0x1dd, 9),
    (0x1e3, 9),
    (0x3d2, 10),
    (0x3dc, 10),
    (0x7cc, 11),
    (0x7ca, 11),
    (0x7de, 11),
    (0xfd8, 12),
    (0xfea, 12),
    (0x1fdb, 13),
    (0x1df, 9),
    (0xeb, 8),
    (0x1dc, 9),
    (0x1e6, 9),
    (0x3d5, 10),
    (0x3de, 10),
    (0x7cb, 11),
    (0x7dd, 11),
    (0x7dc, 11),
    (0xfcd, 12),
    (0xfe2, 12),
    (0xfe7, 12),
    (0x1fe1, 13),
    (0x3d0, 10),
    (0x1e0, 9),
    (0x1e4, 9),
    (0x3d6, 10),
    (0x7c5, 11),
    (0x7d1, 11),
    (0x7db, 11),
    (0xfd2, 12),
    (0x7e0, 11),
    (0xfd9, 12),
    (0xfeb, 12),
    (0x1fe3, 13),
    (0x1fe9, 13),
    (0x7c4, 11),
    (0x1e5, 9),
    (0x3d7, 10),
    (0x7c6, 11),
    (0x7cf, 11),
    (0x7da, 11),
    (0xfcb, 12),
    (0xfda, 12),
    (0xfe3, 12),
    (0xfe9, 12),
    (0x1fe6, 13),
    (0x1ff3, 13),
    (0x1ff7, 13),
    (0x7d3, 11),
    (0x3d8, 10),
    (0x3e1, 10),
    (0x7d4, 11),
    (0x7d9, 11),
    (0xfd3, 12),
    (0xfde, 12),
    (0x1fdd, 13),
    (0x1fd9, 13),
    (0x1fe2, 13),
    (0x1fea, 13),
    (0x1ff1, 13),
    (0x1ff6, 13),
    (0x7d2, 11),
    (0x3d4, 10),
    (0x3da, 10),
    (0x7c7, 11),
    (0x7d7, 11),
    (0x7e2, 11),
    (0xfce, 12),
    (0xfdb, 12),
    (0x1fd8, 13),
    (0x1fee, 13),
    (0x3ff0, 14),
    (0x1ff4, 13),
    (0x3ff2, 14),
    (0x7e1, 11),
    (0x3df, 10),
    (0x7c9, 11),
    (0x7d6, 11),
    (0xfca, 12),
    (0xfd0, 12),
    (0xfe5, 12),
    (0xfe6, 12),
    (0x1feb, 13),
    (0x1fef, 13),
    (0x3ff3, 14),
    (0x3ff4, 14),
    (0x3ff5, 14),
    (0xfe0, 12),
    (0x7ce, 11),
    (0x7d5, 11),
    (0xfc6, 12),
    (0xfd1, 12),
    (0xfe1, 12),
    (0x1fe0, 13),
    (0x1fe8, 13),
    (0x1ff0, 13),
    (0x3ff1, 14),
    (0x3ff8, 14),
    (0x3ff6, 14),
    (0x7ffc, 15),
    (0xfe8, 12),
    (0x7df, 11),
    (0xfc9, 12),
    (0xfd7, 12),
    (0xfdc, 12),
    (0x1fdc, 13),
    (0x1fdf, 13),
    (0x1fed, 13),
    (0x1ff5, 13),
    (0x3ff9, 14),
    (0x3ffb, 14),
    (0x7ffd, 15),
    (0x7ffe, 15),
    (0x1fe7, 13),
    (0xfcc, 12),
    (0xfd6, 12),
    (0xfdf, 12),
    (0x1fde, 13),
    (0x1fda, 13),
    (0x1fe5, 13),
    (0x1ff2, 13),
    (0x3ffa, 14),
    (0x3ff7, 14),
    (0x3ffc, 14),
    (0x3ffd, 14),
    (0x7fff, 15),
];

/// ISO/IEC 14496-3 Subpart 4 Annex A, Table A.11 (HCB 10, 169 entries, 2-tuple unsigned, LAV=12, max len 12).
const HCB_10_TABLE: [(u32, u8); 169] = [
    (0x22, 6),
    (0x8, 5),
    (0x1d, 6),
    (0x26, 6),
    (0x5f, 7),
    (0xd3, 8),
    (0x1cf, 9),
    (0x3d0, 10),
    (0x3d7, 10),
    (0x3ed, 10),
    (0x7f0, 11),
    (0x7f6, 11),
    (0xffd, 12),
    (0x7, 5),
    (0x0, 4),
    (0x1, 4),
    (0x9, 5),
    (0x20, 6),
    (0x54, 7),
    (0x60, 7),
    (0xd5, 8),
    (0xdc, 8),
    (0x1d4, 9),
    (0x3cd, 10),
    (0x3de, 10),
    (0x7e7, 11),
    (0x1c, 6),
    (0x2, 4),
    (0x6, 5),
    (0xc, 5),
    (0x1e, 6),
    (0x28, 6),
    (0x5b, 7),
    (0xcd, 8),
    (0xd9, 8),
    (0x1ce, 9),
    (0x1dc, 9),
    (0x3d9, 10),
    (0x3f1, 10),
    (0x25, 6),
    (0xb, 5),
    (0xa, 5),
    (0xd, 5),
    (0x24, 6),
    (0x57, 7),
    (0x61, 7),
    (0xcc, 8),
    (0xdd, 8),
    (0x1cc, 9),
    (0x1de, 9),
    (0x3d3, 10),
    (0x3e7, 10),
    (0x5d, 7),
    (0x21, 6),
    (0x1f, 6),
    (0x23, 6),
    (0x27, 6),
    (0x59, 7),
    (0x64, 7),
    (0xd8, 8),
    (0xdf, 8),
    (0x1d2, 9),
    (0x1e2, 9),
    (0x3dd, 10),
    (0x3ee, 10),
    (0xd1, 8),
    (0x55, 7),
    (0x29, 6),
    (0x56, 7),
    (0x58, 7),
    (0x62, 7),
    (0xce, 8),
    (0xe0, 8),
    (0xe2, 8),
    (0x1da, 9),
    (0x3d4, 10),
    (0x3e3, 10),
    (0x7eb, 11),
    (0x1c9, 9),
    (0x5e, 7),
    (0x5a, 7),
    (0x5c, 7),
    (0x63, 7),
    (0xca, 8),
    (0xda, 8),
    (0x1c7, 9),
    (0x1ca, 9),
    (0x1e0, 9),
    (0x3db, 10),
    (0x3e8, 10),
    (0x7ec, 11),
    (0x1e3, 9),
    (0xd2, 8),
    (0xcb, 8),
    (0xd0, 8),
    (0xd7, 8),
    (0xdb, 8),
    (0x1c6, 9),
    (0x1d5, 9),
    (0x1d8, 9),
    (0x3ca, 10),
    (0x3da, 10),
    (0x7ea, 11),
    (0x7f1, 11),
    (0x1e1, 9),
    (0xd4, 8),
    (0xcf, 8),
    (0xd6, 8),
    (0xde, 8),
    (0xe1, 8),
    (0x1d0, 9),
    (0x1d6, 9),
    (0x3d1, 10),
    (0x3d5, 10),
    (0x3f2, 10),
    (0x7ee, 11),
    (0x7fb, 11),
    (0x3e9, 10),
    (0x1cd, 9),
    (0x1c8, 9),
    (0x1cb, 9),
    (0x1d1, 9),
    (0x1d7, 9),
    (0x1df, 9),
    (0x3cf, 10),
    (0x3e0, 10),
    (0x3ef, 10),
    (0x7e6, 11),
    (0x7f8, 11),
    (0xffa, 12),
    (0x3eb, 10),
    (0x1dd, 9),
    (0x1d3, 9),
    (0x1d9, 9),
    (0x1db, 9),
    (0x3d2, 10),
    (0x3cc, 10),
    (0x3dc, 10),
    (0x3ea, 10),
    (0x7ed, 11),
    (0x7f3, 11),
    (0x7f9, 11),
    (0xff9, 12),
    (0x7f2, 11),
    (0x3ce, 10),
    (0x1e4, 9),
    (0x3cb, 10),
    (0x3d8, 10),
    (0x3d6, 10),
    (0x3e2, 10),
    (0x3e5, 10),
    (0x7e8, 11),
    (0x7f4, 11),
    (0x7f5, 11),
    (0x7f7, 11),
    (0xffb, 12),
    (0x7fa, 11),
    (0x3ec, 10),
    (0x3df, 10),
    (0x3e1, 10),
    (0x3e4, 10),
    (0x3e6, 10),
    (0x3f0, 10),
    (0x7e9, 11),
    (0x7ef, 11),
    (0xff8, 12),
    (0xffe, 12),
    (0xffc, 12),
    (0xfff, 12),
];

/// ISO/IEC 14496-3 Subpart 4 Annex A, Table A.12 (HCB 11, 289 entries, 2-tuple unsigned, LAV=16 + escape, max len 12).
const HCB_11_TABLE: [(u32, u8); 289] = [
    (0x0, 4),
    (0x6, 5),
    (0x19, 6),
    (0x3d, 7),
    (0x9c, 8),
    (0xc6, 8),
    (0x1a7, 9),
    (0x390, 10),
    (0x3c2, 10),
    (0x3df, 10),
    (0x7e6, 11),
    (0x7f3, 11),
    (0xffb, 12),
    (0x7ec, 11),
    (0xffa, 12),
    (0xffe, 12),
    (0x38e, 10),
    (0x5, 5),
    (0x1, 4),
    (0x8, 5),
    (0x14, 6),
    (0x37, 7),
    (0x42, 7),
    (0x92, 8),
    (0xaf, 8),
    (0x191, 9),
    (0x1a5, 9),
    (0x1b5, 9),
    (0x39e, 10),
    (0x3c0, 10),
    (0x3a2, 10),
    (0x3cd, 10),
    (0x7d6, 11),
    (0xae, 8),
    (0x17, 6),
    (0x7, 5),
    (0x9, 5),
    (0x18, 6),
    (0x39, 7),
    (0x40, 7),
    (0x8e, 8),
    (0xa3, 8),
    (0xb8, 8),
    (0x199, 9),
    (0x1ac, 9),
    (0x1c1, 9),
    (0x3b1, 10),
    (0x396, 10),
    (0x3be, 10),
    (0x3ca, 10),
    (0x9d, 8),
    (0x3c, 7),
    (0x15, 6),
    (0x16, 6),
    (0x1a, 6),
    (0x3b, 7),
    (0x44, 7),
    (0x91, 8),
    (0xa5, 8),
    (0xbe, 8),
    (0x196, 9),
    (0x1ae, 9),
    (0x1b9, 9),
    (0x3a1, 10),
    (0x391, 10),
    (0x3a5, 10),
    (0x3d5, 10),
    (0x94, 8),
    (0x9a, 8),
    (0x36, 7),
    (0x38, 7),
    (0x3a, 7),
    (0x41, 7),
    (0x8c, 8),
    (0x9b, 8),
    (0xb0, 8),
    (0xc3, 8),
    (0x19e, 9),
    (0x1ab, 9),
    (0x1bc, 9),
    (0x39f, 10),
    (0x38f, 10),
    (0x3a9, 10),
    (0x3cf, 10),
    (0x93, 8),
    (0xbf, 8),
    (0x3e, 7),
    (0x3f, 7),
    (0x43, 7),
    (0x45, 7),
    (0x9e, 8),
    (0xa7, 8),
    (0xb9, 8),
    (0x194, 9),
    (0x1a2, 9),
    (0x1ba, 9),
    (0x1c3, 9),
    (0x3a6, 10),
    (0x3a7, 10),
    (0x3bb, 10),
    (0x3d4, 10),
    (0x9f, 8),
    (0x1a0, 9),
    (0x8f, 8),
    (0x8d, 8),
    (0x90, 8),
    (0x98, 8),
    (0xa6, 8),
    (0xb6, 8),
    (0xc4, 8),
    (0x19f, 9),
    (0x1af, 9),
    (0x1bf, 9),
    (0x399, 10),
    (0x3bf, 10),
    (0x3b4, 10),
    (0x3c9, 10),
    (0x3e7, 10),
    (0xa8, 8),
    (0x1b6, 9),
    (0xab, 8),
    (0xa4, 8),
    (0xaa, 8),
    (0xb2, 8),
    (0xc2, 8),
    (0xc5, 8),
    (0x198, 9),
    (0x1a4, 9),
    (0x1b8, 9),
    (0x38c, 10),
    (0x3a4, 10),
    (0x3c4, 10),
    (0x3c6, 10),
    (0x3dd, 10),
    (0x3e8, 10),
    (0xad, 8),
    (0x3af, 10),
    (0x192, 9),
    (0xbd, 8),
    (0xbc, 8),
    (0x18e, 9),
    (0x197, 9),
    (0x19a, 9),
    (0x1a3, 9),
    (0x1b1, 9),
    (0x38d, 10),
    (0x398, 10),
    (0x3b7, 10),
    (0x3d3, 10),
    (0x3d1, 10),
    (0x3db, 10),
    (0x7dd, 11),
    (0xb4, 8),
    (0x3de, 10),
    (0x1a9, 9),
    (0x19b, 9),
    (0x19c, 9),
    (0x1a1, 9),
    (0x1aa, 9),
    (0x1ad, 9),
    (0x1b3, 9),
    (0x38b, 10),
    (0x3b2, 10),
    (0x3b8, 10),
    (0x3ce, 10),
    (0x3e1, 10),
    (0x3e0, 10),
    (0x7d2, 11),
    (0x7e5, 11),
    (0xb7, 8),
    (0x7e3, 11),
    (0x1bb, 9),
    (0x1a8, 9),
    (0x1a6, 9),
    (0x1b0, 9),
    (0x1b2, 9),
    (0x1b7, 9),
    (0x39b, 10),
    (0x39a, 10),
    (0x3ba, 10),
    (0x3b5, 10),
    (0x3d6, 10),
    (0x7d7, 11),
    (0x3e4, 10),
    (0x7d8, 11),
    (0x7ea, 11),
    (0xba, 8),
    (0x7e8, 11),
    (0x3a0, 10),
    (0x1bd, 9),
    (0x1b4, 9),
    (0x38a, 10),
    (0x1c4, 9),
    (0x392, 10),
    (0x3aa, 10),
    (0x3b0, 10),
    (0x3bc, 10),
    (0x3d7, 10),
    (0x7d4, 11),
    (0x7dc, 11),
    (0x7db, 11),
    (0x7d5, 11),
    (0x7f0, 11),
    (0xc1, 8),
    (0x7fb, 11),
    (0x3c8, 10),
    (0x3a3, 10),
    (0x395, 10),
    (0x39d, 10),
    (0x3ac, 10),
    (0x3ae, 10),
    (0x3c5, 10),
    (0x3d8, 10),
    (0x3e2, 10),
    (0x3e6, 10),
    (0x7e4, 11),
    (0x7e7, 11),
    (0x7e0, 11),
    (0x7e9, 11),
    (0x7f7, 11),
    (0x190, 9),
    (0x7f2, 11),
    (0x393, 10),
    (0x1be, 9),
    (0x1c0, 9),
    (0x394, 10),
    (0x397, 10),
    (0x3ad, 10),
    (0x3c3, 10),
    (0x3c1, 10),
    (0x3d2, 10),
    (0x7da, 11),
    (0x7d9, 11),
    (0x7df, 11),
    (0x7eb, 11),
    (0x7f4, 11),
    (0x7fa, 11),
    (0x195, 9),
    (0x7f8, 11),
    (0x3bd, 10),
    (0x39c, 10),
    (0x3ab, 10),
    (0x3a8, 10),
    (0x3b3, 10),
    (0x3b9, 10),
    (0x3d0, 10),
    (0x3e3, 10),
    (0x3e5, 10),
    (0x7e2, 11),
    (0x7de, 11),
    (0x7ed, 11),
    (0x7f1, 11),
    (0x7f9, 11),
    (0x7fc, 11),
    (0x193, 9),
    (0xffd, 12),
    (0x3dc, 10),
    (0x3b6, 10),
    (0x3c7, 10),
    (0x3cc, 10),
    (0x3cb, 10),
    (0x3d9, 10),
    (0x3da, 10),
    (0x7d3, 11),
    (0x7e1, 11),
    (0x7ee, 11),
    (0x7ef, 11),
    (0x7f5, 11),
    (0x7f6, 11),
    (0xffc, 12),
    (0xfff, 12),
    (0x19d, 9),
    (0x1c2, 9),
    (0xb5, 8),
    (0xa1, 8),
    (0x96, 8),
    (0x97, 8),
    (0x95, 8),
    (0x99, 8),
    (0xa0, 8),
    (0xa2, 8),
    (0xac, 8),
    (0xa9, 8),
    (0xb1, 8),
    (0xb3, 8),
    (0xbb, 8),
    (0xc0, 8),
    (0x18f, 9),
    (0x4, 5),
];

#[derive(Debug)]
struct AacCodebooks {
    hcb_sf: AacHuffmanTable,
    hcb: [AacHuffmanTable; 11], // indices 0..10 correspond to HCB 1..=11
}

fn aac_codebooks() -> &'static AacCodebooks {
    static BOOKS: OnceLock<AacCodebooks> = OnceLock::new();
    BOOKS.get_or_init(|| AacCodebooks {
        hcb_sf: AacHuffmanTable::from_codewords(&HCB_SF_TABLE),
        hcb: [
            AacHuffmanTable::from_codewords(&HCB_1_TABLE),
            AacHuffmanTable::from_codewords(&HCB_2_TABLE),
            AacHuffmanTable::from_codewords(&HCB_3_TABLE),
            AacHuffmanTable::from_codewords(&HCB_4_TABLE),
            AacHuffmanTable::from_codewords(&HCB_5_TABLE),
            AacHuffmanTable::from_codewords(&HCB_6_TABLE),
            AacHuffmanTable::from_codewords(&HCB_7_TABLE),
            AacHuffmanTable::from_codewords(&HCB_8_TABLE),
            AacHuffmanTable::from_codewords(&HCB_9_TABLE),
            AacHuffmanTable::from_codewords(&HCB_10_TABLE),
            AacHuffmanTable::from_codewords(&HCB_11_TABLE),
        ],
    })
}

#[inline]
fn decode_escape_val(br: &mut AacBitReader<'_>) -> Result<i32, i32> {
    let mut n = 4u8;
    while br.read_bit()? == 1 {
        n = n.checked_add(1).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if n > 24 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
    }
    let off = br.read_bits(n)? as i32;
    Ok((1i32 << n) + off)
}

fn decode_spectral_tuple(
    cb: u8,
    br: &mut AacBitReader<'_>,
    books: &AacCodebooks,
    out: &mut [i32; 4],
) -> Result<usize, i32> {
    if cb == 0 || cb > 11 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let table = books
        .hcb
        .get(usize::from(cb - 1))
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let idx = table.decode(br)?;
    match cb {
        1 | 2 => {
            // Signed 4-tuple, values in -1..=1
            out[0] = (idx / 27) as i32 - 1;
            out[1] = ((idx / 9) % 3) as i32 - 1;
            out[2] = ((idx / 3) % 3) as i32 - 1;
            out[3] = (idx % 3) as i32 - 1;
            Ok(4)
        }
        3 | 4 => {
            // Unsigned 4-tuple, values in 0..=2 + sign bits
            out[0] = (idx / 27) as i32;
            out[1] = ((idx / 9) % 3) as i32;
            out[2] = ((idx / 3) % 3) as i32;
            out[3] = (idx % 3) as i32;
            for v in out.iter_mut() {
                if *v != 0 && br.read_bit()? != 0 {
                    *v = -*v;
                }
            }
            Ok(4)
        }
        5 | 6 => {
            // Signed 2-tuple, values in -4..=4
            out[0] = (idx / 9) as i32 - 4;
            out[1] = (idx % 9) as i32 - 4;
            Ok(2)
        }
        7 | 8 => {
            // Unsigned 2-tuple, values in 0..=7 + sign bits
            out[0] = (idx / 8) as i32;
            out[1] = (idx % 8) as i32;
            for v in out[..2].iter_mut() {
                if *v != 0 && br.read_bit()? != 0 {
                    *v = -*v;
                }
            }
            Ok(2)
        }
        9 | 10 => {
            // Unsigned 2-tuple, values in 0..=12 + sign bits
            out[0] = (idx / 13) as i32;
            out[1] = (idx % 13) as i32;
            for v in out[..2].iter_mut() {
                if *v != 0 && br.read_bit()? != 0 {
                    *v = -*v;
                }
            }
            Ok(2)
        }
        11 => {
            // Unsigned 2-tuple, values in 0..=16 + sign bits + escapes
            let mut y = (idx / 17) as i32;
            let mut z = (idx % 17) as i32;
            let y_neg = if y != 0 { br.read_bit()? != 0 } else { false };
            let z_neg = if z != 0 { br.read_bit()? != 0 } else { false };
            if y == 16 {
                y = decode_escape_val(br)?;
            }
            if z == 16 {
                z = decode_escape_val(br)?;
            }
            out[0] = if y_neg { -y } else { y };
            out[1] = if z_neg { -z } else { z };
            Ok(2)
        }
        _ => Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
    }
}

// ---- Bitstream Elements: ICS, TNS, Pulse, Stereo, PNS ----

#[derive(Debug, Clone)]
struct IcsInfo {
    window_sequence: u8,
    window_shape: u8,
    max_sfb: usize,
    num_windows: usize,
    num_window_groups: usize,
    window_group_length: [usize; 8],
    swb_offsets: &'static [u16],
}

impl IcsInfo {
    fn parse(br: &mut AacBitReader<'_>, sr_index: usize) -> Result<Self, i32> {
        let _reserved = br.read_bit()?;
        let window_sequence = br.read_bits(2)? as u8;
        let window_shape = br.read_bit()? as u8;
        let (long_offsets, short_offsets) = sfb_offsets_for_index(sr_index);
        if window_sequence == EIGHT_SHORT_SEQUENCE {
            let max_sfb = br.read_bits(4)? as usize;
            let num_swb = short_offsets.len() - 1;
            if max_sfb > num_swb {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let grouping = br.read_bits(7)? as u8;
            let mut window_group_length = [0usize; 8];
            let mut g = 0usize;
            window_group_length[0] = 1;
            for i in 0..7 {
                if (grouping >> (6 - i)) & 1 != 0 {
                    window_group_length[g] += 1;
                } else {
                    g += 1;
                    window_group_length[g] = 1;
                }
            }
            Ok(Self {
                window_sequence,
                window_shape,
                max_sfb,
                num_windows: 8,
                num_window_groups: g + 1,
                window_group_length,
                swb_offsets: short_offsets,
            })
        } else {
            let max_sfb = br.read_bits(6)? as usize;
            let num_swb = long_offsets.len() - 1;
            if max_sfb > num_swb {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let predictor_data_present = br.read_bit()? != 0;
            if predictor_data_present {
                // LTP / Main profile prediction is not valid in AAC-LC.
                return Err(MF_E_TOPO_CODEC_NOT_FOUND);
            }
            let mut window_group_length = [0usize; 8];
            window_group_length[0] = 1;
            Ok(Self {
                window_sequence,
                window_shape,
                max_sfb,
                num_windows: 1,
                num_window_groups: 1,
                window_group_length,
                swb_offsets: long_offsets,
            })
        }
    }
}

#[derive(Debug, Clone)]
struct PulseData {
    number_pulse: usize,
    pulse_start_sfb: usize,
    pulse_offset: [usize; 4],
    pulse_amp: [i32; 4],
}

impl PulseData {
    fn parse(br: &mut AacBitReader<'_>, num_swb_long: usize) -> Result<Self, i32> {
        let number_pulse = br.read_bits(2)? as usize;
        let pulse_start_sfb = br.read_bits(6)? as usize;
        if pulse_start_sfb >= num_swb_long {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut pulse_offset = [0usize; 4];
        let mut pulse_amp = [0i32; 4];
        for i in 0..=number_pulse {
            pulse_offset[i] = br.read_bits(5)? as usize;
            pulse_amp[i] = br.read_bits(4)? as i32;
        }
        Ok(Self {
            number_pulse,
            pulse_start_sfb,
            pulse_offset,
            pulse_amp,
        })
    }
}

#[derive(Debug, Clone, Default)]
struct TnsFilter {
    length: usize,
    order: usize,
    direction: bool,
    lpc: [f64; 13], // a[0..=order], with a[0] = 1.0
}

#[derive(Debug, Clone, Default)]
struct TnsData {
    windows: [Vec<TnsFilter>; 8],
}

impl TnsData {
    fn parse(br: &mut AacBitReader<'_>, ics: &IcsInfo) -> Result<Self, i32> {
        let is_short = ics.window_sequence == EIGHT_SHORT_SEQUENCE;
        let n_filt_bits = if is_short { 1 } else { 2 };
        let length_bits = if is_short { 4 } else { 6 };
        let order_bits = if is_short { 3 } else { 5 };
        let max_order = if is_short { 7 } else { 12 };

        let mut data = Self::default();
        for win_filters in data.windows.iter_mut().take(ics.num_windows) {
            let n_filt = br.read_bits(n_filt_bits)? as usize;
            if n_filt == 0 {
                continue;
            }
            let coef_res = br.read_bit()? as u8;
            let res_bits: u8 = if coef_res == 1 { 4 } else { 3 };
            let iqfac = f64::from((1i32 << (res_bits - 1)) - 1) + 0.5;
            let iqfac_m = f64::from(1i32 << (res_bits - 1)) + 0.5;

            for _ in 0..n_filt {
                let length = br.read_bits(length_bits)? as usize;
                let order = br.read_bits(order_bits)? as usize;
                if order > max_order {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                if order == 0 {
                    win_filters.push(TnsFilter {
                        length,
                        order: 0,
                        direction: false,
                        lpc: [0.0; 13],
                    });
                    continue;
                }
                let direction = br.read_bit()? != 0;
                let coef_compress = br.read_bit()? as u8;
                let coef_bits = res_bits.saturating_sub(coef_compress);
                let sign_bit = 1i32 << (coef_bits.saturating_sub(1));

                let mut refl = [0.0f64; 12];
                for slot in refl.iter_mut().take(order) {
                    let raw = br.read_bits(coef_bits)? as i32;
                    let signed = if (raw & sign_bit) != 0 {
                        raw - (1i32 << coef_bits)
                    } else {
                        raw
                    };
                    let angle = if signed >= 0 {
                        f64::from(signed) * (PI / 2.0) / iqfac
                    } else {
                        f64::from(signed) * (PI / 2.0) / iqfac_m
                    };
                    *slot = angle.sin();
                }

                // Levinson-Durbin step-up from reflection coefficients to AR polynomial a[0..=order].
                let mut lpc = [0.0f64; 13];
                lpc[0] = 1.0;
                for m in 1..=order {
                    let k = refl[m - 1];
                    let mut next = [0.0f64; 13];
                    next[0] = 1.0;
                    for j in 1..m {
                        next[j] = lpc[j] + k * lpc[m - j];
                    }
                    next[m] = k;
                    lpc[..=m].copy_from_slice(&next[..=m]);
                }

                win_filters.push(TnsFilter {
                    length,
                    order,
                    direction,
                    lpc,
                });
            }
        }
        Ok(data)
    }

    fn apply(&self, ics: &IcsInfo, sr_index: usize, spec: &mut [f64; 1024]) {
        let is_short = ics.window_sequence == EIGHT_SHORT_SEQUENCE;
        let (max_long, max_short) = tns_max_bands(sr_index);
        let tns_max = if is_short { max_short } else { max_long };
        let win_stride = if is_short { 128 } else { 1024 };

        for w in 0..ics.num_windows {
            let filters = &self.windows[w];
            if filters.is_empty() {
                continue;
            }
            let mut bottom = ics.max_sfb.min(tns_max);
            let win_slice = &mut spec[w * win_stride..(w + 1) * win_stride];
            for filt in filters {
                let top = bottom;
                bottom = top.saturating_sub(filt.length);
                if filt.order == 0 || top <= bottom {
                    continue;
                }
                let start_bin = usize::from(
                    ics.swb_offsets
                        .get(bottom)
                        .copied()
                        .unwrap_or(win_stride as u16),
                )
                .min(win_stride);
                let end_bin = usize::from(
                    ics.swb_offsets
                        .get(top)
                        .copied()
                        .unwrap_or(win_stride as u16),
                )
                .min(win_stride);
                if end_bin <= start_bin {
                    continue;
                }
                let mut state = [0.0f64; 12];
                let len = end_bin - start_bin;
                for step in 0..len {
                    let idx = if filt.direction {
                        end_bin - 1 - step
                    } else {
                        start_bin + step
                    };
                    let mut y = win_slice[idx];
                    for (j, &s) in state.iter().enumerate().take(filt.order) {
                        y -= filt.lpc[j + 1] * s;
                    }
                    if !y.is_finite() {
                        y = 0.0;
                        state = [0.0; 12];
                    }
                    win_slice[idx] = y;
                    for j in (1..filt.order).rev() {
                        state[j] = state[j - 1];
                    }
                    state[0] = y;
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct ChannelStream {
    ics: IcsInfo,
    sfb_cb: [[u8; 64]; 8],
    scale_factors: [[i32; 64]; 8],
    spec: [f64; 1024],
    tns: Option<TnsData>,
}

impl ChannelStream {
    fn parse(
        br: &mut AacBitReader<'_>,
        sr_index: usize,
        common_ics: Option<&IcsInfo>,
        books: &AacCodebooks,
    ) -> Result<Self, i32> {
        let global_gain = br.read_bits(8)? as i32;
        let ics = match common_ics {
            Some(c) => c.clone(),
            None => IcsInfo::parse(br, sr_index)?,
        };

        // 1. section_data()
        let is_short = ics.window_sequence == EIGHT_SHORT_SEQUENCE;
        let sect_bits = if is_short { 3 } else { 5 };
        let sect_esc_val = (1u32 << sect_bits) - 1;
        let mut sfb_cb = [[0u8; 64]; 8];
        for g_row in sfb_cb.iter_mut().take(ics.num_window_groups) {
            let mut k = 0usize;
            while k < ics.max_sfb {
                let sect_cb = br.read_bits(4)? as u8;
                if sect_cb == 12 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let mut sect_len = 0usize;
                loop {
                    let incr = br.read_bits(sect_bits)?;
                    sect_len = sect_len.saturating_add(incr as usize);
                    if k.saturating_add(sect_len) > ics.max_sfb {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    if incr < sect_esc_val {
                        break;
                    }
                }
                if sect_len == 0
                    || k.checked_add(sect_len)
                        .map_or(true, |end| end > ics.max_sfb)
                {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                for cb_slot in &mut g_row[k..k + sect_len] {
                    *cb_slot = sect_cb;
                }
                k += sect_len;
            }
        }

        // 2. scale_factor_data()
        let mut scale_factors = [[0i32; 64]; 8];
        let mut sf = global_gain;
        let mut noise_energy = global_gain - 90;
        let mut is_pos = 0i32;
        let mut noise_pcm_flag = true;
        for g in 0..ics.num_window_groups {
            for sfb in 0..ics.max_sfb {
                let cb = sfb_cb[g][sfb];
                match cb {
                    ZERO_HCB => {
                        scale_factors[g][sfb] = 0;
                    }
                    INTENSITY_HCB | INTENSITY_HCB2 => {
                        let dpcm = books.hcb_sf.decode(br)? as i32 - 60;
                        is_pos = is_pos.saturating_add(dpcm);
                        scale_factors[g][sfb] = is_pos;
                    }
                    NOISE_HCB => {
                        let dpcm = if noise_pcm_flag {
                            noise_pcm_flag = false;
                            br.read_bits(9)? as i32 - 256
                        } else {
                            books.hcb_sf.decode(br)? as i32 - 60
                        };
                        noise_energy = noise_energy.saturating_add(dpcm);
                        scale_factors[g][sfb] = noise_energy;
                    }
                    _ => {
                        let dpcm = books.hcb_sf.decode(br)? as i32 - 60;
                        sf += dpcm;
                        if !(0..=255).contains(&sf) {
                            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                        }
                        scale_factors[g][sfb] = sf;
                    }
                }
            }
        }

        // 3. pulse_data()
        let pulse_present = br.read_bit()? != 0;
        let pulse_data = if pulse_present {
            if is_short {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            Some(PulseData::parse(br, ics.swb_offsets.len() - 1)?)
        } else {
            None
        };

        // 4. tns_data()
        let tns_present = br.read_bit()? != 0;
        let tns = if tns_present {
            Some(TnsData::parse(br, &ics)?)
        } else {
            None
        };

        // 5. gain_control_data() (forbidden in AAC-LC)
        let gain_control_present = br.read_bit()? != 0;
        if gain_control_present {
            return Err(MF_E_TOPO_CODEC_NOT_FOUND);
        }

        // 6. spectral_data()
        let mut quant_spec = [0i32; 1024];
        let win_stride = if is_short { 128usize } else { 1024usize };
        let mut win_base = 0usize;
        for (g, g_row) in sfb_cb.iter().enumerate().take(ics.num_window_groups) {
            let grp_len = ics.window_group_length[g];
            for (sfb, &cb) in g_row.iter().enumerate().take(ics.max_sfb) {
                if cb == ZERO_HCB || cb >= NOISE_HCB {
                    continue;
                }
                let start_bin = usize::from(ics.swb_offsets[sfb]);
                let end_bin = usize::from(ics.swb_offsets[sfb + 1]);
                let step = if cb <= 4 { 4 } else { 2 };
                for w_in_grp in 0..grp_len {
                    let w_off = (win_base + w_in_grp) * win_stride;
                    let mut bin = start_bin;
                    while bin < end_bin {
                        let mut vals = [0i32; 4];
                        let n = decode_spectral_tuple(cb, br, books, &mut vals)?;
                        debug_assert_eq!(n, step);
                        for i in 0..n {
                            if bin + i < end_bin && w_off + bin + i < 1024 {
                                quant_spec[w_off + bin + i] = vals[i];
                            }
                        }
                        bin += step;
                    }
                }
            }
            win_base += grp_len;
        }

        // Apply pulse_data to integer quantized spectrum before inverse quantization.
        if let Some(pulse) = pulse_data {
            let mut k = usize::from(ics.swb_offsets[pulse.pulse_start_sfb]);
            for i in 0..=pulse.number_pulse {
                k = k.saturating_add(pulse.pulse_offset[i]);
                if k >= 1024 {
                    break;
                }
                if quant_spec[k] > 0 {
                    quant_spec[k] = quant_spec[k].saturating_add(pulse.pulse_amp[i]);
                } else {
                    quant_spec[k] = quant_spec[k].saturating_sub(pulse.pulse_amp[i]);
                }
            }
        }

        // 7. Inverse quantization: sign(x) * |x|^(4/3) * 2^(0.25 * (sf - 100))
        let mut spec = [0.0f64; 1024];
        let mut win_base = 0usize;
        for (g, g_row) in sfb_cb.iter().enumerate().take(ics.num_window_groups) {
            let grp_len = ics.window_group_length[g];
            for (sfb, &cb) in g_row.iter().enumerate().take(ics.max_sfb) {
                if cb == ZERO_HCB || cb >= NOISE_HCB {
                    continue;
                }
                let gain = 2.0_f64.powf(0.25 * f64::from(scale_factors[g][sfb] - 100));
                let start_bin = usize::from(ics.swb_offsets[sfb]).min(win_stride);
                let end_bin = usize::from(ics.swb_offsets[sfb + 1]).min(win_stride);
                for w_in_grp in 0..grp_len {
                    let w_off = (win_base + w_in_grp) * win_stride;
                    for bin in start_bin..end_bin {
                        if w_off + bin >= 1024 {
                            break;
                        }
                        let q = quant_spec[w_off + bin];
                        if q != 0 {
                            let mag = f64::from(q.unsigned_abs()).powf(4.0 / 3.0) * gain;
                            spec[w_off + bin] = if q < 0 { -mag } else { mag };
                        }
                    }
                }
            }
            win_base += grp_len;
        }

        Ok(Self {
            ics,
            sfb_cb,
            scale_factors,
            spec,
            tns,
        })
    }
}

#[inline]
fn pns_next_rand(state: &mut u32) -> f64 {
    // Deterministic 32-bit xorshift PRNG mapped to [-1.0, 1.0].
    let mut x = *state;
    if x == 0 {
        x = 0x1F2E_3D4C;
    }
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    (x as i32 as f64) / 2_147_483_648.0
}

fn apply_pns_single(ch: &mut ChannelStream, prng: &mut u32) {
    let is_short = ch.ics.window_sequence == EIGHT_SHORT_SEQUENCE;
    let win_stride = if is_short { 128usize } else { 1024usize };
    let mut win_base = 0usize;
    for g in 0..ch.ics.num_window_groups {
        let grp_len = ch.ics.window_group_length[g];
        for sfb in 0..ch.ics.max_sfb {
            if ch.sfb_cb[g][sfb] != NOISE_HCB {
                continue;
            }
            let start_bin = usize::from(ch.ics.swb_offsets[sfb]).min(win_stride);
            let end_bin = usize::from(ch.ics.swb_offsets[sfb + 1]).min(win_stride);
            let target_amp =
                2.0_f64.powf((0.25 * f64::from(ch.scale_factors[g][sfb])).clamp(-120.0, 120.0));
            for w_in_grp in 0..grp_len {
                let w_off = (win_base + w_in_grp) * win_stride;
                let mut energy = 0.0f64;
                for bin in start_bin..end_bin {
                    let r = pns_next_rand(prng);
                    ch.spec[w_off + bin] = r;
                    energy += r * r;
                }
                if energy > 0.0 {
                    let scale = target_amp / energy.sqrt();
                    for bin in start_bin..end_bin {
                        ch.spec[w_off + bin] *= scale;
                    }
                }
            }
        }
        win_base += grp_len;
    }
}

fn apply_cpe_stereo_and_pns(
    left: &mut ChannelStream,
    right: &mut ChannelStream,
    common_window: bool,
    ms_mask_present: u8,
    ms_used: &[[bool; 64]; 8],
    prng: &mut u32,
) {
    let is_short = left.ics.window_sequence == EIGHT_SHORT_SEQUENCE;
    let win_stride = if is_short { 128usize } else { 1024usize };

    if !common_window {
        apply_pns_single(left, prng);
        apply_pns_single(right, prng);
        return;
    }

    let mut win_base = 0usize;
    for (g, ms_row) in ms_used.iter().enumerate().take(left.ics.num_window_groups) {
        let grp_len = left.ics.window_group_length[g];
        for (sfb, &ms_flag) in ms_row.iter().enumerate().take(left.ics.max_sfb) {
            let cb_l = left.sfb_cb[g][sfb];
            let cb_r = right.sfb_cb[g][sfb];
            let start_bin = usize::from(left.ics.swb_offsets[sfb]);
            let end_bin = usize::from(left.ics.swb_offsets[sfb + 1]);
            let use_ms = ms_mask_present == 2 || (ms_mask_present == 1 && ms_flag);

            // PNS for left / right (correlated noise vector if both are NOISE_HCB and M/S is set).
            if cb_l == NOISE_HCB && cb_r == NOISE_HCB && use_ms {
                let amp_l = 2.0_f64
                    .powf((0.25 * f64::from(left.scale_factors[g][sfb])).clamp(-120.0, 120.0));
                let amp_r = 2.0_f64
                    .powf((0.25 * f64::from(right.scale_factors[g][sfb])).clamp(-120.0, 120.0));
                for w_in_grp in 0..grp_len {
                    let w_off = (win_base + w_in_grp) * win_stride;
                    let mut energy = 0.0f64;
                    for bin in start_bin..end_bin {
                        let r = pns_next_rand(prng);
                        left.spec[w_off + bin] = r;
                        energy += r * r;
                    }
                    let inv_norm = if energy > 0.0 {
                        1.0 / energy.sqrt()
                    } else {
                        0.0
                    };
                    for bin in start_bin..end_bin {
                        let base = left.spec[w_off + bin] * inv_norm;
                        left.spec[w_off + bin] = base * amp_l;
                        right.spec[w_off + bin] = base * amp_r;
                    }
                }
                continue;
            }

            if cb_l == NOISE_HCB {
                let amp_l = 2.0_f64
                    .powf((0.25 * f64::from(left.scale_factors[g][sfb])).clamp(-120.0, 120.0));
                for w_in_grp in 0..grp_len {
                    let w_off = (win_base + w_in_grp) * win_stride;
                    let mut energy = 0.0f64;
                    for bin in start_bin..end_bin {
                        let r = pns_next_rand(prng);
                        left.spec[w_off + bin] = r;
                        energy += r * r;
                    }
                    if energy > 0.0 {
                        let scale = amp_l / energy.sqrt();
                        for bin in start_bin..end_bin {
                            left.spec[w_off + bin] *= scale;
                        }
                    }
                }
            }
            if cb_r == NOISE_HCB {
                let amp_r = 2.0_f64
                    .powf((0.25 * f64::from(right.scale_factors[g][sfb])).clamp(-120.0, 120.0));
                for w_in_grp in 0..grp_len {
                    let w_off = (win_base + w_in_grp) * win_stride;
                    let mut energy = 0.0f64;
                    for bin in start_bin..end_bin {
                        let r = pns_next_rand(prng);
                        right.spec[w_off + bin] = r;
                        energy += r * r;
                    }
                    if energy > 0.0 {
                        let scale = amp_r / energy.sqrt();
                        for bin in start_bin..end_bin {
                            right.spec[w_off + bin] *= scale;
                        }
                    }
                }
            }

            // Intensity Stereo (INTENSITY_HCB / INTENSITY_HCB2 on right channel)
            if cb_r == INTENSITY_HCB || cb_r == INTENSITY_HCB2 {
                let mut sign = if cb_r == INTENSITY_HCB { 1.0 } else { -1.0 };
                if ms_mask_present == 1 && ms_used[g][sfb] {
                    sign = -sign;
                }
                let scale = sign
                    * 0.5_f64
                        .powf((0.25 * f64::from(right.scale_factors[g][sfb])).clamp(-120.0, 120.0));
                for w_in_grp in 0..grp_len {
                    let w_off = (win_base + w_in_grp) * win_stride;
                    for bin in start_bin..end_bin {
                        right.spec[w_off + bin] = left.spec[w_off + bin] * scale;
                    }
                }
            } else if use_ms && cb_l != NOISE_HCB && cb_r != NOISE_HCB {
                // Mid/Side stereo: L = M + S, R = M - S
                for w_in_grp in 0..grp_len {
                    let w_off = (win_base + w_in_grp) * win_stride;
                    for bin in start_bin..end_bin {
                        let mid = left.spec[w_off + bin];
                        let side = right.spec[w_off + bin];
                        left.spec[w_off + bin] = mid + side;
                        right.spec[w_off + bin] = mid - side;
                    }
                }
            }
        }
        win_base += grp_len;
    }
}

// ---- Filterbank: O(N log N) IMDCT, Sine & KBD Windows, Overlap-Add ----

/// Fast `O(N log N)` AAC IMDCT (ISO/IEC 14496-3 Section 4.6.11.2) for `N = 256` or `N = 2048`.
///
/// Computes `x[n] = (2 / N) * sum_{k=0}^{N/2 - 1} X[k] * cos(2*PI/N * (n + 0.5 + N/4) * (k + 0.5))`.
#[must_use]
pub fn aac_imdct(spec: &[f64]) -> Vec<f64> {
    let Some(n) = spec.len().checked_mul(2) else {
        return Vec::new();
    };
    if n < 8 || !n.is_power_of_two() {
        return vec![0.0; n];
    }
    let scale = 2.0 / (n as f64);
    let mut out = crate::mfplat_vorbis::vorbis_imdct(spec);
    for v in &mut out {
        *v *= scale;
    }
    out
}

#[inline]
fn bessel_i0(x: f64) -> f64 {
    let ax = x.abs();
    let half = ax * 0.5;
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    for k in 1..=40u32 {
        term *= (half / f64::from(k)) * (half / f64::from(k));
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Generates a symmetric Sine or Kaiser-Bessel Derived (KBD) AAC window of length `n` (`256` or `2048`).
#[must_use]
pub fn build_aac_window(n: usize, shape: u8) -> Vec<f64> {
    const MAX_AAC_WINDOW_LEN: usize = 4096;
    if n == 0 || n > MAX_AAC_WINDOW_LEN {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }
    if shape == 0 {
        (0..n)
            .map(|i| (PI / (n as f64) * ((i as f64) + 0.5)).sin())
            .collect()
    } else {
        let alpha = if n <= 256 { 6.0 } else { 4.0 };
        let half = n / 2;
        let pi_alpha = PI * alpha;
        let denom_i0 = bessel_i0(pi_alpha);
        let mut kernel = vec![0.0f64; half + 1];
        let mut total = 0.0f64;
        for (i, slot) in kernel.iter_mut().enumerate() {
            let norm = (2.0 * (i as f64) / (half as f64)) - 1.0;
            let arg = (1.0 - norm * norm).max(0.0).sqrt();
            let v = bessel_i0(pi_alpha * arg) / denom_i0;
            *slot = v;
            total += v;
        }
        let mut win = vec![0.0f64; n];
        let mut cum = 0.0f64;
        for i in 0..half {
            cum += kernel[i];
            let w = (cum / total).sqrt();
            win[i] = w;
            win[n - 1 - i] = w;
        }
        win
    }
}

struct AacWindows {
    long_sine: [f64; 2048],
    long_kbd: [f64; 2048],
    short_sine: [f64; 256],
    short_kbd: [f64; 256],
}

fn aac_windows() -> &'static AacWindows {
    static WINS: OnceLock<AacWindows> = OnceLock::new();
    WINS.get_or_init(|| {
        let ls: [f64; 2048] = build_aac_window(2048, 0).try_into().expect("2048");
        let lk: [f64; 2048] = build_aac_window(2048, 1).try_into().expect("2048");
        let ss: [f64; 256] = build_aac_window(256, 0).try_into().expect("256");
        let sk: [f64; 256] = build_aac_window(256, 1).try_into().expect("256");
        AacWindows {
            long_sine: ls,
            long_kbd: lk,
            short_sine: ss,
            short_kbd: sk,
        }
    })
}

fn filterbank_and_overlap_add(
    ics: &IcsInfo,
    spec: &[f64; 1024],
    prev_shape: &mut u8,
    overlap: &mut [f64; 1024],
) -> [f64; 1024] {
    let wins = aac_windows();
    let long_w = |s: u8| {
        if s == 0 {
            &wins.long_sine
        } else {
            &wins.long_kbd
        }
    };
    let short_w = |s: u8| {
        if s == 0 {
            &wins.short_sine
        } else {
            &wins.short_kbd
        }
    };

    let mut time_buf = [0.0f64; 2048];
    match ics.window_sequence {
        ONLY_LONG_SEQUENCE => {
            let td = aac_imdct(spec);
            let lw = long_w(*prev_shape);
            let rw = long_w(ics.window_shape);
            for i in 0..1024 {
                time_buf[i] = td[i] * lw[i];
                time_buf[1024 + i] = td[1024 + i] * rw[1024 + i];
            }
        }
        LONG_START_SEQUENCE => {
            let td = aac_imdct(spec);
            let lw = long_w(*prev_shape);
            let rw = short_w(ics.window_shape);
            for i in 0..1024 {
                time_buf[i] = td[i] * lw[i];
            }
            time_buf[1024..1472].copy_from_slice(&td[1024..1472]);
            for i in 0..128 {
                time_buf[1472 + i] = td[1472 + i] * rw[128 + i];
            }
        }
        LONG_STOP_SEQUENCE => {
            let td = aac_imdct(spec);
            let lw = short_w(*prev_shape);
            let rw = long_w(ics.window_shape);
            for i in 0..128 {
                time_buf[448 + i] = td[448 + i] * lw[i];
            }
            time_buf[576..1024].copy_from_slice(&td[576..1024]);
            for i in 0..1024 {
                time_buf[1024 + i] = td[1024 + i] * rw[1024 + i];
            }
        }
        EIGHT_SHORT_SEQUENCE => {
            let rw = short_w(ics.window_shape);
            for w in 0..8 {
                let lw = if w == 0 {
                    short_w(*prev_shape)
                } else {
                    short_w(ics.window_shape)
                };
                let td = aac_imdct(&spec[w * 128..(w + 1) * 128]);
                let base = 448 + w * 128;
                for i in 0..128 {
                    time_buf[base + i] += td[i] * lw[i];
                    time_buf[base + 128 + i] += td[128 + i] * rw[128 + i];
                }
            }
        }
        _ => {}
    }

    let mut out = [0.0f64; 1024];
    for i in 0..1024 {
        out[i] = overlap[i] + time_buf[i];
        overlap[i] = time_buf[1024 + i];
    }
    *prev_shape = ics.window_shape;
    out
}

// ---- Stateful AAC-LC Decoder ----

/// Stateful pure-Rust ISO/IEC 14496-3 AAC-LC decoder.
#[derive(Debug, Clone)]
pub struct AacDecoder {
    config: AudioSpecificConfig,
    sr_index: usize,
    overlap: Vec<[f64; 1024]>,
    prev_window_shape: Vec<u8>,
    prng_state: u32,
}

impl AacDecoder {
    /// Creates a new AAC-LC decoder configured from `AudioSpecificConfig`.
    #[must_use]
    pub fn new(config: AudioSpecificConfig) -> Self {
        let ch = usize::from(config.channels).min(usize::from(MAX_AAC_CHANNELS));
        let sr_index = config.sfb_rate_index();
        Self {
            config,
            sr_index,
            overlap: vec![[0.0f64; 1024]; ch],
            prev_window_shape: vec![0u8; ch],
            prng_state: 0x1F2E_3D4C,
        }
    }

    /// Returns the active `AudioSpecificConfig`.
    #[must_use]
    pub const fn config(&self) -> &AudioSpecificConfig {
        &self.config
    }

    /// Resets the overlap-add buffer and window state (used on flush or seek).
    pub fn reset(&mut self) {
        for buf in &mut self.overlap {
            buf.fill(0.0);
        }
        self.prev_window_shape.fill(0);
        self.prng_state = 0x1F2E_3D4C;
    }

    /// Decodes a single AAC-LC `raw_data_block` into interleaved `f64` PCM (`[-1.0, 1.0]` nominal).
    pub fn decode_raw_data_block_f64(&mut self, block: &[u8]) -> Result<Vec<f64>, i32> {
        if block.is_empty() || block.len() > MAX_AAC_FRAME_BYTES {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let books = aac_codebooks();
        let mut br = AacBitReader::new(block);
        let target_channels = usize::from(self.config.channels);
        if target_channels == 0
            || target_channels > usize::from(MAX_AAC_CHANNELS)
            || target_channels > self.overlap.len()
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut decoded_channels: Vec<[f64; 1024]> = Vec::with_capacity(target_channels);
        let mut ch_cursor = 0usize;
        let mut saw_end = false;

        while br.bits_remaining() >= 3 {
            let id_syn_ele = br.read_bits(3)? as u8;
            match id_syn_ele {
                ID_SCE | ID_LFE => {
                    if ch_cursor + 1 > target_channels {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    let _tag = br.read_bits(4)?;
                    let mut ch = ChannelStream::parse(&mut br, self.sr_index, None, books)?;
                    apply_pns_single(&mut ch, &mut self.prng_state);
                    if let Some(tns) = &ch.tns {
                        tns.apply(&ch.ics, self.sr_index, &mut ch.spec);
                    }
                    let pcm = filterbank_and_overlap_add(
                        &ch.ics,
                        &ch.spec,
                        &mut self.prev_window_shape[ch_cursor],
                        &mut self.overlap[ch_cursor],
                    );
                    decoded_channels.push(pcm);
                    ch_cursor += 1;
                }
                ID_CPE => {
                    if ch_cursor + 2 > target_channels {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    let _tag = br.read_bits(4)?;
                    let common_window = br.read_bit()? != 0;
                    let mut ms_mask_present = 0u8;
                    let mut ms_used = [[false; 64]; 8];
                    let common_ics = if common_window {
                        let ics = IcsInfo::parse(&mut br, self.sr_index)?;
                        ms_mask_present = br.read_bits(2)? as u8;
                        if ms_mask_present == 3 {
                            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                        }
                        if ms_mask_present == 1 {
                            for grp in ms_used.iter_mut().take(ics.num_window_groups) {
                                for flag in grp.iter_mut().take(ics.max_sfb) {
                                    *flag = br.read_bit()? != 0;
                                }
                            }
                        }
                        Some(ics)
                    } else {
                        None
                    };

                    let mut left =
                        ChannelStream::parse(&mut br, self.sr_index, common_ics.as_ref(), books)?;
                    let mut right =
                        ChannelStream::parse(&mut br, self.sr_index, common_ics.as_ref(), books)?;

                    apply_cpe_stereo_and_pns(
                        &mut left,
                        &mut right,
                        common_window,
                        ms_mask_present,
                        &ms_used,
                        &mut self.prng_state,
                    );
                    if let Some(tns) = &left.tns {
                        tns.apply(&left.ics, self.sr_index, &mut left.spec);
                    }
                    if let Some(tns) = &right.tns {
                        tns.apply(&right.ics, self.sr_index, &mut right.spec);
                    }

                    let pcm_l = filterbank_and_overlap_add(
                        &left.ics,
                        &left.spec,
                        &mut self.prev_window_shape[ch_cursor],
                        &mut self.overlap[ch_cursor],
                    );
                    let pcm_r = filterbank_and_overlap_add(
                        &right.ics,
                        &right.spec,
                        &mut self.prev_window_shape[ch_cursor + 1],
                        &mut self.overlap[ch_cursor + 1],
                    );
                    decoded_channels.push(pcm_l);
                    decoded_channels.push(pcm_r);
                    ch_cursor += 2;
                }
                ID_DSE => {
                    let _tag = br.read_bits(4)?;
                    let align = br.read_bit()? != 0;
                    let mut count = br.read_bits(8)? as usize;
                    if count == 255 {
                        count = count.saturating_add(br.read_bits(8)? as usize);
                    }
                    if count > MAX_DSE_FIL_BYTES {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    if align {
                        br.byte_align();
                    }
                    br.skip_bits(count * 8)?;
                }
                ID_FIL => {
                    let mut count = br.read_bits(4)? as usize;
                    if count == 15 {
                        let esc = br.read_bits(8)? as usize;
                        count = 15usize.saturating_add(esc).saturating_sub(1);
                    }
                    if count > MAX_DSE_FIL_BYTES {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    br.skip_bits(count * 8)?;
                }
                ID_END => {
                    br.byte_align();
                    saw_end = true;
                    break;
                }
                ID_CCE | ID_PCE => {
                    return Err(MF_E_TOPO_CODEC_NOT_FOUND);
                }
                _ => return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE),
            }
        }

        if !saw_end || decoded_channels.len() != target_channels {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        let mut interleaved = vec![0.0f64; 1024 * target_channels];
        for n in 0..1024 {
            for (c, ch_pcm) in decoded_channels.iter().enumerate() {
                // ISO/IEC 14496-3 spectral values are nominally scaled to 16-bit PCM [-32768, 32767].
                let v = ch_pcm[n] / 32_768.0;
                interleaved[n * target_channels + c] = if v.is_finite() { v } else { 0.0 };
            }
        }
        Ok(interleaved)
    }

    /// Decodes a single AAC-LC `raw_data_block` into normalized `f32` PCM (`[-1.0, 1.0]`).
    pub fn decode_raw_data_block_f32(&mut self, block: &[u8]) -> Result<Vec<f32>, i32> {
        let f64_pcm = self.decode_raw_data_block_f64(block)?;
        Ok(f64_pcm
            .into_iter()
            .map(|s| {
                if s.is_finite() {
                    (s as f32).clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            })
            .collect())
    }

    /// Decodes a single AAC-LC `raw_data_block` into little-endian PCM16 or Float32 bytes.
    pub fn decode_raw_data_block_bytes(
        &mut self,
        block: &[u8],
        out_fmt: AacOutputFormat,
    ) -> Result<Vec<u8>, i32> {
        if out_fmt == AacOutputFormat::NativeAac {
            return Ok(block.to_vec());
        }
        let samples = self.decode_raw_data_block_f64(block)?;
        Ok(encode_aac_pcm_f64(&samples, out_fmt))
    }
}

/// Converts normalized `[-1.0, 1.0]` `f64` samples into little-endian PCM16 or Float32 bytes.
#[must_use]
pub fn encode_aac_pcm_f64(samples: &[f64], out_fmt: AacOutputFormat) -> Vec<u8> {
    match out_fmt {
        AacOutputFormat::Pcm16 => {
            let mut out = Vec::with_capacity(samples.len() * 2);
            for &s in samples {
                let v16 = if s.is_finite() {
                    (s * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16
                } else {
                    0i16
                };
                out.extend_from_slice(&v16.to_le_bytes());
            }
            out
        }
        AacOutputFormat::Float32 => {
            let mut out = Vec::with_capacity(samples.len() * 4);
            for &s in samples {
                let v32 = if s.is_finite() {
                    (s as f32).clamp(-1.0, 1.0)
                } else {
                    0.0f32
                };
                out.extend_from_slice(&v32.to_le_bytes());
            }
            out
        }
        AacOutputFormat::NativeAac => Vec::new(),
    }
}

/// Converts normalized `[-1.0, 1.0]` `f64` samples into clamped `i16` samples.
#[must_use]
pub fn aac_f64_to_i16(samples: &[f64]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| {
            if s.is_finite() {
                (s * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16
            } else {
                0i16
            }
        })
        .collect()
}

/// Converts normalized `[-1.0, 1.0]` `f64` samples into clamped `i32` samples.
#[must_use]
pub fn aac_f64_to_i32(samples: &[f64]) -> Vec<i32> {
    samples
        .iter()
        .map(|&s| {
            if s.is_finite() {
                (s * 2_147_483_648.0)
                    .round()
                    .clamp(-2_147_483_648.0, 2_147_483_647.0) as i32
            } else {
                0i32
            }
        })
        .collect()
}

/// Decodes frame `cursor` from a [`ParsedAdtsAac`] stream (with overlap-add pre-roll on seek).
pub fn decode_adts_aac_frame(
    parsed: &ParsedAdtsAac,
    cursor: usize,
    out_fmt: AacOutputFormat,
    decoder_cache: &mut Option<(usize, AacDecoder)>,
) -> Result<Vec<u8>, i32> {
    let frame = parsed.frames.get(cursor).ok_or(MF_E_END_OF_STREAM)?;
    if out_fmt == AacOutputFormat::NativeAac {
        let end = frame
            .offset
            .checked_add(frame.size)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let slice = parsed
            .data
            .get(frame.offset..end)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        return Ok(slice.to_vec());
    }

    let need_init = decoder_cache
        .as_ref()
        .map_or(true, |(expected, _)| *expected != cursor);
    if need_init {
        let mut dec = AacDecoder::new(parsed.config.clone());
        let pre_start = cursor.saturating_sub(PREROLL_FRAMES_ON_SEEK);
        for idx in pre_start..cursor {
            let pre = parsed.frames[idx];
            let pre_end = pre
                .raw_offset
                .checked_add(pre.raw_size)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let pre_raw = parsed
                .data
                .get(pre.raw_offset..pre_end)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let _ = dec.decode_raw_data_block_f64(pre_raw)?;
        }
        *decoder_cache = Some((cursor, dec));
    }

    let Some((expected, dec)) = decoder_cache.as_mut() else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    };
    let raw_end = frame
        .raw_offset
        .checked_add(frame.raw_size)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let raw = parsed
        .data
        .get(frame.raw_offset..raw_end)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let bytes = dec.decode_raw_data_block_bytes(raw, out_fmt)?;
    *expected = cursor + 1;
    Ok(bytes)
}

/// Decodes sample `cursor` from an MP4 `mp4a` AAC-LC stream (with overlap-add pre-roll on seek).
pub fn decode_mp4_aac_sample(
    mp4_data: &[u8],
    samples: &[DemuxedSample],
    cursor: usize,
    config: &AudioSpecificConfig,
    out_fmt: AacOutputFormat,
    decoder_cache: &mut Option<(usize, AacDecoder)>,
) -> Result<Vec<u8>, i32> {
    let smp = samples.get(cursor).ok_or(MF_E_END_OF_STREAM)?;
    if out_fmt == AacOutputFormat::NativeAac {
        let end = smp
            .offset
            .checked_add(smp.size)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let slice = mp4_data
            .get(smp.offset..end)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        return Ok(slice.to_vec());
    }

    let need_init = decoder_cache
        .as_ref()
        .map_or(true, |(expected, _)| *expected != cursor);
    if need_init {
        let mut dec = AacDecoder::new(config.clone());
        let pre_start = cursor.saturating_sub(PREROLL_FRAMES_ON_SEEK);
        for pre in samples.iter().take(cursor).skip(pre_start) {
            let pre_end = pre
                .offset
                .checked_add(pre.size)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let pre_slice = mp4_data
                .get(pre.offset..pre_end)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let _ = dec.decode_raw_data_block_f64(pre_slice)?;
        }
        *decoder_cache = Some((cursor, dec));
    }

    let Some((expected, dec)) = decoder_cache.as_mut() else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    };
    let end = smp
        .offset
        .checked_add(smp.size)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let slice = mp4_data
        .get(smp.offset..end)
        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let bytes = dec.decode_raw_data_block_bytes(slice, out_fmt)?;
    *expected = cursor + 1;
    Ok(bytes)
}

// ---- Comprehensive Unit Tests ----

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) struct AacBitWriter {
        bytes: Vec<u8>,
        cur: u8,
        bit_pos: u8,
    }

    impl AacBitWriter {
        pub(crate) fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                bit_pos: 0,
            }
        }

        pub(crate) fn write_bits(&mut self, val: u32, n: u8) {
            for i in (0..n).rev() {
                let bit = ((val >> i) & 1) as u8;
                self.cur |= bit << (7 - self.bit_pos);
                self.bit_pos += 1;
                if self.bit_pos == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.bit_pos = 0;
                }
            }
        }

        pub(crate) fn write_bit_slice(&mut self, bits: &[u8]) {
            for &b in bits {
                self.write_bits(u32::from(b & 1), 1);
            }
        }

        pub(crate) fn byte_align(&mut self) {
            if self.bit_pos != 0 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bit_pos = 0;
            }
        }

        pub(crate) fn finish(mut self) -> Vec<u8> {
            self.byte_align();
            self.bytes
        }
    }

    pub(crate) fn encode_adts_frame(
        sr_idx: u8,
        ch_cfg: u8,
        protection_absent: bool,
        raw_block: &[u8],
    ) -> Vec<u8> {
        let hdr_len = if protection_absent { 7 } else { 9 };
        let frame_len = hdr_len + raw_block.len();
        let mut bw = AacBitWriter::new();
        bw.write_bits(0xFFF, 12); // syncword
        bw.write_bits(0, 1); // MPEG-4
        bw.write_bits(0, 2); // layer = 0
        bw.write_bits(u32::from(protection_absent), 1);
        bw.write_bits(1, 2); // profile = 1 (AAC-LC)
        bw.write_bits(u32::from(sr_idx), 4);
        bw.write_bits(0, 1); // private
        bw.write_bits(u32::from(ch_cfg), 3);
        bw.write_bits(0, 1); // original_copy
        bw.write_bits(0, 1); // home
        bw.write_bits(0, 1); // copyright_id_bit
        bw.write_bits(0, 1); // copyright_id_start
        bw.write_bits(frame_len as u32, 13);
        bw.write_bits(0x7FF, 11); // fullness
        bw.write_bits(0, 2); // 1 raw_data_block
        if !protection_absent {
            bw.write_bits(0x1234, 16); // dummy CRC
        }
        let mut out = bw.finish();
        out.extend_from_slice(raw_block);
        out
    }

    fn write_hcb_sf(bw: &mut AacBitWriter, dpcm: i32) {
        let books = aac_codebooks();
        let mut bits = Vec::new();
        books.hcb_sf.encode_symbol((dpcm + 60) as usize, &mut bits);
        bw.write_bit_slice(&bits);
    }

    fn write_hcb_tuple(bw: &mut AacBitWriter, cb: u8, vals: &[i32]) {
        let books = aac_codebooks();
        let table = &books.hcb[usize::from(cb - 1)];
        let sym = match cb {
            1 | 2 => {
                ((vals[0] + 1) * 27 + (vals[1] + 1) * 9 + (vals[2] + 1) * 3 + (vals[3] + 1))
                    as usize
            }
            3 | 4 => {
                (vals[0].abs() * 27 + vals[1].abs() * 9 + vals[2].abs() * 3 + vals[3].abs())
                    as usize
            }
            5 | 6 => ((vals[0] + 4) * 9 + (vals[1] + 4)) as usize,
            7 | 8 => (vals[0].abs() * 8 + vals[1].abs()) as usize,
            9 | 10 => (vals[0].abs() * 13 + vals[1].abs()) as usize,
            11 => {
                let y = vals[0].abs().min(16);
                let z = vals[1].abs().min(16);
                (y * 17 + z) as usize
            }
            _ => unreachable!(),
        };
        let mut bits = Vec::new();
        table.encode_symbol(sym, &mut bits);
        bw.write_bit_slice(&bits);
        if matches!(cb, 3 | 4) {
            for &v in &vals[..4] {
                if v != 0 {
                    bw.write_bits(u32::from(v < 0), 1);
                }
            }
        } else if matches!(cb, 7..=11) {
            for &v in &vals[..2] {
                if v != 0 {
                    bw.write_bits(u32::from(v < 0), 1);
                }
            }
            if cb == 11 {
                for &v in &vals[..2] {
                    let av = v.abs();
                    if av >= 16 {
                        let mut n = 4u8;
                        while (1i32 << (n + 1)) <= av {
                            bw.write_bits(1, 1);
                            n += 1;
                        }
                        bw.write_bits(0, 1);
                        let off = av - (1i32 << n);
                        bw.write_bits(off as u32, n);
                    }
                }
            }
        }
    }

    pub(crate) fn build_synthetic_aac_raw_block(
        stereo: bool,
        short_seq: bool,
        global_gain: u8,
        bin_k: usize,
        quant_val: i32,
        include_dse_fil: bool,
    ) -> Vec<u8> {
        let mut bw = AacBitWriter::new();
        if include_dse_fil {
            // DSE: 2 bytes aligned
            bw.write_bits(u32::from(ID_DSE), 3);
            bw.write_bits(0, 4); // tag
            bw.write_bits(1, 1); // byte_align
            bw.write_bits(2, 8); // count=2
            bw.byte_align();
            bw.write_bits(0xAA, 8);
            bw.write_bits(0x55, 8);
            // FIL: 2 bytes
            bw.write_bits(u32::from(ID_FIL), 3);
            bw.write_bits(2, 4);
            bw.write_bits(0x1234, 16);
        }

        if stereo {
            bw.write_bits(u32::from(ID_CPE), 3);
            bw.write_bits(0, 4); // tag
            bw.write_bits(1, 1); // common_window = 1
        } else {
            bw.write_bits(u32::from(ID_SCE), 3);
            bw.write_bits(0, 4); // tag
        }

        let write_ics_info = |bw: &mut AacBitWriter| {
            bw.write_bits(0, 1); // reserved
            if short_seq {
                bw.write_bits(u32::from(EIGHT_SHORT_SEQUENCE), 2);
                bw.write_bits(1, 1); // KBD
                bw.write_bits(2, 4); // max_sfb = 2 (bins 0..8)
                bw.write_bits(0b111_1111, 7); // all 8 windows in 1 group
            } else {
                bw.write_bits(u32::from(ONLY_LONG_SEQUENCE), 2);
                bw.write_bits(0, 1); // Sine
                bw.write_bits(6, 6); // max_sfb = 6 (bins 0..24 at 48k/44.1k)
                bw.write_bits(0, 1); // predictor = 0
            }
        };

        if stereo {
            write_ics_info(&mut bw);
            bw.write_bits(2, 2); // ms_mask_present = 2 (M/S all bands: L=M, R=0 -> L==R)
        }

        let write_ics = |bw: &mut AacBitWriter, active: bool| {
            bw.write_bits(u32::from(global_gain), 8);
            if !stereo {
                write_ics_info(bw);
            }
            let max_sfb = if short_seq { 2 } else { 6 };
            let sect_bits = if short_seq { 3 } else { 5 };
            if active {
                // Use HCB 11 for all max_sfb bands
                bw.write_bits(11, 4);
                bw.write_bits(max_sfb, sect_bits);
                for _ in 0..max_sfb {
                    write_hcb_sf(bw, 0);
                }
            } else {
                // All ZERO_HCB
                bw.write_bits(0, 4);
                bw.write_bits(max_sfb, sect_bits);
            }
            bw.write_bits(0, 1); // pulse = 0
            bw.write_bits(0, 1); // tns = 0
            bw.write_bits(0, 1); // gain_control = 0
            if active {
                let n_wins = if short_seq { 8 } else { 1 };
                let end_bin = if short_seq { 8 } else { 24 };
                for sfb in 0..max_sfb {
                    let sfb_start = (sfb as usize) * 4;
                    let sfb_end = (sfb_start + 4).min(end_bin);
                    for _w in 0..n_wins {
                        let mut b = sfb_start;
                        while b < sfb_end {
                            let v0 = if b == bin_k { quant_val } else { 0 };
                            let v1 = if b + 1 == bin_k { quant_val } else { 0 };
                            write_hcb_tuple(bw, 11, &[v0, v1]);
                            b += 2;
                        }
                    }
                }
            }
        };

        write_ics(&mut bw, true);
        if stereo {
            write_ics(&mut bw, false); // Side = 0 => L == R
        }

        bw.write_bits(u32::from(ID_END), 3);
        bw.finish()
    }

    #[test]
    fn asc_parsing_heaacwaveinfo_explicit_rate_and_invalid_object_types() {
        // 1. Standard 2-byte AAC-LC 48kHz stereo: AOT=2, sr_idx=3, ch=2 => 0x11 0x90
        let asc = AudioSpecificConfig::parse(&[0x11, 0x90]).expect("valid 48k stereo ASC");
        assert_eq!(asc.audio_object_type, 2);
        assert_eq!(asc.sampling_frequency_index, 3);
        assert_eq!(asc.sample_rate, 48_000);
        assert_eq!(asc.channels, 2);
        assert_eq!(asc.frame_length, 1024);

        // 2. HEAACWAVEINFO 12-byte prefix + ASC (44100 Hz stereo: 0x12 0x10)
        let mut heaac = vec![0u8; 14];
        heaac[0..2].copy_from_slice(&0u16.to_le_bytes()); // wPayloadType = 0 (raw)
        heaac[2..4].copy_from_slice(&0x29u16.to_le_bytes()); // profile level
        heaac[12] = 0x12;
        heaac[13] = 0x10;
        let (pt, parsed) = parse_aac_user_data(&heaac).expect("HEAACWAVEINFO + ASC");
        assert_eq!(pt, 0);
        assert_eq!(parsed.sample_rate, 44_100);
        assert_eq!(parsed.channels, 2);

        // 3. Explicit 24-bit sample rate (sr_idx = 15, rate = 40_000 Hz, mono)
        let exp_asc = AudioSpecificConfig::from_params(40_000, 1).expect("explicit 40kHz");
        assert_eq!(exp_asc.sampling_frequency_index, 0x0F);
        assert_eq!(exp_asc.sample_rate, 40_000);
        assert_eq!(exp_asc.channels, 1);
        assert_eq!(exp_asc.sfb_rate_index(), 4); // maps to 44.1kHz SFB table per Table 4.111

        // 4. Unsupported object types (Main=1, SSR=3, LTP=4, ER-AAC-LC=17) -> MF_E_TOPO_CODEC_NOT_FOUND
        for bad_aot in [1u8, 3, 4, 17] {
            let b0 = (bad_aot << 3) | (3 >> 1);
            let b1 = ((3 & 1) << 7) | (2 << 3);
            assert_eq!(
                AudioSpecificConfig::parse(&[b0, b1]),
                Err(MF_E_TOPO_CODEC_NOT_FOUND)
            );
        }

        // 5. Channel configuration 0 (PCE) and 7 (>6) -> MF_E_TOPO_CODEC_NOT_FOUND
        assert_eq!(
            AudioSpecificConfig::parse(&[0x11, 0x80]),
            Err(MF_E_TOPO_CODEC_NOT_FOUND)
        );
        assert_eq!(
            AudioSpecificConfig::parse(&[0x11, 0xB8]),
            Err(MF_E_TOPO_CODEC_NOT_FOUND)
        );
    }

    #[test]
    fn adts_header_parsing_and_multi_frame_probe() {
        let block0 = build_synthetic_aac_raw_block(false, false, 160, 4, 10, false);
        let block1 = build_synthetic_aac_raw_block(false, false, 160, 4, 12, false);
        let f0 = encode_adts_frame(4, 1, true, &block0); // 44100 Hz mono, no CRC (7B hdr)
        let f1 = encode_adts_frame(4, 1, false, &block1); // 44100 Hz mono, with CRC (9B hdr)

        let h0 = AdtsFrameHeader::parse(&f0).expect("adts f0");
        assert_eq!(h0.sample_rate, 44_100);
        assert_eq!(h0.channel_configuration, 1);
        assert_eq!(h0.header_bytes, 7);
        assert_eq!(h0.frame_length, f0.len());

        let h1 = AdtsFrameHeader::parse(&f1).expect("adts f1");
        assert_eq!(h1.header_bytes, 9);
        assert_eq!(h1.frame_length, f1.len());

        let mut stream = Vec::new();
        stream.extend_from_slice(&f0);
        stream.extend_from_slice(&f1);
        assert!(is_adts_aac_bytes(&stream));
        let parsed = parse_adts_aac(&stream).expect("probe 2 frames");
        assert_eq!(parsed.frames.len(), 2);
        assert_eq!(parsed.config.sample_rate, 44_100);
        assert_eq!(parsed.config.channels, 1);
        assert_eq!(parsed.frames[0].offset, 0);
        assert_eq!(parsed.frames[0].size, f0.len());
        assert_eq!(parsed.frames[1].offset, f0.len());
        assert_eq!(parsed.frames[1].size, f1.len());
        let expected_dur = ((2048u128 * 10_000_000u128) / 44_100u128) as u64;
        assert_eq!(parsed.duration_100ns, expected_dur);

        // Truncated 7-byte ADTS header claiming length 16 must NOT be accepted as complete ADTS stream.
        assert!(!is_adts_aac_bytes(b"\xFF\xF1\x50\x80\x02\x1F\xFC"));
    }

    #[test]
    fn sfb_tables_cover_all_12_sample_rates_and_kraft_valid_huffman_books() {
        for (sr_idx, &rate) in AAC_SAMPLE_RATES.iter().enumerate() {
            let (long_sfb, short_sfb) = sfb_offsets_for_index(sr_idx);
            assert_eq!(long_sfb[0], 0, "rate={rate}");
            assert_eq!(*long_sfb.last().unwrap(), 1024, "rate={rate}");
            assert_eq!(short_sfb[0], 0, "rate={rate}");
            assert_eq!(*short_sfb.last().unwrap(), 128, "rate={rate}");
            for w in long_sfb.windows(2) {
                assert!(w[1] > w[0] && (w[1] - w[0]) % 4 == 0, "rate={rate}");
            }
            for w in short_sfb.windows(2) {
                assert!(w[1] > w[0] && (w[1] - w[0]) % 4 == 0, "rate={rate}");
            }
        }

        // Verify exact ISO/IEC 14496-3 Annex A table sizes, max lengths, Kraft sum == 1.0,
        // zero duplicate/prefix collisions, and normative codeword spot-checks.
        let books = aac_codebooks();
        let verify_table =
            |name: &str, tbl: &AacHuffmanTable, expected_len: usize, expected_max: u8| {
                assert_eq!(tbl.codewords.len(), expected_len, "{name} entry count");
                assert_eq!(tbl.max_len, expected_max, "{name} max length");
                let max_l = u32::from(tbl.max_len);
                let mut sum = 0u64;
                // Trie walk checks duplicate and prefix-colliding codewords directly.
                #[derive(Default)]
                struct TrieNode {
                    leaf: Option<usize>,
                    next: [Option<usize>; 2],
                }
                let mut trie = vec![TrieNode::default()];
                for (sym, &(cw, len)) in tbl.codewords.iter().enumerate() {
                    assert!(len >= 1 && len <= tbl.max_len, "{name} bad len {len}");
                    assert!(cw < (1u32 << len), "{name} cw overflow");
                    sum += 1u64 << (max_l - u32::from(len));
                    let mut cur = 0usize;
                    for bit_idx in (0..len).rev() {
                        assert!(
                            trie[cur].leaf.is_none(),
                            "{name} prefix collision at sym={sym}"
                        );
                        let b = ((cw >> bit_idx) & 1) as usize;
                        if let Some(child) = trie[cur].next[b] {
                            cur = child;
                        } else {
                            let child = trie.len();
                            trie.push(TrieNode::default());
                            trie[cur].next[b] = Some(child);
                            cur = child;
                        }
                    }
                    assert!(
                        trie[cur].leaf.is_none(),
                        "{name} duplicate codeword at sym={sym}"
                    );
                    assert!(
                        trie[cur].next[0].is_none() && trie[cur].next[1].is_none(),
                        "{name} prefix collision (internal) at sym={sym}"
                    );
                    trie[cur].leaf = Some(sym);
                }
                assert_eq!(sum, 1u64 << max_l, "{name} Kraft sum mismatch");
            };
        verify_table("HCB_SF", &books.hcb_sf, 121, 19);
        let expected_shapes: [(usize, u8); 11] = [
            (81, 11),  // HCB 1
            (81, 9),   // HCB 2
            (81, 16),  // HCB 3
            (81, 12),  // HCB 4
            (81, 13),  // HCB 5
            (81, 11),  // HCB 6
            (64, 12),  // HCB 7
            (64, 10),  // HCB 8
            (169, 15), // HCB 9
            (169, 12), // HCB 10
            (289, 12), // HCB 11
        ];
        for (idx, (tbl, &(cnt, mx))) in books.hcb.iter().zip(expected_shapes.iter()).enumerate() {
            verify_table(&format!("HCB_{}", idx + 1), tbl, cnt, mx);
        }

        // Normative ISO/IEC 14496-3 Tables A.1-A.12 spot-checks (codeword, bit_len).
        assert_eq!(books.hcb_sf.codewords[0], (0x3ffe8, 18)); // delta -60
        assert_eq!(books.hcb_sf.codewords[58], (0b1011, 4)); // delta -2
        assert_eq!(books.hcb_sf.codewords[59], (0b100, 3)); // delta -1
        assert_eq!(books.hcb_sf.codewords[60], (0b0, 1)); // delta  0
        assert_eq!(books.hcb_sf.codewords[61], (0b1010, 4)); // delta +1
        assert_eq!(books.hcb_sf.codewords[62], (0b1100, 4)); // delta +2
        assert_eq!(books.hcb_sf.codewords[120], (0x7fff3, 19)); // delta +60
        assert_eq!(books.hcb[0].codewords[40], (0b0, 1)); // HCB 1 (0,0,0,0)
        assert_eq!(books.hcb[2].codewords[0], (0b0, 1)); // HCB 3 (0,0,0,0)
        assert_eq!(books.hcb[4].codewords[40], (0b0, 1)); // HCB 5 (0,0)
        assert_eq!(books.hcb[6].codewords[0], (0b0, 1)); // HCB 7 (0,0)
        assert_eq!(books.hcb[7].codewords[0], (0b01110, 5)); // HCB 8 (0,0)
        assert_eq!(books.hcb[7].codewords[9], (0b000, 3)); // HCB 8 (1,1)
        assert_eq!(books.hcb[8].codewords[0], (0b0, 1)); // HCB 9 (0,0)
        assert_eq!(books.hcb[8].codewords[168], (0x7fff, 15)); // HCB 9 (12,12)
        assert_eq!(books.hcb[9].codewords[0], (0b100010, 6)); // HCB 10 (0,0)
        assert_eq!(books.hcb[9].codewords[14], (0b0000, 4)); // HCB 10 (1,1)
        assert_eq!(books.hcb[10].codewords[0], (0b0000, 4)); // HCB 11 (0,0)
        assert_eq!(books.hcb[10].codewords[18], (0b0001, 4)); // HCB 11 (1,1)
        assert_eq!(books.hcb[10].codewords[16], (0x38e, 10)); // HCB 11 (0,16)
        assert_eq!(books.hcb[10].codewords[272], (0x1c2, 9)); // HCB 11 (16,0)
        assert_eq!(books.hcb[10].codewords[288], (0b00100, 5)); // HCB 11 (16,16)

        // Round-trip every HCB 1..=11 + HCB_SF + HCB 11 escape values.
        let mut bw = AacBitWriter::new();
        let mut sf_bits = Vec::new();
        books.hcb_sf.encode_symbol(60, &mut sf_bits);
        books.hcb_sf.encode_symbol(65, &mut sf_bits);
        books.hcb_sf.encode_symbol(55, &mut sf_bits);
        bw.write_bit_slice(&sf_bits);

        write_hcb_tuple(&mut bw, 1, &[-1, 0, 1, -1]);
        write_hcb_tuple(&mut bw, 2, &[1, 1, -1, 0]);
        write_hcb_tuple(&mut bw, 3, &[-2, 0, 2, 1]);
        write_hcb_tuple(&mut bw, 4, &[2, -2, 0, -1]);
        write_hcb_tuple(&mut bw, 5, &[-4, 3]);
        write_hcb_tuple(&mut bw, 6, &[4, -3]);
        write_hcb_tuple(&mut bw, 7, &[-7, 5]);
        write_hcb_tuple(&mut bw, 8, &[6, -2]);
        write_hcb_tuple(&mut bw, 9, &[-12, 9]);
        write_hcb_tuple(&mut bw, 10, &[11, -10]);
        write_hcb_tuple(&mut bw, 11, &[-42, 300]); // HCB 11 escape codes!
        let bytes = bw.finish();

        let mut br = AacBitReader::new(&bytes);
        assert_eq!(books.hcb_sf.decode(&mut br).unwrap() as i32 - 60, 0);
        assert_eq!(books.hcb_sf.decode(&mut br).unwrap() as i32 - 60, 5);
        assert_eq!(books.hcb_sf.decode(&mut br).unwrap() as i32 - 60, -5);

        let mut out = [0i32; 4];
        assert_eq!(
            decode_spectral_tuple(1, &mut br, books, &mut out).unwrap(),
            4
        );
        assert_eq!(out, [-1, 0, 1, -1]);
        assert_eq!(
            decode_spectral_tuple(2, &mut br, books, &mut out).unwrap(),
            4
        );
        assert_eq!(out, [1, 1, -1, 0]);
        assert_eq!(
            decode_spectral_tuple(3, &mut br, books, &mut out).unwrap(),
            4
        );
        assert_eq!(out, [-2, 0, 2, 1]);
        assert_eq!(
            decode_spectral_tuple(4, &mut br, books, &mut out).unwrap(),
            4
        );
        assert_eq!(out, [2, -2, 0, -1]);
        assert_eq!(
            decode_spectral_tuple(5, &mut br, books, &mut out).unwrap(),
            2
        );
        assert_eq!(&out[..2], &[-4, 3]);
        assert_eq!(
            decode_spectral_tuple(6, &mut br, books, &mut out).unwrap(),
            2
        );
        assert_eq!(&out[..2], &[4, -3]);
        assert_eq!(
            decode_spectral_tuple(7, &mut br, books, &mut out).unwrap(),
            2
        );
        assert_eq!(&out[..2], &[-7, 5]);
        assert_eq!(
            decode_spectral_tuple(8, &mut br, books, &mut out).unwrap(),
            2
        );
        assert_eq!(&out[..2], &[6, -2]);
        assert_eq!(
            decode_spectral_tuple(9, &mut br, books, &mut out).unwrap(),
            2
        );
        assert_eq!(&out[..2], &[-12, 9]);
        assert_eq!(
            decode_spectral_tuple(10, &mut br, books, &mut out).unwrap(),
            2
        );
        assert_eq!(&out[..2], &[11, -10]);
        assert_eq!(
            decode_spectral_tuple(11, &mut br, books, &mut out).unwrap(),
            2
        );
        assert_eq!(&out[..2], &[-42, 300]);
    }

    #[test]
    fn fast_imdct_matches_naive_and_sine_kbd_windows_satisfy_princen_bradley() {
        for n in [256usize, 2048usize] {
            let m = n / 2;
            let spec: Vec<f64> = (0..m).map(|k| ((k as f64) * 0.29).sin() * 1.5).collect();
            let fast = aac_imdct(&spec);
            assert_eq!(fast.len(), n);
            let scale = 2.0 / (n as f64);
            let mut max_err = 0.0f64;
            for j in (0..n).step_by(if n == 2048 { 17 } else { 1 }) {
                let mut naive = 0.0f64;
                for (k, &xk) in spec.iter().enumerate() {
                    let ang = (2.0 * PI / (n as f64))
                        * ((j as f64) + 0.5 + (n as f64) / 4.0)
                        * ((k as f64) + 0.5);
                    naive += xk * ang.cos();
                }
                naive *= scale;
                max_err = max_err.max((fast[j] - naive).abs());
            }
            assert!(max_err < 1e-10, "IMDCT mismatch N={n}: max_err={max_err}");

            for shape in [0u8, 1u8] {
                let win = build_aac_window(n, shape);
                assert_eq!(win.len(), n);
                for i in 0..m {
                    let pb = win[i] * win[i] + win[i + m] * win[i + m];
                    assert!(
                        (pb - 1.0).abs() < 1e-12,
                        "Princen-Bradley failed n={n} shape={shape} i={i}: {pb}"
                    );
                }
            }
        }
    }

    #[test]
    fn synthetic_aac_lc_mono_stereo_ms_and_short_window_decode_correctly() {
        // 1. Mono 48kHz SCE with DSE + FIL skip, bin k=18 (~445 Hz tone: (18+0.5)*48000/2048 = 433.6 Hz).
        let asc_mono = AudioSpecificConfig::from_params(48_000, 1).unwrap();
        let mut dec_mono = AacDecoder::new(asc_mono);
        let blk_mono = build_synthetic_aac_raw_block(false, false, 180, 18, 25, true);
        let _ = dec_mono.decode_raw_data_block_f64(&blk_mono).unwrap();
        let pcm_mono = dec_mono.decode_raw_data_block_f64(&blk_mono).unwrap();
        assert_eq!(pcm_mono.len(), 1024);
        assert!(pcm_mono.iter().all(|v| v.is_finite()));
        assert!(pcm_mono.iter().any(|v| v.abs() > 0.01));

        // Verify dominant frequency near 434 Hz
        let mut best_hz = 0;
        let mut best_mag = -1.0f64;
        for hz in (250..=700).step_by(10) {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (n, &s) in pcm_mono.iter().enumerate() {
                let ang = 2.0 * PI * f64::from(hz) * (n as f64) / 48_000.0;
                re += s * ang.cos();
                im += s * ang.sin();
            }
            let mag = re * re + im * im;
            if mag > best_mag {
                best_mag = mag;
                best_hz = hz;
            }
        }
        assert!(
            (380..=490).contains(&best_hz),
            "expected ~434 Hz tone, got {best_hz} Hz"
        );

        // 2. Stereo 48kHz CPE M/S (Side=0 => L == R) + short-window sequence
        let asc_st = AudioSpecificConfig::from_params(48_000, 2).unwrap();
        let mut dec_st = AacDecoder::new(asc_st);
        let blk_long = build_synthetic_aac_raw_block(true, false, 175, 10, 20, false);
        let blk_short = build_synthetic_aac_raw_block(true, true, 165, 2, 12, false);
        let out_l = dec_st.decode_raw_data_block_f32(&blk_long).unwrap();
        let out_s = dec_st.decode_raw_data_block_f32(&blk_short).unwrap();
        assert_eq!(out_l.len(), 1024 * 2);
        assert_eq!(out_s.len(), 1024 * 2);
        for pair in out_l.chunks_exact(2).chain(out_s.chunks_exact(2)) {
            assert!(pair[0].is_finite() && pair[1].is_finite());
            assert!((pair[0] - pair[1]).abs() < 1e-5, "M/S must yield L == R");
        }
        assert!(out_l.iter().any(|v| v.abs() > 0.01));
        assert!(out_s.iter().any(|v| v.abs() > 0.01));

        // Clamped i16/i32 helpers
        let i16_vals = aac_f64_to_i16(&[-1.5, 0.5, 1.5]);
        assert_eq!(i16_vals, [-32_768, 16_384, 32_767]);
        let i32_vals = aac_f64_to_i32(&[-1.5, 0.0, 1.5]);
        assert_eq!(i32_vals, [i32::MIN, 0, i32::MAX]);
    }

    #[test]
    fn malformed_and_truncated_aac_inputs_fail_safely_with_zero_panics() {
        let asc = AudioSpecificConfig::from_params(48_000, 2).unwrap();
        let mut dec = AacDecoder::new(asc);
        assert!(dec.decode_raw_data_block_f64(&[]).is_err());
        assert!(dec.decode_raw_data_block_f64(&[0x00]).is_err());
        assert!(dec
            .decode_raw_data_block_f64(&[0x21, 0x10, 0x04, 0x60])
            .is_err());
        assert!(AudioSpecificConfig::parse(&[]).is_err());
        assert!(AudioSpecificConfig::parse(&[0x11]).is_err());
        assert!(AdtsFrameHeader::parse(&[0xFF, 0xF1, 0x50]).is_err());
        assert!(AdtsFrameHeader::parse(&[0xFF, 0xFB, 0x90, 0x00, 0x00, 0x00, 0x00]).is_err());
        assert!(parse_adts_aac(b"ID3\x03\x00\x00\x00\x00\x00\x10bad").is_err());
    }

    #[test]
    fn tns_pns_intensity_stereo_pulse_long_start_stop_and_mp4_esds() {
        // 1. Mono SCE with pulse_data + TNS + LONG_START_SEQUENCE -> LONG_STOP_SEQUENCE
        let asc1 = AudioSpecificConfig::from_params(48_000, 1).unwrap();
        let mut dec1 = AacDecoder::new(asc1);

        let build_seq_frame = |seq: u8, with_pulse_tns: bool| -> Vec<u8> {
            let mut bw = AacBitWriter::new();
            bw.write_bits(u32::from(ID_SCE), 3);
            bw.write_bits(0, 4);
            bw.write_bits(175, 8); // global_gain
            bw.write_bits(0, 1); // reserved
            bw.write_bits(u32::from(seq), 2);
            bw.write_bits(1, 1); // KBD window
            bw.write_bits(2, 6); // max_sfb = 2 (bins 0..8)
            bw.write_bits(0, 1); // predictor = 0
            bw.write_bits(11, 4); // HCB 11
            bw.write_bits(2, 5); // sect_len = 2
            write_hcb_sf(&mut bw, 0);
            write_hcb_sf(&mut bw, 0);
            if with_pulse_tns {
                bw.write_bits(1, 1); // pulse_present = 1
                bw.write_bits(0, 2); // 1 pulse
                bw.write_bits(0, 6); // start_sfb = 0
                bw.write_bits(4, 5); // offset = 4 -> bin 4
                bw.write_bits(3, 4); // amp = 3
                bw.write_bits(1, 1); // tns_present = 1
                bw.write_bits(1, 2); // n_filt = 1
                bw.write_bits(1, 1); // coef_res = 4-bit
                bw.write_bits(2, 6); // length = 2 bands
                bw.write_bits(2, 5); // order = 2
                bw.write_bits(0, 1); // direction = 0
                bw.write_bits(0, 1); // coef_compress = 0
                bw.write_bits(2, 4); // refl[0]
                bw.write_bits(0xE, 4); // refl[1] (-2 in 4-bit two's complement)
            } else {
                bw.write_bits(0, 1);
                bw.write_bits(0, 1);
            }
            bw.write_bits(0, 1); // gain_control = 0
            for _b in 0..4 {
                write_hcb_tuple(&mut bw, 11, &[4, 0]);
            }
            bw.write_bits(u32::from(ID_END), 3);
            bw.finish()
        };

        let f_start = build_seq_frame(LONG_START_SEQUENCE, true);
        let f_stop = build_seq_frame(LONG_STOP_SEQUENCE, false);
        let out_start = dec1.decode_raw_data_block_f64(&f_start).unwrap();
        let out_stop = dec1.decode_raw_data_block_f64(&f_stop).unwrap();
        assert_eq!(out_start.len(), 1024);
        assert_eq!(out_stop.len(), 1024);
        assert!(out_start.iter().all(|v| v.is_finite()));
        assert!(out_stop.iter().all(|v| v.is_finite()));
        assert!(out_start.iter().any(|v| v.abs() > 1e-4));
        assert!(out_stop.iter().any(|v| v.abs() > 1e-4));

        // 2. CPE with PNS (NOISE_HCB=13) in band 0 and Intensity Stereo (INTENSITY_HCB=15) in band 1
        let asc2 = AudioSpecificConfig::from_params(48_000, 2).unwrap();
        let mut dec2 = AacDecoder::new(asc2);
        let mut bw = AacBitWriter::new();
        bw.write_bits(u32::from(ID_CPE), 3);
        bw.write_bits(0, 4);
        bw.write_bits(1, 1); // common_window = 1
        bw.write_bits(0, 1); // reserved
        bw.write_bits(u32::from(ONLY_LONG_SEQUENCE), 2);
        bw.write_bits(0, 1); // Sine
        bw.write_bits(2, 6); // max_sfb = 2
        bw.write_bits(0, 1); // predictor = 0
        bw.write_bits(1, 2); // ms_mask_present = 1
        bw.write_bits(1, 1); // ms_used[0][0] = 1 (shared PNS!)
        bw.write_bits(0, 1); // ms_used[0][1] = 0 (IS sign not inverted)

        // Left channel: band 0 = NOISE_HCB (13), band 1 = HCB 11
        bw.write_bits(160, 8);
        bw.write_bits(u32::from(NOISE_HCB), 4);
        bw.write_bits(1, 5);
        bw.write_bits(11, 4);
        bw.write_bits(1, 5);
        bw.write_bits(256, 9); // noise_pcm_flag dpcm = 0 -> noise_energy = 70
        write_hcb_sf(&mut bw, 0);
        bw.write_bits(0, 1); // pulse
        bw.write_bits(0, 1); // tns
        bw.write_bits(0, 1); // gain_control
        write_hcb_tuple(&mut bw, 11, &[12, 0]);
        write_hcb_tuple(&mut bw, 11, &[0, 0]);

        // Right channel: band 0 = NOISE_HCB (13), band 1 = INTENSITY_HCB (15)
        bw.write_bits(160, 8);
        bw.write_bits(u32::from(NOISE_HCB), 4);
        bw.write_bits(1, 5);
        bw.write_bits(u32::from(INTENSITY_HCB), 4);
        bw.write_bits(1, 5);
        bw.write_bits(256, 9); // noise_energy = 70
        write_hcb_sf(&mut bw, 4); // is_pos = 4 -> scale = 0.5^(0.25*4) = 0.5
        bw.write_bits(0, 1); // pulse
        bw.write_bits(0, 1); // tns
        bw.write_bits(0, 1); // gain_control

        bw.write_bits(u32::from(ID_END), 3);
        let cpe_blk = bw.finish();
        let out_cpe = dec2.decode_raw_data_block_f64(&cpe_blk).unwrap();
        assert_eq!(out_cpe.len(), 1024 * 2);
        assert!(out_cpe.iter().all(|v| v.is_finite()));
        assert!(out_cpe.iter().any(|v| v.abs() > 1e-4));

        // 3. MP4 esds extraction helper
        let mp4_box = |tag: &[u8; 4], payload: &[u8]| -> Vec<u8> {
            let mut b = Vec::with_capacity(8 + payload.len());
            b.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
            b.extend_from_slice(tag);
            b.extend_from_slice(payload);
            b
        };
        let esds_payload = vec![
            0, 0, 0, 0, // FullBox
            0x03, 22, 0x00, 0x01, 0x00, // ES_Descriptor (3 + 19 = 22)
            0x04, 17, 0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, // DecoderConfig (13 + 4 = 17)
            0x05, 2, 0x12, 0x10, // DecoderSpecificInfo: 44100 Hz stereo AAC-LC
        ];
        let esds = mp4_box(b"esds", &esds_payload);
        let mut mp4a_payload = vec![0u8; 28];
        mp4a_payload.extend_from_slice(&esds);
        let mp4a = mp4_box(b"mp4a", &mp4a_payload);
        let mut stsd_payload = vec![0u8; 8];
        stsd_payload[4..8].copy_from_slice(&1u32.to_be_bytes());
        stsd_payload.extend_from_slice(&mp4a);
        let stbl = mp4_box(b"stbl", &mp4_box(b"stsd", &stsd_payload));
        let minf = mp4_box(b"minf", &stbl);
        let mut hdlr_p = vec![0u8; 16];
        hdlr_p[8..12].copy_from_slice(b"soun");
        let mut mdia_p = mp4_box(b"hdlr", &hdlr_p);
        mdia_p.extend_from_slice(&minf);
        let trak = mp4_box(b"trak", &mp4_box(b"mdia", &mdia_p));
        let moov = mp4_box(b"moov", &trak);
        let extracted = extract_mp4_aac_configs(&moov);
        assert_eq!(extracted, vec![Some(vec![0x12, 0x10])]);

        // Malformed truncated esds must return None without panicking.
        let bad_esds_payload = vec![
            0, 0, 0, 0, 0x03, 19, 0x00, 0x01, 0x00, 0x04, 15, 0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0x05, 2, 0x12, 0x10,
        ];
        let mut bad_mp4a = vec![0u8; 28];
        bad_mp4a.extend_from_slice(&mp4_box(b"esds", &bad_esds_payload));
        let mut bad_stsd = vec![0u8; 8];
        bad_stsd[4..8].copy_from_slice(&1u32.to_be_bytes());
        bad_stsd.extend_from_slice(&mp4_box(b"mp4a", &bad_mp4a));
        let mut bad_mdia = mp4_box(b"hdlr", &hdlr_p);
        bad_mdia.extend_from_slice(&mp4_box(
            b"minf",
            &mp4_box(b"stbl", &mp4_box(b"stsd", &bad_stsd)),
        ));
        let bad_moov = mp4_box(b"moov", &mp4_box(b"trak", &mp4_box(b"mdia", &bad_mdia)));
        assert_eq!(extract_mp4_aac_configs(&bad_moov), vec![None]);
    }

    #[test]
    fn aac_seek_and_header_overflow_guards() {
        let block = build_synthetic_aac_raw_block(false, false, 160, 4, 10, false);
        let frame = encode_adts_frame(4, 1, true, &block);
        let parsed = parse_adts_aac(&frame).expect("valid single adts frame");
        assert_eq!(parsed.seek_frame(-1), 0);
        assert_eq!(parsed.seek_frame(i64::MIN), 0);
        assert_eq!(parsed.seek_frame(0), 0);
        assert_eq!(parsed.seek_frame(i64::MAX), parsed.frames.len());

        // Non-synchsafe ID3v2 and invalid version bytes stop safely at offset 0.
        assert_eq!(skip_id3v2_prefix(b"ID3\xFF\x00\x00\x00\x00\x00\x01x"), 0);
        assert_eq!(skip_id3v2_prefix(b"ID3\x03\x00\x00\x80\x00\x00\x01x"), 0);

        // ADTS header with frame_length < header_bytes (CRC absent => 7, frame_length = 4).
        let mut short_adts = frame[..7].to_vec();
        short_adts[3] &= 0xFC;
        short_adts[4] = 0;
        short_adts[5] = (short_adts[5] & 0x1F) | (4 << 5);
        assert!(AdtsFrameHeader::parse(&short_adts).is_err());

        // Invalid codebook 0 rejected cleanly.
        let books = aac_codebooks();
        let mut br = AacBitReader::new(&[0u8; 4]);
        let mut out = [0i32; 4];
        assert!(decode_spectral_tuple(0, &mut br, books, &mut out).is_err());
        assert!(decode_spectral_tuple(12, &mut br, books, &mut out).is_err());

        // Out-of-bounds frame index in decode_adts_aac_frame / decode_mp4_aac_sample fails cleanly.
        let mut bad_parsed = parsed.clone();
        bad_parsed.frames[0].raw_offset = usize::MAX - 4;
        bad_parsed.frames[0].raw_size = 16;
        let mut cache = None;
        assert!(decode_adts_aac_frame(&bad_parsed, 0, AacOutputFormat::Pcm16, &mut cache).is_err());

        let bad_smp = [DemuxedSample {
            offset: usize::MAX - 4,
            size: 16,
            timestamp_100ns: 0,
            duration_100ns: 0,
            is_keyframe: true,
        }];
        let mut mp4_cache = None;
        assert!(decode_mp4_aac_sample(
            &[0u8; 8],
            &bad_smp,
            0,
            &parsed.config,
            AacOutputFormat::Pcm16,
            &mut mp4_cache
        )
        .is_err());
    }

    #[test]
    fn aac_malformed_fuzz_1000_iterations_no_panic() {
        let mut state = 0xAAC0_0705_1234_5678u64;
        let mut next_u64 = || {
            let mut x = state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            state = x;
            x
        };

        let seed_mono = build_synthetic_aac_raw_block(false, false, 160, 6, 8, false);
        let seed_stereo = build_synthetic_aac_raw_block(true, false, 160, 6, 8, false);
        let seed_adts = encode_adts_frame(4, 1, true, &seed_mono);
        let asc_mono = AudioSpecificConfig::from_params(48_000, 1).unwrap();
        let asc_stereo = AudioSpecificConfig::from_params(48_000, 2).unwrap();

        for i in 0..1000usize {
            let mut buf = match i % 4 {
                0 => seed_mono.clone(),
                1 => seed_stereo.clone(),
                2 => seed_adts.clone(),
                _ => {
                    let len = (next_u64() as usize) % 96;
                    let mut v = vec![0u8; len];
                    for b in &mut v {
                        *b = (next_u64() & 0xFF) as u8;
                    }
                    v
                }
            };
            if !buf.is_empty() {
                let flips = 1 + ((next_u64() as usize) % 6);
                for _ in 0..flips {
                    let idx = (next_u64() as usize) % buf.len();
                    buf[idx] ^= (next_u64() & 0xFF) as u8;
                }
                if (next_u64() & 3) == 0 {
                    let new_len = (next_u64() as usize) % buf.len();
                    buf.truncate(new_len);
                }
            }

            let _ = AudioSpecificConfig::parse(&buf);
            let _ = parse_aac_user_data(&buf);
            let _ = AdtsFrameHeader::parse(&buf);
            let _ = is_adts_aac_bytes(&buf);
            let _ = parse_adts_aac(&buf);
            let _ = extract_mp4_aac_configs(&buf);

            let mut dec = AacDecoder::new(if i % 2 == 0 {
                asc_mono.clone()
            } else {
                asc_stereo.clone()
            });
            if let Ok(samples) = dec.decode_raw_data_block_f64(&buf) {
                assert!(samples.iter().all(|s| s.is_finite()));
            }
        }
    }
}
