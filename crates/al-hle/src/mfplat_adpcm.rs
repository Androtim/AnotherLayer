//! Pure-Rust compressed RIFF/WAVE audio decoders for Media Foundation `IMFSourceReader`:
//! ITU-T G.711 A-law (`0x0006`), ITU-T G.711 mu-law (`0x0007`),
//! Microsoft ADPCM (`0x0002`), and IMA / DVI ADPCM (`0x0011`).
//!
//! Written strictly from public specifications using Rust `std` only.

use crate::d3d12_com::{Guid, S_OK};
use crate::mfplat_com::{
    MfAttributesStore, MF_AUDIO_FORMAT_FLOAT, MF_AUDIO_FORMAT_PCM, MF_E_INVALIDMEDIATYPE,
    MF_E_TOPO_CODEC_NOT_FOUND, MF_E_UNSUPPORTED_BYTESTREAM_TYPE, MF_MAX_BUFFER_BYTES,
    MF_MEDIA_TYPE_AUDIO, MF_MT_ALL_SAMPLES_INDEPENDENT, MF_MT_AUDIO_AVG_BYTES_PER_SECOND,
    MF_MT_AUDIO_BITS_PER_SAMPLE, MF_MT_AUDIO_BLOCK_ALIGNMENT, MF_MT_AUDIO_CHANNEL_MASK,
    MF_MT_AUDIO_NUM_CHANNELS, MF_MT_AUDIO_SAMPLES_PER_SECOND, MF_MT_COMPRESSED,
    MF_MT_FIXED_SIZE_SAMPLES, MF_MT_MAJOR_TYPE, MF_MT_SAMPLE_SIZE, MF_MT_SUBTYPE,
};
use std::sync::Arc;

/// RIFF/WAVE `wFormatTag` for Microsoft ADPCM (`0x0002`).
pub const WAVE_FORMAT_MS_ADPCM: u16 = 0x0002;
/// RIFF/WAVE `wFormatTag` for ITU-T G.711 A-law (`0x0006`).
pub const WAVE_FORMAT_ALAW: u16 = 0x0006;
/// RIFF/WAVE `wFormatTag` for ITU-T G.711 mu-law (`0x0007`).
pub const WAVE_FORMAT_MULAW: u16 = 0x0007;
/// RIFF/WAVE `wFormatTag` for IMA / DVI ADPCM (`0x0011`).
pub const WAVE_FORMAT_IMA_ADPCM: u16 = 0x0011;

/// `MFAudioFormat` GUID for Microsoft ADPCM (`00000002-0000-0010-8000-00aa00389b71`).
pub const MF_AUDIO_FORMAT_MS_ADPCM: Guid = Guid::new(
    0x0000_0002,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);
/// `MFAudioFormat` GUID for ITU-T G.711 A-law (`00000006-0000-0010-8000-00aa00389b71`).
pub const MF_AUDIO_FORMAT_ALAW: Guid = Guid::new(
    0x0000_0006,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);
/// `MFAudioFormat` GUID for ITU-T G.711 mu-law (`00000007-0000-0010-8000-00aa00389b71`).
pub const MF_AUDIO_FORMAT_MULAW: Guid = Guid::new(
    0x0000_0007,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);
/// `MFAudioFormat` GUID for IMA / DVI ADPCM (`00000011-0000-0010-8000-00aa00389b71`).
pub const MF_AUDIO_FORMAT_IMA_ADPCM: Guid = Guid::new(
    0x0000_0011,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);

/// Standard 7 Microsoft ADPCM predictor coefficient pairs (8.8 fixed point).
pub const MS_ADPCM_STANDARD_COEFS: [(i16, i16); 7] = [
    (256, 0),
    (512, -256),
    (0, 0),
    (192, 64),
    (240, 0),
    (460, -208),
    (392, -232),
];

const MS_ADPCM_ADAPTATION_TABLE: [i32; 16] = [
    230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230,
];

const IMA_INDEX_TABLE: [i8; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

const IMA_STEP_TABLE: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];

const G711_SEG_END: [i32; 8] = [0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF, 0x3FFF, 0x7FFF];
const G711_ULAW_BIAS: i32 = 0x84;
const G711_ULAW_CLIP: i32 = 32635;

const MAX_MS_ADPCM_COEFS: usize = 256;

/// Decodes one ITU-T G.711 A-law byte into signed 16-bit linear PCM.
#[must_use]
pub const fn alaw_to_pcm16(a_val: u8) -> i16 {
    let a = a_val ^ 0x55;
    let mut t = ((a & 0x0F) as i32) << 4;
    let seg = ((a & 0x70) >> 4) as i32;
    match seg {
        0 => t += 8,
        1 => t += 0x108,
        _ => {
            t += 0x108;
            t <<= seg - 1;
        }
    }
    if (a & 0x80) != 0 {
        t as i16
    } else {
        (-t) as i16
    }
}

/// Encodes one signed 16-bit linear PCM sample into ITU-T G.711 A-law.
#[must_use]
pub const fn pcm16_to_alaw(pcm_val: i16) -> u8 {
    let mut pcm = pcm_val as i32;
    let mask: u8 = if pcm >= 0 {
        0xD5
    } else {
        pcm = -pcm - 8;
        if pcm < 0 {
            pcm = 0;
        }
        0x55
    };
    let mut seg = 0usize;
    while seg < 8 && pcm > G711_SEG_END[seg] {
        seg += 1;
    }
    if seg >= 8 {
        0x7F ^ mask
    } else {
        let mut aval = (seg as u8) << 4;
        let shift = if seg < 2 { 4 } else { seg + 3 };
        aval |= ((pcm >> shift) & 0x0F) as u8;
        aval ^ mask
    }
}

/// Decodes one ITU-T G.711 mu-law byte into signed 16-bit linear PCM.
#[must_use]
pub const fn mulaw_to_pcm16(u_val: u8) -> i16 {
    let u = !u_val;
    let mut t = (((u & 0x0F) as i32) << 3) + G711_ULAW_BIAS;
    t <<= ((u & 0x70) >> 4) as i32;
    if (u & 0x80) != 0 {
        (G711_ULAW_BIAS - t) as i16
    } else {
        (t - G711_ULAW_BIAS) as i16
    }
}

/// Encodes one signed 16-bit linear PCM sample into ITU-T G.711 mu-law.
#[must_use]
pub const fn pcm16_to_mulaw(pcm_val: i16) -> u8 {
    let mut pcm = pcm_val as i32;
    let mask: u8 = if pcm < 0 {
        pcm = -pcm;
        0x7F
    } else {
        0xFF
    };
    if pcm > G711_ULAW_CLIP {
        pcm = G711_ULAW_CLIP;
    }
    pcm += G711_ULAW_BIAS;
    let mut seg = 0usize;
    while seg < 8 && pcm > G711_SEG_END[seg] {
        seg += 1;
    }
    if seg >= 8 {
        0x7F ^ mask
    } else {
        let uval = ((seg as u8) << 4) | (((pcm >> (seg + 3)) & 0x0F) as u8);
        uval ^ mask
    }
}

/// Decodes a single Microsoft ADPCM (`0x0002`) block (mono or stereo) into interleaved `i16` samples.
///
/// Emits `iSamp2` first, `iSamp1` second, and then high-nibble-first 4-bit ADPCM samples up to
/// `samples_per_block` frames (or as many complete frames as `block` holds if truncated).
pub fn decode_ms_adpcm_block(
    block: &[u8],
    channels: u16,
    samples_per_block: usize,
    coefs: &[(i16, i16)],
    out: &mut Vec<i16>,
) -> Result<(), i32> {
    let ch = usize::from(channels);
    if !matches!(ch, 1 | 2) || samples_per_block < 2 || coefs.is_empty() {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let header_bytes = 7 * ch;
    if block.len() < header_bytes {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut coef_pair = [(0i16, 0i16); 2];
    let mut delta = [0i32; 2];
    let mut samp1 = [0i16; 2];
    let mut samp2 = [0i16; 2];

    for (c, cp) in coef_pair.iter_mut().enumerate().take(ch) {
        let pred = usize::from(block[c]);
        *cp = coefs.get(pred).copied().unwrap_or(coefs[0]);
    }
    for (c, d) in delta.iter_mut().enumerate().take(ch) {
        let off = ch + c * 2;
        *d = i32::from(i16::from_le_bytes([block[off], block[off + 1]])).max(16);
    }
    for (c, s1) in samp1.iter_mut().enumerate().take(ch) {
        let off = ch * 3 + c * 2;
        *s1 = i16::from_le_bytes([block[off], block[off + 1]]);
    }
    for (c, s2) in samp2.iter_mut().enumerate().take(ch) {
        let off = ch * 5 + c * 2;
        *s2 = i16::from_le_bytes([block[off], block[off + 1]]);
    }

    let payload = &block[header_bytes..];
    let max_nibbles = payload.len().saturating_mul(2);
    let max_frames = 2usize.saturating_add(max_nibbles / ch);
    let target_frames = samples_per_block.min(max_frames);
    let total_samples = target_frames
        .checked_mul(ch)
        .ok_or(crate::d3d12_com::E_OUTOFMEMORY)?;
    if out.len().saturating_add(total_samples).saturating_mul(2) > MF_MAX_BUFFER_BYTES {
        return Err(crate::d3d12_com::E_OUTOFMEMORY);
    }
    out.reserve(total_samples);

    // Frame 0 = iSamp2, Frame 1 = iSamp1.
    out.extend_from_slice(&samp2[..ch]);
    out.extend_from_slice(&samp1[..ch]);

    let step_nibble = |c: usize,
                       nibble: u8,
                       samp1: &mut [i16; 2],
                       samp2: &mut [i16; 2],
                       delta: &mut [i32; 2]|
     -> i16 {
        let (c1, c2) = coef_pair[c];
        let predictor =
            (i64::from(samp1[c]) * i64::from(c1) + i64::from(samp2[c]) * i64::from(c2)) / 256;
        let signed_err = if nibble >= 8 {
            i64::from(nibble) - 16
        } else {
            i64::from(nibble)
        };
        let next = (predictor + signed_err * i64::from(delta[c]))
            .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
        samp2[c] = samp1[c];
        samp1[c] = next;
        let next_delta =
            (i64::from(MS_ADPCM_ADAPTATION_TABLE[usize::from(nibble)]) * i64::from(delta[c])) >> 8;
        delta[c] = next_delta.clamp(16, i64::from(i32::MAX)) as i32;
        next
    };

    let mut emitted_frames = 2usize;
    if ch == 1 {
        for &byte in payload {
            if emitted_frames >= target_frames {
                break;
            }
            out.push(step_nibble(
                0,
                byte >> 4,
                &mut samp1,
                &mut samp2,
                &mut delta,
            ));
            emitted_frames += 1;
            if emitted_frames >= target_frames {
                break;
            }
            out.push(step_nibble(
                0,
                byte & 0x0F,
                &mut samp1,
                &mut samp2,
                &mut delta,
            ));
            emitted_frames += 1;
        }
    } else {
        for &byte in payload {
            if emitted_frames >= target_frames {
                break;
            }
            out.push(step_nibble(
                0,
                byte >> 4,
                &mut samp1,
                &mut samp2,
                &mut delta,
            ));
            out.push(step_nibble(
                1,
                byte & 0x0F,
                &mut samp1,
                &mut samp2,
                &mut delta,
            ));
            emitted_frames += 1;
        }
    }

    Ok(())
}

#[inline]
fn decode_ima_nibble(nibble: u8, predictor: &mut i32, step_index: &mut u8) -> i16 {
    let step = IMA_STEP_TABLE[usize::from(*step_index)];
    let mut diff = step >> 3;
    if (nibble & 4) != 0 {
        diff += step;
    }
    if (nibble & 2) != 0 {
        diff += step >> 1;
    }
    if (nibble & 1) != 0 {
        diff += step >> 2;
    }
    if (nibble & 8) != 0 {
        *predictor -= diff;
    } else {
        *predictor += diff;
    }
    *predictor = (*predictor).clamp(i32::from(i16::MIN), i32::from(i16::MAX));
    *step_index =
        ((*step_index as i32) + i32::from(IMA_INDEX_TABLE[usize::from(nibble)])).clamp(0, 88) as u8;
    *predictor as i16
}

/// Decodes a single IMA / DVI ADPCM (`0x0011`) block (mono or stereo, 4-byte interleaved chunks
/// per channel) into interleaved `i16` samples.
pub fn decode_ima_adpcm_block(
    block: &[u8],
    channels: u16,
    samples_per_block: usize,
    out: &mut Vec<i16>,
) -> Result<(), i32> {
    let ch = usize::from(channels);
    if !matches!(ch, 1 | 2) || samples_per_block == 0 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    let header_bytes = 4 * ch;
    if block.len() < header_bytes {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut predictor = [0i32; 2];
    let mut step_index = [0u8; 2];
    for c in 0..ch {
        let off = c * 4;
        predictor[c] = i32::from(i16::from_le_bytes([block[off], block[off + 1]]));
        step_index[c] = block[off + 2].min(88);
    }

    let payload = &block[header_bytes..];
    let chunk_stride = 4 * ch;
    let complete_chunks = payload.len() / chunk_stride;
    let max_frames = 1usize.saturating_add(complete_chunks.saturating_mul(8));
    let target_frames = samples_per_block.min(max_frames);
    let total_samples = target_frames
        .checked_mul(ch)
        .ok_or(crate::d3d12_com::E_OUTOFMEMORY)?;
    if out.len().saturating_add(total_samples).saturating_mul(2) > MF_MAX_BUFFER_BYTES {
        return Err(crate::d3d12_com::E_OUTOFMEMORY);
    }
    out.reserve(total_samples);

    // Frame 0 comes directly from the block header initial predictors.
    for &p in &predictor[..ch] {
        out.push(p as i16);
    }

    let mut emitted_frames = 1usize;
    let mut ch_samples = [[0i16; 8]; 2];
    for chunk in payload.chunks_exact(chunk_stride) {
        if emitted_frames >= target_frames {
            break;
        }
        for c in 0..ch {
            let word = &chunk[c * 4..(c + 1) * 4];
            for (byte_idx, &b) in word.iter().enumerate() {
                ch_samples[c][byte_idx * 2] =
                    decode_ima_nibble(b & 0x0F, &mut predictor[c], &mut step_index[c]);
                ch_samples[c][byte_idx * 2 + 1] =
                    decode_ima_nibble(b >> 4, &mut predictor[c], &mut step_index[c]);
            }
        }
        let take = 8usize.min(target_frames - emitted_frames);
        for s in 0..take {
            for ch_buf in &ch_samples[..ch] {
                out.push(ch_buf[s]);
            }
        }
        emitted_frames += take;
    }

    Ok(())
}

/// Requested uncompressed PCM16 or IEEE Float32 output format for compressed WAV decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompressedWavOutputFormat {
    #[default]
    Pcm16,
    Float32,
}

impl CompressedWavOutputFormat {
    /// Output bits per sample (`16` or `32`).
    #[must_use]
    pub const fn bits_per_sample(self) -> u16 {
        match self {
            Self::Pcm16 => 16,
            Self::Float32 => 32,
        }
    }

    /// Media Foundation audio subtype GUID (`MFAudioFormat_PCM` or `MFAudioFormat_Float`).
    #[must_use]
    pub const fn subtype_guid(self) -> Guid {
        match self {
            Self::Pcm16 => MF_AUDIO_FORMAT_PCM,
            Self::Float32 => MF_AUDIO_FORMAT_FLOAT,
        }
    }

    /// Validates an incoming `SetCurrentMediaType` attribute store.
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

/// Decoded compressed WAV codec metadata.
#[derive(Debug, Clone)]
pub enum CompressedWavCodec {
    Alaw,
    Mulaw,
    MsAdpcm {
        samples_per_block: usize,
        coefs: Vec<(i16, i16)>,
    },
    ImaAdpcm {
        samples_per_block: usize,
    },
}

impl CompressedWavCodec {
    /// Native Media Foundation audio subtype GUID for this compressed WAV format.
    #[must_use]
    pub const fn native_subtype_guid(&self) -> Guid {
        match self {
            Self::Alaw => MF_AUDIO_FORMAT_ALAW,
            Self::Mulaw => MF_AUDIO_FORMAT_MULAW,
            Self::MsAdpcm { .. } => MF_AUDIO_FORMAT_MS_ADPCM,
            Self::ImaAdpcm { .. } => MF_AUDIO_FORMAT_IMA_ADPCM,
        }
    }

    /// Samples per block (`1` for G.711, `wSamplesPerBlock` for ADPCM).
    #[must_use]
    pub const fn samples_per_block(&self) -> usize {
        match *self {
            Self::Alaw | Self::Mulaw => 1,
            Self::MsAdpcm {
                samples_per_block, ..
            }
            | Self::ImaAdpcm { samples_per_block } => samples_per_block,
        }
    }
}

/// Parsed compressed RIFF/WAVE source (`0x0002`, `0x0006`, `0x0007`, `0x0011`)
/// supporting block-aligned 100ns seeking and PCM16 / Float32 output decoding.
#[derive(Debug, Clone)]
pub struct ParsedCompressedWav {
    pub codec: CompressedWavCodec,
    pub channels: u16,
    pub sample_rate: u32,
    pub block_align: u16,
    pub avg_bytes_per_sec: u32,
    pub native_bits_per_sample: u16,
    pub data: Arc<Vec<u8>>,
    pub num_blocks: usize,
    pub total_frames: usize,
}

fn channel_mask_for(channels: u16) -> u32 {
    match channels {
        1 => 0x0000_0004,
        2 => 0x0000_0003,
        3 => 0x0000_0007,
        4 => 0x0000_0033,
        5 => 0x0000_0037,
        6 => 0x0000_003F,
        7 => 0x0000_013F,
        8 => 0x0000_063F,
        _ => 0,
    }
}

fn encode_samples(samples: &[i16], out_fmt: CompressedWavOutputFormat) -> Vec<u8> {
    match out_fmt {
        CompressedWavOutputFormat::Pcm16 => {
            let mut out = Vec::with_capacity(samples.len() * 2);
            for &s in samples {
                out.extend_from_slice(&s.to_le_bytes());
            }
            out
        }
        CompressedWavOutputFormat::Float32 => {
            let mut out = Vec::with_capacity(samples.len() * 4);
            for &s in samples {
                let f = (f32::from(s) / 32768.0).clamp(-1.0, 1.0);
                out.extend_from_slice(&f.to_le_bytes());
            }
            out
        }
    }
}

/// Single decoded chunk/block returned by [`ParsedCompressedWav::read_decoded_chunk`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedWavChunk {
    pub data: Vec<u8>,
    pub timestamp_100ns: i64,
    pub duration_100ns: i64,
    pub next_cursor: usize,
}

impl ParsedCompressedWav {
    /// Parses compressed RIFF/WAVE `fmt ` and `data` chunk payloads (plus optional `fact` sample count).
    pub fn parse_chunks(
        format_tag: u16,
        fmt: &[u8],
        data: &[u8],
        fact_samples: Option<u32>,
    ) -> Result<Self, i32> {
        if fmt.len() < 16 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if data.len() > MF_MAX_BUFFER_BYTES {
            return Err(crate::d3d12_com::E_OUTOFMEMORY);
        }
        let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
        let sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
        let avg_bytes_per_sec = u32::from_le_bytes([fmt[8], fmt[9], fmt[10], fmt[11]]);
        let block_align = u16::from_le_bytes([fmt[12], fmt[13]]);
        let bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);

        if sample_rate == 0 || block_align == 0 {
            return Err(MF_E_INVALIDMEDIATYPE);
        }

        let codec = match format_tag {
            WAVE_FORMAT_ALAW | WAVE_FORMAT_MULAW => {
                if !(1..=8).contains(&channels) {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                if bits_per_sample != 8 || block_align != channels {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                if format_tag == WAVE_FORMAT_ALAW {
                    CompressedWavCodec::Alaw
                } else {
                    CompressedWavCodec::Mulaw
                }
            }
            WAVE_FORMAT_MS_ADPCM => {
                if !matches!(channels, 1 | 2) || bits_per_sample != 4 {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                let header_bytes = 7 * usize::from(channels);
                if usize::from(block_align) < header_bytes {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                if fmt.len() < 22 {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                let samples_per_block = usize::from(u16::from_le_bytes([fmt[18], fmt[19]]));
                let num_coef = usize::from(u16::from_le_bytes([fmt[20], fmt[21]]));
                if samples_per_block < 2 || num_coef == 0 || num_coef > MAX_MS_ADPCM_COEFS {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                let max_per_block = 2usize.saturating_add(
                    ((usize::from(block_align) - header_bytes).saturating_mul(2))
                        / usize::from(channels),
                );
                let samples_per_block = samples_per_block.min(max_per_block);
                let coef_bytes = num_coef.saturating_mul(4);
                let required_len = 22usize
                    .checked_add(coef_bytes)
                    .ok_or(MF_E_INVALIDMEDIATYPE)?;
                if fmt.len() < required_len {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                let mut coefs = Vec::with_capacity(num_coef);
                for i in 0..num_coef {
                    let off = 22 + i * 4;
                    let c1 = i16::from_le_bytes([fmt[off], fmt[off + 1]]);
                    let c2 = i16::from_le_bytes([fmt[off + 2], fmt[off + 3]]);
                    coefs.push((c1, c2));
                }
                CompressedWavCodec::MsAdpcm {
                    samples_per_block,
                    coefs,
                }
            }
            WAVE_FORMAT_IMA_ADPCM => {
                if !matches!(channels, 1 | 2) || bits_per_sample != 4 {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                let header_bytes = 4 * usize::from(channels);
                if usize::from(block_align) < header_bytes {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                let max_per_block = 1usize.saturating_add(
                    ((usize::from(block_align) - header_bytes) / (4 * usize::from(channels))) * 8,
                );
                let samples_per_block = if fmt.len() >= 20 {
                    let spb = usize::from(u16::from_le_bytes([fmt[18], fmt[19]]));
                    if spb == 0 {
                        max_per_block
                    } else {
                        spb.min(max_per_block)
                    }
                } else {
                    max_per_block
                };
                if samples_per_block == 0 {
                    return Err(MF_E_INVALIDMEDIATYPE);
                }
                CompressedWavCodec::ImaAdpcm { samples_per_block }
            }
            _ => return Err(MF_E_TOPO_CODEC_NOT_FOUND),
        };

        let align_usize = usize::from(block_align);
        let (num_blocks, raw_total_frames) = match &codec {
            CompressedWavCodec::Alaw | CompressedWavCodec::Mulaw => {
                let frames = data.len() / align_usize;
                (frames, frames)
            }
            CompressedWavCodec::MsAdpcm {
                samples_per_block, ..
            } => {
                let header_bytes = 7 * usize::from(channels);
                let full_blocks = data.len() / align_usize;
                let rem = data.len() % align_usize;
                let mut total = full_blocks.saturating_mul(*samples_per_block);
                let mut blocks = full_blocks;
                if rem >= header_bytes {
                    let tail_frames = (2usize
                        + ((rem - header_bytes).saturating_mul(2)) / usize::from(channels))
                    .min(*samples_per_block);
                    total = total.saturating_add(tail_frames);
                    blocks += 1;
                }
                (blocks, total)
            }
            CompressedWavCodec::ImaAdpcm { samples_per_block } => {
                let header_bytes = 4 * usize::from(channels);
                let chunk_stride = 4 * usize::from(channels);
                let full_blocks = data.len() / align_usize;
                let rem = data.len() % align_usize;
                let mut total = full_blocks.saturating_mul(*samples_per_block);
                let mut blocks = full_blocks;
                if rem >= header_bytes {
                    let tail_chunks = (rem - header_bytes) / chunk_stride;
                    let tail_frames =
                        (1usize + tail_chunks.saturating_mul(8)).min(*samples_per_block);
                    total = total.saturating_add(tail_frames);
                    blocks += 1;
                }
                (blocks, total)
            }
        };

        let total_frames = match fact_samples {
            Some(fact) if fact > 0 => raw_total_frames.min(fact as usize),
            _ => raw_total_frames,
        };
        let effective_blocks = match &codec {
            CompressedWavCodec::Alaw | CompressedWavCodec::Mulaw => total_frames,
            CompressedWavCodec::MsAdpcm {
                samples_per_block, ..
            }
            | CompressedWavCodec::ImaAdpcm { samples_per_block } => {
                if total_frames == 0 {
                    0
                } else {
                    num_blocks.min(total_frames.div_ceil(*samples_per_block))
                }
            }
        };
        let max_pcm_bytes = total_frames
            .saturating_mul(usize::from(channels))
            .saturating_mul(2);
        if max_pcm_bytes > MF_MAX_BUFFER_BYTES {
            return Err(crate::d3d12_com::E_OUTOFMEMORY);
        }

        let computed_avg = if avg_bytes_per_sec > 0 {
            avg_bytes_per_sec
        } else {
            sample_rate.saturating_mul(u32::from(block_align))
        };

        Ok(Self {
            codec,
            channels,
            sample_rate,
            block_align,
            avg_bytes_per_sec: computed_avg,
            native_bits_per_sample: bits_per_sample,
            data: Arc::new(data.to_vec()),
            num_blocks: effective_blocks,
            total_frames,
        })
    }

    /// Total stream duration in 100-nanosecond units.
    #[must_use]
    pub fn duration_100ns(&self) -> u64 {
        if self.sample_rate == 0 {
            return 0;
        }
        ((self.total_frames as u128 * 10_000_000u128) / u128::from(self.sample_rate))
            .min(u64::MAX as u128) as u64
    }

    /// Populates an `IMFMediaType` store with the native compressed WAV format.
    pub fn populate_native_media_type(&self, store: &MfAttributesStore) -> i32 {
        let spb = self.codec.samples_per_block();
        let all_independent = u32::from(spb <= 1);
        for result in [
            store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
            store.set_guid(MF_MT_SUBTYPE, self.codec.native_subtype_guid()),
            store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(self.channels)),
            store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, self.sample_rate),
            store.set_u32(
                MF_MT_AUDIO_BITS_PER_SAMPLE,
                u32::from(self.native_bits_per_sample),
            ),
            store.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, u32::from(self.block_align)),
            store.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, self.avg_bytes_per_sec),
            store.set_u32(MF_MT_COMPRESSED, 1),
            store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, all_independent),
            store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, u32::from(spb <= 1)),
            store.set_u32(MF_MT_SAMPLE_SIZE, u32::from(self.block_align)),
        ] {
            if result != S_OK {
                return result;
            }
        }
        let mask = channel_mask_for(self.channels);
        if mask != 0 {
            let hr = store.set_u32(MF_MT_AUDIO_CHANNEL_MASK, mask);
            if hr != S_OK {
                return hr;
            }
        }
        S_OK
    }

    /// Populates an `IMFMediaType` store with the decoded PCM16 or Float32 output format.
    pub fn populate_output_media_type(
        &self,
        store: &MfAttributesStore,
        out_fmt: CompressedWavOutputFormat,
    ) -> i32 {
        let bps = out_fmt.bits_per_sample();
        let out_align = self.channels.saturating_mul(bps / 8);
        let out_avg = self.sample_rate.saturating_mul(u32::from(out_align));
        for result in [
            store.set_guid(MF_MT_MAJOR_TYPE, MF_MEDIA_TYPE_AUDIO),
            store.set_guid(MF_MT_SUBTYPE, out_fmt.subtype_guid()),
            store.set_u32(MF_MT_AUDIO_NUM_CHANNELS, u32::from(self.channels)),
            store.set_u32(MF_MT_AUDIO_SAMPLES_PER_SECOND, self.sample_rate),
            store.set_u32(MF_MT_AUDIO_BITS_PER_SAMPLE, u32::from(bps)),
            store.set_u32(MF_MT_AUDIO_BLOCK_ALIGNMENT, u32::from(out_align)),
            store.set_u32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, out_avg),
            store.set_u32(MF_MT_COMPRESSED, 0),
            store.set_u32(MF_MT_ALL_SAMPLES_INDEPENDENT, 1),
            store.set_u32(MF_MT_FIXED_SIZE_SAMPLES, 1),
            store.set_u32(MF_MT_SAMPLE_SIZE, u32::from(out_align)),
        ] {
            if result != S_OK {
                return result;
            }
        }
        let mask = channel_mask_for(self.channels);
        if mask != 0 {
            let hr = store.set_u32(MF_MT_AUDIO_CHANNEL_MASK, mask);
            if hr != S_OK {
                return hr;
            }
        }
        S_OK
    }

    /// Computes the cursor (frame index for G.711, block index for ADPCM) for `pos_100ns`.
    #[must_use]
    pub fn seek_cursor(&self, pos_100ns: i64) -> usize {
        if pos_100ns <= 0 {
            return 0;
        }
        let target_frame = ((pos_100ns as u128 * u128::from(self.sample_rate)) / 10_000_000u128)
            .min(usize::MAX as u128) as usize;
        if target_frame >= self.total_frames {
            return self.num_blocks;
        }
        match &self.codec {
            CompressedWavCodec::Alaw | CompressedWavCodec::Mulaw => {
                target_frame.min(self.num_blocks)
            }
            CompressedWavCodec::MsAdpcm {
                samples_per_block, ..
            }
            | CompressedWavCodec::ImaAdpcm { samples_per_block } => {
                if *samples_per_block == 0 {
                    return self.num_blocks;
                }
                (target_frame / *samples_per_block).min(self.num_blocks)
            }
        }
    }

    /// Returns the 100-nanosecond timestamp of the next sample at `cursor`, or `None` at EOS.
    #[must_use]
    pub fn sample_timestamp_100ns(&self, cursor: usize) -> Option<i64> {
        if cursor >= self.num_blocks || self.sample_rate == 0 {
            return None;
        }
        let start_frame = match &self.codec {
            CompressedWavCodec::Alaw | CompressedWavCodec::Mulaw => cursor,
            CompressedWavCodec::MsAdpcm {
                samples_per_block, ..
            }
            | CompressedWavCodec::ImaAdpcm { samples_per_block } => {
                cursor.checked_mul(*samples_per_block)?
            }
        };
        if start_frame >= self.total_frames {
            return None;
        }
        Some(
            ((start_frame as u128 * 10_000_000u128) / u128::from(self.sample_rate))
                .min(i64::MAX as u128) as i64,
        )
    }

    /// Decodes the next chunk or ADPCM block starting at `cursor`.
    ///
    /// Returns `Ok(None)` at EOS.
    pub fn read_decoded_chunk(
        &self,
        cursor: usize,
        chunk_frames: usize,
        out_fmt: CompressedWavOutputFormat,
    ) -> Result<Option<DecodedWavChunk>, i32> {
        if cursor >= self.num_blocks {
            return Ok(None);
        }
        if self.sample_rate == 0 || self.channels == 0 || self.block_align == 0 {
            return Err(MF_E_INVALIDMEDIATYPE);
        }
        let align = usize::from(self.block_align);
        let ch = usize::from(self.channels);
        match &self.codec {
            CompressedWavCodec::Alaw | CompressedWavCodec::Mulaw => {
                let remaining = self.total_frames.saturating_sub(cursor);
                if remaining == 0 {
                    return Ok(None);
                }
                let take_frames = remaining.min(chunk_frames.max(1));
                let byte_start = cursor
                    .checked_mul(align)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let byte_len = take_frames
                    .checked_mul(align)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let byte_end = byte_start
                    .checked_add(byte_len)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let slice = self
                    .data
                    .get(byte_start..byte_end)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let mut pcm = Vec::with_capacity(slice.len());
                if matches!(self.codec, CompressedWavCodec::Alaw) {
                    for &b in slice {
                        pcm.push(alaw_to_pcm16(b));
                    }
                } else {
                    for &b in slice {
                        pcm.push(mulaw_to_pcm16(b));
                    }
                }
                let ts = ((cursor as u128 * 10_000_000u128) / u128::from(self.sample_rate))
                    .min(i64::MAX as u128) as i64;
                let dur = ((take_frames as u128 * 10_000_000u128) / u128::from(self.sample_rate))
                    .min(i64::MAX as u128) as i64;
                Ok(Some(DecodedWavChunk {
                    data: encode_samples(&pcm, out_fmt),
                    timestamp_100ns: ts,
                    duration_100ns: dur,
                    next_cursor: cursor + take_frames,
                }))
            }
            CompressedWavCodec::MsAdpcm {
                samples_per_block,
                coefs,
            } => {
                let start_frame = cursor
                    .checked_mul(*samples_per_block)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let remaining_frames = self.total_frames.saturating_sub(start_frame);
                if remaining_frames == 0 {
                    return Ok(None);
                }
                let block_start = cursor
                    .checked_mul(align)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let block_end = block_start.saturating_add(align).min(self.data.len());
                let block_slice = self
                    .data
                    .get(block_start..block_end)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let target_frames = (*samples_per_block).min(remaining_frames);
                let decode_frames = target_frames.max(2);
                let mut pcm = Vec::new();
                decode_ms_adpcm_block(block_slice, self.channels, decode_frames, coefs, &mut pcm)?;
                pcm.truncate(target_frames.saturating_mul(ch));
                let frames_decoded = pcm.len() / ch;
                let ts = ((start_frame as u128 * 10_000_000u128) / u128::from(self.sample_rate))
                    .min(i64::MAX as u128) as i64;
                let dur = ((frames_decoded as u128 * 10_000_000u128) / u128::from(self.sample_rate))
                    .min(i64::MAX as u128) as i64;
                Ok(Some(DecodedWavChunk {
                    data: encode_samples(&pcm, out_fmt),
                    timestamp_100ns: ts,
                    duration_100ns: dur,
                    next_cursor: cursor + 1,
                }))
            }
            CompressedWavCodec::ImaAdpcm { samples_per_block } => {
                let start_frame = cursor
                    .checked_mul(*samples_per_block)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let remaining_frames = self.total_frames.saturating_sub(start_frame);
                if remaining_frames == 0 {
                    return Ok(None);
                }
                let block_start = cursor
                    .checked_mul(align)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let block_end = block_start.saturating_add(align).min(self.data.len());
                let block_slice = self
                    .data
                    .get(block_start..block_end)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                let target_frames = (*samples_per_block).min(remaining_frames);
                let mut pcm = Vec::new();
                decode_ima_adpcm_block(block_slice, self.channels, target_frames, &mut pcm)?;
                let frames_decoded = pcm.len() / ch;
                let ts = ((start_frame as u128 * 10_000_000u128) / u128::from(self.sample_rate))
                    .min(i64::MAX as u128) as i64;
                let dur = ((frames_decoded as u128 * 10_000_000u128) / u128::from(self.sample_rate))
                    .min(i64::MAX as u128) as i64;
                Ok(Some(DecodedWavChunk {
                    data: encode_samples(&pcm, out_fmt),
                    timestamp_100ns: ts,
                    duration_100ns: dur,
                    next_cursor: cursor + 1,
                }))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mfplat_com::{
        MfComObject, MfPlatformState, MfPropVariant, MF_MT_MAJOR_TYPE,
        MF_SOURCE_READERF_ENDOFSTREAM, MF_SOURCE_READER_FIRST_AUDIO_STREAM, VT_I8,
    };
    use std::ptr;

    unsafe fn vslot<T: Copy>(obj: *mut MfComObject, idx: usize) -> T {
        let vtbl = *(*obj).lp_vtbl.cast::<*const usize>();
        let _ = vtbl;
        let slot = *((*obj).lp_vtbl).add(idx);
        std::mem::transmute_copy(&slot)
    }

    type FnRelease = unsafe extern "win64" fn(*mut MfComObject) -> u32;
    type FnGetGuid = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut Guid) -> i32;
    type FnGetU32 = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *mut u32) -> i32;
    type FnSetGuid = unsafe extern "win64" fn(*mut MfComObject, *const Guid, *const Guid) -> i32;
    type FnSetU32 = unsafe extern "win64" fn(*mut MfComObject, *const Guid, u32) -> i32;
    type FnSrGetNatMt =
        unsafe extern "win64" fn(*mut MfComObject, u32, u32, *mut *mut MfComObject) -> i32;
    type FnSrGetCurMt =
        unsafe extern "win64" fn(*mut MfComObject, u32, *mut *mut MfComObject) -> i32;
    type FnSrSetCurMt =
        unsafe extern "win64" fn(*mut MfComObject, u32, *mut u32, *mut MfComObject) -> i32;
    type FnSrSetCurPos =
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
    type FnSmpToContig = unsafe extern "win64" fn(*mut MfComObject, *mut *mut MfComObject) -> i32;

    fn build_wav_with_chunks(
        fmt_chunk: &[u8],
        data_chunk: &[u8],
        fact_samples: Option<u32>,
    ) -> Vec<u8> {
        let fact_len = if fact_samples.is_some() { 12 } else { 0 };
        let data_pad = data_chunk.len() & 1;
        let fmt_pad = fmt_chunk.len() & 1;
        let riff_size =
            4 + 8 + fmt_chunk.len() + fmt_pad + fact_len + 8 + data_chunk.len() + data_pad;
        let mut out = Vec::with_capacity(8 + riff_size);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(riff_size as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&(fmt_chunk.len() as u32).to_le_bytes());
        out.extend_from_slice(fmt_chunk);
        if fmt_pad != 0 {
            out.push(0);
        }
        if let Some(samples) = fact_samples {
            out.extend_from_slice(b"fact");
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&samples.to_le_bytes());
        }
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data_chunk.len() as u32).to_le_bytes());
        out.extend_from_slice(data_chunk);
        if data_pad != 0 {
            out.push(0);
        }
        out
    }

    fn encode_ms_adpcm_mono_block(
        samples: &[i16],
        pred: u8,
        coef: (i16, i16),
        delta_init: i16,
    ) -> Vec<u8> {
        assert!(samples.len() >= 2);
        let mut samp2 = samples[0];
        let mut samp1 = samples[1];
        let mut delta = i32::from(delta_init).max(16);
        let mut block = Vec::new();
        block.push(pred);
        block.extend_from_slice(&(delta as i16).to_le_bytes());
        block.extend_from_slice(&samp1.to_le_bytes());
        block.extend_from_slice(&samp2.to_le_bytes());

        let mut nibbles = Vec::new();
        for &target in &samples[2..] {
            let prediction =
                (i64::from(samp1) * i64::from(coef.0) + i64::from(samp2) * i64::from(coef.1)) / 256;
            let err = i64::from(target) - prediction;
            let mut q = if err >= 0 {
                (err + i64::from(delta) / 2) / i64::from(delta)
            } else {
                (err - i64::from(delta) / 2) / i64::from(delta)
            };
            q = q.clamp(-8, 7);
            let nib = if q < 0 { (q + 16) as u8 } else { q as u8 };
            let decoded = (prediction + q * i64::from(delta))
                .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
            samp2 = samp1;
            samp1 = decoded;
            delta = ((MS_ADPCM_ADAPTATION_TABLE[usize::from(nib)] * delta) >> 8).max(16);
            nibbles.push(nib);
        }
        for pair in nibbles.chunks(2) {
            let hi = pair[0];
            let lo = *pair.get(1).unwrap_or(&0);
            block.push((hi << 4) | lo);
        }
        block
    }

    fn encode_ima_adpcm_nibble(sample: i16, predictor: &mut i32, step_index: &mut u8) -> u8 {
        let step = IMA_STEP_TABLE[usize::from(*step_index)];
        let mut diff = i32::from(sample) - *predictor;
        let mut nibble = 0u8;
        if diff < 0 {
            nibble = 8;
            diff = -diff;
        }
        let mut temp_step = step;
        if diff >= temp_step {
            nibble |= 4;
            diff -= temp_step;
        }
        temp_step >>= 1;
        if diff >= temp_step {
            nibble |= 2;
            diff -= temp_step;
        }
        temp_step >>= 1;
        if diff >= temp_step {
            nibble |= 1;
        }
        let _ = decode_ima_nibble(nibble, predictor, step_index);
        nibble
    }

    #[test]
    fn g711_alaw_and_mulaw_round_trip_silence_and_sign_symmetry() {
        // Silence codes.
        assert_eq!(alaw_to_pcm16(0xD5), 8);
        assert_eq!(alaw_to_pcm16(0x55), -8);
        assert_eq!(mulaw_to_pcm16(0xFF), 0);
        assert_eq!(mulaw_to_pcm16(0x7F), 0);

        // Exact 256-code bijection/sign symmetry for A-law.
        for code in 0u8..=255u8 {
            let pcm = alaw_to_pcm16(code);
            let sym = alaw_to_pcm16(code ^ 0x80);
            assert_eq!(pcm, -sym, "A-law sign symmetry failed for 0x{code:02X}");
            assert_eq!(
                pcm16_to_alaw(pcm),
                code,
                "A-law round-trip failed for 0x{code:02X}"
            );
        }

        // Exact sign symmetry and round-trip for mu-law (both 0x7F and 0xFF decode to 0).
        for code in 0u8..=255u8 {
            let pcm = mulaw_to_pcm16(code);
            let sym = mulaw_to_pcm16(code ^ 0x80);
            assert_eq!(pcm, -sym, "mu-law sign symmetry failed for 0x{code:02X}");
            let re = pcm16_to_mulaw(pcm);
            if code == 0x7F {
                assert_eq!(re, 0xFF);
            } else {
                assert_eq!(re, code, "mu-law round-trip failed for 0x{code:02X}");
            }
        }

        // Clamping/monotonicity on extremes.
        assert_eq!(pcm16_to_mulaw(i16::MAX), 0x80);
        assert_eq!(pcm16_to_mulaw(i16::MIN), 0x00);
        assert_eq!(pcm16_to_alaw(i16::MAX), 0xAA);
        assert_eq!(pcm16_to_alaw(i16::MIN), 0x2A);
    }

    #[test]
    fn ms_adpcm_mono_stereo_custom_coefs_and_clamping() {
        // Mono block with custom coefficient pair at index 7 (e.g. (320, -64)) + clamping test.
        let mut coefs = MS_ADPCM_STANDARD_COEFS.to_vec();
        coefs.push((320, -64));
        let input = [0i16, 400, 900, 1450, 2000, 2500, 2900, 3100];
        let block = encode_ms_adpcm_mono_block(&input, 7, coefs[7], 128);
        let mut decoded = Vec::new();
        decode_ms_adpcm_block(&block, 1, input.len(), &coefs, &mut decoded).expect("decode mono");
        assert_eq!(decoded.len(), input.len());
        assert_eq!(decoded[0], input[0]);
        assert_eq!(decoded[1], input[1]);
        for (a, b) in input.iter().zip(decoded.iter()) {
            assert!((i32::from(*a) - i32::from(*b)).abs() < 400);
        }

        // Verify i16 clamping with extreme predictor + error delta.
        let clamp_block = [
            0u8, // pred = 0 (256, 0)
            0xFF, 0x7F, // delta = 32767
            0xFF, 0x7F, // iSamp1 = 32767
            0xFF, 0x7F, // iSamp2 = 32767
            0x78, // hi=7 (+7*delta -> saturate i16::MAX), lo=8 (-8*delta -> saturate i16::MIN)
        ];
        let mut clamped = Vec::new();
        decode_ms_adpcm_block(&clamp_block, 1, 4, &MS_ADPCM_STANDARD_COEFS, &mut clamped)
            .expect("decode clamp");
        assert_eq!(clamped, vec![32767, 32767, i16::MAX, i16::MIN]);

        // Stereo block: header = 14 bytes (2x bPredictor, 2x iDelta, 2x iSamp1, 2x iSamp2).
        let stereo_block = [
            0u8, 2u8, // predictors L=0 (256,0), R=2 (0,0)
            16, 0, 16, 0, // deltas L=16, R=16
            100, 0, 0x9C, 0xFF, // samp1 L=100, R=-100
            50, 0, 0xCE, 0xFF, // samp2 L=50, R=-50
            0x1F, // frame 2: L=+1 -> 100+16=116, R=0xF (-1) -> 0 - 16 = -16
            0x2E, // frame 3: L=+2 -> 116+2*16=148, R=0xE (-2) -> 0 - 2*16 = -32
        ];
        let mut stereo_out = Vec::new();
        decode_ms_adpcm_block(
            &stereo_block,
            2,
            4,
            &MS_ADPCM_STANDARD_COEFS,
            &mut stereo_out,
        )
        .expect("decode stereo");
        assert_eq!(stereo_out, vec![50, -50, 100, -100, 116, -16, 148, -32]);
    }

    #[test]
    fn ima_adpcm_mono_stereo_and_clamping() {
        // Mono IMA block: 4-byte header + 4-byte chunk (9 samples total).
        let mut pred = 0i32;
        let mut idx = 35u8;
        let wave: [i16; 9] = [0, 300, 700, 1200, 1800, 1500, 900, 200, -500];
        let mut nibs = [0u8; 8];
        for (i, &s) in wave[1..].iter().enumerate() {
            nibs[i] = encode_ima_adpcm_nibble(s, &mut pred, &mut idx);
        }
        let mut block = vec![0, 0, 35, 0];
        for pair in nibs.chunks_exact(2) {
            block.push((pair[0] & 0x0F) | ((pair[1] & 0x0F) << 4));
        }
        let mut decoded = Vec::new();
        decode_ima_adpcm_block(&block, 1, 9, &mut decoded).expect("decode ima mono");
        assert_eq!(decoded.len(), 9);
        assert_eq!(decoded[0], 0);
        for (a, b) in wave.iter().zip(decoded.iter()) {
            assert!((i32::from(*a) - i32::from(*b)).abs() < 300);
        }

        // Stereo IMA block: 8-byte header + 8-byte interleaved chunk (4 bytes L, 4 bytes R).
        let mut stereo_block = Vec::new();
        stereo_block.extend_from_slice(&1000i16.to_le_bytes()); // L pred=1000
        stereo_block.push(20); // L idx=20 (step=50)
        stereo_block.push(0);
        stereo_block.extend_from_slice(&(-1000i16).to_le_bytes()); // R pred=-1000
        stereo_block.push(20); // R idx=20 (step=50)
        stereo_block.push(0);
        // 4 bytes L: all 0x00 (8 positive min-diff nibbles), 4 bytes R: all 0x88 (8 negative min-diff nibbles)
        stereo_block.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        stereo_block.extend_from_slice(&[0x88, 0x88, 0x88, 0x88]);
        let mut stereo_out = Vec::new();
        decode_ima_adpcm_block(&stereo_block, 2, 9, &mut stereo_out).expect("decode ima stereo");
        assert_eq!(stereo_out.len(), 18);
        assert_eq!((stereo_out[0], stereo_out[1]), (1000, -1000));
        // Frame 1: L increases by 50>>3 = 6 -> 1006, R decreases by 6 -> -1006.
        assert_eq!((stereo_out[2], stereo_out[3]), (1006, -1006));

        // Clamping test at step_index = 88 (step = 32767).
        let clamp_ima = [
            0xFF, 0x7F, 88, 0, // pred=32767, idx=88
            0x87, 0x00, 0x00,
            0x00, // nibble 0 = 7 (+diff -> clamped MAX), nibble 1 = 8 (-diff -> <0)
        ];
        let mut ima_clamped = Vec::new();
        decode_ima_adpcm_block(&clamp_ima, 1, 3, &mut ima_clamped).expect("decode ima clamp");
        assert_eq!(ima_clamped[0], 32767);
        assert_eq!(ima_clamped[1], i16::MAX);
    }

    #[test]
    fn source_reader_compressed_wav_g711_adpcm_seek_and_float_output() {
        let platform = MfPlatformState::new();

        // 1. G.711 mu-law 8-channel / stereo test at 8kHz with SetCurrentMediaType to Float32.
        let ulaw_samples = [0i16, 4000, -4000, 12000, -12000, 20000, -20000, 0];
        let ulaw_bytes: Vec<u8> = ulaw_samples.iter().map(|&s| pcm16_to_mulaw(s)).collect();
        let mut fmt_ulaw = Vec::new();
        fmt_ulaw.extend_from_slice(&WAVE_FORMAT_MULAW.to_le_bytes());
        fmt_ulaw.extend_from_slice(&2u16.to_le_bytes()); // stereo
        fmt_ulaw.extend_from_slice(&8_000u32.to_le_bytes());
        fmt_ulaw.extend_from_slice(&16_000u32.to_le_bytes());
        fmt_ulaw.extend_from_slice(&2u16.to_le_bytes()); // block_align = channels * 1
        fmt_ulaw.extend_from_slice(&8u16.to_le_bytes());
        let wav_ulaw = build_wav_with_chunks(&fmt_ulaw, &ulaw_bytes, None);

        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                platform.create_source_reader_from_bytes(wav_ulaw, &mut sr),
                S_OK
            );
            let get_nat: FnSrGetNatMt = vslot(sr, 5);
            let get_cur: FnSrGetCurMt = vslot(sr, 6);
            let set_cur: FnSrSetCurMt = vslot(sr, 7);
            let set_pos: FnSrSetCurPos = vslot(sr, 8);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let rel: FnRelease = vslot(sr, 2);

            let mut nat_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                get_nat(sr, MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, &mut nat_mt),
                S_OK
            );
            let mt_get_g: FnGetGuid = vslot(nat_mt, 10);
            let mt_get_u32: FnGetU32 = vslot(nat_mt, 7);
            let mt_rel: FnRelease = vslot(nat_mt, 2);
            let mut sub = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(mt_get_g(nat_mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_AUDIO_FORMAT_MULAW);
            assert_eq!(mt_rel(nat_mt), 0);

            // Switch to Float32 output and seek to frame 2 (2500 us = 25000 * 100ns).
            let mut fmt_req: *mut MfComObject = ptr::null_mut();
            assert_eq!(platform.create_media_type(&mut fmt_req), S_OK);
            let set_g: FnSetGuid = vslot(fmt_req, 24);
            let set_u32: FnSetU32 = vslot(fmt_req, 21);
            assert_eq!(
                set_g(fmt_req, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO),
                S_OK
            );
            assert_eq!(set_g(fmt_req, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_FLOAT), S_OK);
            assert_eq!(set_u32(fmt_req, &MF_MT_AUDIO_BITS_PER_SAMPLE, 32), S_OK);
            assert_eq!(set_cur(sr, 0, ptr::null_mut(), fmt_req), S_OK);
            assert_eq!(mt_rel(fmt_req), 0);

            let mut cur_mt: *mut MfComObject = ptr::null_mut();
            assert_eq!(get_cur(sr, 0, &mut cur_mt), S_OK);
            assert_eq!(mt_get_g(cur_mt, &MF_MT_SUBTYPE, &mut sub), S_OK);
            assert_eq!(sub, MF_AUDIO_FORMAT_FLOAT);
            let mut bps = 0u32;
            assert_eq!(
                mt_get_u32(cur_mt, &MF_MT_AUDIO_BITS_PER_SAMPLE, &mut bps),
                S_OK
            );
            assert_eq!(bps, 32);
            assert_eq!(mt_rel(cur_mt), 0);

            let pos_var = MfPropVariant {
                vt: VT_I8,
                w_reserved1: 0,
                w_reserved2: 0,
                w_reserved3: 0,
                payload: [2_500, 0], // 0.25 ms at 8 kHz = frame 2
            };
            assert_eq!(set_pos(sr, ptr::null(), &pos_var), S_OK);

            let mut flags = 0u32;
            let mut ts = -1i64;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            assert_eq!(flags, 0);
            assert_eq!(ts, 2_500);
            let smp_to_contig: FnSmpToContig = vslot(smp, 41);
            let smp_rel: FnRelease = vslot(smp, 2);
            let mut buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf), S_OK);
            let bytes = (*buf).as_media_buffer().unwrap().read_bytes();
            // Remaining 2 stereo frames = 4 floats = 16 bytes.
            assert_eq!(bytes.len(), 16);
            let f0 = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let expected0 = f32::from(mulaw_to_pcm16(ulaw_bytes[4])) / 32768.0;
            assert!((f0 - expected0).abs() < 1e-6);
            let buf_rel: FnRelease = vslot(buf, 2);
            assert_eq!(buf_rel(buf), 1);
            assert_eq!(smp_rel(smp), 0);
            assert_eq!(rel(sr), 0);
        }

        // 2. Multi-block MS-ADPCM with block-aligned 100ns seek and `fact` chunk trimming.
        let b0 = encode_ms_adpcm_mono_block(
            &[0, 100, 200, 300, 400, 500],
            0,
            MS_ADPCM_STANDARD_COEFS[0],
            16,
        );
        let b1 = encode_ms_adpcm_mono_block(
            &[1000, 1100, 1200, 1300, 1400, 1500],
            0,
            MS_ADPCM_STANDARD_COEFS[0],
            16,
        );
        assert_eq!(b0.len(), b1.len());
        let block_align = b0.len() as u16;
        let mut ms_data = Vec::new();
        ms_data.extend_from_slice(&b0);
        ms_data.extend_from_slice(&b1);

        let mut fmt_ms = Vec::new();
        fmt_ms.extend_from_slice(&WAVE_FORMAT_MS_ADPCM.to_le_bytes());
        fmt_ms.extend_from_slice(&1u16.to_le_bytes());
        fmt_ms.extend_from_slice(&10_000u32.to_le_bytes()); // 10 kHz -> 6 samples = 6000 * 100ns
        fmt_ms.extend_from_slice(&(10_000u32 * u32::from(block_align) / 6).to_le_bytes());
        fmt_ms.extend_from_slice(&block_align.to_le_bytes());
        fmt_ms.extend_from_slice(&4u16.to_le_bytes());
        fmt_ms.extend_from_slice(&32u16.to_le_bytes()); // cbSize
        fmt_ms.extend_from_slice(&6u16.to_le_bytes()); // wSamplesPerBlock
        fmt_ms.extend_from_slice(&7u16.to_le_bytes()); // wNumCoef
        for &(c1, c2) in &MS_ADPCM_STANDARD_COEFS {
            fmt_ms.extend_from_slice(&c1.to_le_bytes());
            fmt_ms.extend_from_slice(&c2.to_le_bytes());
        }
        // `fact` trims total frames from 12 down to 10 (block 1 yields 4 frames instead of 6).
        let wav_ms = build_wav_with_chunks(&fmt_ms, &ms_data, Some(10));

        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                platform.create_source_reader_from_bytes(wav_ms, &mut sr),
                S_OK
            );
            let set_pos: FnSrSetCurPos = vslot(sr, 8);
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let rel: FnRelease = vslot(sr, 2);

            // Seek to 7000 * 100ns (frame 7, inside block 1 starting at frame 6 = 6000 * 100ns).
            let pos_var = MfPropVariant {
                vt: VT_I8,
                w_reserved1: 0,
                w_reserved2: 0,
                w_reserved3: 0,
                payload: [7000, 0],
            };
            assert_eq!(set_pos(sr, ptr::null(), &pos_var), S_OK);

            let mut flags = 0u32;
            let mut ts = -1i64;
            let mut smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut smp),
                S_OK
            );
            assert_eq!(flags, 0);
            assert_eq!(ts, 6000);
            let smp_to_contig: FnSmpToContig = vslot(smp, 41);
            let smp_rel: FnRelease = vslot(smp, 2);
            let mut buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf), S_OK);
            let bytes = (*buf).as_media_buffer().unwrap().read_bytes();
            assert_eq!(bytes.len(), 8); // 4 remaining PCM16 frames
            assert_eq!(i16::from_le_bytes([bytes[0], bytes[1]]), 1000);
            assert_eq!(i16::from_le_bytes([bytes[2], bytes[3]]), 1100);
            let buf_rel: FnRelease = vslot(buf, 2);
            assert_eq!(buf_rel(buf), 1);
            assert_eq!(smp_rel(smp), 0);

            // Next read returns EOS.
            let mut eos_smp: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                read_smp(sr, 0, 0, ptr::null_mut(), &mut flags, &mut ts, &mut eos_smp),
                S_OK
            );
            assert_eq!(flags, MF_SOURCE_READERF_ENDOFSTREAM);
            assert!(eos_smp.is_null());
            assert_eq!(rel(sr), 0);
        }

        // 3. Multi-channel G.711 A-law (6 channels) + IMA ADPCM mono via SourceReader.
        let alaw_wav_fmt = [
            WAVE_FORMAT_ALAW.to_le_bytes()[0],
            WAVE_FORMAT_ALAW.to_le_bytes()[1],
            6,
            0, // 6 channels
            0x80,
            0xBB,
            0,
            0, // 48000 Hz
            0,
            0,
            0,
            0,
            6,
            0, // block_align = 6
            8,
            0, // bits_per_sample = 8
        ];
        let alaw_data = [0xD5u8; 12]; // 2 frames of 6 channels
        let wav_alaw = build_wav_with_chunks(&alaw_wav_fmt, &alaw_data, None);
        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                platform.create_source_reader_from_bytes(wav_alaw, &mut sr),
                S_OK
            );
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let rel: FnRelease = vslot(sr, 2);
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
            let smp_to_contig: FnSmpToContig = vslot(smp, 41);
            let smp_rel: FnRelease = vslot(smp, 2);
            let mut buf: *mut MfComObject = ptr::null_mut();
            assert_eq!(smp_to_contig(smp, &mut buf), S_OK);
            let bytes = (*buf).as_media_buffer().unwrap().read_bytes();
            assert_eq!(bytes.len(), 24);
            assert_eq!(i16::from_le_bytes([bytes[0], bytes[1]]), 8);
            let buf_rel: FnRelease = vslot(buf, 2);
            assert_eq!(buf_rel(buf), 1);
            assert_eq!(smp_rel(smp), 0);
            assert_eq!(rel(sr), 0);
        }

        // 4. Malformed / truncated safety checks.
        // Truncated MS-ADPCM fmt chunk (missing coefs).
        let bad_ms_fmt = [
            2, 0, 1, 0, 0x40, 0x1F, 0, 0, 0, 0, 0, 0, 16, 0, 4, 0, 4, 0, 10, 0, 7, 0,
        ];
        let bad_wav = build_wav_with_chunks(&bad_ms_fmt, &[0u8; 16], None);
        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                platform.create_source_reader_from_bytes(bad_wav, &mut sr),
                MF_E_INVALIDMEDIATYPE
            );
            assert!(sr.is_null());
        }
        // Truncated block payload (< header size) yields 0 frames / immediate EOS without panic.
        let mut fmt_ima = Vec::new();
        fmt_ima.extend_from_slice(&WAVE_FORMAT_IMA_ADPCM.to_le_bytes());
        fmt_ima.extend_from_slice(&1u16.to_le_bytes());
        fmt_ima.extend_from_slice(&22_050u32.to_le_bytes());
        fmt_ima.extend_from_slice(&11_025u32.to_le_bytes());
        fmt_ima.extend_from_slice(&8u16.to_le_bytes());
        fmt_ima.extend_from_slice(&4u16.to_le_bytes());
        fmt_ima.extend_from_slice(&2u16.to_le_bytes());
        fmt_ima.extend_from_slice(&9u16.to_le_bytes());
        let trunc_ima = build_wav_with_chunks(&fmt_ima, &[1u8, 2u8], None);
        unsafe {
            let mut sr: *mut MfComObject = ptr::null_mut();
            assert_eq!(
                platform.create_source_reader_from_bytes(trunc_ima, &mut sr),
                S_OK
            );
            let read_smp: FnSrReadSample = vslot(sr, 9);
            let rel: FnRelease = vslot(sr, 2);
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
            assert_eq!(flags, MF_SOURCE_READERF_ENDOFSTREAM);
            assert!(smp.is_null());
            assert_eq!(rel(sr), 0);
        }
    }

    #[test]
    fn adpcm_edge_cases_and_delta_overflow_guards() {
        // 1. MS-ADPCM with 32 consecutive 0x8 nibbles (max adaptation factor 768/256 = 3x per nibble).
        // Previously overflowed i32 in debug mode when multiplying 768 * delta.
        let mut grow_block = vec![
            0xFFu8, // out-of-range predictor index -> clamped to coefs[0]
            0xFF, 0x7F, // delta = 32767
            0x00, 0x00, // samp1 = 0
            0x00, 0x00, // samp2 = 0
        ];
        grow_block.extend_from_slice(&[0x88u8; 16]);
        let mut out = Vec::new();
        decode_ms_adpcm_block(&grow_block, 1, 34, &MS_ADPCM_STANDARD_COEFS, &mut out)
            .expect("delta overflow guarded");
        assert_eq!(out.len(), 34);

        // 2. Reject invalid channels, zero samples_per_block, empty coefs, and short block headers.
        assert!(
            decode_ms_adpcm_block(&grow_block, 0, 4, &MS_ADPCM_STANDARD_COEFS, &mut out).is_err()
        );
        assert!(
            decode_ms_adpcm_block(&grow_block, 3, 4, &MS_ADPCM_STANDARD_COEFS, &mut out).is_err()
        );
        assert!(
            decode_ms_adpcm_block(&grow_block, 1, 1, &MS_ADPCM_STANDARD_COEFS, &mut out).is_err()
        );
        assert!(decode_ms_adpcm_block(&grow_block, 1, 4, &[], &mut out).is_err());
        assert!(
            decode_ms_adpcm_block(&[0u8; 6], 1, 4, &MS_ADPCM_STANDARD_COEFS, &mut out).is_err()
        );

        // 3. IMA-ADPCM step_index = 255 clamped to 88 and partial trailing chunk handled safely.
        let ima_block = [0x00u8, 0x00, 255, 0x00, 0x12, 0x34]; // partial chunk (< 4 bytes)
        let mut ima_out = Vec::new();
        decode_ima_adpcm_block(&ima_block, 1, 9, &mut ima_out).expect("clamped ima block");
        assert_eq!(ima_out, vec![0]);
        assert!(decode_ima_adpcm_block(&[0u8; 3], 1, 4, &mut ima_out).is_err());
        assert!(decode_ima_adpcm_block(&ima_block, 2, 4, &mut ima_out).is_err());

        // 4. Reject block_align == 0, num_coef == 0, and num_coef > MAX_MS_ADPCM_COEFS.
        let mut fmt_zero_align = [0u8; 16];
        fmt_zero_align[0..2].copy_from_slice(&WAVE_FORMAT_ALAW.to_le_bytes());
        fmt_zero_align[2..4].copy_from_slice(&1u16.to_le_bytes());
        fmt_zero_align[4..8].copy_from_slice(&8_000u32.to_le_bytes());
        fmt_zero_align[14..16].copy_from_slice(&8u16.to_le_bytes());
        assert!(ParsedCompressedWav::parse_chunks(
            WAVE_FORMAT_ALAW,
            &fmt_zero_align,
            &[0; 8],
            None
        )
        .is_err());

        let mut fmt_huge_coef = vec![0u8; 22];
        fmt_huge_coef[0..2].copy_from_slice(&WAVE_FORMAT_MS_ADPCM.to_le_bytes());
        fmt_huge_coef[2..4].copy_from_slice(&1u16.to_le_bytes());
        fmt_huge_coef[4..8].copy_from_slice(&8_000u32.to_le_bytes());
        fmt_huge_coef[12..14].copy_from_slice(&16u16.to_le_bytes());
        fmt_huge_coef[14..16].copy_from_slice(&4u16.to_le_bytes());
        fmt_huge_coef[18..20].copy_from_slice(&10u16.to_le_bytes());
        fmt_huge_coef[20..22].copy_from_slice(&257u16.to_le_bytes());
        assert!(ParsedCompressedWav::parse_chunks(
            WAVE_FORMAT_MS_ADPCM,
            &fmt_huge_coef,
            &[0; 16],
            None
        )
        .is_err());

        fmt_huge_coef[20..22].copy_from_slice(&0u16.to_le_bytes());
        assert!(ParsedCompressedWav::parse_chunks(
            WAVE_FORMAT_MS_ADPCM,
            &fmt_huge_coef,
            &[0; 16],
            None
        )
        .is_err());

        // 5. G.711 A-law / mu-law mismatched block_align rejected.
        let mut fmt_bad_alaw = fmt_zero_align;
        fmt_bad_alaw[12..14].copy_from_slice(&2u16.to_le_bytes());
        assert!(
            ParsedCompressedWav::parse_chunks(WAVE_FORMAT_ALAW, &fmt_bad_alaw, &[0; 8], None)
                .is_err()
        );
        assert!(
            ParsedCompressedWav::parse_chunks(WAVE_FORMAT_MULAW, &fmt_bad_alaw, &[0; 8], None)
                .is_err()
        );
    }

    #[test]
    fn adpcm_malformed_fuzz_1000_iterations_no_panic() {
        let mut state = 0xAD00_0705_CAFE_BABEu64;
        let mut next_u64 = || {
            let mut x = state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            state = x;
            x
        };
        let tags = [
            WAVE_FORMAT_MS_ADPCM,
            WAVE_FORMAT_ALAW,
            WAVE_FORMAT_MULAW,
            WAVE_FORMAT_IMA_ADPCM,
        ];

        for i in 0..1000usize {
            let fmt_len = (next_u64() as usize) % 64;
            let data_len = (next_u64() as usize) % 128;
            let mut fmt = vec![0u8; fmt_len];
            let mut data = vec![0u8; data_len];
            for b in &mut fmt {
                *b = (next_u64() & 0xFF) as u8;
            }
            for b in &mut data {
                *b = (next_u64() & 0xFF) as u8;
            }

            let tag = tags[i % tags.len()];
            let fact = if (i & 3) == 0 {
                Some((next_u64() & 0xFFFF_FFFF) as u32)
            } else {
                None
            };
            if let Ok(wav) = ParsedCompressedWav::parse_chunks(tag, &fmt, &data, fact) {
                let _ = wav.seek_cursor(-100);
                let _ = wav.seek_cursor(i64::MAX);
                let _ = wav.sample_timestamp_100ns(0);
                let _ = wav.read_decoded_chunk(0, 64, CompressedWavOutputFormat::Float32);
            }

            let ch = if (i & 1) == 0 { 1u16 } else { 2u16 };
            let spb = ((next_u64() as usize) % 256).saturating_add(1);
            let mut out = Vec::new();
            let _ = decode_ms_adpcm_block(&data, ch, spb, &MS_ADPCM_STANDARD_COEFS, &mut out);
            out.clear();
            let _ = decode_ima_adpcm_block(&data, ch, spb, &mut out);
        }
    }
}
