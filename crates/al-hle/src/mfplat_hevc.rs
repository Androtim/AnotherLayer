//! Built-from-scratch ITU-T Rec. H.265 / ISO/IEC 23008-2 Main Profile
//! (4:2:0 8-bit) video decoder.
//!
//! Part 1 scope: Annex B and MP4 `hvcC` framing, VPS/SPS/PPS/SliceHeader,
//! I/IDR/CRA slice CABAC decoding, CTU/CU/TU quadtree reconstruction,
//! all 35 Intra prediction modes with reference smoothing and boundary
//! filtering, flat and scaling-list dequantization, 4x4 DST and
//! 4x4/8x8/16x16/32x32 DCT-II integer inverse transforms, in-loop
//! deblocking filter, Sample Adaptive Offset (SAO), conformance window
//! cropping, and NV12/I420/BGRA32 output via `DecodedVideoFrame`.
//!
//! Written strictly from the public ITU-T Rec. H.265 and ISO/IEC 14496-15
//! specifications using Rust `std` only (zero external crates).
//
// Part 1 keeps this decoder standalone so it does not overlap with concurrent
// container/MFT wiring; Part 2 wires `IMFSourceReader` and `CLSID_AL_HEVC_DECODER_MFT`.
#![allow(dead_code)]

#[path = "mfplat_hevc_cabac.rs"]
mod cabac;
#[path = "mfplat_hevc_tables.rs"]
mod tables;

pub use super::DecodedVideoFrame;
use super::{
    split_annex_b_nals, split_length_prefixed_nals, MF_E_INVALIDMEDIATYPE,
    MF_E_UNSUPPORTED_BYTESTREAM_TYPE,
};
use cabac::{sig_coeff_ctx_idx, CabacContexts, HevcCabacDecoder};
use std::collections::BTreeMap;
use tables::{
    build_scan_order, dct_coeff, scan_2x2, scan_4x4, scan_diag_8x8, CHROMA_QP_TABLE,
    DEBLOCK_BETA_TABLE, DEBLOCK_TC_TABLE, DEFAULT_SCALING_LIST_4X4, DEFAULT_SCALING_LIST_8X8_INTER,
    DEFAULT_SCALING_LIST_8X8_INTRA, DST_4X4, INTRA_PRED_ANGLE, INV_ANGLE, LEVEL_SCALE,
    SAO_EDGE_IDX_TO_CAT, SAO_EO_OFFSETS,
};

const MAX_HEVC_WIDTH: u32 = 4096;
const MAX_HEVC_HEIGHT: u32 = 4096;
const MAX_VPS_COUNT: usize = 16;
const MAX_SPS_COUNT: usize = 16;
const MAX_PPS_COUNT: usize = 64;
const MAX_MP4_BOX_DEPTH: usize = 16;
const MAX_HEVC_NAL_BYTES: usize = 32 * 1024 * 1024;

// ITU-T H.265 Table 7-1 NAL unit types.
const NAL_TRAIL_N: u8 = 0;
const NAL_RASL_R: u8 = 9;
const NAL_BLA_W_LP: u8 = 16;
const NAL_IDR_W_RADL: u8 = 19;
const NAL_IDR_N_LP: u8 = 20;
const NAL_CRA_NUT: u8 = 21;
const NAL_VPS: u8 = 32;
const NAL_SPS: u8 = 33;
const NAL_PPS: u8 = 34;

// ITU-T H.265 Table 7-7 slice types.
const SLICE_TYPE_I: u32 = 2;

/// Parsed 2-byte HEVC NAL unit header (ITU-T H.265 Section 7.3.1.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HevcNalHeader {
    pub nal_unit_type: u8,
    pub nuh_layer_id: u8,
    pub nuh_temporal_id_plus1: u8,
}

impl HevcNalHeader {
    /// Parses the 2-byte NAL header from `raw` and returns `(header, payload_slice)`.
    pub fn parse(raw: &[u8]) -> Result<(Self, &[u8]), i32> {
        if raw.len() < 2 || raw.len() > MAX_HEVC_NAL_BYTES {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let forbidden = (raw[0] >> 7) & 1;
        if forbidden != 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let nal_unit_type = (raw[0] >> 1) & 0x3F;
        let nuh_layer_id = ((raw[0] & 1) << 5) | ((raw[1] >> 3) & 0x1F);
        let nuh_temporal_id_plus1 = raw[1] & 0x07;
        if nuh_temporal_id_plus1 == 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        Ok((
            Self {
                nal_unit_type,
                nuh_layer_id,
                nuh_temporal_id_plus1,
            },
            &raw[2..],
        ))
    }

    #[inline]
    pub fn is_vcl(self) -> bool {
        self.nal_unit_type <= 31
    }

    #[inline]
    pub fn is_irap(self) -> bool {
        (NAL_BLA_W_LP..=NAL_CRA_NUT).contains(&self.nal_unit_type)
    }

    #[inline]
    pub fn is_idr(self) -> bool {
        self.nal_unit_type == NAL_IDR_W_RADL || self.nal_unit_type == NAL_IDR_N_LP
    }
}

/// Strips RBSP emulation-prevention bytes (`0x00 0x00 0x03`) and returns `(rbsp, ep_raw_offsets)`,
/// where `ep_raw_offsets` contains the sorted byte indices in `payload` of each stripped `0x03`.
fn unescape_rbsp_with_ep(payload: &[u8]) -> (Vec<u8>, Vec<usize>) {
    let mut rbsp = Vec::with_capacity(payload.len());
    let mut ep_raw_offsets = Vec::new();
    let mut zeros = 0u32;
    for (i, &b) in payload.iter().enumerate() {
        if zeros >= 2 && b == 0x03 {
            ep_raw_offsets.push(i);
            zeros = 0;
            continue;
        }
        rbsp.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    (rbsp, ep_raw_offsets)
}

#[inline]
fn rbsp_to_raw_offset(rbsp_off: usize, ep_raw_offsets: &[usize]) -> usize {
    let mut raw = rbsp_off;
    for &ep in ep_raw_offsets {
        if ep <= raw {
            raw += 1;
        } else {
            break;
        }
    }
    raw
}

#[inline]
fn raw_to_rbsp_offset(raw_off: usize, ep_raw_offsets: &[usize]) -> usize {
    let stripped = ep_raw_offsets.partition_point(|&ep| ep < raw_off);
    raw_off.saturating_sub(stripped)
}

/// Bit reader over an unescaped HEVC RBSP payload.
pub struct HevcBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> HevcBitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline]
    pub fn bits_remaining(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.bit_pos)
    }

    #[inline]
    pub fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    #[inline]
    pub fn read_bit(&mut self) -> Result<u32, i32> {
        let byte_idx = self.bit_pos >> 3;
        if byte_idx >= self.data.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(u32::from((self.data[byte_idx] >> shift) & 1))
    }

    #[inline]
    pub fn read_bool(&mut self) -> Result<bool, i32> {
        Ok(self.read_bit()? != 0)
    }

    pub fn read_bits(&mut self, n: u32) -> Result<u32, i32> {
        if n > 32 || self.bits_remaining() < n as usize {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut val = 0u32;
        for _ in 0..n {
            val = (val << 1) | self.read_bit()?;
        }
        Ok(val)
    }

    pub fn skip_bits(&mut self, n: usize) -> Result<(), i32> {
        if self.bits_remaining() < n {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        self.bit_pos += n;
        Ok(())
    }

    pub fn read_ue(&mut self) -> Result<u32, i32> {
        let mut zeros = 0u32;
        while self.read_bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
        }
        if zeros == 0 {
            Ok(0)
        } else {
            let suffix = self.read_bits(zeros)?;
            Ok(((1u32 << zeros) - 1) + suffix)
        }
    }

    pub fn read_se(&mut self) -> Result<i32, i32> {
        let code = self.read_ue()?;
        let mag = code.div_ceil(2) as i32;
        if code & 1 != 0 {
            Ok(mag)
        } else {
            Ok(-mag)
        }
    }

    pub fn byte_align_skip(&mut self) -> Result<(), i32> {
        // Consumes rbsp_alignment / byte_alignment `1` bit + trailing `0` bits to byte boundary.
        let _one = self.read_bit()?;
        while (self.bit_pos & 7) != 0 {
            let _zero = self.read_bit()?;
        }
        Ok(())
    }
}

/// Parsed ISO/IEC 14496-15 `HEVCDecoderConfigurationRecord` (`hvcC` box payload).
#[derive(Debug, Clone)]
pub struct HvccConfig {
    pub general_profile_idc: u8,
    pub nal_length_size: usize,
    pub vps_list: Vec<Vec<u8>>,
    pub sps_list: Vec<Vec<u8>>,
    pub pps_list: Vec<Vec<u8>>,
}

impl HvccConfig {
    pub fn parse(data: &[u8]) -> Result<Self, i32> {
        if data.len() < 23 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if data[0] != 1 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let general_profile_idc = data[1] & 0x1F;
        let nal_length_size = usize::from((data[21] & 0x03) + 1);
        let num_arrays = usize::from(data[22]);
        let mut pos = 23usize;
        let mut vps_list = Vec::new();
        let mut sps_list = Vec::new();
        let mut pps_list = Vec::new();
        for _ in 0..num_arrays {
            if pos + 3 > data.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let nal_type = data[pos] & 0x3F;
            let num_nalus = usize::from(u16::from_be_bytes([data[pos + 1], data[pos + 2]]));
            pos += 3;
            for _ in 0..num_nalus {
                if pos + 2 > data.len() {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let len = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
                pos += 2;
                if pos + len > data.len() {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let nal = data[pos..pos + len].to_vec();
                pos += len;
                match nal_type {
                    NAL_VPS => vps_list.push(nal),
                    NAL_SPS => sps_list.push(nal),
                    NAL_PPS => pps_list.push(nal),
                    _ => {}
                }
            }
        }
        Ok(Self {
            general_profile_idc,
            nal_length_size,
            vps_list,
            sps_list,
            pps_list,
        })
    }
}

/// Extracts all `hvcC` configuration box payloads from an MP4/ISOBMFF byte buffer.
pub fn extract_mp4_hvcc_configs(mp4_data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    scan_mp4_boxes_for_hvcc(mp4_data, 0, &mut out);
    out
}

fn scan_mp4_boxes_for_hvcc(data: &[u8], depth: usize, out: &mut Vec<Vec<u8>>) {
    if depth > MAX_MP4_BOX_DEPTH {
        return;
    }
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let box_type = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let (hdr, total) = if size32 == 1 {
            if pos + 16 > data.len() {
                break;
            }
            let s64 = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            (16usize, s64 as usize)
        } else if size32 == 0 {
            (8usize, data.len() - pos)
        } else {
            (8usize, size32 as usize)
        };
        if total < hdr || pos + total > data.len() {
            break;
        }
        let payload = &data[pos + hdr..pos + total];
        if &box_type == b"hvcC" {
            out.push(payload.to_vec());
        } else if matches!(
            &box_type,
            b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"dinf" | b"edts" | b"udta"
        ) {
            scan_mp4_boxes_for_hvcc(payload, depth + 1, out);
        } else if &box_type == b"stsd" && payload.len() > 8 {
            scan_mp4_boxes_for_hvcc(&payload[8..], depth + 1, out);
        } else if matches!(&box_type, b"hvc1" | b"hev1") && payload.len() > 78 {
            scan_mp4_boxes_for_hvcc(&payload[78..], depth + 1, out);
        }
        pos += total;
    }
}

/// Extracts video sample payloads (length-prefixed access units) from a single-track MP4
/// containing an `hvc1`/`hev1` video sample entry. Returns `(hvcc_config, samples)`.
pub fn extract_mp4_hevc_samples(mp4_data: &[u8]) -> Result<(HvccConfig, Vec<Vec<u8>>), i32> {
    let configs = extract_mp4_hvcc_configs(mp4_data);
    let raw_hvcc = configs.first().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let hvcc = HvccConfig::parse(raw_hvcc)?;
    let mut tracks = Vec::new();
    collect_mp4_tracks(mp4_data, 0, &mut tracks);
    for trak in tracks {
        if !extract_mp4_hvcc_configs(trak).is_empty() {
            let samples = parse_trak_samples(trak, mp4_data)?;
            return Ok((hvcc, samples));
        }
    }
    Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
}

fn collect_mp4_tracks<'a>(data: &'a [u8], depth: usize, out: &mut Vec<&'a [u8]>) {
    if depth > MAX_MP4_BOX_DEPTH {
        return;
    }
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let box_type = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let (hdr, total) = if size32 == 1 && pos + 16 <= data.len() {
            let s64 = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            (16usize, s64 as usize)
        } else if size32 == 0 {
            (8usize, data.len() - pos)
        } else {
            (8usize, size32 as usize)
        };
        if total < hdr || pos + total > data.len() {
            break;
        }
        let payload = &data[pos + hdr..pos + total];
        if &box_type == b"trak" {
            out.push(payload);
        } else if &box_type == b"moov" {
            collect_mp4_tracks(payload, depth + 1, out);
        }
        pos += total;
    }
}

fn find_box<'a>(data: &'a [u8], target: &[u8; 4]) -> Option<&'a [u8]> {
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let size32 = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let box_type = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let (hdr, total) = if size32 == 1 && pos + 16 <= data.len() {
            let s64 = u64::from_be_bytes([
                data[pos + 8],
                data[pos + 9],
                data[pos + 10],
                data[pos + 11],
                data[pos + 12],
                data[pos + 13],
                data[pos + 14],
                data[pos + 15],
            ]);
            (16usize, s64 as usize)
        } else if size32 == 0 {
            (8usize, data.len() - pos)
        } else {
            (8usize, size32 as usize)
        };
        if total < hdr || pos + total > data.len() {
            break;
        }
        if &box_type == target {
            return Some(&data[pos + hdr..pos + total]);
        }
        pos += total;
    }
    None
}

fn parse_trak_samples(trak: &[u8], mp4_data: &[u8]) -> Result<Vec<Vec<u8>>, i32> {
    let mdia = find_box(trak, b"mdia").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let minf = find_box(mdia, b"minf").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    let stbl = find_box(minf, b"stbl").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;

    let stsz = find_box(stbl, b"stsz").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if stsz.len() < 12 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let default_size = u32::from_be_bytes([stsz[4], stsz[5], stsz[6], stsz[7]]);
    let sample_count = u32::from_be_bytes([stsz[8], stsz[9], stsz[10], stsz[11]]) as usize;
    let mut sample_sizes = Vec::with_capacity(sample_count);
    for i in 0..sample_count {
        if default_size != 0 {
            sample_sizes.push(default_size as usize);
        } else {
            let off = 12 + i * 4;
            if off + 4 > stsz.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            sample_sizes.push(u32::from_be_bytes([
                stsz[off],
                stsz[off + 1],
                stsz[off + 2],
                stsz[off + 3],
            ]) as usize);
        }
    }

    let mut chunk_offsets = Vec::new();
    if let Some(stco) = find_box(stbl, b"stco") {
        if stco.len() < 8 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let n = u32::from_be_bytes([stco[4], stco[5], stco[6], stco[7]]) as usize;
        for i in 0..n {
            let off = 8 + i * 4;
            if off + 4 > stco.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            chunk_offsets.push(u32::from_be_bytes([
                stco[off],
                stco[off + 1],
                stco[off + 2],
                stco[off + 3],
            ]) as usize);
        }
    } else if let Some(co64) = find_box(stbl, b"co64") {
        if co64.len() < 8 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let n = u32::from_be_bytes([co64[4], co64[5], co64[6], co64[7]]) as usize;
        for i in 0..n {
            let off = 8 + i * 8;
            if off + 8 > co64.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            chunk_offsets.push(u64::from_be_bytes([
                co64[off],
                co64[off + 1],
                co64[off + 2],
                co64[off + 3],
                co64[off + 4],
                co64[off + 5],
                co64[off + 6],
                co64[off + 7],
            ]) as usize);
        }
    } else {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let stsc = find_box(stbl, b"stsc").ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if stsc.len() < 8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let stsc_n = u32::from_be_bytes([stsc[4], stsc[5], stsc[6], stsc[7]]) as usize;
    let mut runs = Vec::with_capacity(stsc_n);
    for i in 0..stsc_n {
        let off = 8 + i * 12;
        if off + 12 > stsc.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let first_chunk =
            u32::from_be_bytes([stsc[off], stsc[off + 1], stsc[off + 2], stsc[off + 3]]) as usize;
        let spc = u32::from_be_bytes([stsc[off + 4], stsc[off + 5], stsc[off + 6], stsc[off + 7]])
            as usize;
        runs.push((first_chunk, spc));
    }

    let mut samples = Vec::with_capacity(sample_count);
    let mut sample_idx = 0usize;
    let mut run_idx = 0usize;
    for (ci, &chunk_off) in chunk_offsets.iter().enumerate() {
        let chunk_num = ci + 1;
        while run_idx + 1 < runs.len() && runs[run_idx + 1].0 <= chunk_num {
            run_idx += 1;
        }
        let spc = runs.get(run_idx).map(|r| r.1).unwrap_or(0);
        let mut off = chunk_off;
        for _ in 0..spc {
            if sample_idx >= sample_count {
                break;
            }
            let sz = sample_sizes[sample_idx];
            if off.saturating_add(sz) > mp4_data.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            samples.push(mp4_data[off..off + sz].to_vec());
            off += sz;
            sample_idx += 1;
        }
    }
    Ok(samples)
}

/// Resolved scaling matrices for 4x4, 8x8, 16x16, and 32x32 transforms.
#[derive(Debug, Clone)]
pub struct ScalingLists {
    /// Flattened 4x4 matrices (`[matrix_id][y*4 + x]`).
    pub list_4x4: [[i32; 16]; 6],
    /// Flattened 8x8 matrices (`[matrix_id][y*8 + x]`).
    pub list_8x8: [[i32; 64]; 6],
    /// Flattened 16x16 matrices stored in 8x8 sub-sampled form + DC override.
    pub list_16x16: [[i32; 64]; 6],
    pub dc_16x16: [i32; 6],
    /// Flattened 32x32 matrices (`[matrix_id][y*8 + x]`, only indices 0 and 3 used) + DC override.
    pub list_32x32: [[i32; 64]; 6],
    pub dc_32x32: [i32; 6],
}

impl ScalingLists {
    pub fn flat() -> Self {
        Self {
            list_4x4: [[16; 16]; 6],
            list_8x8: [[16; 64]; 6],
            list_16x16: [[16; 64]; 6],
            dc_16x16: [16; 6],
            list_32x32: [[16; 64]; 6],
            dc_32x32: [16; 6],
        }
    }

    pub fn default_hevc() -> Self {
        let mut s = Self::flat();
        for m in 0..6 {
            let is_intra = m < 3;
            let src8 = if is_intra {
                &DEFAULT_SCALING_LIST_8X8_INTRA
            } else {
                &DEFAULT_SCALING_LIST_8X8_INTER
            };
            for (dst, &v) in s.list_4x4[m].iter_mut().zip(&DEFAULT_SCALING_LIST_4X4) {
                *dst = i32::from(v);
            }
            for (i, &val) in src8.iter().enumerate().take(64) {
                let v = i32::from(val);
                s.list_8x8[m][i] = v;
                s.list_16x16[m][i] = v;
                s.list_32x32[m][i] = v;
            }
            s.dc_16x16[m] = 16;
            s.dc_32x32[m] = 16;
        }
        s
    }

    #[inline]
    pub fn weight(&self, size_id: usize, matrix_id: usize, x: usize, y: usize) -> i32 {
        match size_id {
            0 => self.list_4x4[matrix_id][y * 4 + x],
            1 => self.list_8x8[matrix_id][y * 8 + x],
            2 => {
                if x == 0 && y == 0 {
                    self.dc_16x16[matrix_id]
                } else {
                    self.list_16x16[matrix_id][(y >> 1) * 8 + (x >> 1)]
                }
            }
            _ => {
                if x == 0 && y == 0 {
                    self.dc_32x32[matrix_id]
                } else {
                    self.list_32x32[matrix_id][(y >> 2) * 8 + (x >> 2)]
                }
            }
        }
    }
}

fn parse_scaling_list_data(br: &mut HevcBitReader<'_>) -> Result<ScalingLists, i32> {
    let mut sl = ScalingLists::default_hevc();
    let scan8 = scan_diag_8x8();
    for size_id in 0..4usize {
        let step = if size_id == 3 { 3 } else { 1 };
        let mut matrix_id = 0usize;
        while matrix_id < 6 {
            let pred_mode_flag = br.read_bool()?;
            if !pred_mode_flag {
                let delta_id = br.read_ue()? as usize;
                let ref_id = if delta_id == 0 {
                    // Use default scaling list.
                    None
                } else {
                    Some(matrix_id.saturating_sub(delta_id))
                };
                match size_id {
                    0 => {
                        if let Some(rid) = ref_id {
                            sl.list_4x4[matrix_id] = sl.list_4x4[rid];
                        }
                    }
                    1 => {
                        if let Some(rid) = ref_id {
                            sl.list_8x8[matrix_id] = sl.list_8x8[rid];
                        }
                    }
                    2 => {
                        if let Some(rid) = ref_id {
                            sl.list_16x16[matrix_id] = sl.list_16x16[rid];
                            sl.dc_16x16[matrix_id] = sl.dc_16x16[rid];
                        }
                    }
                    _ => {
                        if let Some(rid) = ref_id {
                            sl.list_32x32[matrix_id] = sl.list_32x32[rid];
                            sl.dc_32x32[matrix_id] = sl.dc_32x32[rid];
                        }
                    }
                }
            } else {
                let mut next_coef = 8i32;
                let coef_num = (1usize << (4 + (size_id << 1))).min(64);
                if size_id > 1 {
                    let dc_minus8 = br.read_se()?;
                    next_coef = dc_minus8 + 8;
                    if size_id == 2 {
                        sl.dc_16x16[matrix_id] = next_coef;
                    } else {
                        sl.dc_32x32[matrix_id] = next_coef;
                    }
                }
                for (i, &pos8) in scan8.iter().enumerate().take(coef_num) {
                    let delta = br.read_se()?;
                    next_coef = (next_coef + delta + 256) % 256;
                    if size_id == 0 {
                        let (x, y) = tables::SCAN_DIAG_4X4[i];
                        sl.list_4x4[matrix_id][y * 4 + x] = next_coef;
                    } else {
                        let (x, y) = pos8;
                        match size_id {
                            1 => sl.list_8x8[matrix_id][y * 8 + x] = next_coef,
                            2 => sl.list_16x16[matrix_id][y * 8 + x] = next_coef,
                            _ => sl.list_32x32[matrix_id][y * 8 + x] = next_coef,
                        }
                    }
                }
            }
            matrix_id += step;
        }
    }
    Ok(sl)
}

fn parse_profile_tier_level(
    br: &mut HevcBitReader<'_>,
    profile_present: bool,
    max_sub_layers_minus1: u8,
) -> Result<(u8, u8), i32> {
    let mut general_profile_idc = 0u8;
    if profile_present {
        let _space = br.read_bits(2)?;
        let _tier = br.read_bit()?;
        general_profile_idc = br.read_bits(5)? as u8;
        let _compat = br.read_bits(32)?;
        let _flags = br.read_bits(4)?;
        br.skip_bits(44)?;
    }
    let general_level_idc = br.read_bits(8)? as u8;
    let n = usize::from(max_sub_layers_minus1);
    let mut sub_prof = [false; 8];
    let mut sub_lvl = [false; 8];
    for i in 0..n {
        sub_prof[i] = br.read_bool()?;
        sub_lvl[i] = br.read_bool()?;
    }
    if n > 0 {
        for _ in n..8 {
            let _ = br.read_bits(2)?;
        }
    }
    for i in 0..n {
        if sub_prof[i] {
            br.skip_bits(88)?;
        }
        if sub_lvl[i] {
            br.skip_bits(8)?;
        }
    }
    Ok((general_profile_idc, general_level_idc))
}

#[derive(Debug, Clone)]
pub struct ShortTermRps {
    pub num_negative_pics: usize,
    pub num_positive_pics: usize,
}

fn parse_short_term_rps(
    br: &mut HevcBitReader<'_>,
    idx: usize,
    num_st_rps: usize,
    prev: &[ShortTermRps],
) -> Result<ShortTermRps, i32> {
    let inter_pred = if idx != 0 { br.read_bool()? } else { false };
    if inter_pred {
        let delta_idx_minus1 = if idx == num_st_rps {
            br.read_ue()? as usize
        } else {
            0
        };
        let ref_rps_idx = idx.saturating_sub(delta_idx_minus1 + 1);
        let ref_rps = prev
            .get(ref_rps_idx)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let _delta_rps_sign = br.read_bit()?;
        let _abs_delta_rps_minus1 = br.read_ue()?;
        let num_delta_pocs = ref_rps.num_negative_pics + ref_rps.num_positive_pics;
        let mut neg = 0usize;
        let mut pos = 0usize;
        for j in 0..=num_delta_pocs {
            let used_by_curr = br.read_bool()?;
            let use_delta = if !used_by_curr { br.read_bool()? } else { true };
            if use_delta {
                if j < ref_rps.num_negative_pics {
                    neg += 1;
                } else {
                    pos += 1;
                }
            }
        }
        Ok(ShortTermRps {
            num_negative_pics: neg,
            num_positive_pics: pos,
        })
    } else {
        let num_neg = br.read_ue()? as usize;
        let num_pos = br.read_ue()? as usize;
        for _ in 0..num_neg {
            let _ = br.read_ue()?;
            let _ = br.read_bit()?;
        }
        for _ in 0..num_pos {
            let _ = br.read_ue()?;
            let _ = br.read_bit()?;
        }
        Ok(ShortTermRps {
            num_negative_pics: num_neg,
            num_positive_pics: num_pos,
        })
    }
}

/// Parsed HEVC Video Parameter Set (VPS).
#[derive(Debug, Clone)]
pub struct Vps {
    pub vps_id: u8,
    pub max_sub_layers_minus1: u8,
    pub general_profile_idc: u8,
    pub general_level_idc: u8,
}

impl Vps {
    pub fn parse(rbsp: &[u8]) -> Result<Self, i32> {
        let mut br = HevcBitReader::new(rbsp);
        let vps_id = br.read_bits(4)? as u8;
        let _base_layer_internal = br.read_bit()?;
        let _base_layer_available = br.read_bit()?;
        let _max_layers_minus1 = br.read_bits(6)?;
        let max_sub_layers_minus1 = br.read_bits(3)? as u8;
        let _nesting = br.read_bit()?;
        let _reserved = br.read_bits(16)?;
        let (general_profile_idc, general_level_idc) =
            parse_profile_tier_level(&mut br, true, max_sub_layers_minus1)?;
        Ok(Self {
            vps_id,
            max_sub_layers_minus1,
            general_profile_idc,
            general_level_idc,
        })
    }
}

/// Parsed HEVC Sequence Parameter Set (SPS).
#[derive(Debug, Clone)]
pub struct Sps {
    pub sps_id: u8,
    pub vps_id: u8,
    pub general_profile_idc: u8,
    pub chroma_format_idc: u32,
    pub pic_width_in_luma_samples: u32,
    pub pic_height_in_luma_samples: u32,
    pub conf_win_left_offset: u32,
    pub conf_win_right_offset: u32,
    pub conf_win_top_offset: u32,
    pub conf_win_bottom_offset: u32,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub log2_max_pic_order_cnt_lsb: u8,
    pub log2_min_cb_size: u8,
    pub log2_ctb_size: u8,
    pub log2_min_tb_size: u8,
    pub log2_max_tb_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub scaling_list_enabled: bool,
    pub scaling_lists: ScalingLists,
    pub amp_enabled: bool,
    pub sample_adaptive_offset_enabled: bool,
    pub pcm_enabled: bool,
    pub pcm_loop_filter_disabled: bool,
    pub short_term_rps: Vec<ShortTermRps>,
    pub long_term_ref_pics_present: bool,
    pub num_long_term_ref_pics_sps: usize,
    pub strong_intra_smoothing_enabled: bool,
    pub video_full_range: bool,
    pub matrix_coefficients: u8,
}

impl Sps {
    pub fn parse(rbsp: &[u8]) -> Result<Self, i32> {
        let mut br = HevcBitReader::new(rbsp);
        let vps_id = br.read_bits(4)? as u8;
        let max_sub_layers_minus1 = br.read_bits(3)? as u8;
        let _nesting = br.read_bit()?;
        let (general_profile_idc, _level) =
            parse_profile_tier_level(&mut br, true, max_sub_layers_minus1)?;
        let sps_id = br.read_ue()? as u8;
        if sps_id as usize >= MAX_SPS_COUNT {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let chroma_format_idc = br.read_ue()?;
        if chroma_format_idc == 3 {
            let _ = br.read_bit()?;
        }
        // Part 1 supports Main Profile 4:2:0 only.
        if chroma_format_idc != 1 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let pic_width = br.read_ue()?;
        let pic_height = br.read_ue()?;
        if pic_width == 0
            || pic_height == 0
            || pic_width > MAX_HEVC_WIDTH
            || pic_height > MAX_HEVC_HEIGHT
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let (mut wl, mut wr, mut wt, mut wb) = (0, 0, 0, 0);
        if br.read_bool()? {
            wl = br.read_ue()?;
            wr = br.read_ue()?;
            wt = br.read_ue()?;
            wb = br.read_ue()?;
        }
        let bit_depth_luma_minus8 = br.read_ue()?;
        let bit_depth_chroma_minus8 = br.read_ue()?;
        if bit_depth_luma_minus8 != 0 || bit_depth_chroma_minus8 != 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let log2_max_poc_lsb = (br.read_ue()? + 4) as u8;
        let sub_layer_ordering = br.read_bool()?;
        let start = if sub_layer_ordering {
            0
        } else {
            usize::from(max_sub_layers_minus1)
        };
        for _ in start..=usize::from(max_sub_layers_minus1) {
            let _ = br.read_ue()?;
            let _ = br.read_ue()?;
            let _ = br.read_ue()?;
        }
        let log2_min_cb_size = (br.read_ue()? + 3) as u8;
        let log2_diff_max_min_cb = br.read_ue()? as u8;
        let log2_ctb_size = log2_min_cb_size + log2_diff_max_min_cb;
        if !(4..=6).contains(&log2_ctb_size) {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let log2_min_tb_size = (br.read_ue()? + 2) as u8;
        let log2_diff_max_min_tb = br.read_ue()? as u8;
        let log2_max_tb_size = log2_min_tb_size + log2_diff_max_min_tb;
        if !(2..=5).contains(&log2_max_tb_size) || log2_min_tb_size < 2 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let max_depth_inter = br.read_ue()? as u8;
        let max_depth_intra = br.read_ue()? as u8;
        let scaling_list_enabled = br.read_bool()?;
        let scaling_lists = if scaling_list_enabled {
            if br.read_bool()? {
                parse_scaling_list_data(&mut br)?
            } else {
                ScalingLists::default_hevc()
            }
        } else {
            ScalingLists::flat()
        };
        let amp_enabled = br.read_bool()?;
        let sao_enabled = br.read_bool()?;
        let pcm_enabled = br.read_bool()?;
        let mut pcm_loop_filter_disabled = false;
        if pcm_enabled {
            let _ = br.read_bits(4)?;
            let _ = br.read_bits(4)?;
            let _ = br.read_ue()?;
            let _ = br.read_ue()?;
            pcm_loop_filter_disabled = br.read_bool()?;
        }
        let num_st_rps = br.read_ue()? as usize;
        if num_st_rps > 64 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut st_rps = Vec::with_capacity(num_st_rps);
        for i in 0..num_st_rps {
            let r = parse_short_term_rps(&mut br, i, num_st_rps, &st_rps)?;
            st_rps.push(r);
        }
        let long_term_present = br.read_bool()?;
        let mut num_lt = 0usize;
        if long_term_present {
            num_lt = br.read_ue()? as usize;
            for _ in 0..num_lt {
                br.skip_bits(usize::from(log2_max_poc_lsb))?;
                let _ = br.read_bit()?;
            }
        }
        let _temporal_mvp = br.read_bool()?;
        let strong_intra_smoothing = br.read_bool()?;

        let mut video_full_range = false;
        let mut matrix_coefficients = 6u8; // Default BT.601 for SD.
        if br.read_bool()? {
            // vui_parameters (minimal parsing for color range & matrix coefficients).
            if br.read_bool()? {
                let aspect_idc = br.read_bits(8)?;
                if aspect_idc == 255 {
                    br.skip_bits(32)?;
                }
            }
            if br.read_bool()? {
                let _ = br.read_bit()?;
            }
            if br.read_bool()? {
                let _video_format = br.read_bits(3)?;
                video_full_range = br.read_bool()?;
                if br.read_bool()? {
                    let _colour_primaries = br.read_bits(8)?;
                    let _transfer = br.read_bits(8)?;
                    matrix_coefficients = br.read_bits(8)? as u8;
                }
            }
        }

        Ok(Self {
            sps_id,
            vps_id,
            general_profile_idc,
            chroma_format_idc,
            pic_width_in_luma_samples: pic_width,
            pic_height_in_luma_samples: pic_height,
            conf_win_left_offset: wl,
            conf_win_right_offset: wr,
            conf_win_top_offset: wt,
            conf_win_bottom_offset: wb,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            log2_max_pic_order_cnt_lsb: log2_max_poc_lsb,
            log2_min_cb_size,
            log2_ctb_size,
            log2_min_tb_size,
            log2_max_tb_size,
            max_transform_hierarchy_depth_inter: max_depth_inter,
            max_transform_hierarchy_depth_intra: max_depth_intra,
            scaling_list_enabled,
            scaling_lists,
            amp_enabled,
            sample_adaptive_offset_enabled: sao_enabled,
            pcm_enabled,
            pcm_loop_filter_disabled,
            short_term_rps: st_rps,
            long_term_ref_pics_present: long_term_present,
            num_long_term_ref_pics_sps: num_lt,
            strong_intra_smoothing_enabled: strong_intra_smoothing,
            video_full_range,
            matrix_coefficients,
        })
    }

    pub fn cropped_dimensions(&self) -> (u32, u32) {
        // 4:2:0 => SubWidthC = 2, SubHeightC = 2.
        let crop_x = (self.conf_win_left_offset + self.conf_win_right_offset) * 2;
        let crop_y = (self.conf_win_top_offset + self.conf_win_bottom_offset) * 2;
        (
            self.pic_width_in_luma_samples.saturating_sub(crop_x),
            self.pic_height_in_luma_samples.saturating_sub(crop_y),
        )
    }

    pub fn ctb_size(&self) -> usize {
        1usize << self.log2_ctb_size
    }

    pub fn pic_width_in_ctbs(&self) -> usize {
        let ctb = self.ctb_size();
        (self.pic_width_in_luma_samples as usize).div_ceil(ctb)
    }

    pub fn pic_height_in_ctbs(&self) -> usize {
        let ctb = self.ctb_size();
        (self.pic_height_in_luma_samples as usize).div_ceil(ctb)
    }
}

/// Parsed HEVC Picture Parameter Set (PPS).
#[derive(Debug, Clone)]
pub struct Pps {
    pub pps_id: u8,
    pub sps_id: u8,
    pub dependent_slice_segments_enabled: bool,
    pub output_flag_present: bool,
    pub num_extra_slice_header_bits: u8,
    pub sign_data_hiding_enabled: bool,
    pub cabac_init_present: bool,
    pub init_qp_minus26: i32,
    pub constrained_intra_pred: bool,
    pub transform_skip_enabled: bool,
    pub cu_qp_delta_enabled: bool,
    pub diff_cu_qp_delta_depth: u8,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub slice_chroma_qp_offsets_present: bool,
    pub transquant_bypass_enabled: bool,
    pub tiles_enabled: bool,
    pub entropy_coding_sync_enabled: bool,
    pub num_tile_columns_minus1: usize,
    pub num_tile_rows_minus1: usize,
    pub uniform_spacing: bool,
    pub col_widths: Vec<usize>,
    pub row_heights: Vec<usize>,
    pub loop_filter_across_tiles_enabled: bool,
    pub loop_filter_across_slices_enabled: bool,
    pub deblocking_filter_override_enabled: bool,
    pub deblocking_filter_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    pub scaling_list_override: Option<ScalingLists>,
    pub lists_modification_present: bool,
    pub slice_segment_header_extension_present: bool,
}

impl Pps {
    pub fn parse(rbsp: &[u8]) -> Result<Self, i32> {
        let mut br = HevcBitReader::new(rbsp);
        let pps_id = br.read_ue()? as u8;
        let sps_id = br.read_ue()? as u8;
        if pps_id as usize >= MAX_PPS_COUNT || sps_id as usize >= MAX_SPS_COUNT {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let dependent_slice_segments_enabled = br.read_bool()?;
        let output_flag_present = br.read_bool()?;
        let num_extra_slice_header_bits = br.read_bits(3)? as u8;
        let sign_data_hiding_enabled = br.read_bool()?;
        let cabac_init_present = br.read_bool()?;
        let _num_ref_l0 = br.read_ue()?;
        let _num_ref_l1 = br.read_ue()?;
        let init_qp_minus26 = br.read_se()?;
        let constrained_intra_pred = br.read_bool()?;
        let transform_skip_enabled = br.read_bool()?;
        let cu_qp_delta_enabled = br.read_bool()?;
        let diff_cu_qp_delta_depth = if cu_qp_delta_enabled {
            br.read_ue()? as u8
        } else {
            0
        };
        let cb_qp_offset = br.read_se()?;
        let cr_qp_offset = br.read_se()?;
        let slice_chroma_qp_offsets_present = br.read_bool()?;
        let _weighted_pred = br.read_bool()?;
        let _weighted_bipred = br.read_bool()?;
        let transquant_bypass_enabled = br.read_bool()?;
        let tiles_enabled = br.read_bool()?;
        let entropy_coding_sync_enabled = br.read_bool()?;
        let mut num_tile_cols_m1 = 0usize;
        let mut num_tile_rows_m1 = 0usize;
        let mut uniform_spacing = true;
        let mut col_widths = Vec::new();
        let mut row_heights = Vec::new();
        let mut loop_filter_across_tiles_enabled = true;
        if tiles_enabled {
            num_tile_cols_m1 = br.read_ue()? as usize;
            num_tile_rows_m1 = br.read_ue()? as usize;
            uniform_spacing = br.read_bool()?;
            if !uniform_spacing {
                for _ in 0..num_tile_cols_m1 {
                    col_widths.push(br.read_ue()? as usize + 1);
                }
                for _ in 0..num_tile_rows_m1 {
                    row_heights.push(br.read_ue()? as usize + 1);
                }
            }
            loop_filter_across_tiles_enabled = br.read_bool()?;
        }
        let loop_filter_across_slices_enabled = br.read_bool()?;
        let mut deblocking_filter_override_enabled = false;
        let mut deblocking_filter_disabled = false;
        let mut beta_offset_div2 = 0i32;
        let mut tc_offset_div2 = 0i32;
        if br.read_bool()? {
            deblocking_filter_override_enabled = br.read_bool()?;
            deblocking_filter_disabled = br.read_bool()?;
            if !deblocking_filter_disabled {
                beta_offset_div2 = br.read_se()?;
                tc_offset_div2 = br.read_se()?;
            }
        }
        let scaling_list_override = if br.read_bool()? {
            Some(parse_scaling_list_data(&mut br)?)
        } else {
            None
        };
        let lists_modification_present = br.read_bool()?;
        let _log2_parallel_merge_level_minus2 = br.read_ue()?;
        let slice_segment_header_extension_present = br.read_bool()?;

        Ok(Self {
            pps_id,
            sps_id,
            dependent_slice_segments_enabled,
            output_flag_present,
            num_extra_slice_header_bits,
            sign_data_hiding_enabled,
            cabac_init_present,
            init_qp_minus26,
            constrained_intra_pred,
            transform_skip_enabled,
            cu_qp_delta_enabled,
            diff_cu_qp_delta_depth,
            cb_qp_offset,
            cr_qp_offset,
            slice_chroma_qp_offsets_present,
            transquant_bypass_enabled,
            tiles_enabled,
            entropy_coding_sync_enabled,
            num_tile_columns_minus1: num_tile_cols_m1,
            num_tile_rows_minus1: num_tile_rows_m1,
            uniform_spacing,
            col_widths,
            row_heights,
            loop_filter_across_tiles_enabled,
            loop_filter_across_slices_enabled,
            deblocking_filter_override_enabled,
            deblocking_filter_disabled,
            beta_offset_div2,
            tc_offset_div2,
            scaling_list_override,
            lists_modification_present,
            slice_segment_header_extension_present,
        })
    }
}

/// Parsed HEVC Slice Segment Header (I/IDR/CRA slices).
#[derive(Debug, Clone)]
pub struct SliceHeader {
    pub first_slice_segment_in_pic: bool,
    pub pps_id: u8,
    pub dependent_slice_segment: bool,
    pub slice_segment_address: usize,
    pub slice_type: u32,
    pub poc_lsb: u32,
    pub sao_luma_flag: bool,
    pub sao_chroma_flag: bool,
    pub slice_qp_y: i32,
    pub slice_cb_qp_offset: i32,
    pub slice_cr_qp_offset: i32,
    pub deblocking_filter_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    pub loop_filter_across_slices_enabled: bool,
    pub entry_point_offsets: Vec<usize>,
    pub data_byte_offset: usize,
}

impl SliceHeader {
    pub fn parse(
        hdr: HevcNalHeader,
        rbsp: &[u8],
        sps_map: &BTreeMap<u8, Sps>,
        pps_map: &BTreeMap<u8, Pps>,
    ) -> Result<(Self, u8), i32> {
        let mut br = HevcBitReader::new(rbsp);
        let first_slice_in_pic = br.read_bool()?;
        if hdr.is_irap() {
            let _no_output_of_prior_pics = br.read_bool()?;
        }
        let pps_id = br.read_ue()? as u8;
        let pps = pps_map
            .get(&pps_id)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let sps_id = pps.sps_id;
        let sps = sps_map
            .get(&sps_id)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;

        let dependent = if !first_slice_in_pic && pps.dependent_slice_segments_enabled {
            br.read_bool()?
        } else {
            false
        };
        let pic_size_in_ctbs = sps.pic_width_in_ctbs() * sps.pic_height_in_ctbs();
        let addr_bits = if pic_size_in_ctbs <= 1 {
            0
        } else {
            (pic_size_in_ctbs - 1).ilog2() + 1
        };
        let slice_segment_address = if !first_slice_in_pic && addr_bits > 0 {
            br.read_bits(addr_bits)? as usize
        } else {
            0
        };

        let mut slice_type = SLICE_TYPE_I;
        let mut poc_lsb = 0u32;
        let mut sao_luma_flag = false;
        let mut sao_chroma_flag = false;
        let mut slice_qp_y = 26 + pps.init_qp_minus26;
        let mut slice_cb_qp_offset = 0i32;
        let mut slice_cr_qp_offset = 0i32;
        let mut deblocking_disabled = pps.deblocking_filter_disabled;
        let mut beta_off = pps.beta_offset_div2;
        let mut tc_off = pps.tc_offset_div2;
        let mut lf_across_slices = pps.loop_filter_across_slices_enabled;
        let mut entry_points = Vec::new();

        if !dependent {
            if pps.num_extra_slice_header_bits > 0 {
                br.skip_bits(usize::from(pps.num_extra_slice_header_bits))?;
            }
            slice_type = br.read_ue()?;
            if slice_type != SLICE_TYPE_I {
                // Part 1 only supports I-slices.
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            if pps.output_flag_present {
                let _pic_output_flag = br.read_bool()?;
            }
            if !hdr.is_idr() {
                poc_lsb = br.read_bits(u32::from(sps.log2_max_pic_order_cnt_lsb))?;
                let st_rps_from_sps = br.read_bool()?;
                if !st_rps_from_sps {
                    let _ = parse_short_term_rps(
                        &mut br,
                        sps.short_term_rps.len(),
                        sps.short_term_rps.len(),
                        &sps.short_term_rps,
                    )?;
                } else if sps.short_term_rps.len() > 1 {
                    let bits = (sps.short_term_rps.len() - 1).ilog2() + 1;
                    br.skip_bits(bits as usize)?;
                }
                if sps.long_term_ref_pics_present {
                    let num_lt_sps = if sps.num_long_term_ref_pics_sps > 0 {
                        br.read_ue()? as usize
                    } else {
                        0
                    };
                    let num_lt_pics = br.read_ue()? as usize;
                    for i in 0..(num_lt_sps + num_lt_pics) {
                        if i < num_lt_sps {
                            if sps.num_long_term_ref_pics_sps > 1 {
                                let bits = (sps.num_long_term_ref_pics_sps - 1).ilog2() + 1;
                                br.skip_bits(bits as usize)?;
                            }
                        } else {
                            br.skip_bits(usize::from(sps.log2_max_pic_order_cnt_lsb))?;
                            let _ = br.read_bit()?;
                        }
                        if br.read_bool()? {
                            let _ = br.read_ue()?;
                        }
                    }
                }
            }
            if sps.sample_adaptive_offset_enabled {
                sao_luma_flag = br.read_bool()?;
                sao_chroma_flag = br.read_bool()?;
            }
            let slice_qp_delta = br.read_se()?;
            slice_qp_y = 26 + pps.init_qp_minus26 + slice_qp_delta;
            if pps.slice_chroma_qp_offsets_present {
                slice_cb_qp_offset = br.read_se()?;
                slice_cr_qp_offset = br.read_se()?;
            }
            let mut deblock_override = false;
            if pps.deblocking_filter_override_enabled {
                deblock_override = br.read_bool()?;
            }
            if deblock_override {
                deblocking_disabled = br.read_bool()?;
                if !deblocking_disabled {
                    beta_off = br.read_se()?;
                    tc_off = br.read_se()?;
                }
            }
            if pps.loop_filter_across_slices_enabled
                && (sao_luma_flag || sao_chroma_flag || !deblocking_disabled)
            {
                lf_across_slices = br.read_bool()?;
            }
        }

        if pps.tiles_enabled || pps.entropy_coding_sync_enabled {
            let num_entry_points = br.read_ue()? as usize;
            if num_entry_points > 0 {
                let offset_len_minus1 = br.read_ue()?;
                let bits = offset_len_minus1 + 1;
                for _ in 0..num_entry_points {
                    entry_points.push(br.read_bits(bits)? as usize + 1);
                }
            }
        }
        if pps.slice_segment_header_extension_present {
            let ext_len = br.read_ue()? as usize;
            br.skip_bits(ext_len * 8)?;
        }
        br.byte_align_skip()?;
        let data_byte_offset = br.bit_pos() >> 3;

        Ok((
            Self {
                first_slice_segment_in_pic: first_slice_in_pic,
                pps_id,
                dependent_slice_segment: dependent,
                slice_segment_address,
                slice_type,
                poc_lsb,
                sao_luma_flag,
                sao_chroma_flag,
                slice_qp_y,
                slice_cb_qp_offset,
                slice_cr_qp_offset,
                deblocking_filter_disabled: deblocking_disabled,
                beta_offset_div2: beta_off,
                tc_offset_div2: tc_off,
                loop_filter_across_slices_enabled: lf_across_slices,
                entry_point_offsets: entry_points,
                data_byte_offset,
            },
            sps_id,
        ))
    }
}

/// Per-CTU, per-component SAO parameters (ITU-T H.265 Section 7.3.8.3).
#[derive(Debug, Clone, Copy, Default)]
struct SaoParams {
    type_idx: u8, // 0 = OFF, 1 = BO, 2 = EO
    band_position: u8,
    eo_class: u8,
    offsets: [i8; 4],
}

/// Active picture reconstruction state and metadata grid.
struct HevcPicture {
    width: usize,
    height: usize,
    c_width: usize,
    c_height: usize,
    ctb_size: usize,
    ctbs_w: usize,
    ctbs_h: usize,
    w4: usize,
    h4: usize,
    w8: usize,
    h8: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    /// Tracks which 4x4 luma blocks have already been reconstructed (for intra neighbor availability).
    decoded_4x4: Vec<bool>,
    /// Luma intra prediction mode on a 4x4 grid (`0..=34`).
    pred_mode_y: Vec<u8>,
    /// Luma QP on an 8x8 grid (used by dequant QG prediction and deblocking).
    qp_y_8x8: Vec<i32>,
    /// Coding quadtree depth on an 8x8 grid (used by `split_cu_flag` context derivation).
    ct_depth_8x8: Vec<u8>,
    /// Whether an 8x8 block has `cu_transquant_bypass_flag == 1`.
    tq_bypass_8x8: Vec<bool>,
    /// Slice ID per CTU (for `loop_filter_across_slices_enabled_flag`).
    slice_id_ctu: Vec<u32>,
    /// Tile ID per CTU (for `loop_filter_across_tiles_enabled_flag`).
    tile_id_ctu: Vec<u32>,
    /// Vertical TU/PU boundary flag on 4x4 luma grid (`edge_ver[y4 * w4 + x4]`).
    edge_ver_4x4: Vec<bool>,
    /// Horizontal TU/PU boundary flag on 4x4 luma grid (`edge_hor[y4 * w4 + x4]`).
    edge_hor_4x4: Vec<bool>,
    /// Vertical TU boundary flag on 8x8 chroma grid (`c_edge_ver[yc8 * w16 + xc8]`).
    edge_ver_c: Vec<bool>,
    /// Horizontal TU boundary flag on 8x8 chroma grid.
    edge_hor_c: Vec<bool>,
    /// Per-CTU SAO params for `[Y, Cb, Cr]`.
    sao: Vec<[SaoParams; 3]>,
    // Quantization group tracking.
    qpy_prev: i32,
    cur_qg_x: usize,
    cur_qg_y: usize,
    qg_qp_pred: i32,
    is_cu_qp_delta_coded: bool,
    cu_qp_delta_val: i32,
    // Active slice/SPS/PPS parameters for post-filters.
    deblock_disabled: bool,
    beta_offset_div2: i32,
    tc_offset_div2: i32,
    sao_luma_flag: bool,
    sao_chroma_flag: bool,
    cb_qp_offset: i32,
    cr_qp_offset: i32,
    loop_filter_across_slices: bool,
    loop_filter_across_tiles: bool,
    conf_left: usize,
    conf_right: usize,
    conf_top: usize,
    conf_bottom: usize,
    full_range: bool,
    matrix_coefficients: u8,
}

impl HevcPicture {
    fn new(sps: &Sps, pps: &Pps, sh: &SliceHeader) -> Self {
        let width = sps.pic_width_in_luma_samples as usize;
        let height = sps.pic_height_in_luma_samples as usize;
        let c_width = width / 2;
        let c_height = height / 2;
        let ctb_size = sps.ctb_size();
        let ctbs_w = sps.pic_width_in_ctbs();
        let ctbs_h = sps.pic_height_in_ctbs();
        let w4 = width.div_ceil(4);
        let h4 = height.div_ceil(4);
        let w8 = width.div_ceil(8);
        let h8 = height.div_ceil(8);
        let cw8 = c_width.div_ceil(8);
        let ch8 = c_height.div_ceil(8);

        let mut tile_id_ctu = vec![0u32; ctbs_w * ctbs_h];
        if pps.tiles_enabled {
            let num_cols = pps.num_tile_columns_minus1 + 1;
            let num_rows = pps.num_tile_rows_minus1 + 1;
            let mut col_bd = vec![0usize; num_cols + 1];
            let mut row_bd = vec![0usize; num_rows + 1];
            if pps.uniform_spacing {
                for (i, slot) in col_bd.iter_mut().enumerate().take(num_cols + 1) {
                    *slot = i * ctbs_w / num_cols;
                }
                for (i, slot) in row_bd.iter_mut().enumerate().take(num_rows + 1) {
                    *slot = i * ctbs_h / num_rows;
                }
            } else {
                let mut x = 0;
                for i in 0..pps.num_tile_columns_minus1 {
                    x += pps.col_widths.get(i).copied().unwrap_or(1);
                    col_bd[i + 1] = x.min(ctbs_w);
                }
                col_bd[num_cols] = ctbs_w;
                let mut y = 0;
                for i in 0..pps.num_tile_rows_minus1 {
                    y += pps.row_heights.get(i).copied().unwrap_or(1);
                    row_bd[i + 1] = y.min(ctbs_h);
                }
                row_bd[num_rows] = ctbs_h;
            }
            for ry in 0..ctbs_h {
                let tr = (0..num_rows)
                    .find(|&r| ry >= row_bd[r] && ry < row_bd[r + 1])
                    .unwrap_or(0);
                for rx in 0..ctbs_w {
                    let tc = (0..num_cols)
                        .find(|&c| rx >= col_bd[c] && rx < col_bd[c + 1])
                        .unwrap_or(0);
                    tile_id_ctu[ry * ctbs_w + rx] = (tr * num_cols + tc) as u32;
                }
            }
        }

        Self {
            width,
            height,
            c_width,
            c_height,
            ctb_size,
            ctbs_w,
            ctbs_h,
            w4,
            h4,
            w8,
            h8,
            y: vec![128u8; width * height],
            u: vec![128u8; c_width * c_height],
            v: vec![128u8; c_width * c_height],
            decoded_4x4: vec![false; w4 * h4],
            pred_mode_y: vec![255u8; w4 * h4],
            qp_y_8x8: vec![sh.slice_qp_y; w8 * h8],
            ct_depth_8x8: vec![0u8; w8 * h8],
            tq_bypass_8x8: vec![false; w8 * h8],
            slice_id_ctu: vec![0u32; ctbs_w * ctbs_h],
            tile_id_ctu,
            edge_ver_4x4: vec![false; w4 * h4],
            edge_hor_4x4: vec![false; w4 * h4],
            edge_ver_c: vec![false; cw8 * ch8],
            edge_hor_c: vec![false; cw8 * ch8],
            sao: vec![[SaoParams::default(); 3]; ctbs_w * ctbs_h],
            qpy_prev: sh.slice_qp_y,
            cur_qg_x: usize::MAX,
            cur_qg_y: usize::MAX,
            qg_qp_pred: sh.slice_qp_y,
            is_cu_qp_delta_coded: false,
            cu_qp_delta_val: 0,
            deblock_disabled: sh.deblocking_filter_disabled,
            beta_offset_div2: sh.beta_offset_div2,
            tc_offset_div2: sh.tc_offset_div2,
            sao_luma_flag: sh.sao_luma_flag,
            sao_chroma_flag: sh.sao_chroma_flag,
            cb_qp_offset: pps.cb_qp_offset + sh.slice_cb_qp_offset,
            cr_qp_offset: pps.cr_qp_offset + sh.slice_cr_qp_offset,
            loop_filter_across_slices: sh.loop_filter_across_slices_enabled,
            loop_filter_across_tiles: pps.loop_filter_across_tiles_enabled,
            conf_left: (sps.conf_win_left_offset * 2) as usize,
            conf_right: (sps.conf_win_right_offset * 2) as usize,
            conf_top: (sps.conf_win_top_offset * 2) as usize,
            conf_bottom: (sps.conf_win_bottom_offset * 2) as usize,
            full_range: sps.video_full_range,
            matrix_coefficients: sps.matrix_coefficients,
        }
    }

    #[inline]
    fn is_avail_4x4(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return false;
        }
        let x4 = (x as usize) >> 2;
        let y4 = (y as usize) >> 2;
        self.decoded_4x4[y4 * self.w4 + x4]
    }

    #[inline]
    fn mark_decoded(&mut self, x0: usize, y0: usize, size: usize) {
        let x4_0 = x0 >> 2;
        let y4_0 = y0 >> 2;
        let n4 = size >> 2;
        for dy in 0..n4 {
            let yy = y4_0 + dy;
            if yy >= self.h4 {
                break;
            }
            for dx in 0..n4 {
                let xx = x4_0 + dx;
                if xx >= self.w4 {
                    break;
                }
                self.decoded_4x4[yy * self.w4 + xx] = true;
            }
        }
    }

    #[inline]
    fn set_tu_edges_y(&mut self, x0: usize, y0: usize, size: usize) {
        let x4_0 = x0 >> 2;
        let y4_0 = y0 >> 2;
        let n4 = size >> 2;
        if x4_0 < self.w4 {
            for dy in 0..n4 {
                let yy = y4_0 + dy;
                if yy < self.h4 {
                    self.edge_ver_4x4[yy * self.w4 + x4_0] = true;
                }
            }
        }
        if y4_0 < self.h4 {
            for dx in 0..n4 {
                let xx = x4_0 + dx;
                if xx < self.w4 {
                    self.edge_hor_4x4[y4_0 * self.w4 + xx] = true;
                }
            }
        }
    }

    #[inline]
    fn set_tu_edges_c(&mut self, xc: usize, yc: usize, size_c: usize) {
        let cw8 = self.c_width.div_ceil(8);
        let ch8 = self.c_height.div_ceil(8);
        let xc8 = xc >> 3;
        let yc8 = yc >> 3;
        let n8 = (size_c >> 3).max(1);
        if (xc & 7) == 0 && xc8 < cw8 {
            for dy in 0..n8 {
                let yy = yc8 + dy;
                if yy < ch8 {
                    self.edge_ver_c[yy * cw8 + xc8] = true;
                }
            }
        }
        if (yc & 7) == 0 && yc8 < ch8 {
            for dx in 0..n8 {
                let xx = xc8 + dx;
                if xx < cw8 {
                    self.edge_hor_c[yc8 * cw8 + xx] = true;
                }
            }
        }
    }

    #[inline]
    fn set_pred_mode_y(&mut self, x0: usize, y0: usize, size: usize, mode: u8) {
        let x4_0 = x0 >> 2;
        let y4_0 = y0 >> 2;
        let n4 = size >> 2;
        for dy in 0..n4 {
            let yy = y4_0 + dy;
            if yy >= self.h4 {
                break;
            }
            for dx in 0..n4 {
                let xx = x4_0 + dx;
                if xx >= self.w4 {
                    break;
                }
                self.pred_mode_y[yy * self.w4 + xx] = mode;
            }
        }
    }

    #[inline]
    fn set_qp_and_bypass(&mut self, x0: usize, y0: usize, size: usize, qp: i32, tq_bypass: bool) {
        let x8_0 = x0 >> 3;
        let y8_0 = y0 >> 3;
        let n8 = (size >> 3).max(1);
        for dy in 0..n8 {
            let yy = y8_0 + dy;
            if yy >= self.h8 {
                break;
            }
            for dx in 0..n8 {
                let xx = x8_0 + dx;
                if xx >= self.w8 {
                    break;
                }
                self.qp_y_8x8[yy * self.w8 + xx] = qp;
                self.tq_bypass_8x8[yy * self.w8 + xx] = tq_bypass;
            }
        }
    }

    fn qpy_pred(&self, x_qg: usize, y_qg: usize) -> i32 {
        let mask = self.ctb_size - 1;
        let qpy_a = if (x_qg & mask) == 0 || x_qg == 0 {
            self.qpy_prev
        } else {
            self.qp_y_8x8[(y_qg >> 3) * self.w8 + ((x_qg - 1) >> 3)]
        };
        let qpy_b = if (y_qg & mask) == 0 || y_qg == 0 {
            self.qpy_prev
        } else {
            self.qp_y_8x8[((y_qg - 1) >> 3) * self.w8 + (x_qg >> 3)]
        };
        (qpy_a + qpy_b + 1) >> 1
    }

    fn derive_mpm(&self, x0: usize, y0: usize) -> [u8; 3] {
        let cand_l = if x0 > 0 {
            let m = self.pred_mode_y[(y0 >> 2) * self.w4 + ((x0 - 1) >> 2)];
            if m != 255 {
                m
            } else {
                1
            }
        } else {
            1
        };
        let in_same_ctu_row = (y0 & (self.ctb_size - 1)) != 0;
        let cand_a = if y0 > 0 && in_same_ctu_row {
            let m = self.pred_mode_y[((y0 - 1) >> 2) * self.w4 + (x0 >> 2)];
            if m != 255 {
                m
            } else {
                1
            }
        } else {
            1
        };
        if cand_l == cand_a {
            if cand_l < 2 {
                [0, 1, 26]
            } else {
                let m1 = 2 + ((cand_l + 29) % 32);
                let m2 = 2 + ((cand_l - 1) % 32);
                [cand_l, m1, m2]
            }
        } else {
            let m2 = if cand_l != 0 && cand_a != 0 {
                0
            } else if cand_l != 1 && cand_a != 1 {
                1
            } else {
                26
            };
            [cand_l, cand_a, m2]
        }
    }

    fn build_intra_ref(
        &self,
        c_idx: usize,
        x0: usize,
        y0: usize,
        n: usize,
        mode: u8,
        strong_intra_smoothing: bool,
    ) -> (i32, [i32; 64], [i32; 64]) {
        let (plane, pw, ph, scale) = match c_idx {
            0 => (&self.y, self.width, self.height, 1usize),
            1 => (&self.u, self.c_width, self.c_height, 2usize),
            _ => (&self.v, self.c_width, self.c_height, 2usize),
        };
        let x0_i = x0 as i32;
        let y0_i = y0 as i32;
        let mut top = [128i32; 64];
        let mut top_avail = [false; 64];
        let mut left = [128i32; 64];
        let mut left_avail = [false; 64];
        let mut corner = 128i32;
        let mut corner_avail = false;

        let sample_avail = |px: i32, py: i32| -> bool {
            if px < 0 || py < 0 || px >= pw as i32 || py >= ph as i32 {
                return false;
            }
            self.is_avail_4x4(px * scale as i32, py * scale as i32)
        };
        let get_px = |px: i32, py: i32| -> i32 { i32::from(plane[py as usize * pw + px as usize]) };

        for i in 0..(2 * n) {
            let lx = x0_i - 1;
            let ly = y0_i + i as i32;
            if sample_avail(lx, ly) {
                left[i] = get_px(lx, ly);
                left_avail[i] = true;
            }
            let tx = x0_i + i as i32;
            let ty = y0_i - 1;
            if sample_avail(tx, ty) {
                top[i] = get_px(tx, ty);
                top_avail[i] = true;
            }
        }
        if sample_avail(x0_i - 1, y0_i - 1) {
            corner = get_px(x0_i - 1, y0_i - 1);
            corner_avail = true;
        }

        // Reference sample substitution (Section 8.4.4.2.2) walking clockwise from left[2n-1] to top[2n-1].
        let total = 4 * n + 1;
        let mut ring = vec![128i32; total];
        let mut avail = vec![false; total];
        let mut any_avail = false;
        let mut first_avail = 0usize;
        for i in 0..(2 * n) {
            let src = 2 * n - 1 - i;
            ring[i] = left[src];
            avail[i] = left_avail[src];
            if avail[i] && !any_avail {
                any_avail = true;
                first_avail = i;
            }
        }
        ring[2 * n] = corner;
        avail[2 * n] = corner_avail;
        if avail[2 * n] && !any_avail {
            any_avail = true;
            first_avail = 2 * n;
        }
        for i in 0..(2 * n) {
            let dst = 2 * n + 1 + i;
            ring[dst] = top[i];
            avail[dst] = top_avail[i];
            if avail[dst] && !any_avail {
                any_avail = true;
                first_avail = dst;
            }
        }
        if any_avail {
            if !avail[0] {
                let v = ring[first_avail];
                for i in 0..first_avail {
                    ring[i] = v;
                    avail[i] = true;
                }
            }
            for i in 1..total {
                if !avail[i] {
                    ring[i] = ring[i - 1];
                }
            }
        }

        for i in 0..(2 * n) {
            left[i] = ring[2 * n - 1 - i];
            top[i] = ring[2 * n + 1 + i];
        }
        corner = ring[2 * n];

        // Reference sample filtering (Section 8.4.4.2.3): luma only, n >= 8, not DC.
        if c_idx == 0 && n >= 8 && mode != 1 {
            let min_dist = (i32::from(mode) - 26)
                .abs()
                .min((i32::from(mode) - 10).abs());
            let thresh = match n {
                8 => 7,
                16 => 1,
                _ => 0,
            };
            if mode == 0 || min_dist > thresh {
                let bi_int = strong_intra_smoothing
                    && n == 32
                    && (corner + top[63] - 2 * top[31]).abs() < 8
                    && (corner + left[63] - 2 * left[31]).abs() < 8;
                if bi_int {
                    let p_tl = corner;
                    let p_tr = top[63];
                    let p_bl = left[63];
                    for i in 0..63 {
                        let k = i as i32 + 1;
                        top[i] = ((64 - k) * p_tl + k * p_tr + 32) >> 6;
                        left[i] = ((64 - k) * p_tl + k * p_bl + 32) >> 6;
                    }
                } else {
                    let old_corner = corner;
                    let old_top = top;
                    let old_left = left;
                    corner = (old_left[0] + 2 * old_corner + old_top[0] + 2) >> 2;
                    top[0] = (old_corner + 2 * old_top[0] + old_top[1] + 2) >> 2;
                    for i in 1..(2 * n - 1) {
                        top[i] = (old_top[i - 1] + 2 * old_top[i] + old_top[i + 1] + 2) >> 2;
                    }
                    left[0] = (old_corner + 2 * old_left[0] + old_left[1] + 2) >> 2;
                    for i in 1..(2 * n - 1) {
                        left[i] = (old_left[i - 1] + 2 * old_left[i] + old_left[i + 1] + 2) >> 2;
                    }
                }
            }
        }

        (corner, top, left)
    }

    fn predict_intra_block(
        &mut self,
        c_idx: usize,
        x0: usize,
        y0: usize,
        n: usize,
        mode: u8,
        strong_intra_smoothing: bool,
    ) {
        let log2_n = n.ilog2();
        let (corner, top, left) =
            self.build_intra_ref(c_idx, x0, y0, n, mode, strong_intra_smoothing);
        let (plane, pw, ph) = match c_idx {
            0 => (&mut self.y, self.width, self.height),
            1 => (&mut self.u, self.c_width, self.c_height),
            _ => (&mut self.v, self.c_width, self.c_height),
        };
        let mut pred = vec![0u8; n * n];

        if mode == 0 {
            // Planar (Section 8.4.4.2.4).
            let n_i = n as i32;
            let shift = log2_n + 1;
            for y in 0..n {
                let y_i = y as i32;
                for x in 0..n {
                    let x_i = x as i32;
                    let val = ((n_i - 1 - x_i) * left[y]
                        + (x_i + 1) * top[n]
                        + (n_i - 1 - y_i) * top[x]
                        + (y_i + 1) * left[n]
                        + n_i)
                        >> shift;
                    pred[y * n + x] = val.clamp(0, 255) as u8;
                }
            }
        } else if mode == 1 {
            // DC (Section 8.4.4.2.5).
            let mut sum = n as i32;
            for i in 0..n {
                sum += top[i] + left[i];
            }
            let dc = sum >> (log2_n + 1);
            pred.fill(dc.clamp(0, 255) as u8);
            if c_idx == 0 && n < 32 {
                pred[0] = ((left[0] + 2 * dc + top[0] + 2) >> 2).clamp(0, 255) as u8;
                for x in 1..n {
                    pred[x] = ((top[x] + 3 * dc + 2) >> 2).clamp(0, 255) as u8;
                }
                for y in 1..n {
                    pred[y * n] = ((left[y] + 3 * dc + 2) >> 2).clamp(0, 255) as u8;
                }
            }
        } else {
            // Angular modes 2..=34 (Section 8.4.4.2.6).
            let angle = INTRA_PRED_ANGLE[mode as usize];
            let inv_angle = INV_ANGLE[mode as usize];
            let is_ver = mode >= 18;
            let mut ref_buf = [0i32; 129];
            let base = n + 1;
            if is_ver {
                ref_buf[base - 1] = corner;
                ref_buf[base..(n + base)].copy_from_slice(&top[..n]);
                if angle < 0 {
                    let min_x = (n as i32 * angle) >> 5;
                    let mut x = -1i32;
                    while x >= min_x {
                        let idx = (((x * inv_angle) + 128) >> 8) - 1;
                        let sample = if idx < 0 {
                            corner
                        } else {
                            left[(idx as usize).min(2 * n - 1)]
                        };
                        ref_buf[(base as i32 - 1 + x) as usize] = sample;
                        x -= 1;
                    }
                } else {
                    for x in n..=(2 * n) {
                        let idx = x.min(2 * n - 1);
                        ref_buf[base + x] = top[idx];
                    }
                }
                for y in 0..n {
                    let i_idx = ((y as i32 + 1) * angle) >> 5;
                    let i_fact = ((y as i32 + 1) * angle) & 31;
                    for x in 0..n {
                        let r0 = (base as i32 + x as i32 + i_idx) as usize;
                        let val = if i_fact != 0 {
                            ((32 - i_fact) * ref_buf[r0] + i_fact * ref_buf[r0 + 1] + 16) >> 5
                        } else {
                            ref_buf[r0]
                        };
                        pred[y * n + x] = val.clamp(0, 255) as u8;
                    }
                }
                if mode == 26 && c_idx == 0 && n < 32 {
                    for y in 0..n {
                        pred[y * n] = (top[0] + ((left[y] - corner) >> 1)).clamp(0, 255) as u8;
                    }
                }
            } else {
                // Horizontal-ish modes 2..=17.
                ref_buf[base - 1] = corner;
                ref_buf[base..(n + base)].copy_from_slice(&left[..n]);
                if angle < 0 {
                    let min_y = (n as i32 * angle) >> 5;
                    let mut y = -1i32;
                    while y >= min_y {
                        let idx = (((y * inv_angle) + 128) >> 8) - 1;
                        let sample = if idx < 0 {
                            corner
                        } else {
                            top[(idx as usize).min(2 * n - 1)]
                        };
                        ref_buf[(base as i32 - 1 + y) as usize] = sample;
                        y -= 1;
                    }
                } else {
                    for y in n..=(2 * n) {
                        let idx = y.min(2 * n - 1);
                        ref_buf[base + y] = left[idx];
                    }
                }
                for x in 0..n {
                    let i_idx = ((x as i32 + 1) * angle) >> 5;
                    let i_fact = ((x as i32 + 1) * angle) & 31;
                    for y in 0..n {
                        let r0 = (base as i32 + y as i32 + i_idx) as usize;
                        let val = if i_fact != 0 {
                            ((32 - i_fact) * ref_buf[r0] + i_fact * ref_buf[r0 + 1] + 16) >> 5
                        } else {
                            ref_buf[r0]
                        };
                        pred[y * n + x] = val.clamp(0, 255) as u8;
                    }
                }
                if mode == 10 && c_idx == 0 && n < 32 {
                    for x in 0..n {
                        pred[x] = (left[0] + ((top[x] - corner) >> 1)).clamp(0, 255) as u8;
                    }
                }
            }
        }

        for y in 0..n {
            let py = y0 + y;
            if py >= ph {
                break;
            }
            for x in 0..n {
                let px = x0 + x;
                if px >= pw {
                    break;
                }
                plane[py * pw + px] = pred[y * n + x];
            }
        }
    }

    fn apply_deblock_filter(&mut self) {
        if self.deblock_disabled {
            return;
        }
        // Pass 1: Vertical edges (luma on 8x8 grid, chroma on 8x8 chroma = 16x16 luma grid).
        for x8 in 1..self.w8 {
            let x = x8 * 8;
            if x >= self.width {
                break;
            }
            for y4 in 0..self.h4 {
                let y = y4 * 4;
                if y + 3 >= self.height {
                    break;
                }
                if !self.edge_ver_4x4[y4 * self.w4 + (x >> 2)] {
                    continue;
                }
                if !self.can_filter_edge(x - 1, y, x, y) {
                    continue;
                }
                let tq_p = self.tq_bypass_8x8[(y >> 3) * self.w8 + (x8 - 1)];
                let tq_q = self.tq_bypass_8x8[(y >> 3) * self.w8 + x8];
                let qp_p = self.qp_y_8x8[(y >> 3) * self.w8 + (x8 - 1)];
                let qp_q = self.qp_y_8x8[(y >> 3) * self.w8 + x8];
                let qp = (qp_p + qp_q + 1) >> 1;
                let beta =
                    DEBLOCK_BETA_TABLE[(qp + (self.beta_offset_div2 << 1)).clamp(0, 51) as usize];
                let tc =
                    DEBLOCK_TC_TABLE[(qp + 2 + (self.tc_offset_div2 << 1)).clamp(0, 53) as usize];
                if beta == 0 && tc == 0 {
                    continue;
                }
                deblock_luma_edge(&mut self.y, self.width, x, y, true, beta, tc, tq_p, tq_q);
            }
        }
        let cw8 = self.c_width.div_ceil(8);
        let ch8 = self.c_height.div_ceil(8);
        for xc8 in 1..cw8 {
            let xc = xc8 * 8;
            if xc >= self.c_width {
                break;
            }
            let xl = xc * 2;
            for yc4 in 0..(self.c_height / 4) {
                let yc = yc4 * 4;
                if !self.edge_ver_c[(yc >> 3) * cw8 + xc8] {
                    continue;
                }
                let yl = yc * 2;
                if !self.can_filter_edge(xl - 1, yl, xl, yl) {
                    continue;
                }
                let x8 = xl >> 3;
                let y8 = yl >> 3;
                let tq_p = self.tq_bypass_8x8[y8 * self.w8 + (x8 - 1)];
                let tq_q = self.tq_bypass_8x8[y8 * self.w8 + x8];
                let qp_p = self.qp_y_8x8[y8 * self.w8 + (x8 - 1)];
                let qp_q = self.qp_y_8x8[y8 * self.w8 + x8];
                let qp_avg = (qp_p + qp_q + 1) >> 1;
                let qpc_cb = CHROMA_QP_TABLE[(qp_avg + self.cb_qp_offset).clamp(0, 57) as usize];
                let qpc_cr = CHROMA_QP_TABLE[(qp_avg + self.cr_qp_offset).clamp(0, 57) as usize];
                let tc_cb = DEBLOCK_TC_TABLE
                    [(qpc_cb + 2 + (self.tc_offset_div2 << 1)).clamp(0, 53) as usize];
                let tc_cr = DEBLOCK_TC_TABLE
                    [(qpc_cr + 2 + (self.tc_offset_div2 << 1)).clamp(0, 53) as usize];
                if tc_cb > 0 {
                    deblock_chroma_edge(&mut self.u, self.c_width, xc, yc, true, tc_cb, tq_p, tq_q);
                }
                if tc_cr > 0 {
                    deblock_chroma_edge(&mut self.v, self.c_width, xc, yc, true, tc_cr, tq_p, tq_q);
                }
            }
        }

        // Pass 2: Horizontal edges.
        for y8 in 1..self.h8 {
            let y = y8 * 8;
            if y >= self.height {
                break;
            }
            for x4 in 0..self.w4 {
                let x = x4 * 4;
                if x + 3 >= self.width {
                    break;
                }
                if !self.edge_hor_4x4[(y >> 2) * self.w4 + x4] {
                    continue;
                }
                if !self.can_filter_edge(x, y - 1, x, y) {
                    continue;
                }
                let tq_p = self.tq_bypass_8x8[(y8 - 1) * self.w8 + (x >> 3)];
                let tq_q = self.tq_bypass_8x8[y8 * self.w8 + (x >> 3)];
                let qp_p = self.qp_y_8x8[(y8 - 1) * self.w8 + (x >> 3)];
                let qp_q = self.qp_y_8x8[y8 * self.w8 + (x >> 3)];
                let qp = (qp_p + qp_q + 1) >> 1;
                let beta =
                    DEBLOCK_BETA_TABLE[(qp + (self.beta_offset_div2 << 1)).clamp(0, 51) as usize];
                let tc =
                    DEBLOCK_TC_TABLE[(qp + 2 + (self.tc_offset_div2 << 1)).clamp(0, 53) as usize];
                if beta == 0 && tc == 0 {
                    continue;
                }
                deblock_luma_edge(&mut self.y, self.width, x, y, false, beta, tc, tq_p, tq_q);
            }
        }
        for yc8 in 1..ch8 {
            let yc = yc8 * 8;
            if yc >= self.c_height {
                break;
            }
            let yl = yc * 2;
            for xc4 in 0..(self.c_width / 4) {
                let xc = xc4 * 4;
                if !self.edge_hor_c[yc8 * cw8 + (xc >> 3)] {
                    continue;
                }
                let xl = xc * 2;
                if !self.can_filter_edge(xl, yl - 1, xl, yl) {
                    continue;
                }
                let x8 = xl >> 3;
                let y8 = yl >> 3;
                let tq_p = self.tq_bypass_8x8[(y8 - 1) * self.w8 + x8];
                let tq_q = self.tq_bypass_8x8[y8 * self.w8 + x8];
                let qp_p = self.qp_y_8x8[(y8 - 1) * self.w8 + x8];
                let qp_q = self.qp_y_8x8[y8 * self.w8 + x8];
                let qp_avg = (qp_p + qp_q + 1) >> 1;
                let qpc_cb = CHROMA_QP_TABLE[(qp_avg + self.cb_qp_offset).clamp(0, 57) as usize];
                let qpc_cr = CHROMA_QP_TABLE[(qp_avg + self.cr_qp_offset).clamp(0, 57) as usize];
                let tc_cb = DEBLOCK_TC_TABLE
                    [(qpc_cb + 2 + (self.tc_offset_div2 << 1)).clamp(0, 53) as usize];
                let tc_cr = DEBLOCK_TC_TABLE
                    [(qpc_cr + 2 + (self.tc_offset_div2 << 1)).clamp(0, 53) as usize];
                if tc_cb > 0 {
                    deblock_chroma_edge(
                        &mut self.u,
                        self.c_width,
                        xc,
                        yc,
                        false,
                        tc_cb,
                        tq_p,
                        tq_q,
                    );
                }
                if tc_cr > 0 {
                    deblock_chroma_edge(
                        &mut self.v,
                        self.c_width,
                        xc,
                        yc,
                        false,
                        tc_cr,
                        tq_p,
                        tq_q,
                    );
                }
            }
        }
    }

    #[inline]
    fn can_filter_edge(&self, xp: usize, yp: usize, xq: usize, yq: usize) -> bool {
        let rx_p = xp / self.ctb_size;
        let ry_p = yp / self.ctb_size;
        let rx_q = xq / self.ctb_size;
        let ry_q = yq / self.ctb_size;
        let idx_p = ry_p * self.ctbs_w + rx_p;
        let idx_q = ry_q * self.ctbs_w + rx_q;
        if !self.loop_filter_across_slices && self.slice_id_ctu[idx_p] != self.slice_id_ctu[idx_q] {
            return false;
        }
        if !self.loop_filter_across_tiles && self.tile_id_ctu[idx_p] != self.tile_id_ctu[idx_q] {
            return false;
        }
        true
    }

    fn apply_sao_filter(&mut self) {
        if !self.sao_luma_flag && !self.sao_chroma_flag {
            return;
        }
        if self.sao_luma_flag {
            let src = self.y.clone();
            apply_sao_plane(
                &src,
                &mut self.y,
                self.width,
                self.height,
                self.ctb_size,
                self.ctbs_w,
                &self.sao,
                0,
                self.loop_filter_across_slices,
                self.loop_filter_across_tiles,
                &self.slice_id_ctu,
                &self.tile_id_ctu,
            );
        }
        if self.sao_chroma_flag {
            let src_u = self.u.clone();
            let src_v = self.v.clone();
            let ctb_c = self.ctb_size / 2;
            apply_sao_plane(
                &src_u,
                &mut self.u,
                self.c_width,
                self.c_height,
                ctb_c,
                self.ctbs_w,
                &self.sao,
                1,
                self.loop_filter_across_slices,
                self.loop_filter_across_tiles,
                &self.slice_id_ctu,
                &self.tile_id_ctu,
            );
            apply_sao_plane(
                &src_v,
                &mut self.v,
                self.c_width,
                self.c_height,
                ctb_c,
                self.ctbs_w,
                &self.sao,
                2,
                self.loop_filter_across_slices,
                self.loop_filter_across_tiles,
                &self.slice_id_ctu,
                &self.tile_id_ctu,
            );
        }
    }

    fn to_decoded_frame(&self) -> DecodedVideoFrame {
        let out_w = self.width.saturating_sub(self.conf_left + self.conf_right);
        let out_h = self.height.saturating_sub(self.conf_top + self.conf_bottom);
        let out_cw = out_w / 2;
        let out_ch = out_h / 2;
        let cl = self.conf_left / 2;
        let ct = self.conf_top / 2;
        let mut y = Vec::with_capacity(out_w * out_h);
        let mut u = Vec::with_capacity(out_cw * out_ch);
        let mut v = Vec::with_capacity(out_cw * out_ch);
        for row in 0..out_h {
            let off = (self.conf_top + row) * self.width + self.conf_left;
            y.extend_from_slice(&self.y[off..off + out_w]);
        }
        for row in 0..out_ch {
            let off = (ct + row) * self.c_width + cl;
            u.extend_from_slice(&self.u[off..off + out_cw]);
            v.extend_from_slice(&self.v[off..off + out_cw]);
        }
        DecodedVideoFrame {
            width: out_w as u32,
            height: out_h as u32,
            y,
            u,
            v,
            full_range: self.full_range,
            matrix_coefficients: self.matrix_coefficients,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn deblock_luma_edge(
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    vertical: bool,
    beta: i32,
    tc: i32,
    tq_p: bool,
    tq_q: bool,
) {
    let get = |p: &[u8], k: usize, idx: i32| -> i32 {
        if vertical {
            i32::from(p[(y + k) * stride + (x as i32 + idx) as usize])
        } else {
            i32::from(p[(y as i32 + idx) as usize * stride + (x + k)])
        }
    };
    let set = |p: &mut [u8], k: usize, idx: i32, val: i32| {
        let clamped = val.clamp(0, 255) as u8;
        if vertical {
            p[(y + k) * stride + (x as i32 + idx) as usize] = clamped;
        } else {
            p[(y as i32 + idx) as usize * stride + (x + k)] = clamped;
        }
    };

    let p0_0 = get(plane, 0, -1);
    let p1_0 = get(plane, 0, -2);
    let p2_0 = get(plane, 0, -3);
    let q0_0 = get(plane, 0, 0);
    let q1_0 = get(plane, 0, 1);
    let q2_0 = get(plane, 0, 2);

    let p0_3 = get(plane, 3, -1);
    let p1_3 = get(plane, 3, -2);
    let p2_3 = get(plane, 3, -3);
    let q0_3 = get(plane, 3, 0);
    let q1_3 = get(plane, 3, 1);
    let q2_3 = get(plane, 3, 2);

    let dp0 = (p2_0 - 2 * p1_0 + p0_0).abs();
    let dp3 = (p2_3 - 2 * p1_3 + p0_3).abs();
    let dq0 = (q2_0 - 2 * q1_0 + q0_0).abs();
    let dq3 = (q2_3 - 2 * q1_3 + q0_3).abs();
    let dpq0 = dp0 + dq0;
    let dpq3 = dp3 + dq3;
    let dp = dp0 + dp3;
    let dq = dq0 + dq3;
    let d = dpq0 + dpq3;
    if d >= beta {
        return;
    }

    let p3_0 = get(plane, 0, -4);
    let q3_0 = get(plane, 0, 3);
    let p3_3 = get(plane, 3, -4);
    let q3_3 = get(plane, 3, 3);
    let d_sam0 = 2 * dpq0 < (beta >> 2)
        && (p3_0 - p0_0).abs() + (q0_0 - q3_0).abs() < (beta >> 3)
        && (p0_0 - q0_0).abs() < ((5 * tc + 1) >> 1);
    let d_sam3 = 2 * dpq3 < (beta >> 2)
        && (p3_3 - p0_3).abs() + (q0_3 - q3_3).abs() < (beta >> 3)
        && (p0_3 - q0_3).abs() < ((5 * tc + 1) >> 1);
    let strong = d_sam0 && d_sam3;

    if strong {
        let tc2 = tc * 2;
        for k in 0..4 {
            let p3 = get(plane, k, -4);
            let p2 = get(plane, k, -3);
            let p1 = get(plane, k, -2);
            let p0 = get(plane, k, -1);
            let q0 = get(plane, k, 0);
            let q1 = get(plane, k, 1);
            let q2 = get(plane, k, 2);
            let q3 = get(plane, k, 3);
            if !tq_p {
                set(
                    plane,
                    k,
                    -1,
                    p0 + (((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) - p0).clamp(-tc2, tc2),
                );
                set(
                    plane,
                    k,
                    -2,
                    p1 + (((p2 + p1 + p0 + q0 + 2) >> 2) - p1).clamp(-tc2, tc2),
                );
                set(
                    plane,
                    k,
                    -3,
                    p2 + (((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) - p2).clamp(-tc2, tc2),
                );
            }
            if !tq_q {
                set(
                    plane,
                    k,
                    0,
                    q0 + (((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) - q0).clamp(-tc2, tc2),
                );
                set(
                    plane,
                    k,
                    1,
                    q1 + (((p0 + q0 + q1 + q2 + 2) >> 2) - q1).clamp(-tc2, tc2),
                );
                set(
                    plane,
                    k,
                    2,
                    q2 + (((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3) - q2).clamp(-tc2, tc2),
                );
            }
        }
    } else {
        let dep = dp < ((beta + (beta >> 1)) >> 3);
        let deq = dq < ((beta + (beta >> 1)) >> 3);
        let tc_half = tc >> 1;
        for k in 0..4 {
            let p2 = get(plane, k, -3);
            let p1 = get(plane, k, -2);
            let p0 = get(plane, k, -1);
            let q0 = get(plane, k, 0);
            let q1 = get(plane, k, 1);
            let q2 = get(plane, k, 2);
            let delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
            if delta.abs() >= tc * 10 {
                continue;
            }
            let delta_c = delta.clamp(-tc, tc);
            if !tq_p {
                set(plane, k, -1, p0 + delta_c);
                if dep {
                    let dp1 = ((((p2 + p0 + 1) >> 1) - p1 + delta_c) >> 1).clamp(-tc_half, tc_half);
                    set(plane, k, -2, p1 + dp1);
                }
            }
            if !tq_q {
                set(plane, k, 0, q0 - delta_c);
                if deq {
                    let dq1 = ((((q2 + q0 + 1) >> 1) - q1 - delta_c) >> 1).clamp(-tc_half, tc_half);
                    set(plane, k, 1, q1 + dq1);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn deblock_chroma_edge(
    plane: &mut [u8],
    stride: usize,
    x: usize,
    y: usize,
    vertical: bool,
    tc: i32,
    tq_p: bool,
    tq_q: bool,
) {
    for k in 0..4 {
        let (p1, p0, q0, q1) = if vertical {
            (
                i32::from(plane[(y + k) * stride + x - 2]),
                i32::from(plane[(y + k) * stride + x - 1]),
                i32::from(plane[(y + k) * stride + x]),
                i32::from(plane[(y + k) * stride + x + 1]),
            )
        } else {
            (
                i32::from(plane[(y - 2) * stride + x + k]),
                i32::from(plane[(y - 1) * stride + x + k]),
                i32::from(plane[y * stride + x + k]),
                i32::from(plane[(y + 1) * stride + x + k]),
            )
        };
        let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
        if vertical {
            if !tq_p {
                plane[(y + k) * stride + x - 1] = (p0 + delta).clamp(0, 255) as u8;
            }
            if !tq_q {
                plane[(y + k) * stride + x] = (q0 - delta).clamp(0, 255) as u8;
            }
        } else {
            if !tq_p {
                plane[(y - 1) * stride + x + k] = (p0 + delta).clamp(0, 255) as u8;
            }
            if !tq_q {
                plane[y * stride + x + k] = (q0 - delta).clamp(0, 255) as u8;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_sao_plane(
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ctb_size: usize,
    ctbs_w: usize,
    sao: &[[SaoParams; 3]],
    c_idx: usize,
    across_slices: bool,
    across_tiles: bool,
    slice_id: &[u32],
    tile_id: &[u32],
) {
    let ctbs_h = h.div_ceil(ctb_size);
    for ry in 0..ctbs_h {
        let y0 = ry * ctb_size;
        let y1 = (y0 + ctb_size).min(h);
        for rx in 0..ctbs_w {
            let x0 = rx * ctb_size;
            let x1 = (x0 + ctb_size).min(w);
            let ctu_idx = ry * ctbs_w + rx;
            let p = sao[ctu_idx][c_idx];
            if p.type_idx == 0 {
                continue;
            }
            if p.type_idx == 1 {
                // Band Offset.
                let mut band_lut = [0i32; 32];
                for j in 0..4usize {
                    let b = (usize::from(p.band_position) + j) & 31;
                    band_lut[b] = i32::from(p.offsets[j]);
                }
                for y in y0..y1 {
                    let row = y * w;
                    for x in x0..x1 {
                        let c = i32::from(src[row + x]);
                        let off = band_lut[(c as usize) >> 3];
                        dst[row + x] = (c + off).clamp(0, 255) as u8;
                    }
                }
            } else {
                // Edge Offset.
                let ((dx0, dy0), (dx1, dy1)) = SAO_EO_OFFSETS[(p.eo_class & 3) as usize];
                let my_slice = slice_id[ctu_idx];
                let my_tile = tile_id[ctu_idx];
                for y in y0..y1 {
                    let row = y * w;
                    for x in x0..x1 {
                        let nx0 = x as i32 + dx0;
                        let ny0 = y as i32 + dy0;
                        let nx1 = x as i32 + dx1;
                        let ny1 = y as i32 + dy1;
                        if nx0 < 0
                            || ny0 < 0
                            || nx0 >= w as i32
                            || ny0 >= h as i32
                            || nx1 < 0
                            || ny1 < 0
                            || nx1 >= w as i32
                            || ny1 >= h as i32
                        {
                            continue;
                        }
                        if !across_slices || !across_tiles {
                            let ctu0 =
                                (ny0 as usize / ctb_size) * ctbs_w + (nx0 as usize / ctb_size);
                            let ctu1 =
                                (ny1 as usize / ctb_size) * ctbs_w + (nx1 as usize / ctb_size);
                            if !across_slices
                                && (slice_id[ctu0] != my_slice || slice_id[ctu1] != my_slice)
                            {
                                continue;
                            }
                            if !across_tiles
                                && (tile_id[ctu0] != my_tile || tile_id[ctu1] != my_tile)
                            {
                                continue;
                            }
                        }
                        let c = i32::from(src[row + x]);
                        let n0 = i32::from(src[ny0 as usize * w + nx0 as usize]);
                        let n1 = i32::from(src[ny1 as usize * w + nx1 as usize]);
                        let s0 = (c - n0).signum();
                        let s1 = (c - n1).signum();
                        let edge_idx = (2 + s0 + s1) as usize;
                        let cat = SAO_EDGE_IDX_TO_CAT[edge_idx];
                        if cat > 0 {
                            let off = i32::from(p.offsets[(cat - 1) as usize]);
                            dst[row + x] = (c + off).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }
    }
}

/// Applies 1D inverse DST-4 to 4 elements (ITU-T H.265 Eq. 8-307 transpose).
#[inline]
fn idst4_1d(src: &[i32; 4], dst: &mut [i32; 4], shift: u32) {
    let add = 1i32 << (shift - 1);
    for col in 0..4 {
        let mut sum = 0i32;
        for row in 0..4 {
            sum += src[row] * DST_4X4[row][col];
        }
        dst[col] = (sum + add) >> shift;
    }
}

/// Applies 1D inverse DCT-II of size `N` (`4, 8, 16, 32`) using the exact ITU-T H.265 matrix.
fn idct_1d(n: usize, src: &[i32], dst: &mut [i32], shift: u32) {
    let add = 1i32 << (shift - 1);
    for (col, out) in dst.iter_mut().enumerate().take(n) {
        let mut sum = 0i32;
        for (row, &s) in src.iter().enumerate().take(n) {
            if s != 0 {
                sum += s * dct_coeff(n, row, col);
            }
        }
        *out = (sum + add) >> shift;
    }
}

/// Dequantizes and inverse-transforms a residual coefficient block (`n x n`),
/// adding the result onto `plane[y0..y0+n, x0..x0+n]`.
#[allow(clippy::too_many_arguments)]
fn dequant_itransform_add(
    plane: &mut [u8],
    pw: usize,
    ph: usize,
    x0: usize,
    y0: usize,
    n: usize,
    log2_n: u8,
    c_idx: usize,
    coeffs: &[i32],
    qp: i32,
    scaling: &ScalingLists,
    transform_skip: bool,
    tq_bypass: bool,
) {
    if tq_bypass {
        for y in 0..n {
            let py = y0 + y;
            if py >= ph {
                break;
            }
            for x in 0..n {
                let px = x0 + x;
                if px >= pw {
                    break;
                }
                let p = i32::from(plane[py * pw + px]);
                plane[py * pw + px] = (p + coeffs[y * n + x]).clamp(0, 255) as u8;
            }
        }
        return;
    }

    // Dequantize (ITU-T H.265 Section 8.6.3, 8-bit).
    let size_id = usize::from(log2_n - 2);
    let matrix_id = c_idx; // Intra: 0 = Y, 1 = Cb, 2 = Cr.
    let bd_shift = u32::from(log2_n + 3); // 8 + log2_n - 5
    let bd_offset = 1i32 << (bd_shift - 1);
    let q_div = qp.div_euclid(6);
    let q_rem = qp.rem_euclid(6) as usize;
    let ls = LEVEL_SCALE[q_rem];

    let mut d = vec![0i32; n * n];
    for y in 0..n {
        for x in 0..n {
            let c = coeffs[y * n + x];
            if c == 0 {
                continue;
            }
            let m = scaling.weight(size_id, matrix_id, x, y);
            let scaled = if q_div >= 0 {
                ((c.wrapping_mul(m).wrapping_mul(ls)) << q_div).wrapping_add(bd_offset) >> bd_shift
            } else {
                let neg_sh = (-q_div) as u32;
                ((c.wrapping_mul(m).wrapping_mul(ls)) >> neg_sh).wrapping_add(bd_offset) >> bd_shift
            };
            d[y * n + x] = scaled.clamp(-32768, 32767);
        }
    }

    if transform_skip {
        // 8-bit 4x4 transform_skip (Section 8.6.4.1 Eq. 8-302): ((d << 7) + 2048) >> 12 == (d + 16) >> 5.
        for y in 0..n {
            let py = y0 + y;
            if py >= ph {
                break;
            }
            for x in 0..n {
                let px = x0 + x;
                if px >= pw {
                    break;
                }
                let r = (d[y * n + x] + 16) >> 5;
                let p = i32::from(plane[py * pw + px]);
                plane[py * pw + px] = (p + r).clamp(0, 255) as u8;
            }
        }
        return;
    }

    // 2D Inverse Transform (Section 8.6.4.2): stage 1 shift 7, clip to i16; stage 2 shift 12.
    let use_dst4 = n == 4 && c_idx == 0;
    let mut g = vec![0i32; n * n];
    if use_dst4 {
        let mut col_in = [0i32; 4];
        let mut col_out = [0i32; 4];
        for x in 0..4 {
            for y in 0..4 {
                col_in[y] = d[y * 4 + x];
            }
            idst4_1d(&col_in, &mut col_out, 7);
            for y in 0..4 {
                g[y * 4 + x] = col_out[y].clamp(-32768, 32767);
            }
        }
        let mut row_in = [0i32; 4];
        let mut row_out = [0i32; 4];
        for y in 0..4 {
            let py = y0 + y;
            if py >= ph {
                break;
            }
            for x in 0..4 {
                row_in[x] = g[y * 4 + x];
            }
            idst4_1d(&row_in, &mut row_out, 12);
            for (x, &ro) in row_out.iter().enumerate() {
                let px = x0 + x;
                if px >= pw {
                    break;
                }
                let p = i32::from(plane[py * pw + px]);
                plane[py * pw + px] = (p + ro).clamp(0, 255) as u8;
            }
        }
    } else {
        let mut col_in = vec![0i32; n];
        let mut col_out = vec![0i32; n];
        for x in 0..n {
            let mut any = false;
            for y in 0..n {
                let v = d[y * n + x];
                col_in[y] = v;
                if v != 0 {
                    any = true;
                }
            }
            if !any {
                continue;
            }
            idct_1d(n, &col_in, &mut col_out, 7);
            for y in 0..n {
                g[y * n + x] = col_out[y].clamp(-32768, 32767);
            }
        }
        let mut row_out = vec![0i32; n];
        for y in 0..n {
            let py = y0 + y;
            if py >= ph {
                break;
            }
            let row = &g[y * n..(y + 1) * n];
            if row.iter().all(|&v| v == 0) {
                continue;
            }
            idct_1d(n, row, &mut row_out, 12);
            for (x, &ro) in row_out.iter().enumerate().take(n) {
                let px = x0 + x;
                if px >= pw {
                    break;
                }
                let p = i32::from(plane[py * pw + px]);
                plane[py * pw + px] = (p + ro).clamp(0, 255) as u8;
            }
        }
    }
}

/// Pure-Rust HEVC / H.265 Main Profile Intra decoder.
pub struct HevcDecoder {
    vps_map: BTreeMap<u8, Vps>,
    sps_map: BTreeMap<u8, Sps>,
    pps_map: BTreeMap<u8, Pps>,
    nal_length_size: usize,
    current_pic: Option<HevcPicture>,
    output_queue: Vec<DecodedVideoFrame>,
    slice_counter: u32,
}

impl Default for HevcDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl HevcDecoder {
    pub fn new() -> Self {
        Self {
            vps_map: BTreeMap::new(),
            sps_map: BTreeMap::new(),
            pps_map: BTreeMap::new(),
            nal_length_size: 4,
            current_pic: None,
            output_queue: Vec::new(),
            slice_counter: 0,
        }
    }

    /// Loads parameter sets and `nal_length_size` from an MP4 `hvcC` configuration record.
    pub fn configure_hvcc(&mut self, hvcc: &HvccConfig) -> Result<(), i32> {
        self.nal_length_size = hvcc.nal_length_size;
        for nal in &hvcc.vps_list {
            self.decode_nal(nal)?;
        }
        for nal in &hvcc.sps_list {
            self.decode_nal(nal)?;
        }
        for nal in &hvcc.pps_list {
            self.decode_nal(nal)?;
        }
        Ok(())
    }

    /// Decodes a complete Annex B H.265 byte stream and returns all decoded frames.
    pub fn decode_annex_b(&mut self, data: &[u8]) -> Result<Vec<DecodedVideoFrame>, i32> {
        let nals = split_annex_b_nals(data);
        for nal in nals {
            self.decode_nal(nal)?;
        }
        self.flush();
        Ok(std::mem::take(&mut self.output_queue))
    }

    /// Decodes a single length-prefixed MP4 `hvc1`/`hev1` access unit.
    pub fn decode_mp4_sample(&mut self, sample: &[u8]) -> Result<Vec<DecodedVideoFrame>, i32> {
        let nals = split_length_prefixed_nals(sample, self.nal_length_size)?;
        for nal in nals {
            self.decode_nal(nal)?;
        }
        Ok(std::mem::take(&mut self.output_queue))
    }

    /// Finalizes the currently buffered picture (if any) and pushes it to the output queue.
    pub fn flush(&mut self) {
        if let Some(mut pic) = self.current_pic.take() {
            pic.apply_deblock_filter();
            pic.apply_sao_filter();
            self.output_queue.push(pic.to_decoded_frame());
        }
    }

    /// Drains all completed frames currently in the output queue.
    pub fn take_frames(&mut self) -> Vec<DecodedVideoFrame> {
        std::mem::take(&mut self.output_queue)
    }

    /// Feeds one raw NAL unit (without start code or length prefix).
    pub fn decode_nal(&mut self, raw_nal: &[u8]) -> Result<(), i32> {
        if raw_nal.len() < 2 {
            return Ok(());
        }
        let (hdr, payload) = HevcNalHeader::parse(raw_nal)?;
        let (rbsp, ep_raw_offsets) = unescape_rbsp_with_ep(payload);
        match hdr.nal_unit_type {
            NAL_VPS => {
                let vps = Vps::parse(&rbsp)?;
                if (vps.vps_id as usize) < MAX_VPS_COUNT {
                    self.vps_map.insert(vps.vps_id, vps);
                }
            }
            NAL_SPS => {
                let sps = Sps::parse(&rbsp)?;
                self.sps_map.insert(sps.sps_id, sps);
            }
            NAL_PPS => {
                let pps = Pps::parse(&rbsp)?;
                self.pps_map.insert(pps.pps_id, pps);
            }
            t if (NAL_TRAIL_N..=NAL_RASL_R).contains(&t)
                || (NAL_BLA_W_LP..=NAL_CRA_NUT).contains(&t) =>
            {
                let (sh, sps_id) = SliceHeader::parse(hdr, &rbsp, &self.sps_map, &self.pps_map)?;
                if sh.first_slice_segment_in_pic {
                    self.flush();
                }
                let sps = self.sps_map[&sps_id].clone();
                let pps = self.pps_map[&sh.pps_id].clone();
                if self.current_pic.is_none() {
                    self.current_pic = Some(HevcPicture::new(&sps, &pps, &sh));
                }
                self.slice_counter = self.slice_counter.wrapping_add(1);
                let slice_id = self.slice_counter;
                self.decode_slice_data(&sps, &pps, &sh, &rbsp, &ep_raw_offsets, slice_id)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn decode_slice_data(
        &mut self,
        sps: &Sps,
        pps: &Pps,
        sh: &SliceHeader,
        rbsp: &[u8],
        ep_raw_offsets: &[usize],
        slice_id: u32,
    ) -> Result<(), i32> {
        let scaling = pps
            .scaling_list_override
            .as_ref()
            .unwrap_or(&sps.scaling_lists);
        let mut cabac = HevcCabacDecoder::new(rbsp, sh.data_byte_offset, sh.slice_qp_y);
        let pic = self.current_pic.as_mut().ok_or(MF_E_INVALIDMEDIATYPE)?;
        pic.qpy_prev = sh.slice_qp_y;
        pic.cur_qg_x = usize::MAX;
        pic.cur_qg_y = usize::MAX;
        pic.qg_qp_pred = sh.slice_qp_y;

        let ctbs_w = sps.pic_width_in_ctbs();
        let ctbs_h = sps.pic_height_in_ctbs();
        let total_ctbs = ctbs_w * ctbs_h;
        let ctb_size = sps.ctb_size();
        let log2_ctb = sps.log2_ctb_size;
        let mut ctb_addr = sh.slice_segment_address;
        let mut saved_wpp_ctx: Option<CabacContexts> = None;
        let mut wpp_entry_idx: usize = 0;
        let mut wpp_raw_byte_offset: usize =
            rbsp_to_raw_offset(sh.data_byte_offset, ep_raw_offsets);

        while ctb_addr < total_ctbs {
            let rx = ctb_addr % ctbs_w;
            let ry = ctb_addr / ctbs_w;
            let x_ctb = rx * ctb_size;
            let y_ctb = ry * ctb_size;

            // WPP (entropy_coding_sync_enabled_flag): at the start of each new CTB row
            // (rx == 0, after the first CTB of the slice), sync CABAC contexts from the
            // saved state of CTB (1, ry-1) and restart the arithmetic decoder at the
            // byte-aligned substream offset (ITU-T H.265 Sections 7.3.8.1, 7.4.7.1, and 9.3.2.2).
            // Per Section 7.4.7.1, entry_point_offset_minus1 counts raw payload bytes
            // including emulation-prevention (0x03) bytes.
            if pps.entropy_coding_sync_enabled && rx == 0 && ctb_addr > sh.slice_segment_address {
                let next_offset = if let Some(&ep_len) = sh.entry_point_offsets.get(wpp_entry_idx) {
                    wpp_raw_byte_offset = wpp_raw_byte_offset.saturating_add(ep_len);
                    wpp_entry_idx += 1;
                    raw_to_rbsp_offset(wpp_raw_byte_offset, ep_raw_offsets)
                } else {
                    cabac.next_aligned_byte()
                };
                let ctx = saved_wpp_ctx
                    .take()
                    .unwrap_or_else(|| CabacContexts::init_i_slice(sh.slice_qp_y));
                cabac.reinit_with_ctx(next_offset, ctx);
                pic.qpy_prev = sh.slice_qp_y;
                pic.cur_qg_x = usize::MAX;
                pic.cur_qg_y = usize::MAX;
                pic.qg_qp_pred = sh.slice_qp_y;
            }

            // SAO syntax (Section 7.3.8.3).
            if sh.sao_luma_flag || sh.sao_chroma_flag {
                Self::decode_sao(&mut cabac, pic, sh, rx, ry, ctbs_w);
            }

            // Coding quadtree (Section 7.3.8.4).
            Self::decode_coding_quadtree(
                &mut cabac, pic, sps, pps, sh, scaling, x_ctb, y_ctb, log2_ctb, 0,
            );

            // Save CABAC context states right after CTB (1, ry) for the next WPP row.
            if pps.entropy_coding_sync_enabled && rx == 1 && ctbs_w > 1 {
                saved_wpp_ctx = Some(cabac.ctx.clone());
            }

            pic.slice_id_ctu[ctb_addr] = slice_id;
            let end_of_slice = cabac.decode_terminate();
            ctb_addr += 1;
            if end_of_slice != 0 {
                break;
            }
        }
        Ok(())
    }

    fn decode_sao(
        cabac: &mut HevcCabacDecoder<'_>,
        pic: &mut HevcPicture,
        sh: &SliceHeader,
        rx: usize,
        ry: usize,
        ctbs_w: usize,
    ) {
        let ctu_idx = ry * ctbs_w + rx;
        let mut merge_left = false;
        let mut merge_up = false;
        if rx > 0 {
            merge_left = cabac.decode_bin(|c| &mut c.sao_merge_flag[0]) != 0;
        }
        if ry > 0 && !merge_left {
            merge_up = cabac.decode_bin(|c| &mut c.sao_merge_flag[0]) != 0;
        }
        if merge_left {
            pic.sao[ctu_idx] = pic.sao[ctu_idx - 1];
            return;
        }
        if merge_up {
            pic.sao[ctu_idx] = pic.sao[ctu_idx - ctbs_w];
            return;
        }
        for c_idx in 0..3usize {
            let enabled = if c_idx == 0 {
                sh.sao_luma_flag
            } else {
                sh.sao_chroma_flag
            };
            if !enabled {
                continue;
            }
            let type_idx = if c_idx == 2 {
                pic.sao[ctu_idx][1].type_idx
            } else {
                cabac.decode_sao_type_idx()
            };
            let mut sp = SaoParams {
                type_idx,
                ..SaoParams::default()
            };
            if type_idx != 0 {
                let mut offsets = [0i32; 4];
                for off in &mut offsets {
                    *off = cabac.decode_sao_offset_abs();
                }
                if type_idx == 1 {
                    for off in &mut offsets {
                        if *off != 0 && cabac.decode_bypass() != 0 {
                            *off = -*off;
                        }
                    }
                    sp.band_position = cabac.decode_bypass_bins(5) as u8;
                } else {
                    if c_idx == 2 {
                        sp.eo_class = pic.sao[ctu_idx][1].eo_class;
                    } else {
                        sp.eo_class = cabac.decode_bypass_bins(2) as u8;
                    }
                    offsets[2] = -offsets[2];
                    offsets[3] = -offsets[3];
                }
                for (dst, &off) in sp.offsets.iter_mut().zip(&offsets) {
                    *dst = off as i8;
                }
            }
            pic.sao[ctu_idx][c_idx] = sp;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_coding_quadtree(
        cabac: &mut HevcCabacDecoder<'_>,
        pic: &mut HevcPicture,
        sps: &Sps,
        pps: &Pps,
        sh: &SliceHeader,
        scaling: &ScalingLists,
        x0: usize,
        y0: usize,
        log2_cb_size: u8,
        cqt_depth: u8,
    ) {
        let cb_size = 1usize << log2_cb_size;
        let split = if x0 + cb_size <= pic.width
            && y0 + cb_size <= pic.height
            && log2_cb_size > sps.log2_min_cb_size
        {
            // Context derivation (ITU-T H.265 Section 9.3.4.2.2, Table 9-37): condL + condA.
            let x8 = x0 >> 3;
            let y8 = y0 >> 3;
            let cond_l = x0 > 0
                && pic.is_avail_4x4(x0 as i32 - 1, y0 as i32)
                && pic.ct_depth_8x8[y8 * pic.w8 + (x8 - 1)] > cqt_depth;
            let cond_a = y0 > 0
                && pic.is_avail_4x4(x0 as i32, y0 as i32 - 1)
                && pic.ct_depth_8x8[(y8 - 1) * pic.w8 + x8] > cqt_depth;
            let ctx_inc = usize::from(cond_l) + usize::from(cond_a);
            cabac.decode_bin(|c| &mut c.split_cu_flag[ctx_inc]) != 0
        } else {
            log2_cb_size > sps.log2_min_cb_size
        };

        if split {
            let half = cb_size >> 1;
            let next_log2 = log2_cb_size - 1;
            let next_depth = cqt_depth + 1;
            Self::decode_coding_quadtree(
                cabac, pic, sps, pps, sh, scaling, x0, y0, next_log2, next_depth,
            );
            if x0 + half < pic.width {
                Self::decode_coding_quadtree(
                    cabac,
                    pic,
                    sps,
                    pps,
                    sh,
                    scaling,
                    x0 + half,
                    y0,
                    next_log2,
                    next_depth,
                );
            }
            if y0 + half < pic.height {
                Self::decode_coding_quadtree(
                    cabac,
                    pic,
                    sps,
                    pps,
                    sh,
                    scaling,
                    x0,
                    y0 + half,
                    next_log2,
                    next_depth,
                );
            }
            if x0 + half < pic.width && y0 + half < pic.height {
                Self::decode_coding_quadtree(
                    cabac,
                    pic,
                    sps,
                    pps,
                    sh,
                    scaling,
                    x0 + half,
                    y0 + half,
                    next_log2,
                    next_depth,
                );
            }
        } else {
            let x8_0 = x0 >> 3;
            let y8_0 = y0 >> 3;
            let n8 = (cb_size >> 3).max(1);
            for dy in 0..n8 {
                let yy = y8_0 + dy;
                if yy >= pic.h8 {
                    break;
                }
                for dx in 0..n8 {
                    let xx = x8_0 + dx;
                    if xx >= pic.w8 {
                        break;
                    }
                    pic.ct_depth_8x8[yy * pic.w8 + xx] = cqt_depth;
                }
            }
            Self::decode_coding_unit(cabac, pic, sps, pps, sh, scaling, x0, y0, log2_cb_size);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_coding_unit(
        cabac: &mut HevcCabacDecoder<'_>,
        pic: &mut HevcPicture,
        sps: &Sps,
        pps: &Pps,
        sh: &SliceHeader,
        scaling: &ScalingLists,
        x0: usize,
        y0: usize,
        log2_cb_size: u8,
    ) {
        let cb_size = 1usize << log2_cb_size;
        let tq_bypass = if pps.transquant_bypass_enabled {
            cabac.decode_bin(|c| &mut c.cu_transquant_bypass_flag[0]) != 0
        } else {
            false
        };

        // I-slice: part_mode is 2Nx2N (0) or NxN (1, only when log2_cb_size == log2_min_cb_size).
        let is_nxn = if log2_cb_size == sps.log2_min_cb_size {
            cabac.decode_bin(|c| &mut c.part_mode[0]) == 0
        } else {
            false
        };

        let pb_split = if is_nxn { 2usize } else { 1usize };
        let pb_size = cb_size / pb_split;
        let mut prev_flag = [[false; 2]; 2];
        let mut luma_modes = [[0u8; 2]; 2];

        // Pass 1: decode prev_intra_luma_pred_flag for all PBs in CU.
        for row in prev_flag.iter_mut().take(pb_split) {
            for cell in row.iter_mut().take(pb_split) {
                *cell = cabac.decode_bin(|c| &mut c.prev_intra_luma_pred_flag[0]) != 0;
            }
        }
        // Pass 2: decode mpm_idx or rem_intra_luma_pred_mode and derive luma_modes.
        for j in 0..pb_split {
            for i in 0..pb_split {
                let xp = x0 + i * pb_size;
                let yp = y0 + j * pb_size;
                let mpm = pic.derive_mpm(xp, yp);
                let mode = if prev_flag[j][i] {
                    if cabac.decode_bypass() == 0 {
                        mpm[0]
                    } else if cabac.decode_bypass() == 0 {
                        mpm[1]
                    } else {
                        mpm[2]
                    }
                } else {
                    let mut rem = cabac.decode_bypass_bins(5) as u8;
                    let mut sorted = mpm;
                    sorted.sort_unstable();
                    for &s in &sorted {
                        if rem >= s {
                            rem += 1;
                        }
                    }
                    rem
                };
                luma_modes[j][i] = mode;
                pic.set_pred_mode_y(xp, yp, pb_size, mode);
            }
        }

        let chroma_mode = cabac.decode_intra_chroma_pred_mode(luma_modes[0][0]);

        // Determine initial QpY for this CU (updated in transform_unit if cu_qp_delta is coded).
        let qg_size = 1usize << (sps.log2_ctb_size.saturating_sub(pps.diff_cu_qp_delta_depth));
        let x_qg = x0 & !(qg_size - 1);
        let y_qg = y0 & !(qg_size - 1);
        if pps.cu_qp_delta_enabled && (x_qg != pic.cur_qg_x || y_qg != pic.cur_qg_y) {
            pic.cur_qg_x = x_qg;
            pic.cur_qg_y = y_qg;
            pic.is_cu_qp_delta_coded = false;
            pic.cu_qp_delta_val = 0;
            pic.qg_qp_pred = pic.qpy_pred(x_qg, y_qg);
        }
        let qp_pred = pic.qg_qp_pred;
        let mut cu_qp = if pps.cu_qp_delta_enabled {
            (qp_pred + pic.cu_qp_delta_val + 52) % 52
        } else {
            sh.slice_qp_y
        };
        // Decode transform tree (reconstructs intra prediction + residual for every TU).
        Self::decode_transform_tree(
            cabac,
            pic,
            sps,
            pps,
            scaling,
            x0,
            y0,
            x0,
            y0,
            log2_cb_size,
            0,
            0,
            is_nxn,
            chroma_mode,
            &luma_modes,
            pb_size,
            x0,
            y0,
            tq_bypass,
            false,
            false,
            qp_pred,
            &mut cu_qp,
        );

        pic.set_qp_and_bypass(x0, y0, cb_size, cu_qp, tq_bypass);
        if pps.cu_qp_delta_enabled {
            pic.qpy_prev = cu_qp;
        }
        pic.mark_decoded(x0, y0, cb_size);
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_transform_tree(
        cabac: &mut HevcCabacDecoder<'_>,
        pic: &mut HevcPicture,
        sps: &Sps,
        pps: &Pps,
        scaling: &ScalingLists,
        x0: usize,
        y0: usize,
        x_base: usize,
        y_base: usize,
        log2_trafo_size: u8,
        trafo_depth: u8,
        blk_idx: u8,
        is_nxn: bool,
        chroma_mode: u8,
        luma_modes: &[[u8; 2]; 2],
        _pb_size: usize,
        cu_x0: usize,
        cu_y0: usize,
        tq_bypass: bool,
        parent_cbf_cb: bool,
        parent_cbf_cr: bool,
        qp_pred: i32,
        cu_qp: &mut i32,
    ) {
        let split_flag = if log2_trafo_size <= sps.log2_max_tb_size
            && log2_trafo_size > sps.log2_min_tb_size
            && trafo_depth < sps.max_transform_hierarchy_depth_intra
            && !(is_nxn && trafo_depth == 0)
        {
            let ctx_idx = (5 - usize::from(log2_trafo_size)).min(2);
            cabac.decode_bin(|c| &mut c.split_transform_flag[ctx_idx]) != 0
        } else {
            log2_trafo_size > sps.log2_max_tb_size || (is_nxn && trafo_depth == 0)
        };

        let mut cbf_cb = false;
        let mut cbf_cr = false;
        if log2_trafo_size > 2 {
            let td_ctx = usize::from(trafo_depth).min(3);
            if trafo_depth == 0 || parent_cbf_cb {
                cbf_cb = cabac.decode_bin(|c| &mut c.cbf_cb_cr[td_ctx]) != 0;
            }
            if trafo_depth == 0 || parent_cbf_cr {
                cbf_cr = cabac.decode_bin(|c| &mut c.cbf_cb_cr[td_ctx]) != 0;
            }
        } else {
            cbf_cb = parent_cbf_cb;
            cbf_cr = parent_cbf_cr;
        }

        if split_flag {
            let half = 1usize << (log2_trafo_size - 1);
            let next_log2 = log2_trafo_size - 1;
            let next_depth = trafo_depth + 1;
            for bi in 0..4u8 {
                let dx = if (bi & 1) != 0 { half } else { 0 };
                let dy = if (bi & 2) != 0 { half } else { 0 };
                Self::decode_transform_tree(
                    cabac,
                    pic,
                    sps,
                    pps,
                    scaling,
                    x0 + dx,
                    y0 + dy,
                    x0,
                    y0,
                    next_log2,
                    next_depth,
                    bi,
                    is_nxn,
                    chroma_mode,
                    luma_modes,
                    _pb_size,
                    cu_x0,
                    cu_y0,
                    tq_bypass,
                    cbf_cb,
                    cbf_cr,
                    qp_pred,
                    cu_qp,
                );
            }
        } else {
            // ITU-T H.265 Section 7.3.8.8: for Intra, cbf_luma is coded at every TU leaf.
            let luma_ctx = usize::from(trafo_depth == 0);
            let cbf_luma = cabac.decode_bin(|c| &mut c.cbf_luma[luma_ctx]) != 0;

            let tu_size = 1usize << log2_trafo_size;
            let has_chroma = log2_trafo_size > 2 || blk_idx == 3;
            let chroma_cbf_cb = if has_chroma { cbf_cb } else { false };
            let chroma_cbf_cr = if has_chroma { cbf_cr } else { false };

            if (cbf_luma || cbf_cb || cbf_cr)
                && pps.cu_qp_delta_enabled
                && !pic.is_cu_qp_delta_coded
            {
                let delta = cabac.decode_cu_qp_delta();
                pic.cu_qp_delta_val = delta;
                pic.is_cu_qp_delta_coded = true;
                *cu_qp = (qp_pred + delta + 52) % 52;
                pic.qpy_prev = *cu_qp;
            }

            // Determine luma intra mode for this TU.
            let li = if is_nxn && x0 > cu_x0 { 1 } else { 0 };
            let lj = if is_nxn && y0 > cu_y0 { 1 } else { 0 };
            let luma_mode = luma_modes[lj][li];

            // 1. Reconstruct luma TU.
            pic.predict_intra_block(
                0,
                x0,
                y0,
                tu_size,
                luma_mode,
                sps.strong_intra_smoothing_enabled,
            );
            if cbf_luma {
                let (coeffs, tskip) = Self::decode_residual_coding(
                    cabac,
                    pps,
                    log2_trafo_size,
                    0,
                    luma_mode,
                    tq_bypass,
                );
                dequant_itransform_add(
                    &mut pic.y,
                    pic.width,
                    pic.height,
                    x0,
                    y0,
                    tu_size,
                    log2_trafo_size,
                    0,
                    &coeffs,
                    *cu_qp,
                    scaling,
                    tskip,
                    tq_bypass,
                );
            }
            pic.set_tu_edges_y(x0, y0, tu_size);
            pic.mark_decoded(x0, y0, tu_size);

            // 2. Reconstruct chroma TUs (4:2:0: 4x4 chroma TU decoded at blk_idx == 3).
            if has_chroma {
                let (cx, cy, c_log2) = if log2_trafo_size == 2 {
                    (x_base >> 1, y_base >> 1, 2u8)
                } else {
                    (x0 >> 1, y0 >> 1, log2_trafo_size - 1)
                };
                let c_size = 1usize << c_log2;
                let qpc_cb = CHROMA_QP_TABLE[(*cu_qp + pic.cb_qp_offset).clamp(0, 57) as usize];
                let qpc_cr = CHROMA_QP_TABLE[(*cu_qp + pic.cr_qp_offset).clamp(0, 57) as usize];

                pic.predict_intra_block(1, cx, cy, c_size, chroma_mode, false);
                if chroma_cbf_cb {
                    let (coeffs, tskip) =
                        Self::decode_residual_coding(cabac, pps, c_log2, 1, chroma_mode, tq_bypass);
                    dequant_itransform_add(
                        &mut pic.u,
                        pic.c_width,
                        pic.c_height,
                        cx,
                        cy,
                        c_size,
                        c_log2,
                        1,
                        &coeffs,
                        qpc_cb,
                        scaling,
                        tskip,
                        tq_bypass,
                    );
                }

                pic.predict_intra_block(2, cx, cy, c_size, chroma_mode, false);
                if chroma_cbf_cr {
                    let (coeffs, tskip) =
                        Self::decode_residual_coding(cabac, pps, c_log2, 2, chroma_mode, tq_bypass);
                    dequant_itransform_add(
                        &mut pic.v,
                        pic.c_width,
                        pic.c_height,
                        cx,
                        cy,
                        c_size,
                        c_log2,
                        2,
                        &coeffs,
                        qpc_cr,
                        scaling,
                        tskip,
                        tq_bypass,
                    );
                }
                pic.set_tu_edges_c(cx, cy, c_size);
            }
        }
    }

    /// Decodes a single TU residual block (`Section 7.3.8.11`).
    fn decode_residual_coding(
        cabac: &mut HevcCabacDecoder<'_>,
        pps: &Pps,
        log2_trafo_size: u8,
        c_idx: usize,
        intra_pred_mode: u8,
        tq_bypass: bool,
    ) -> (Vec<i32>, bool) {
        let n = 1usize << log2_trafo_size;
        let mut coeffs = vec![0i32; n * n];
        let mut transform_skip = false;
        if pps.transform_skip_enabled && !tq_bypass && log2_trafo_size == 2 {
            let ts_ctx = usize::from(c_idx != 0);
            transform_skip = cabac.decode_bin(|c| &mut c.transform_skip_flag[ts_ctx]) != 0;
        }

        // Scan order selection for Intra (Section 7.3.8.11).
        let scan_idx = if log2_trafo_size == 2 || (log2_trafo_size == 3 && c_idx == 0) {
            if (6..=14).contains(&intra_pred_mode) {
                2 // vertical
            } else if (22..=30).contains(&intra_pred_mode) {
                1 // horizontal
            } else {
                0 // up-right diagonal
            }
        } else {
            0
        };

        let prefix_x = cabac.decode_last_sig_coeff_prefix(true, log2_trafo_size, c_idx);
        let prefix_y = cabac.decode_last_sig_coeff_prefix(false, log2_trafo_size, c_idx);
        let mut last_x = cabac.decode_last_sig_coeff_suffix(prefix_x) as usize;
        let mut last_y = cabac.decode_last_sig_coeff_suffix(prefix_y) as usize;
        if scan_idx == 2 {
            std::mem::swap(&mut last_x, &mut last_y);
        }
        last_x = last_x.min(n - 1);
        last_y = last_y.min(n - 1);

        let sb_dim = n >> 2;
        let sb_scan: Vec<(usize, usize)> = match sb_dim {
            1 => vec![(0, 0)],
            2 => scan_2x2(scan_idx).to_vec(),
            4 => scan_4x4(scan_idx).to_vec(),
            _ => build_scan_order(sb_dim, scan_idx),
        };
        let coeff_scan = scan_4x4(scan_idx);

        // Locate lastSubBlock and lastScanPos.
        let last_sb_x = last_x >> 2;
        let last_sb_y = last_y >> 2;
        let last_sb_idx = sb_scan
            .iter()
            .position(|&p| p == (last_sb_x, last_sb_y))
            .unwrap_or(0);
        let last_pos_in_sb = coeff_scan
            .iter()
            .position(|&p| p == (last_x & 3, last_y & 3))
            .unwrap_or(0);

        let mut coded_sb = [false; 64];
        let mut prev_greater1_ctx = 1u8;
        let mut first_sub_block_done = false;
        let mut last_ctx_set = 0usize;

        for i in (0..=last_sb_idx).rev() {
            let (x_s, y_s) = sb_scan[i];
            let mut infer_sb_dc_sig = false;

            let is_coded = if i == last_sb_idx || i == 0 {
                true
            } else {
                let right = if x_s + 1 < sb_dim {
                    coded_sb[y_s * sb_dim + x_s + 1]
                } else {
                    false
                };
                let below = if y_s + 1 < sb_dim {
                    coded_sb[(y_s + 1) * sb_dim + x_s]
                } else {
                    false
                };
                let csbf_ctx = usize::from(right || below) + if c_idx != 0 { 2 } else { 0 };
                let flag = cabac.decode_bin(|c| &mut c.coded_sub_block_flag[csbf_ctx]) != 0;
                if flag {
                    infer_sb_dc_sig = true;
                }
                flag
            };
            coded_sb[y_s * sb_dim + x_s] = is_coded;
            if !is_coded {
                continue;
            }

            let right_csbf = if x_s + 1 < sb_dim {
                u8::from(coded_sb[y_s * sb_dim + x_s + 1])
            } else {
                0
            };
            let below_csbf = if y_s + 1 < sb_dim {
                u8::from(coded_sb[(y_s + 1) * sb_dim + x_s])
            } else {
                0
            };
            let prev_csbf = right_csbf + (below_csbf << 1);

            let start_n = if i == last_sb_idx { last_pos_in_sb } else { 15 };
            let mut sig_flags = [false; 16];
            let mut num_sig = 0usize;
            for pos in (0..=start_n).rev() {
                let (xp, yp) = coeff_scan[pos];
                let x_c = (x_s << 2) + xp;
                let y_c = (y_s << 2) + yp;
                let sig = if (pos == last_pos_in_sb && i == last_sb_idx)
                    || (pos == 0 && infer_sb_dc_sig)
                {
                    true
                } else {
                    let sctx =
                        sig_coeff_ctx_idx(x_c, y_c, log2_trafo_size, c_idx, scan_idx, prev_csbf);
                    cabac.decode_bin(|c| &mut c.sig_coeff_flag[sctx]) != 0
                };
                if sig {
                    sig_flags[pos] = true;
                    num_sig += 1;
                    if pos > 0 {
                        infer_sb_dc_sig = false;
                    }
                }
            }
            if num_sig == 0 {
                continue;
            }

            let mut first_sig_pos = 16usize;
            let mut last_sig_pos = 0usize;
            let mut first_nz_found = false;
            let mut sig_positions = [0usize; 16];
            let mut sig_count = 0usize;
            for pos in (0..=start_n).rev() {
                if sig_flags[pos] {
                    if !first_nz_found {
                        last_sig_pos = pos;
                        first_nz_found = true;
                    }
                    first_sig_pos = pos;
                    sig_positions[sig_count] = pos;
                    sig_count += 1;
                }
            }

            // Context set derivation (Section 9.3.4.2.6).
            let mut ctx_set = if i > 0 && c_idx == 0 { 2 } else { 0 };
            if first_sub_block_done && prev_greater1_ctx == 0 {
                ctx_set += 1;
            }
            first_sub_block_done = true;
            let _ = last_ctx_set;
            last_ctx_set = ctx_set;

            let mut greater1_ctx = 1u8;
            let mut greater1 = [false; 16];
            let mut first_greater1_pos = None;
            let mut greater2 = false;

            for (num_greater1, &pos) in sig_positions[..sig_count].iter().enumerate() {
                if num_greater1 >= 8 {
                    break;
                }
                let mut g1_idx = (ctx_set << 2) + usize::from(greater1_ctx.min(3));
                if c_idx > 0 {
                    g1_idx += 16;
                }
                let g1 = cabac.decode_bin(|c| &mut c.coeff_abs_greater1[g1_idx]) != 0;
                greater1[pos] = g1;
                if g1 {
                    if first_greater1_pos.is_none() {
                        first_greater1_pos = Some(pos);
                    }
                    greater1_ctx = 0;
                } else if greater1_ctx > 0 && greater1_ctx < 3 {
                    greater1_ctx += 1;
                }
            }
            prev_greater1_ctx = greater1_ctx;

            if first_greater1_pos.is_some() {
                let g2_idx = ctx_set + if c_idx > 0 { 4 } else { 0 };
                greater2 = cabac.decode_bin(|c| &mut c.coeff_abs_greater2[g2_idx]) != 0;
            }

            let sign_hidden =
                pps.sign_data_hiding_enabled && !tq_bypass && (last_sig_pos - first_sig_pos) > 3;

            let mut signs = [0u8; 16];
            for (idx, &pos) in sig_positions.iter().enumerate().take(sig_count) {
                if sign_hidden && idx == sig_count - 1 {
                    signs[pos] = 0;
                } else {
                    signs[pos] = cabac.decode_bypass();
                }
            }

            let mut c_rice_param = 0u32;
            let mut sum_abs = 0i32;
            for (idx, &pos) in sig_positions[..sig_count].iter().enumerate() {
                let base_level = 1
                    + i32::from(greater1[pos])
                    + i32::from(Some(pos) == first_greater1_pos && greater2);
                let need_rem = if idx < 8 {
                    if Some(pos) == first_greater1_pos {
                        greater2
                    } else {
                        greater1[pos]
                    }
                } else {
                    true
                };
                let abs_level = if need_rem {
                    let rem = cabac.decode_coeff_abs_level_remaining(c_rice_param);
                    let lvl = base_level + rem;
                    if lvl > (3 * (1 << c_rice_param)) {
                        c_rice_param = (c_rice_param + 1).min(4);
                    }
                    lvl
                } else {
                    base_level
                };
                sum_abs += abs_level;
                let (xp, yp) = coeff_scan[pos];
                let x_c = (x_s << 2) + xp;
                let y_c = (y_s << 2) + yp;
                let mut val = if signs[pos] != 0 {
                    -abs_level
                } else {
                    abs_level
                };
                if sign_hidden && idx == sig_count - 1 && (sum_abs & 1) != 0 {
                    val = -val;
                }
                coeffs[y_c * n + x_c] = val;
            }
        }

        (coeffs, transform_skip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hevc_nal_header_round_trip() {
        // IDR_W_RADL = 19, layer_id = 0, tid_plus1 = 1 -> 0x26, 0x01
        let raw = [0x26u8, 0x01, 0xAA, 0xBB];
        let (hdr, payload) = HevcNalHeader::parse(&raw).unwrap();
        assert_eq!(hdr.nal_unit_type, NAL_IDR_W_RADL);
        assert_eq!(hdr.nuh_layer_id, 0);
        assert_eq!(hdr.nuh_temporal_id_plus1, 1);
        assert!(hdr.is_idr());
        assert!(hdr.is_irap());
        assert!(hdr.is_vcl());
        assert_eq!(payload, &[0xAA, 0xBB]);
    }

    #[test]
    fn hevc_dct_orthogonality_sanity() {
        for &n in &[4usize, 8, 16, 32] {
            let mut norm0 = 0i64;
            for c in 0..n {
                let v = i64::from(dct_coeff(n, 0, c));
                norm0 += v * v;
            }
            let expected = 4096i64 * n as i64;
            assert_eq!(norm0, expected, "DC row norm mismatch for n={n}");
        }
    }

    #[test]
    fn hevc_ep_offset_roundtrip() {
        // Payload containing two emulation-prevention bytes (0x00 0x00 0x03).
        let payload = [
            0xaa, 0x00, 0x00, 0x03, 0x01, 0xbb, 0x00, 0x00, 0x03, 0x00, 0xcc,
        ];
        let (rbsp, ep) = unescape_rbsp_with_ep(&payload);
        assert_eq!(
            rbsp,
            vec![0xaa, 0x00, 0x00, 0x01, 0xbb, 0x00, 0x00, 0x00, 0xcc]
        );
        assert_eq!(ep, vec![3, 8]);
        assert_eq!(rbsp_to_raw_offset(0, &ep), 0);
        assert_eq!(rbsp_to_raw_offset(2, &ep), 2);
        assert_eq!(rbsp_to_raw_offset(3, &ep), 4);
        assert_eq!(rbsp_to_raw_offset(7, &ep), 9);
        assert_eq!(raw_to_rbsp_offset(0, &ep), 0);
        assert_eq!(raw_to_rbsp_offset(4, &ep), 3);
        assert_eq!(raw_to_rbsp_offset(9, &ep), 7);
        assert_eq!(raw_to_rbsp_offset(10, &ep), 8);
    }

    #[test]
    fn hevc_embedded_64x64_bit_exact() {
        // Real libx265 all-intra Main Profile 64x64 (2 frames, SEI stripped) verified
        // bit-exact (0 differing bytes, max_err=0) against ffmpeg 8.0.1 YUV420p output.
        #[rustfmt::skip]
        const STREAM_64X64: &[u8] = &[
            0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0c, 0x01, 0xff, 0xff, 0x04, 0x08, 0x00, 0x00, 0x03, 0x00,
            0x9f, 0xa8, 0x00, 0x00, 0x03, 0x00, 0x00, 0x1e, 0xba, 0x02, 0x40, 0x00, 0x00, 0x00, 0x01, 0x42,
            0x01, 0x01, 0x04, 0x08, 0x00, 0x00, 0x03, 0x00, 0x9f, 0xa8, 0x00, 0x00, 0x03, 0x00, 0x00, 0x1e,
            0xa0, 0x20, 0x81, 0x05, 0x96, 0xea, 0x49, 0x32, 0xbc, 0x05, 0xa0, 0x20, 0x00, 0x00, 0x03, 0x00,
            0x20, 0x00, 0x00, 0x03, 0x03, 0x21, 0x00, 0x00, 0x00, 0x01, 0x44, 0x01, 0xc1, 0x72, 0xb0, 0x22,
            0x40, 0x00, 0x00, 0x00, 0x01, 0x28, 0x01, 0xaf, 0x78, 0xa4, 0x79, 0x4d, 0x7d, 0x86, 0xae, 0x8f,
            0xf7, 0x52, 0x4d, 0xde, 0xf8, 0x85, 0x07, 0x58, 0x86, 0x8d, 0x75, 0xae, 0x3e, 0x10, 0xaa, 0x88,
            0xb5, 0x51, 0xe9, 0x2a, 0xfc, 0xdc, 0xf7, 0x6f, 0xfd, 0xd1, 0xe6, 0xe8, 0x42, 0x32, 0x51, 0x0a,
            0x86, 0x30, 0xc9, 0x1e, 0xe7, 0x82, 0x3a, 0x88, 0x0b, 0x5b, 0x36, 0xa4, 0xa0, 0x2b, 0x73, 0x6e,
            0xaf, 0x1e, 0xff, 0x63, 0xd2, 0xd4, 0xc1, 0x47, 0x6b, 0xff, 0xff, 0x49, 0xb0, 0xd4, 0x37, 0xa0,
            0xb1, 0x42, 0xb2, 0xc1, 0xd9, 0x3d, 0xce, 0x39, 0xf9, 0xe8, 0x94, 0xab, 0x41, 0x62, 0x3a, 0x87,
            0x3f, 0x84, 0x83, 0x82, 0x52, 0x46, 0xed, 0x40, 0x50, 0x3e, 0xd8, 0x9e, 0xb6, 0x4e, 0xab, 0x9f,
            0xce, 0x8a, 0xc7, 0x0d, 0xd8, 0xe5, 0xc6, 0x4f, 0xeb, 0x3a, 0x50, 0x2c, 0x6f, 0xf5, 0xf8, 0x1f,
            0x6c, 0xd1, 0x1b, 0xd8, 0xe3, 0x27, 0xf4, 0xa6, 0xa0, 0xc3, 0xc1, 0x56, 0x68, 0x65, 0x24, 0xce,
            0xeb, 0xd9, 0x35, 0x36, 0x4f, 0xd8, 0xa5, 0xe0, 0xc8, 0x05, 0x2c, 0xd9, 0x64, 0x5e, 0x3e, 0xbc,
            0xe6, 0xbd, 0x48, 0x27, 0x1f, 0x69, 0x94, 0x63, 0xc0, 0x88, 0x06, 0x83, 0xd1, 0x1b, 0xb1, 0x42,
            0x99, 0x06, 0x4a, 0x11, 0x4a, 0xee, 0xf8, 0xae, 0x03, 0xfa, 0x73, 0x89, 0x28, 0x19, 0x3a, 0x85,
            0x3f, 0xb7, 0x44, 0x8f, 0xb9, 0x50, 0x36, 0x95, 0x28, 0xcb, 0x6c, 0x41, 0x74, 0xae, 0x7e, 0x49,
            0x57, 0xbf, 0x13, 0x48, 0x17, 0xb4, 0xe6, 0x72, 0x97, 0x0c, 0x75, 0x55, 0x56, 0x87, 0x25, 0xb4,
            0xd1, 0xb5, 0xf2, 0xab, 0x50, 0xef, 0xa6, 0x4c, 0xc6, 0x1f, 0xe4, 0xb6, 0x5c, 0x4c, 0x14, 0x1c,
            0x9d, 0x35, 0xf1, 0x89, 0x67, 0xd1, 0xf6, 0x53, 0x79, 0xa1, 0x29, 0xfd, 0x73, 0x7b, 0x6e, 0xd6,
            0xb1, 0x8a, 0x7f, 0xe9, 0x03, 0xcc, 0x46, 0x73, 0x1b, 0xc9, 0x08, 0x8c, 0xff, 0x3e, 0x53, 0x04,
            0x81, 0xb3, 0x9a, 0x3f, 0xab, 0xef, 0x97, 0xab, 0x92, 0xb6, 0x8d, 0xda, 0xac, 0x47, 0x60, 0x59,
            0x46, 0x4f, 0x0b, 0xc7, 0x1c, 0xb0, 0xde, 0x68, 0xb4, 0xf6, 0x04, 0xa1, 0x47, 0x2f, 0x78, 0x92,
            0x5f, 0x35, 0x74, 0xcc, 0x50, 0x38, 0x0f, 0xc2, 0xc6, 0x9d, 0x4b, 0x84, 0x4a, 0xc1, 0xc7, 0x93,
            0x00, 0x9f, 0x81, 0x6e, 0x2a, 0xab, 0xfd, 0xbd, 0xf9, 0x0e, 0x32, 0x45, 0xb4, 0xbd, 0x2a, 0x4b,
            0xb5, 0x6b, 0x1f, 0xab, 0x27, 0xf4, 0x36, 0x89, 0xb1, 0xa8, 0x1a, 0x8c, 0xad, 0x06, 0xac, 0x40,
            0xb3, 0x54, 0x79, 0x36, 0x0e, 0x35, 0x57, 0x60, 0xd3, 0x9c, 0xb9, 0x55, 0x3f, 0x51, 0x85, 0xfb,
            0xe4, 0xa3, 0x51, 0x42, 0x52, 0xc8, 0x1d, 0xf7, 0x46, 0x15, 0xb0, 0xc8, 0x49, 0xc3, 0x3c, 0x5d,
            0xa3, 0xab, 0xbb, 0x1a, 0x23, 0x99, 0xf3, 0xc2, 0x49, 0x0b, 0x85, 0x50, 0xf4, 0xa2, 0x4a, 0x26,
            0x02, 0x4d, 0xf5, 0x5a, 0xf1, 0x67, 0xc6, 0x66, 0x58, 0x76, 0x5b, 0x2b, 0x63, 0x67, 0xcd, 0x10,
            0x7c, 0x36, 0xd1, 0x7f, 0xba, 0x44, 0xe9, 0x95, 0x82, 0xd5, 0x02, 0x7b, 0x89, 0xc1, 0xd8, 0xab,
            0xeb, 0xeb, 0xcd, 0x93, 0xf2, 0x25, 0x22, 0x2f, 0x36, 0xce, 0x66, 0x38, 0xad, 0x6b, 0xb2, 0xef,
            0x9f, 0x79, 0xba, 0x2e, 0xc7, 0xa9, 0xe5, 0xcb, 0x58, 0xec, 0xe3, 0x7b, 0x92, 0xbc, 0x4f, 0x3e,
            0x0d, 0x70, 0x30, 0x85, 0xd1, 0xc3, 0xdf, 0x9c, 0xbc, 0x5a, 0xfb, 0x83, 0xd3, 0x5b, 0x88, 0xb3,
            0xa6, 0xc2, 0x5f, 0x2f, 0x7d, 0x26, 0x2d, 0xd9, 0xb1, 0xf8, 0xd7, 0x0e, 0x3c, 0x2c, 0x54, 0x2d,
            0xcc, 0x6c, 0x1a, 0xff, 0x3d, 0x32, 0x44, 0x8e, 0x30, 0xf0, 0x8d, 0x1d, 0xff, 0xec, 0xc2, 0x22,
            0xd6, 0x38, 0x92, 0x7d, 0x66, 0x3f, 0x00, 0xac, 0x14, 0x01, 0x3c, 0x44, 0x8c, 0x39, 0xa4, 0x61,
            0xdc, 0x1a, 0xa4, 0xfb, 0x42, 0xba, 0xaa, 0xa6, 0x2d, 0x89, 0xa6, 0xb1, 0x6c, 0x06, 0x79, 0x0f,
            0x5c, 0x57, 0x0c, 0x2e, 0xcf, 0x78, 0x6f, 0x83, 0xe9, 0xfb, 0x63, 0x03, 0x13, 0xaf, 0x9a, 0x20,
            0xe8, 0x2f, 0x79, 0x95, 0xa8, 0x73, 0xae, 0xdb, 0xa0, 0x54, 0x31, 0xfa, 0xab, 0xf6, 0xb9, 0x75,
            0x7c, 0xcb, 0x69, 0xd6, 0x58, 0x52, 0x1a, 0x0d, 0xfa, 0xae, 0x8c, 0x85, 0x18, 0x99, 0x75, 0x85,
            0x6e, 0xd7, 0x64, 0x6b, 0xc6, 0x3b, 0x88, 0xf0, 0xd4, 0x95, 0x92, 0x0d, 0x7b, 0x74, 0x2f, 0x91,
            0x7d, 0x64, 0xdf, 0x71, 0x5e, 0x00, 0x63, 0x17, 0x9e, 0xe7, 0x3c, 0xa7, 0x84, 0x4f, 0x39, 0x7c,
            0xa0, 0x25, 0x64, 0x46, 0xe8, 0x9a, 0x2d, 0x33, 0xa6, 0xef, 0x68, 0x10, 0x4b, 0x13, 0xd3, 0x24,
            0x88, 0x31, 0x14, 0x0f, 0xe7, 0xfb, 0xeb, 0x3a, 0x0a, 0xae, 0x87, 0xd7, 0xcf, 0x93, 0x5e, 0x01,
            0xe0, 0x3a, 0x51, 0x80, 0xd0, 0x62, 0x51, 0xb7, 0x6d, 0x54, 0xa2, 0x10, 0xdf, 0xb6, 0x94, 0x6b,
            0xc8, 0x46, 0x82, 0x7e, 0x61, 0x4f, 0x93, 0xe9, 0x71, 0xc8, 0x76, 0xd9, 0xb0, 0xb3, 0x6b, 0xf6,
            0x89, 0x47, 0x6a, 0x69, 0x11, 0x80, 0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0c, 0x01, 0xff, 0xff,
            0x04, 0x08, 0x00, 0x00, 0x03, 0x00, 0x9f, 0xa8, 0x00, 0x00, 0x03, 0x00, 0x00, 0x1e, 0xba, 0x02,
            0x40, 0x00, 0x00, 0x00, 0x01, 0x42, 0x01, 0x01, 0x04, 0x08, 0x00, 0x00, 0x03, 0x00, 0x9f, 0xa8,
            0x00, 0x00, 0x03, 0x00, 0x00, 0x1e, 0xa0, 0x20, 0x81, 0x05, 0x96, 0xea, 0x49, 0x32, 0xbc, 0x05,
            0xa0, 0x20, 0x00, 0x00, 0x03, 0x00, 0x20, 0x00, 0x00, 0x03, 0x03, 0x21, 0x00, 0x00, 0x00, 0x01,
            0x44, 0x01, 0xc1, 0x72, 0xb0, 0x22, 0x40, 0x00, 0x00, 0x00, 0x01, 0x28, 0x01, 0xaf, 0x0b, 0xe0,
            0xe4, 0xbc, 0x1a, 0x3f, 0xf2, 0x64, 0x0d, 0x0f, 0x3f, 0xfc, 0x5e, 0xab, 0xab, 0xfa, 0x6e, 0xc0,
            0x0e, 0xa3, 0x52, 0xcd, 0x3a, 0xd9, 0x8c, 0xa2, 0x06, 0x10, 0xf2, 0xdd, 0xa3, 0x87, 0x11, 0x32,
            0x5b, 0x4b, 0x25, 0xd7, 0xff, 0xaf, 0x3d, 0xa6, 0x76, 0xdc, 0x8e, 0xe6, 0xeb, 0x25, 0x9f, 0xfe,
            0x95, 0x77, 0x78, 0x11, 0x2c, 0x68, 0x5f, 0x1e, 0xf5, 0x55, 0x70, 0xdb, 0x0f, 0x3f, 0x76, 0x28,
            0x20, 0xff, 0xf5, 0xf5, 0xa1, 0x21, 0x79, 0x66, 0x6b, 0x55, 0xe1, 0x47, 0xb4, 0xa4, 0xba, 0xa6,
            0xef, 0x21, 0x81, 0xb5, 0x97, 0x0c, 0x05, 0x34, 0x73, 0xfc, 0xde, 0x10, 0x4f, 0xc4, 0x1e, 0xe9,
            0x32, 0x68, 0x36, 0x73, 0x1f, 0x33, 0x08, 0x86, 0x0a, 0x70, 0xf3, 0x40, 0xa0, 0x40, 0xfa, 0xd6,
            0xfb, 0xb5, 0x5f, 0xdf, 0xcd, 0x54, 0x80, 0x7a, 0xc7, 0xfe, 0xbb, 0xfc, 0x67, 0x2e, 0x6c, 0xac,
            0x3f, 0xec, 0x3a, 0x3d, 0xdd, 0x28, 0x23, 0x12, 0x8e, 0xd9, 0x47, 0x89, 0x6c, 0xab, 0x44, 0x0d,
            0x9e, 0x33, 0x70, 0x22, 0xe5, 0x89, 0x8f, 0xa8, 0x82, 0x50, 0x43, 0xf7, 0xdf, 0x0d, 0xb1, 0x72,
            0x01, 0x36, 0xf6, 0xdc, 0xfe, 0x34, 0xfa, 0x72, 0x41, 0x31, 0x28, 0xed, 0xd3, 0xf7, 0x7f, 0x3d,
            0xae, 0x7a, 0x19, 0x86, 0x8d, 0x65, 0xcc, 0xf5, 0x2f, 0x58, 0x1b, 0x39, 0x3d, 0xfb, 0xc9, 0x28,
            0xea, 0xc0, 0x6d, 0xf0, 0xd7, 0xfe, 0xb7, 0x47, 0x3e, 0x85, 0x46, 0xfd, 0xec, 0x29, 0x94, 0x25,
            0xe7, 0xc6, 0xe0, 0x57, 0x3e, 0xb9, 0x75, 0x20, 0x1b, 0xa7, 0xfc, 0x99, 0x12, 0xe6, 0x40, 0xb8,
            0x18, 0x83, 0xf5, 0x6b, 0x23, 0x4e, 0xd1, 0x4b, 0x97, 0xab, 0xa6, 0x06, 0x61, 0x13, 0xf6, 0x63,
            0x14, 0x14, 0xf7, 0xc2, 0x10, 0x04, 0xa1, 0xc0, 0xab, 0xde, 0x54, 0x97, 0xe4, 0x9e, 0xcf, 0x3f,
            0x2f, 0xa2, 0x0f, 0x24, 0x7e, 0x96, 0x5a, 0xb6, 0x6c, 0xc4, 0x12, 0xff, 0xb3, 0x40, 0x0e, 0x7e,
            0x97, 0xf2, 0xa6, 0xf7, 0x8f, 0xbf, 0xdb, 0xea, 0xe6, 0xb0, 0xca, 0x01, 0x26, 0x00, 0x77, 0x07,
            0xe3, 0x3e, 0x4b, 0x3d, 0x61, 0x6e, 0x05, 0x75, 0x30, 0xf4, 0x0d, 0xc6, 0x2b, 0xa1, 0x1c, 0xd6,
            0x85, 0x82, 0xee, 0x7f, 0x90, 0x0f, 0xe0, 0xae, 0x7a, 0x51, 0xad, 0xf4, 0xf3, 0xb3, 0x92, 0xbb,
            0x0f, 0x58, 0xef, 0x3b, 0x52, 0x20, 0x04, 0xeb, 0xae, 0xc3, 0xac, 0x71, 0xb0, 0xae, 0x78, 0xd3,
            0x6e, 0x3c, 0xbc, 0x7e, 0xca, 0xf8, 0x9c, 0x04, 0xed, 0xd1, 0xdb, 0x77, 0x54, 0x2d, 0x2d, 0x7f,
            0xc1, 0xe8, 0x4f, 0xf3, 0x54, 0x3e, 0xba, 0x56, 0x01, 0x1b, 0x01, 0x8a, 0x31, 0x1d, 0xae, 0xd5,
            0x53, 0xaa, 0x62, 0xa9, 0x5e, 0x3b, 0xcd, 0x65, 0xbc, 0x65, 0x97, 0x5f, 0x97, 0xc0, 0x1a, 0xf1,
            0xbb, 0x72, 0xa0, 0xe5, 0xfe, 0x5c, 0x22, 0xb3, 0x95, 0x1d, 0xbd, 0x4b, 0x9a, 0xc5, 0xf7, 0x23,
            0x7b, 0xb2, 0x41, 0x00, 0xd4, 0x63, 0x60, 0x80, 0x04, 0xe0, 0x7a, 0x85, 0xbe, 0x6f, 0xe1, 0x0b,
            0x76, 0x9b, 0x3c, 0x8e, 0x2e, 0x64, 0x92, 0xdc, 0x58, 0xf7, 0x14, 0xc9, 0x37, 0x3c, 0x60, 0x15,
            0x2d, 0xa6, 0x59, 0x1a, 0x1f, 0x38, 0xe7, 0xea, 0xcc, 0x63, 0xf7, 0x50, 0x1b, 0x47, 0x40, 0x1b,
            0x4a, 0x50, 0x38, 0xa3, 0x51, 0x09, 0x30, 0x49, 0x34, 0xd2, 0xc9, 0xc8, 0x09, 0x11, 0xbf, 0x3f,
            0x80, 0x88, 0xa4, 0x67, 0x3f, 0xd0, 0xe6, 0x2b, 0xa5, 0x0a, 0xf8, 0x37, 0x3e, 0x7e, 0x46, 0x2e,
            0xc6, 0x94, 0x15, 0xaa, 0xc4, 0x41, 0x46, 0xd3, 0xc1, 0x77, 0xa6, 0xd3, 0x5f, 0x80, 0x3e, 0x0e,
            0xca, 0xca, 0x79, 0xae, 0x0e, 0x47, 0x3c, 0xf4, 0x1f, 0xe1, 0x6a, 0x4a, 0x7f, 0xfd, 0xdb, 0x84,
            0xb5, 0x93, 0x66, 0xc7, 0x40, 0x2c, 0x34, 0x5d, 0x1f, 0xee, 0x02, 0x9d, 0x9b, 0x3e, 0x89, 0x49,
            0x19, 0xbc, 0xa0, 0xeb, 0xfe, 0x99, 0xf6, 0xad, 0x3b, 0x45, 0xac, 0x15, 0x40, 0xde, 0xf2, 0x8b,
            0x77, 0xd0, 0xf0, 0xc7, 0xa7, 0xc0, 0x69, 0x7c, 0x1b, 0xdf, 0x83, 0x5d, 0x2c, 0xab, 0x92, 0x17,
            0xba, 0xae, 0x7a, 0x8e, 0x65, 0xbf, 0x3d, 0x1c, 0x58, 0x2e, 0xf3, 0xea, 0x12, 0x6c, 0x34, 0x8d,
            0x44, 0xd4, 0x84, 0x86, 0xf8, 0x90, 0xe1, 0x05, 0x29, 0xbf, 0xb0, 0xb5, 0x49, 0xbb, 0x8b, 0x81,
            0xd0, 0x6d, 0x8e, 0x3a, 0x6b, 0x50, 0x48, 0x08, 0x75, 0x14, 0x34, 0x22, 0xa4, 0xf8, 0x13, 0x16,
            0x36, 0x65, 0xd9, 0x68, 0x47, 0xc5, 0x34, 0xd4, 0x86, 0x44, 0xf0, 0x99, 0x63, 0xb8, 0xb9, 0x41,
            0x6e, 0x65, 0xe8, 0x5f, 0x54, 0x1b, 0x95, 0xdc, 0xe1, 0x93, 0xba, 0x1c, 0xf6, 0x33, 0xcb, 0x74,
            0x78, 0xa5, 0x78, 0xea, 0xe1, 0x08, 0xd1, 0xc7, 0xa5, 0x0a, 0xa0, 0x8c, 0x5d, 0x5a, 0xda, 0xd6,
            0xe0, 0xcc, 0x05, 0x00, 0xd5, 0xc2, 0x82, 0x3c, 0x22, 0x94, 0x1f, 0x4a, 0x7b, 0xef, 0x3d, 0xac,
            0xf4, 0x83, 0xef, 0x3b, 0xa1, 0xc0, 0x70, 0xe8, 0x1a, 0x7c, 0xd4, 0xa1, 0x52, 0x6f, 0xc5, 0x42,
            0x58, 0x4d, 0x89, 0xa9, 0x78, 0x24, 0x9b, 0x8a, 0x89, 0x57, 0x5f, 0xc6, 0xb9, 0xf4, 0x66, 0xc4,
            0xdf, 0x27, 0xfa, 0x4a, 0x41, 0x39, 0x59, 0x32, 0xfb, 0x4c, 0xc6, 0x2a, 0x44, 0x16, 0x7e, 0x32,
            0x44, 0x5d, 0xc5, 0x0b, 0xd7, 0x6c, 0x14, 0x99, 0x52, 0xa7, 0x15, 0x5d, 0x6c, 0xaa, 0x91, 0xff,
            0x09, 0xd3, 0xba, 0xa2, 0x09, 0x5d, 0x2a, 0x4d, 0x95, 0x39, 0x79, 0x58, 0xc2, 0xc5, 0x77, 0xb8,
            0x79, 0xb5, 0x22, 0x54, 0x65, 0xfb, 0x49, 0x03, 0x52, 0xb5, 0xc4, 0xaf, 0x5c, 0x06, 0x93, 0x05,
            0xa7, 0x13, 0xec, 0xc9, 0x88, 0xc3, 0x9a, 0xb8, 0x8a, 0xf0, 0x96, 0x60, 0xd6, 0x1f, 0xbe, 0xc1,
            0x6e, 0x25, 0xaa, 0x80, 0x69, 0x38, 0x18, 0xa6, 0x6b, 0xa0, 0xa3, 0xcb, 0x4a, 0x64, 0xdb, 0x0d,
            0x70, 0x3f, 0xb5, 0x62, 0x18, 0x57, 0xb3, 0xc1, 0xcc, 0xe5, 0xaf, 0x0e, 0x1c, 0x6d, 0x78, 0xd5,
            0x5d, 0xc4, 0xd6, 0x58, 0x1e, 0x4b, 0x99, 0x3e, 0xd6, 0xac, 0xd9, 0x90, 0x97, 0x9c, 0x7b, 0x29,
            0x71, 0xb8, 0xf9, 0xc0, 0xbd, 0x39, 0xf8, 0xbd, 0xc3, 0xe2, 0x58, 0x4b, 0x72, 0x2d, 0x05, 0x6f,
            0xd6, 0x7e, 0x32, 0x14, 0xa8, 0x60, 0x9b, 0xcb, 0x12, 0xd6, 0x19, 0xdf, 0xc1, 0x6d, 0x9d, 0xbf,
            0xa9, 0x87, 0x08, 0xc2, 0x14, 0xe8, 0x19, 0xcc, 0x4c, 0x4e, 0x76, 0x1d, 0x98, 0x8f, 0xb5, 0xb5,
            0xc1, 0x3c, 0xee, 0x4b, 0x01, 0x57, 0x5a, 0x2e, 0x6b, 0xe1, 0xd4, 0xba, 0x59, 0x3a, 0xfa, 0x06,
            0x1b, 0xde, 0xf1, 0x0a, 0xef, 0xe9, 0xf7, 0x74, 0x94, 0xd8, 0x03, 0xbd, 0x82, 0x41, 0x6f, 0x61,
            0xa8, 0x58, 0xa8, 0xde, 0xdb, 0x20, 0x75, 0xd9, 0xe1, 0xe5, 0x49, 0xce, 0x53, 0x6f, 0x29, 0xb1,
            0xcd, 0xba, 0x1a, 0x20, 0xa0, 0x7b, 0x31, 0x9c, 0xa0, 0x70, 0x62, 0x93, 0xf0, 0xc2, 0x1e, 0x7c,
            0x43, 0x01, 0xb0, 0x1a, 0xe3, 0x94, 0x23, 0x52, 0xdb, 0x81, 0xd0, 0x76, 0xec, 0xf6, 0x8b, 0x95,
            0x07, 0xc5, 0x68, 0x8a, 0x09, 0x03, 0x4d, 0x65, 0x1e, 0x98, 0xb3, 0x19, 0x8d, 0x3f, 0x07, 0xfb,
            0x54, 0x12, 0xde, 0x95, 0xda, 0xb3, 0x98, 0x01, 0x9d, 0x32, 0x74, 0x65, 0x15, 0xd5, 0x1e, 0xc8,
            0x74, 0x43, 0xb7, 0x4f, 0xad, 0x03, 0xcb, 0x48, 0xb5, 0x83, 0xc7, 0x12, 0xab, 0xae, 0x04, 0x67,
            0x95, 0x5e, 0xe0, 0xa3, 0x10, 0x3d, 0x0f, 0xb3, 0x4d, 0x75, 0xc8, 0x73, 0xad, 0x5a, 0xaa, 0x17,
            0x39, 0xbe, 0xab, 0x74, 0x76, 0xdc, 0xb8, 0xac, 0x13, 0x54, 0xdf, 0x3a, 0x0c, 0xe2, 0xeb, 0xef,
            0x7b, 0xc3, 0x32, 0xeb, 0x6f, 0xb3, 0xdf, 0x7e, 0xfd, 0x13, 0x00, 0x52, 0x45, 0x0f, 0x1f, 0x80,
        ];
        fn fnv1a64(bytes: &[u8]) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        }
        let mut dec = HevcDecoder::new();
        let frames = dec.decode_annex_b(STREAM_64X64).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!((frames[0].width, frames[0].height), (64, 64));
        assert_eq!((frames[1].width, frames[1].height), (64, 64));
        assert_eq!(fnv1a64(&frames[0].to_i420()), 0x2c17_fad9_ab01_3e4e);
        assert_eq!(fnv1a64(&frames[1].to_i420()), 0x92d0_0db5_6796_1241);
    }

    #[test]
    fn hevc_oracle_streams_bit_exact() {
        let dir = std::path::Path::new(r"D:\Temp\hevc_214");
        if !dir.exists() {
            return;
        }
        let annex_b_cases = [
            "one_32x32_zero",
            "one_32x32",
            "dbg_gray_noqpd",
            "dbg_gray_64x64",
            "dbg_flat_64x64",
            "tiny_64x64",
            "default_160x128",
            "odd_170x114",
            "detail_testsrc2",
            "detail_mandelbrot",
            "raw_nodeb_nosao",
            "deb_only",
            "scaling_default",
            "tskip_highqp",
        ];
        let mut failed = Vec::new();
        for name in annex_b_cases {
            let bs_path = dir.join(format!("{name}.h265"));
            let ref_path = dir.join(format!("{name}_ref.yuv"));
            if !bs_path.exists() || !ref_path.exists() {
                continue;
            }
            let bs = std::fs::read(&bs_path).unwrap();
            let expected = std::fs::read(&ref_path).unwrap();
            let mut dec = HevcDecoder::new();
            let frames = dec
                .decode_annex_b(&bs)
                .unwrap_or_else(|e| panic!("{name}: decode error 0x{e:08X}"));
            let mut actual = Vec::new();
            for f in &frames {
                actual.extend_from_slice(&f.to_i420());
            }
            if actual.len() != expected.len() {
                let msg = format!(
                    "{name}: len {} vs {} ({} frames)",
                    actual.len(),
                    expected.len(),
                    frames.len()
                );
                println!("FAIL {msg}");
                failed.push(msg);
                continue;
            }
            let mut diff_bytes = 0usize;
            let mut max_err = 0i32;
            let mut first_diff = None;
            for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                if a != e {
                    diff_bytes += 1;
                    let err = (i32::from(a) - i32::from(e)).abs();
                    if err > max_err {
                        max_err = err;
                    }
                    if first_diff.is_none() {
                        first_diff = Some((i, a, e));
                    }
                }
            }
            if diff_bytes == 0 {
                println!(
                    "PASS {name}: {} frames, {}/{} exact (0 diff, max_err=0)",
                    frames.len(),
                    actual.len(),
                    expected.len()
                );
            } else {
                let msg = format!(
                    "{name}: {diff_bytes}/{} diff, max_err={max_err}, first={first_diff:?}",
                    actual.len()
                );
                println!("FAIL {msg}");
                failed.push(msg);
            }
        }
        assert!(failed.is_empty(), "failures: {failed:#?}");

        // MP4 hvc1/hvcC container case.
        let mp4_path = dir.join("container_160x128.mp4");
        let mp4_ref = dir.join("container_160x128_ref.yuv");
        if mp4_path.exists() && mp4_ref.exists() {
            let mp4 = std::fs::read(&mp4_path).unwrap();
            let expected = std::fs::read(&mp4_ref).unwrap();
            let (hvcc, samples) = extract_mp4_hevc_samples(&mp4).unwrap();
            let mut dec = HevcDecoder::new();
            dec.configure_hvcc(&hvcc).unwrap();
            let mut frames = Vec::new();
            for s in &samples {
                frames.extend(dec.decode_mp4_sample(s).unwrap());
            }
            dec.flush();
            frames.extend(dec.take_frames());
            let mut actual = Vec::new();
            for f in &frames {
                actual.extend_from_slice(&f.to_i420());
            }
            assert_eq!(actual, expected, "container_160x128.mp4 mismatch");
        }
    }
}
