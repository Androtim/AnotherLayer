//! Built-from-scratch ITU-T Rec. H.265 / ISO/IEC 23008-2 Main Profile
//! (4:2:0 8-bit) video decoder.
//!
//! Scope: Annex B and MP4 `hvcC` framing, VPS/SPS/PPS/SliceHeader,
//! I/IDR/CRA/P/B slice CABAC decoding, CTU/CU/PU/TU quadtree reconstruction,
//! all 35 Intra prediction modes with reference smoothing and boundary
//! filtering, Inter Merge/AMVP/TMVP motion vector prediction, symmetric and
//! asymmetric (AMP) partitions, 8-tap luma quarter-pel and 4-tap chroma
//! eighth-pel motion compensation, explicit weighted prediction, flat and
//! scaling-list dequantization, 4x4 DST/DCT and 8x8/16x16/32x32 DCT-II
//! integer inverse transforms, DPB with POC display-order reordering,
//! in-loop deblocking filter (bS = 0, 1, 2), Sample Adaptive Offset (SAO),
//! conformance window cropping, and NV12/I420/BGRA32 output via
//! `DecodedVideoFrame`.
//!
//! Written strictly from the public ITU-T Rec. H.265 and ISO/IEC 14496-15
//! specifications using Rust `std` only (zero external crates).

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
use std::sync::Arc;
use tables::{
    build_scan_order, dct_coeff, scan_2x2, scan_4x4, scan_diag_8x8, CHROMA_INTERP_FILTER,
    CHROMA_QP_TABLE, COMB_MERGE_IDX, DEBLOCK_BETA_TABLE, DEBLOCK_TC_TABLE,
    DEFAULT_SCALING_LIST_4X4, DEFAULT_SCALING_LIST_8X8_INTER, DEFAULT_SCALING_LIST_8X8_INTRA,
    DST_4X4, INTRA_PRED_ANGLE, INV_ANGLE, LEVEL_SCALE, LUMA_INTERP_FILTER, SAO_EDGE_IDX_TO_CAT,
    SAO_EO_OFFSETS,
};

const MAX_HEVC_WIDTH: u32 = 4096;
const MAX_HEVC_HEIGHT: u32 = 4096;
const MAX_VPS_COUNT: usize = 16;
const MAX_SPS_COUNT: usize = 16;
const MAX_PPS_COUNT: usize = 64;
#[cfg(test)]
const MAX_MP4_BOX_DEPTH: usize = 16;
const MAX_HEVC_NAL_BYTES: usize = 32 * 1024 * 1024;
const MAX_HEVC_NALS_PER_AU: usize = 4096;
const MAX_HEVC_DPB_SIZE: usize = 16;
const MAX_HEVC_OUTPUT_QUEUE: usize = 32;

// ITU-T H.265 Table 7-1 NAL unit types.
const NAL_TRAIL_N: u8 = 0;
const NAL_TSA_N: u8 = 2;
const NAL_STSA_N: u8 = 4;
const NAL_RADL_N: u8 = 6;
const NAL_RADL_R: u8 = 7;
const NAL_RASL_N: u8 = 8;
const NAL_RASL_R: u8 = 9;
const NAL_BLA_W_LP: u8 = 16;
const NAL_BLA_N_LP: u8 = 18;
const NAL_IDR_W_RADL: u8 = 19;
const NAL_IDR_N_LP: u8 = 20;
const NAL_CRA_NUT: u8 = 21;
const NAL_VPS: u8 = 32;
const NAL_SPS: u8 = 33;
const NAL_PPS: u8 = 34;

// ITU-T H.265 Table 7-7 slice types.
const SLICE_TYPE_B: u32 = 0;
const SLICE_TYPE_P: u32 = 1;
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
    #[cfg(test)]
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

    #[inline]
    pub fn is_bla(self) -> bool {
        (NAL_BLA_W_LP..=NAL_BLA_N_LP).contains(&self.nal_unit_type)
    }

    #[inline]
    pub fn is_cra(self) -> bool {
        self.nal_unit_type == NAL_CRA_NUT
    }

    #[inline]
    pub fn is_rasl(self) -> bool {
        self.nal_unit_type == NAL_RASL_N || self.nal_unit_type == NAL_RASL_R
    }

    #[inline]
    pub fn is_radl(self) -> bool {
        self.nal_unit_type == NAL_RADL_N || self.nal_unit_type == NAL_RADL_R
    }

    #[inline]
    pub fn is_sublayer_non_ref(self) -> bool {
        matches!(
            self.nal_unit_type,
            NAL_TRAIL_N | NAL_TSA_N | NAL_STSA_N | NAL_RADL_N | NAL_RASL_N
        )
    }

    /// True if this picture updates `prevPicOrderCntLsb` / `prevPicOrderCntMsb` (Section 8.3.1).
    #[inline]
    pub fn updates_prev_poc(self) -> bool {
        self.nuh_temporal_id_plus1 == 1
            && !self.is_rasl()
            && !self.is_radl()
            && !self.is_sublayer_non_ref()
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
        if code == u32::MAX {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mag = code.div_ceil(2) as i32;
        if code & 1 != 0 {
            Ok(mag)
        } else {
            mag.checked_neg().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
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
    #[allow(dead_code)]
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
#[cfg(test)]
pub fn extract_mp4_hvcc_configs(mp4_data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    scan_mp4_boxes_for_hvcc(mp4_data, 0, &mut out);
    out
}

#[cfg(test)]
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
#[cfg(test)]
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

#[cfg(test)]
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

#[cfg(test)]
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

#[cfg(test)]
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
                    if !(-7..=247).contains(&dc_minus8) {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    next_coef = dc_minus8 + 8;
                    if size_id == 2 {
                        sl.dc_16x16[matrix_id] = next_coef;
                    } else {
                        sl.dc_32x32[matrix_id] = next_coef;
                    }
                }
                for (i, &pos8) in scan8.iter().enumerate().take(coef_num) {
                    let delta = br.read_se()?;
                    if !(-128..=127).contains(&delta) {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    next_coef = (next_coef + delta + 256).rem_euclid(256);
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

/// Short-term Reference Picture Set (ITU-T H.265 Section 7.3.7 & Section 7.4.8).
#[derive(Debug, Clone, Default)]
pub struct ShortTermRps {
    pub num_negative_pics: usize,
    pub num_positive_pics: usize,
    /// Negative POC deltas relative to current picture (closest to 0 first).
    pub delta_poc_s0: Vec<i32>,
    pub used_by_curr_pic_s0: Vec<bool>,
    /// Positive POC deltas relative to current picture (closest to 0 first).
    pub delta_poc_s1: Vec<i32>,
    pub used_by_curr_pic_s1: Vec<bool>,
}

impl ShortTermRps {
    #[inline]
    pub fn num_delta_pocs(&self) -> usize {
        self.num_negative_pics + self.num_positive_pics
    }

    #[inline]
    pub fn num_poc_total_curr(&self) -> usize {
        self.used_by_curr_pic_s0.iter().filter(|&&u| u).count()
            + self.used_by_curr_pic_s1.iter().filter(|&&u| u).count()
    }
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
        let ref_rps_idx = delta_idx_minus1
            .checked_add(1)
            .and_then(|d| idx.checked_sub(d))
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let ref_rps = prev
            .get(ref_rps_idx)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let delta_rps_sign = br.read_bit()? as i32;
        let abs_delta_rps_minus1_u32 = br.read_ue()?;
        if abs_delta_rps_minus1_u32 > 32767 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let abs_delta_rps_minus1 = abs_delta_rps_minus1_u32 as i32;
        let delta_rps = (1 - 2 * delta_rps_sign) * (abs_delta_rps_minus1 + 1);
        let num_delta_pocs = ref_rps.num_delta_pocs();
        if num_delta_pocs > 16 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut used_flags = vec![false; num_delta_pocs + 1];
        let mut use_delta = vec![false; num_delta_pocs + 1];
        for j in 0..=num_delta_pocs {
            let u = br.read_bool()?;
            used_flags[j] = u;
            use_delta[j] = if !u { br.read_bool()? } else { true };
        }
        let mut delta_poc_s0 = Vec::new();
        let mut used_s0 = Vec::new();
        for j in (0..ref_rps.num_positive_pics).rev() {
            let d_poc = ref_rps.delta_poc_s1[j]
                .checked_add(delta_rps)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            if d_poc < 0 && use_delta[ref_rps.num_negative_pics + j] {
                delta_poc_s0.push(d_poc);
                used_s0.push(used_flags[ref_rps.num_negative_pics + j]);
            }
        }
        if delta_rps < 0 && use_delta[num_delta_pocs] {
            delta_poc_s0.push(delta_rps);
            used_s0.push(used_flags[num_delta_pocs]);
        }
        for j in 0..ref_rps.num_negative_pics {
            let d_poc = ref_rps.delta_poc_s0[j]
                .checked_add(delta_rps)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            if d_poc < 0 && use_delta[j] {
                delta_poc_s0.push(d_poc);
                used_s0.push(used_flags[j]);
            }
        }

        let mut delta_poc_s1 = Vec::new();
        let mut used_s1 = Vec::new();
        for j in (0..ref_rps.num_negative_pics).rev() {
            let d_poc = ref_rps.delta_poc_s0[j]
                .checked_add(delta_rps)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            if d_poc > 0 && use_delta[j] {
                delta_poc_s1.push(d_poc);
                used_s1.push(used_flags[j]);
            }
        }
        if delta_rps > 0 && use_delta[num_delta_pocs] {
            delta_poc_s1.push(delta_rps);
            used_s1.push(used_flags[num_delta_pocs]);
        }
        for j in 0..ref_rps.num_positive_pics {
            let d_poc = ref_rps.delta_poc_s1[j]
                .checked_add(delta_rps)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            if d_poc > 0 && use_delta[ref_rps.num_negative_pics + j] {
                delta_poc_s1.push(d_poc);
                used_s1.push(used_flags[ref_rps.num_negative_pics + j]);
            }
        }
        if delta_poc_s0.len().saturating_add(delta_poc_s1.len()) > 16 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        Ok(ShortTermRps {
            num_negative_pics: delta_poc_s0.len(),
            num_positive_pics: delta_poc_s1.len(),
            delta_poc_s0,
            used_by_curr_pic_s0: used_s0,
            delta_poc_s1,
            used_by_curr_pic_s1: used_s1,
        })
    } else {
        let num_neg = br.read_ue()? as usize;
        let num_pos = br.read_ue()? as usize;
        if num_neg > 16 || num_pos > 16 || num_neg + num_pos > 16 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut delta_poc_s0 = Vec::with_capacity(num_neg);
        let mut used_s0 = Vec::with_capacity(num_neg);
        let mut prev_dp = 0i32;
        for _ in 0..num_neg {
            let delta_m1 = br.read_ue()?;
            if delta_m1 > 32767 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            prev_dp = prev_dp
                .checked_sub(delta_m1 as i32 + 1)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let used = br.read_bool()?;
            delta_poc_s0.push(prev_dp);
            used_s0.push(used);
        }
        let mut delta_poc_s1 = Vec::with_capacity(num_pos);
        let mut used_s1 = Vec::with_capacity(num_pos);
        let mut prev_dp = 0i32;
        for _ in 0..num_pos {
            let delta_m1 = br.read_ue()?;
            if delta_m1 > 32767 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            prev_dp = prev_dp
                .checked_add(delta_m1 as i32 + 1)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let used = br.read_bool()?;
            delta_poc_s1.push(prev_dp);
            used_s1.push(used);
        }
        Ok(ShortTermRps {
            num_negative_pics: num_neg,
            num_positive_pics: num_pos,
            delta_poc_s0,
            used_by_curr_pic_s0: used_s0,
            delta_poc_s1,
            used_by_curr_pic_s1: used_s1,
        })
    }
}

/// Parsed HEVC Video Parameter Set (VPS).
#[derive(Debug, Clone)]
pub struct Vps {
    pub vps_id: u8,
    #[allow(dead_code)]
    pub max_sub_layers_minus1: u8,
    #[allow(dead_code)]
    pub general_profile_idc: u8,
    #[allow(dead_code)]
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
    #[allow(dead_code)]
    pub vps_id: u8,
    #[allow(dead_code)]
    pub general_profile_idc: u8,
    #[allow(dead_code)]
    pub chroma_format_idc: u32,
    pub pic_width_in_luma_samples: u32,
    pub pic_height_in_luma_samples: u32,
    pub conf_win_left_offset: u32,
    pub conf_win_right_offset: u32,
    pub conf_win_top_offset: u32,
    pub conf_win_bottom_offset: u32,
    #[allow(dead_code)]
    pub bit_depth_luma: u8,
    #[allow(dead_code)]
    pub bit_depth_chroma: u8,
    pub log2_max_pic_order_cnt_lsb: u8,
    pub max_dec_pic_buffering_minus1: u32,
    pub max_num_reorder_pics: u32,
    #[allow(dead_code)]
    pub max_latency_increase_plus1: u32,
    pub log2_min_cb_size: u8,
    pub log2_ctb_size: u8,
    pub log2_min_tb_size: u8,
    pub log2_max_tb_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    #[allow(dead_code)]
    pub scaling_list_enabled: bool,
    pub scaling_lists: ScalingLists,
    pub amp_enabled: bool,
    pub sample_adaptive_offset_enabled: bool,
    #[allow(dead_code)]
    pub pcm_enabled: bool,
    #[allow(dead_code)]
    pub pcm_loop_filter_disabled: bool,
    pub short_term_rps: Vec<ShortTermRps>,
    pub long_term_ref_pics_present: bool,
    pub num_long_term_ref_pics_sps: usize,
    pub lt_ref_pic_poc_lsb_sps: Vec<u32>,
    pub used_by_curr_pic_lt_sps_flag: Vec<bool>,
    pub temporal_mvp_enabled: bool,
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
        let raw_sps_id = br.read_ue()?;
        if raw_sps_id as usize >= MAX_SPS_COUNT {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let sps_id = raw_sps_id as u8;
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
        if !matches!(bit_depth_luma_minus8, 0 | 2)
            || bit_depth_chroma_minus8 != bit_depth_luma_minus8
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let bit_depth_luma = (bit_depth_luma_minus8 + 8) as u8;
        let bit_depth_chroma = (bit_depth_chroma_minus8 + 8) as u8;
        let log2_max_poc_lsb_m4 = br.read_ue()?;
        if log2_max_poc_lsb_m4 > 12 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let log2_max_poc_lsb = (log2_max_poc_lsb_m4 + 4) as u8;
        let sub_layer_ordering = br.read_bool()?;
        let start = if sub_layer_ordering {
            0
        } else {
            usize::from(max_sub_layers_minus1)
        };
        let mut max_dec_pic_buffering_minus1 = 0u32;
        let mut max_num_reorder_pics = 0u32;
        let mut max_latency_increase_plus1 = 0u32;
        for _ in start..=usize::from(max_sub_layers_minus1) {
            max_dec_pic_buffering_minus1 = br.read_ue()?;
            max_num_reorder_pics = br.read_ue()?;
            max_latency_increase_plus1 = br.read_ue()?;
        }
        if max_dec_pic_buffering_minus1 > 15 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let log2_min_cb_m3 = br.read_ue()?;
        let log2_diff_max_min_cb_u32 = br.read_ue()?;
        if log2_min_cb_m3 > 3 || log2_diff_max_min_cb_u32 > 3 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let log2_min_cb_size = (log2_min_cb_m3 + 3) as u8;
        let log2_diff_max_min_cb = log2_diff_max_min_cb_u32 as u8;
        let log2_ctb_size = log2_min_cb_size + log2_diff_max_min_cb;
        if !(4..=6).contains(&log2_ctb_size) {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let min_cb_mask = (1u32 << log2_min_cb_size) - 1;
        if (pic_width & min_cb_mask) != 0 || (pic_height & min_cb_mask) != 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let crop_x = wl.saturating_add(wr).saturating_mul(2);
        let crop_y = wt.saturating_add(wb).saturating_mul(2);
        if crop_x >= pic_width || crop_y >= pic_height {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let log2_min_tb_m2 = br.read_ue()?;
        let log2_diff_max_min_tb_u32 = br.read_ue()?;
        if log2_min_tb_m2 > 3 || log2_diff_max_min_tb_u32 > 3 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let log2_min_tb_size = (log2_min_tb_m2 + 2) as u8;
        let log2_diff_max_min_tb = log2_diff_max_min_tb_u32 as u8;
        let log2_max_tb_size = log2_min_tb_size + log2_diff_max_min_tb;
        if !(2..=5).contains(&log2_max_tb_size)
            || log2_min_tb_size < 2
            || log2_min_tb_size >= log2_min_cb_size
            || log2_max_tb_size > log2_ctb_size
        {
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
        let mut lt_ref_pic_poc_lsb_sps = Vec::new();
        let mut used_by_curr_pic_lt_sps_flag = Vec::new();
        if long_term_present {
            num_lt = br.read_ue()? as usize;
            if num_lt > 32 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            for _ in 0..num_lt {
                lt_ref_pic_poc_lsb_sps.push(br.read_bits(u32::from(log2_max_poc_lsb))?);
                used_by_curr_pic_lt_sps_flag.push(br.read_bool()?);
            }
        }
        let temporal_mvp_enabled = br.read_bool()?;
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
            bit_depth_luma,
            bit_depth_chroma,
            log2_max_pic_order_cnt_lsb: log2_max_poc_lsb,
            max_dec_pic_buffering_minus1,
            max_num_reorder_pics,
            max_latency_increase_plus1,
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
            lt_ref_pic_poc_lsb_sps,
            used_by_curr_pic_lt_sps_flag,
            temporal_mvp_enabled,
            strong_intra_smoothing_enabled: strong_intra_smoothing,
            video_full_range,
            matrix_coefficients,
        })
    }

    pub fn cropped_dimensions(&self) -> (u32, u32) {
        // 4:2:0 => SubWidthC = 2, SubHeightC = 2.
        let crop_x = self
            .conf_win_left_offset
            .saturating_add(self.conf_win_right_offset)
            .saturating_mul(2);
        let crop_y = self
            .conf_win_top_offset
            .saturating_add(self.conf_win_bottom_offset)
            .saturating_mul(2);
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
    pub num_ref_idx_l0_default_active_minus1: u32,
    pub num_ref_idx_l1_default_active_minus1: u32,
    pub init_qp_minus26: i32,
    pub constrained_intra_pred: bool,
    pub transform_skip_enabled: bool,
    pub cu_qp_delta_enabled: bool,
    pub diff_cu_qp_delta_depth: u8,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub slice_chroma_qp_offsets_present: bool,
    pub weighted_pred: bool,
    pub weighted_bipred: bool,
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
    pub log2_parallel_merge_level: u8,
    pub slice_segment_header_extension_present: bool,
}

impl Pps {
    pub fn parse(rbsp: &[u8]) -> Result<Self, i32> {
        let mut br = HevcBitReader::new(rbsp);
        let raw_pps_id = br.read_ue()?;
        let raw_sps_id = br.read_ue()?;
        if raw_pps_id as usize >= MAX_PPS_COUNT || raw_sps_id as usize >= MAX_SPS_COUNT {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let pps_id = raw_pps_id as u8;
        let sps_id = raw_sps_id as u8;
        let dependent_slice_segments_enabled = br.read_bool()?;
        let output_flag_present = br.read_bool()?;
        let num_extra_slice_header_bits = br.read_bits(3)? as u8;
        let sign_data_hiding_enabled = br.read_bool()?;
        let cabac_init_present = br.read_bool()?;
        let num_ref_idx_l0_default_active_minus1 = br.read_ue()?;
        let num_ref_idx_l1_default_active_minus1 = br.read_ue()?;
        let init_qp_minus26 = br.read_se()?;
        if !(-38..=25).contains(&init_qp_minus26) {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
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
        if !(-12..=12).contains(&cb_qp_offset) || !(-12..=12).contains(&cr_qp_offset) {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let slice_chroma_qp_offsets_present = br.read_bool()?;
        let weighted_pred = br.read_bool()?;
        let weighted_bipred = br.read_bool()?;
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
            if num_tile_cols_m1 > 255 || num_tile_rows_m1 > 255 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            uniform_spacing = br.read_bool()?;
            if !uniform_spacing {
                for _ in 0..num_tile_cols_m1 {
                    let w = br.read_ue()? as usize;
                    if w > 256 {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    col_widths.push(w + 1);
                }
                for _ in 0..num_tile_rows_m1 {
                    let h = br.read_ue()? as usize;
                    if h > 256 {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    row_heights.push(h + 1);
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
                if !(-6..=6).contains(&beta_offset_div2) || !(-6..=6).contains(&tc_offset_div2) {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
            }
        }
        let scaling_list_override = if br.read_bool()? {
            Some(parse_scaling_list_data(&mut br)?)
        } else {
            None
        };
        let lists_modification_present = br.read_bool()?;
        let log2_pm_m2 = br.read_ue()?;
        if log2_pm_m2 > 4 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let log2_parallel_merge_level = (log2_pm_m2 + 2) as u8;
        let slice_segment_header_extension_present = br.read_bool()?;

        Ok(Self {
            pps_id,
            sps_id,
            dependent_slice_segments_enabled,
            output_flag_present,
            num_extra_slice_header_bits,
            sign_data_hiding_enabled,
            cabac_init_present,
            num_ref_idx_l0_default_active_minus1,
            num_ref_idx_l1_default_active_minus1,
            init_qp_minus26,
            constrained_intra_pred,
            transform_skip_enabled,
            cu_qp_delta_enabled,
            diff_cu_qp_delta_depth,
            cb_qp_offset,
            cr_qp_offset,
            slice_chroma_qp_offsets_present,
            weighted_pred,
            weighted_bipred,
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
            log2_parallel_merge_level,
            slice_segment_header_extension_present,
        })
    }
}

/// Long-term reference picture entry from slice segment header (Section 7.3.6.1).
#[derive(Debug, Clone, Copy, Default)]
pub struct LtRpsEntry {
    pub poc_lsb: u32,
    pub used_by_curr: bool,
    pub delta_poc_msb_present: bool,
    pub delta_poc_msb_cycle_lt: u32,
}

/// Explicit weighted prediction parameters for one reference list (Section 7.3.6.3).
#[derive(Debug, Clone, Default)]
pub struct WeightList {
    pub luma_weight: [i32; 16],
    pub luma_offset: [i32; 16],
    pub chroma_weight: [[i32; 2]; 16],
    pub chroma_offset: [[i32; 2]; 16],
}

/// Parsed `pred_weight_table` (ITU-T H.265 Section 7.3.6.3).
#[derive(Debug, Clone, Default)]
pub struct PredWeightTable {
    pub luma_log2_weight_denom: i32,
    pub chroma_log2_weight_denom: i32,
    pub l0: WeightList,
    pub l1: WeightList,
}

fn parse_pred_weight_list(
    br: &mut HevcBitReader<'_>,
    num_ref_active: usize,
    luma_wd: i32,
    chroma_wd: i32,
    bit_depth_y: u8,
    bit_depth_c: u8,
) -> Result<WeightList, i32> {
    let n = num_ref_active.min(16);
    let default_lw = 1i32 << luma_wd;
    let default_cw = 1i32 << chroma_wd;
    let wp_shift_y = u32::from(bit_depth_y.saturating_sub(8));
    let wp_shift_c = u32::from(bit_depth_c.saturating_sub(8));
    let mut wl = WeightList {
        luma_weight: [default_lw; 16],
        luma_offset: [0; 16],
        chroma_weight: [[default_cw; 2]; 16],
        chroma_offset: [[0; 2]; 16],
    };
    let mut luma_flag = [false; 16];
    let mut chroma_flag = [false; 16];
    for flag in luma_flag.iter_mut().take(n) {
        *flag = br.read_bool()?;
    }
    for flag in chroma_flag.iter_mut().take(n) {
        *flag = br.read_bool()?;
    }
    for i in 0..n {
        if luma_flag[i] {
            let delta_lw = br.read_se()?;
            if !(-128..=127).contains(&delta_lw) {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            wl.luma_weight[i] = default_lw.saturating_add(delta_lw);
            wl.luma_offset[i] = br.read_se()?.clamp(-128, 127) << wp_shift_y;
        }
        if chroma_flag[i] {
            for j in 0..2 {
                let delta_cw = br.read_se()?;
                let delta_co = br.read_se()?;
                if !(-128..=127).contains(&delta_cw) {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let cw = default_cw.saturating_add(delta_cw);
                wl.chroma_weight[i][j] = cw;
                // ITU-T H.265 Eq. (7-56) with Main/Main10 wp_offset_bd_shift_c.
                let co_term = (128i64 + i64::from(delta_co)
                    - ((128i64 * i64::from(cw)) >> chroma_wd))
                    .clamp(-128, 127) as i32;
                wl.chroma_offset[i][j] = co_term << wp_shift_c;
            }
        }
    }
    Ok(wl)
}

fn parse_pred_weight_table(
    br: &mut HevcBitReader<'_>,
    slice_type: u32,
    num_ref_l0: usize,
    num_ref_l1: usize,
    bit_depth_y: u8,
    bit_depth_c: u8,
) -> Result<PredWeightTable, i32> {
    let luma_wd = (br.read_ue()? as i32).clamp(0, 7);
    let delta_chroma_wd = br.read_se()?;
    let chroma_wd = luma_wd.saturating_add(delta_chroma_wd).clamp(0, 7);
    let l0 = parse_pred_weight_list(br, num_ref_l0, luma_wd, chroma_wd, bit_depth_y, bit_depth_c)?;
    let l1 = if slice_type == SLICE_TYPE_B {
        parse_pred_weight_list(br, num_ref_l1, luma_wd, chroma_wd, bit_depth_y, bit_depth_c)?
    } else {
        WeightList::default()
    };
    Ok(PredWeightTable {
        luma_log2_weight_denom: luma_wd,
        chroma_log2_weight_denom: chroma_wd,
        l0,
        l1,
    })
}

/// Parsed HEVC Slice Segment Header (I/P/B slices).
#[derive(Debug, Clone)]
pub struct SliceHeader {
    pub hdr: HevcNalHeader,
    pub first_slice_segment_in_pic: bool,
    pub no_output_of_prior_pics: bool,
    pub pps_id: u8,
    pub dependent_slice_segment: bool,
    pub slice_segment_address: usize,
    pub slice_type: u32,
    pub pic_output_flag: bool,
    pub poc_lsb: u32,
    pub st_rps: ShortTermRps,
    pub lt_entries: Vec<LtRpsEntry>,
    pub slice_temporal_mvp_enabled: bool,
    pub sao_luma_flag: bool,
    pub sao_chroma_flag: bool,
    pub num_ref_idx_l0_active: usize,
    pub num_ref_idx_l1_active: usize,
    pub ref_pic_list_mod_l0: Option<Vec<usize>>,
    pub ref_pic_list_mod_l1: Option<Vec<usize>>,
    pub mvd_l1_zero_flag: bool,
    pub cabac_init_flag: bool,
    pub collocated_from_l0_flag: bool,
    pub collocated_ref_idx: usize,
    pub pred_weight_table: Option<PredWeightTable>,
    pub max_num_merge_cand: usize,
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
    /// Returns CABAC `initType` (`0 = I`, `1 = P`, `2 = B`) per ITU-T H.265 Table 9-5.
    #[inline]
    pub fn cabac_init_type(&self) -> usize {
        match self.slice_type {
            SLICE_TYPE_I => 0,
            SLICE_TYPE_P => {
                if self.cabac_init_flag {
                    2
                } else {
                    1
                }
            }
            _ => {
                if self.cabac_init_flag {
                    1
                } else {
                    2
                }
            }
        }
    }

    pub fn parse(
        hdr: HevcNalHeader,
        rbsp: &[u8],
        sps_map: &BTreeMap<u8, Sps>,
        pps_map: &BTreeMap<u8, Pps>,
        prev_indep: Option<&SliceHeader>,
    ) -> Result<(Self, u8), i32> {
        let mut br = HevcBitReader::new(rbsp);
        let first_slice_in_pic = br.read_bool()?;
        let no_output_of_prior_pics = if hdr.is_irap() {
            br.read_bool()?
        } else {
            false
        };
        let raw_pps_id = br.read_ue()?;
        if raw_pps_id as usize >= MAX_PPS_COUNT {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let pps_id = raw_pps_id as u8;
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
        if slice_segment_address >= pic_size_in_ctbs {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        let mut out = if dependent {
            let prev = prev_indep.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let mut cloned = prev.clone();
            cloned.hdr = hdr;
            cloned.first_slice_segment_in_pic = first_slice_in_pic;
            cloned.pps_id = pps_id;
            cloned.dependent_slice_segment = true;
            cloned.slice_segment_address = slice_segment_address;
            cloned.entry_point_offsets.clear();
            cloned
        } else {
            Self {
                hdr,
                first_slice_segment_in_pic: first_slice_in_pic,
                no_output_of_prior_pics,
                pps_id,
                dependent_slice_segment: false,
                slice_segment_address,
                slice_type: SLICE_TYPE_I,
                pic_output_flag: true,
                poc_lsb: 0,
                st_rps: ShortTermRps::default(),
                lt_entries: Vec::new(),
                slice_temporal_mvp_enabled: false,
                sao_luma_flag: false,
                sao_chroma_flag: false,
                num_ref_idx_l0_active: 0,
                num_ref_idx_l1_active: 0,
                ref_pic_list_mod_l0: None,
                ref_pic_list_mod_l1: None,
                mvd_l1_zero_flag: false,
                cabac_init_flag: false,
                collocated_from_l0_flag: true,
                collocated_ref_idx: 0,
                pred_weight_table: None,
                max_num_merge_cand: 5,
                slice_qp_y: 26 + pps.init_qp_minus26,
                slice_cb_qp_offset: 0,
                slice_cr_qp_offset: 0,
                deblocking_filter_disabled: pps.deblocking_filter_disabled,
                beta_offset_div2: pps.beta_offset_div2,
                tc_offset_div2: pps.tc_offset_div2,
                loop_filter_across_slices_enabled: pps.loop_filter_across_slices_enabled,
                entry_point_offsets: Vec::new(),
                data_byte_offset: 0,
            }
        };

        if !dependent {
            if pps.num_extra_slice_header_bits > 0 {
                br.skip_bits(usize::from(pps.num_extra_slice_header_bits))?;
            }
            let slice_type = br.read_ue()?;
            if slice_type > SLICE_TYPE_I {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            out.slice_type = slice_type;
            if pps.output_flag_present {
                out.pic_output_flag = br.read_bool()?;
            }
            if !hdr.is_idr() {
                out.poc_lsb = br.read_bits(u32::from(sps.log2_max_pic_order_cnt_lsb))?;
                let st_rps_from_sps = br.read_bool()?;
                if !st_rps_from_sps {
                    out.st_rps = parse_short_term_rps(
                        &mut br,
                        sps.short_term_rps.len(),
                        sps.short_term_rps.len(),
                        &sps.short_term_rps,
                    )?;
                } else if !sps.short_term_rps.is_empty() {
                    let st_idx = if sps.short_term_rps.len() > 1 {
                        let bits = (sps.short_term_rps.len() - 1).ilog2() + 1;
                        br.read_bits(bits)? as usize
                    } else {
                        0
                    };
                    out.st_rps = sps
                        .short_term_rps
                        .get(st_idx)
                        .cloned()
                        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                }
                if sps.long_term_ref_pics_present {
                    let num_lt_sps = if sps.num_long_term_ref_pics_sps > 0 {
                        br.read_ue()? as usize
                    } else {
                        0
                    };
                    let num_lt_pics = br.read_ue()? as usize;
                    let total_lt = num_lt_sps
                        .checked_add(num_lt_pics)
                        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                    if total_lt > 32 {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    let mut prev_delta_msb = 0u32;
                    for i in 0..total_lt {
                        let (poc_lsb_lt, used_by_curr) = if i < num_lt_sps {
                            let lt_idx = if sps.num_long_term_ref_pics_sps > 1 {
                                let bits = (sps.num_long_term_ref_pics_sps - 1).ilog2() + 1;
                                br.read_bits(bits)? as usize
                            } else {
                                0
                            };
                            (
                                sps.lt_ref_pic_poc_lsb_sps.get(lt_idx).copied().unwrap_or(0),
                                sps.used_by_curr_pic_lt_sps_flag
                                    .get(lt_idx)
                                    .copied()
                                    .unwrap_or(false),
                            )
                        } else {
                            let lsb = br.read_bits(u32::from(sps.log2_max_pic_order_cnt_lsb))?;
                            let used = br.read_bool()?;
                            (lsb, used)
                        };
                        let delta_poc_msb_present = br.read_bool()?;
                        let delta_poc_msb_cycle_lt = if delta_poc_msb_present {
                            let d = br.read_ue()?;
                            let cycle = if i == 0 || i == num_lt_sps {
                                d
                            } else {
                                d.wrapping_add(prev_delta_msb)
                            };
                            prev_delta_msb = cycle;
                            cycle
                        } else {
                            0
                        };
                        out.lt_entries.push(LtRpsEntry {
                            poc_lsb: poc_lsb_lt,
                            used_by_curr,
                            delta_poc_msb_present,
                            delta_poc_msb_cycle_lt,
                        });
                    }
                }
                if sps.temporal_mvp_enabled {
                    out.slice_temporal_mvp_enabled = br.read_bool()?;
                }
            }
            if sps.sample_adaptive_offset_enabled {
                out.sao_luma_flag = br.read_bool()?;
                out.sao_chroma_flag = br.read_bool()?;
            }
            if slice_type == SLICE_TYPE_P || slice_type == SLICE_TYPE_B {
                let mut num_l0 =
                    (pps.num_ref_idx_l0_default_active_minus1 as usize).saturating_add(1);
                let mut num_l1 = if slice_type == SLICE_TYPE_B {
                    (pps.num_ref_idx_l1_default_active_minus1 as usize).saturating_add(1)
                } else {
                    0
                };
                if br.read_bool()? {
                    num_l0 = (br.read_ue()? as usize).saturating_add(1);
                    if slice_type == SLICE_TYPE_B {
                        num_l1 = (br.read_ue()? as usize).saturating_add(1);
                    }
                }
                out.num_ref_idx_l0_active = num_l0.clamp(1, 15);
                out.num_ref_idx_l1_active = if slice_type == SLICE_TYPE_B {
                    num_l1.clamp(1, 15)
                } else {
                    0
                };
                let num_poc_total_curr = out.st_rps.num_poc_total_curr()
                    + out.lt_entries.iter().filter(|e| e.used_by_curr).count();
                if pps.lists_modification_present && num_poc_total_curr > 1 {
                    let list_bits = (num_poc_total_curr - 1).ilog2() + 1;
                    if br.read_bool()? {
                        let mut mod0 = Vec::with_capacity(out.num_ref_idx_l0_active);
                        for _ in 0..out.num_ref_idx_l0_active {
                            mod0.push(br.read_bits(list_bits)? as usize);
                        }
                        out.ref_pic_list_mod_l0 = Some(mod0);
                    }
                    if slice_type == SLICE_TYPE_B && br.read_bool()? {
                        let mut mod1 = Vec::with_capacity(out.num_ref_idx_l1_active);
                        for _ in 0..out.num_ref_idx_l1_active {
                            mod1.push(br.read_bits(list_bits)? as usize);
                        }
                        out.ref_pic_list_mod_l1 = Some(mod1);
                    }
                }
                if slice_type == SLICE_TYPE_B {
                    out.mvd_l1_zero_flag = br.read_bool()?;
                }
                if pps.cabac_init_present {
                    out.cabac_init_flag = br.read_bool()?;
                }
                if out.slice_temporal_mvp_enabled {
                    out.collocated_from_l0_flag = if slice_type == SLICE_TYPE_B {
                        br.read_bool()?
                    } else {
                        true
                    };
                    let need_col_idx = (out.collocated_from_l0_flag
                        && out.num_ref_idx_l0_active > 1)
                        || (!out.collocated_from_l0_flag && out.num_ref_idx_l1_active > 1);
                    if need_col_idx {
                        out.collocated_ref_idx = br.read_ue()? as usize;
                    }
                }
                if (pps.weighted_pred && slice_type == SLICE_TYPE_P)
                    || (pps.weighted_bipred && slice_type == SLICE_TYPE_B)
                {
                    out.pred_weight_table = Some(parse_pred_weight_table(
                        &mut br,
                        slice_type,
                        out.num_ref_idx_l0_active,
                        out.num_ref_idx_l1_active,
                        sps.bit_depth_luma,
                        sps.bit_depth_chroma,
                    )?);
                }
                let five_minus = br.read_ue()? as usize;
                out.max_num_merge_cand = 5usize.saturating_sub(five_minus).clamp(1, 5);
            }
            let slice_qp_delta = br.read_se()?;
            out.slice_qp_y = 26i32
                .saturating_add(pps.init_qp_minus26)
                .saturating_add(slice_qp_delta)
                .clamp(-12, 51);
            if pps.slice_chroma_qp_offsets_present {
                out.slice_cb_qp_offset = br.read_se()?;
                out.slice_cr_qp_offset = br.read_se()?;
                if !(-12..=12).contains(&out.slice_cb_qp_offset)
                    || !(-12..=12).contains(&out.slice_cr_qp_offset)
                {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
            }
            let mut deblock_override = false;
            if pps.deblocking_filter_override_enabled {
                deblock_override = br.read_bool()?;
            }
            if deblock_override {
                out.deblocking_filter_disabled = br.read_bool()?;
                if !out.deblocking_filter_disabled {
                    out.beta_offset_div2 = br.read_se()?;
                    out.tc_offset_div2 = br.read_se()?;
                    if !(-6..=6).contains(&out.beta_offset_div2)
                        || !(-6..=6).contains(&out.tc_offset_div2)
                    {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                } else {
                    out.beta_offset_div2 = 0;
                    out.tc_offset_div2 = 0;
                }
            }
            if pps.loop_filter_across_slices_enabled
                && (out.sao_luma_flag || out.sao_chroma_flag || !out.deblocking_filter_disabled)
            {
                out.loop_filter_across_slices_enabled = br.read_bool()?;
            }
        }

        if pps.tiles_enabled || pps.entropy_coding_sync_enabled {
            let num_entry_points = br.read_ue()? as usize;
            if num_entry_points > 4096 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            if num_entry_points > 0 {
                let offset_len_minus1 = br.read_ue()?;
                if offset_len_minus1 > 31 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                let bits = offset_len_minus1 + 1;
                for _ in 0..num_entry_points {
                    out.entry_point_offsets
                        .push((br.read_bits(bits)? as usize).saturating_add(1));
                }
            }
        }
        if pps.slice_segment_header_extension_present {
            let ext_len = br.read_ue()? as usize;
            let ext_bits = ext_len
                .checked_mul(8)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            br.skip_bits(ext_bits)?;
        }
        br.byte_align_skip()?;
        out.data_byte_offset = br.bit_pos() >> 3;

        Ok((out, sps_id))
    }
}

/// Quarter-pel luma motion vector (ITU-T H.265 16-bit signed range `[-32768, 32767]`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Mv {
    x: i32,
    y: i32,
}

/// Per-4x4 luma block motion and prediction metadata (used by Merge, AMVP, TMVP, deblocking).
#[derive(Debug, Clone, Copy)]
struct MotionInfo {
    pred_flag_l0: bool,
    pred_flag_l1: bool,
    ref_idx_l0: i8,
    ref_idx_l1: i8,
    mv_l0: Mv,
    mv_l1: Mv,
    ref_poc_l0: i32,
    ref_poc_l1: i32,
    ref_is_lt_l0: bool,
    ref_is_lt_l1: bool,
    is_intra: bool,
    cbf_luma: bool,
}

impl Default for MotionInfo {
    fn default() -> Self {
        Self {
            pred_flag_l0: false,
            pred_flag_l1: false,
            ref_idx_l0: -1,
            ref_idx_l1: -1,
            mv_l0: Mv::default(),
            mv_l1: Mv::default(),
            ref_poc_l0: 0,
            ref_poc_l1: 0,
            ref_is_lt_l0: false,
            ref_is_lt_l1: false,
            is_intra: true,
            cbf_luma: false,
        }
    }
}

impl MotionInfo {
    #[inline]
    fn same_merge_cand(&self, other: &Self) -> bool {
        if self.pred_flag_l0 != other.pred_flag_l0 || self.pred_flag_l1 != other.pred_flag_l1 {
            return false;
        }
        if self.pred_flag_l0 && (self.ref_idx_l0 != other.ref_idx_l0 || self.mv_l0 != other.mv_l0) {
            return false;
        }
        if self.pred_flag_l1 && (self.ref_idx_l1 != other.ref_idx_l1 || self.mv_l1 != other.mv_l1) {
            return false;
        }
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RefStatus {
    Unused,
    ShortTerm,
    LongTerm,
}

/// Completed decoded picture held in the DPB (post-deblock, post-SAO, uncropped).
struct RefPicture {
    poc: i32,
    width: usize,
    height: usize,
    c_width: usize,
    c_height: usize,
    w4: usize,
    h4: usize,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
    motion: Vec<MotionInfo>,
    frame: DecodedVideoFrame,
}

/// DPB slot holding an immutable `Arc<RefPicture>` plus mutable reference/output flags.
struct DpbSlot {
    pic: Arc<RefPicture>,
    is_ref: RefStatus,
    needed_for_output: bool,
}

#[derive(Clone)]
struct RefEntry {
    pic: Arc<RefPicture>,
    is_long_term: bool,
}

/// Active reference picture lists for a P or B slice.
#[derive(Default)]
struct RefLists {
    l0: Vec<RefEntry>,
    l1: Vec<RefEntry>,
    no_backward_pred: bool,
}

/// ITU-T H.265 `PartMode` values (Table 7-10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PartMode {
    P2Nx2N,
    P2NxN,
    PNx2N,
    PNxN,
    P2NxnU,
    P2NxnD,
    PnLx2N,
    PnRx2N,
}

/// Scales a motion vector using ITU-T H.265 Eq. (8-174)..(8-181).
#[inline]
fn scale_mv(mv: Mv, cur_poc: i32, cur_ref_poc: i32, col_poc: i32, col_ref_poc: i32) -> Mv {
    let td = col_poc.saturating_sub(col_ref_poc).clamp(-128, 127);
    let tb = cur_poc.saturating_sub(cur_ref_poc).clamp(-128, 127);
    if td == 0 || td == tb {
        return mv;
    }
    let tx = (16384 + (td.abs() >> 1)) / td;
    let dist_scale = i64::from(((tb * tx + 32) >> 6).clamp(-4096, 4095));
    let sx = dist_scale * i64::from(mv.x);
    let sy = dist_scale * i64::from(mv.y);
    let rx = (if sx >= 0 {
        (sx + 127) >> 8
    } else {
        -((-sx + 127) >> 8)
    })
    .clamp(-32768, 32767) as i32;
    let ry = (if sy >= 0 {
        (sy + 127) >> 8
    } else {
        -((-sy + 127) >> 8)
    })
    .clamp(-32768, 32767) as i32;
    Mv { x: rx, y: ry }
}

/// Per-CTU, per-component SAO parameters (ITU-T H.265 Section 7.3.8.3).
#[derive(Debug, Clone, Copy, Default)]
struct SaoParams {
    type_idx: u8, // 0 = OFF, 1 = BO, 2 = EO
    band_position: u8,
    eo_class: u8,
    offsets: [i16; 4],
}

/// Active picture reconstruction state and metadata grid.
struct HevcPicture {
    poc: i32,
    pic_output_flag: bool,
    bit_depth_y: u8,
    bit_depth_c: u8,
    width: usize,
    height: usize,
    c_width: usize,
    c_height: usize,
    ctb_size: usize,
    log2_ctb_size: u8,
    ctbs_w: usize,
    w4: usize,
    h4: usize,
    w8: usize,
    h8: usize,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
    /// Tracks which 4x4 luma blocks have already been reconstructed (for neighbor availability).
    decoded_4x4: Vec<bool>,
    /// Luma intra prediction mode on a 4x4 grid (`0..=34`, `255` for inter).
    pred_mode_y: Vec<u8>,
    /// Per-4x4 motion vector and reference metadata (also tracks `is_intra` and `cbf_luma`).
    motion_4x4: Vec<MotionInfo>,
    /// Whether a 4x4 luma block belongs to a `cu_skip_flag == 1` CU.
    cu_skip_4x4: Vec<bool>,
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
    /// Vertical CU/PU/TU boundary flag on 4x4 luma grid.
    edge_ver_4x4: Vec<bool>,
    /// Horizontal CU/PU/TU boundary flag on 4x4 luma grid.
    edge_hor_4x4: Vec<bool>,
    /// Vertical TU boundary flag on 4x4 luma grid (for inter deblocking `bS == 1` CBF check).
    tu_edge_ver_4x4: Vec<bool>,
    /// Horizontal TU boundary flag on 4x4 luma grid.
    tu_edge_hor_4x4: Vec<bool>,
    /// Vertical TU boundary flag on 8x8 chroma grid (`c_edge_ver[yc8 * cw8 + xc8]`).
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
    constrained_intra_pred: bool,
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
    fn new(sps: &Sps, pps: &Pps, sh: &SliceHeader, poc: i32) -> Self {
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
                let mut x = 0usize;
                for i in 0..pps.num_tile_columns_minus1 {
                    x = x.saturating_add(pps.col_widths.get(i).copied().unwrap_or(1));
                    col_bd[i + 1] = x.min(ctbs_w);
                }
                col_bd[num_cols] = ctbs_w;
                let mut y = 0usize;
                for i in 0..pps.num_tile_rows_minus1 {
                    y = y.saturating_add(pps.row_heights.get(i).copied().unwrap_or(1));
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
            poc,
            pic_output_flag: sh.pic_output_flag,
            bit_depth_y: sps.bit_depth_luma,
            bit_depth_c: sps.bit_depth_chroma,
            width,
            height,
            c_width,
            c_height,
            ctb_size,
            log2_ctb_size: sps.log2_ctb_size,
            ctbs_w,
            w4,
            h4,
            w8,
            h8,
            y: vec![1u16 << (sps.bit_depth_luma - 1); width * height],
            u: vec![1u16 << (sps.bit_depth_chroma - 1); c_width * c_height],
            v: vec![1u16 << (sps.bit_depth_chroma - 1); c_width * c_height],
            decoded_4x4: vec![false; w4 * h4],
            pred_mode_y: vec![255u8; w4 * h4],
            motion_4x4: vec![MotionInfo::default(); w4 * h4],
            cu_skip_4x4: vec![false; w4 * h4],
            qp_y_8x8: vec![sh.slice_qp_y; w8 * h8],
            ct_depth_8x8: vec![0u8; w8 * h8],
            tq_bypass_8x8: vec![false; w8 * h8],
            slice_id_ctu: vec![0u32; ctbs_w * ctbs_h],
            tile_id_ctu,
            edge_ver_4x4: vec![false; w4 * h4],
            edge_hor_4x4: vec![false; w4 * h4],
            tu_edge_ver_4x4: vec![false; w4 * h4],
            tu_edge_hor_4x4: vec![false; w4 * h4],
            edge_ver_c: vec![false; cw8 * ch8],
            edge_hor_c: vec![false; cw8 * ch8],
            sao: vec![[SaoParams::default(); 3]; ctbs_w * ctbs_h],
            qpy_prev: sh.slice_qp_y,
            cur_qg_x: usize::MAX,
            cur_qg_y: usize::MAX,
            qg_qp_pred: sh.slice_qp_y,
            is_cu_qp_delta_coded: false,
            cu_qp_delta_val: 0,
            constrained_intra_pred: pps.constrained_intra_pred,
            deblock_disabled: sh.deblocking_filter_disabled,
            beta_offset_div2: sh.beta_offset_div2,
            tc_offset_div2: sh.tc_offset_div2,
            sao_luma_flag: sh.sao_luma_flag,
            sao_chroma_flag: sh.sao_chroma_flag,
            cb_qp_offset: pps.cb_qp_offset.saturating_add(sh.slice_cb_qp_offset),
            cr_qp_offset: pps.cr_qp_offset.saturating_add(sh.slice_cr_qp_offset),
            loop_filter_across_slices: sh.loop_filter_across_slices_enabled,
            loop_filter_across_tiles: pps.loop_filter_across_tiles_enabled,
            conf_left: sps.conf_win_left_offset.saturating_mul(2) as usize,
            conf_right: sps.conf_win_right_offset.saturating_mul(2) as usize,
            conf_top: sps.conf_win_top_offset.saturating_mul(2) as usize,
            conf_bottom: sps.conf_win_bottom_offset.saturating_mul(2) as usize,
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
    fn is_avail_same_slice_tile(&self, x0: usize, y0: usize, xn: i32, yn: i32) -> bool {
        if !self.is_avail_4x4(xn, yn) {
            return false;
        }
        let c0 = (y0 / self.ctb_size) * self.ctbs_w + (x0 / self.ctb_size);
        let cn = (yn as usize / self.ctb_size) * self.ctbs_w + (xn as usize / self.ctb_size);
        self.slice_id_ctu[c0] == self.slice_id_ctu[cn]
            && self.tile_id_ctu[c0] == self.tile_id_ctu[cn]
    }

    #[inline]
    fn is_skip_4x4(&self, x: i32, y: i32) -> bool {
        if !self.is_avail_4x4(x, y) {
            return false;
        }
        self.cu_skip_4x4[((y as usize) >> 2) * self.w4 + ((x as usize) >> 2)]
    }

    #[inline]
    fn set_cu_skip(&mut self, x0: usize, y0: usize, size: usize, is_skip: bool) {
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
                self.cu_skip_4x4[yy * self.w4 + xx] = is_skip;
            }
        }
    }

    #[inline]
    fn set_motion_rect(&mut self, x0: usize, y0: usize, w: usize, h: usize, info: MotionInfo) {
        let x4_0 = x0 >> 2;
        let y4_0 = y0 >> 2;
        let nw4 = (w >> 2).max(1);
        let nh4 = (h >> 2).max(1);
        for dy in 0..nh4 {
            let yy = y4_0 + dy;
            if yy >= self.h4 {
                break;
            }
            for dx in 0..nw4 {
                let xx = x4_0 + dx;
                if xx >= self.w4 {
                    break;
                }
                self.motion_4x4[yy * self.w4 + xx] = info;
            }
        }
    }

    #[inline]
    fn set_cbf_luma_rect(&mut self, x0: usize, y0: usize, size: usize, cbf: bool) {
        let x4_0 = x0 >> 2;
        let y4_0 = y0 >> 2;
        let n4 = (size >> 2).max(1);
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
                self.motion_4x4[yy * self.w4 + xx].cbf_luma = cbf;
            }
        }
    }

    #[inline]
    fn set_pu_edges_y(&mut self, x0: usize, y0: usize, w: usize, h: usize) {
        let x4_0 = x0 >> 2;
        let y4_0 = y0 >> 2;
        let nw4 = (w >> 2).max(1);
        let nh4 = (h >> 2).max(1);
        let x4_r = x4_0 + nw4;
        let y4_b = y4_0 + nh4;
        for dy in 0..nh4 {
            let yy = y4_0 + dy;
            if yy >= self.h4 {
                break;
            }
            if x4_0 < self.w4 {
                self.edge_ver_4x4[yy * self.w4 + x4_0] = true;
            }
            if x4_r < self.w4 {
                self.edge_ver_4x4[yy * self.w4 + x4_r] = true;
            }
        }
        for dx in 0..nw4 {
            let xx = x4_0 + dx;
            if xx >= self.w4 {
                break;
            }
            if y4_0 < self.h4 {
                self.edge_hor_4x4[y4_0 * self.w4 + xx] = true;
            }
            if y4_b < self.h4 {
                self.edge_hor_4x4[y4_b * self.w4 + xx] = true;
            }
        }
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
        let x4_r = x4_0 + n4;
        let y4_b = y4_0 + n4;
        for dy in 0..n4 {
            let yy = y4_0 + dy;
            if yy >= self.h4 {
                break;
            }
            if x4_0 < self.w4 {
                self.edge_ver_4x4[yy * self.w4 + x4_0] = true;
                self.tu_edge_ver_4x4[yy * self.w4 + x4_0] = true;
            }
            if x4_r < self.w4 {
                self.edge_ver_4x4[yy * self.w4 + x4_r] = true;
                self.tu_edge_ver_4x4[yy * self.w4 + x4_r] = true;
            }
        }
        for dx in 0..n4 {
            let xx = x4_0 + dx;
            if xx >= self.w4 {
                break;
            }
            if y4_0 < self.h4 {
                self.edge_hor_4x4[y4_0 * self.w4 + xx] = true;
                self.tu_edge_hor_4x4[y4_0 * self.w4 + xx] = true;
            }
            if y4_b < self.h4 {
                self.edge_hor_4x4[y4_b * self.w4 + xx] = true;
                self.tu_edge_hor_4x4[y4_b * self.w4 + xx] = true;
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
        let xr = xc + size_c;
        let xr8 = xr >> 3;
        if (xr & 7) == 0 && xr8 < cw8 {
            for dy in 0..n8 {
                let yy = yc8 + dy;
                if yy < ch8 {
                    self.edge_ver_c[yy * cw8 + xr8] = true;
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
        let yb = yc + size_c;
        let yb8 = yb >> 3;
        if (yb & 7) == 0 && yb8 < ch8 {
            for dx in 0..n8 {
                let xx = xc8 + dx;
                if xx < cw8 {
                    self.edge_hor_c[yb8 * cw8 + xx] = true;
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
        let (plane, pw, ph, scale, bd) = match c_idx {
            0 => (&self.y, self.width, self.height, 1usize, self.bit_depth_y),
            1 => (
                &self.u,
                self.c_width,
                self.c_height,
                2usize,
                self.bit_depth_c,
            ),
            _ => (
                &self.v,
                self.c_width,
                self.c_height,
                2usize,
                self.bit_depth_c,
            ),
        };
        let mid = 1i32 << (bd - 1);
        let x0_i = x0 as i32;
        let y0_i = y0 as i32;
        let mut top = [mid; 64];
        let mut top_avail = [false; 64];
        let mut left = [mid; 64];
        let mut left_avail = [false; 64];
        let mut corner = mid;
        let mut corner_avail = false;

        let sample_avail = |px: i32, py: i32| -> bool {
            if px < 0 || py < 0 || px >= pw as i32 || py >= ph as i32 {
                return false;
            }
            let lx = px * scale as i32;
            let ly = py * scale as i32;
            if !self.is_avail_4x4(lx, ly) {
                return false;
            }
            if self.constrained_intra_pred {
                let x4 = (lx as usize) >> 2;
                let y4 = (ly as usize) >> 2;
                if !self.motion_4x4[y4 * self.w4 + x4].is_intra {
                    return false;
                }
            }
            true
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
        let mut ring = vec![mid; total];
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
                let bi_thresh = 1i32 << (bd - 5);
                let bi_int = strong_intra_smoothing
                    && n == 32
                    && (corner + top[63] - 2 * top[31]).abs() < bi_thresh
                    && (corner + left[63] - 2 * left[31]).abs() < bi_thresh;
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
        let (plane, pw, ph, bd) = match c_idx {
            0 => (&mut self.y, self.width, self.height, self.bit_depth_y),
            1 => (&mut self.u, self.c_width, self.c_height, self.bit_depth_c),
            _ => (&mut self.v, self.c_width, self.c_height, self.bit_depth_c),
        };
        let max_val = (1i32 << bd) - 1;
        let mut pred = vec![0u16; n * n];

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
                    pred[y * n + x] = val.clamp(0, max_val) as u16;
                }
            }
        } else if mode == 1 {
            // DC (Section 8.4.4.2.5).
            let mut sum = n as i32;
            for i in 0..n {
                sum += top[i] + left[i];
            }
            let dc = sum >> (log2_n + 1);
            pred.fill(dc.clamp(0, max_val) as u16);
            if c_idx == 0 && n < 32 {
                pred[0] = ((left[0] + 2 * dc + top[0] + 2) >> 2).clamp(0, max_val) as u16;
                for x in 1..n {
                    pred[x] = ((top[x] + 3 * dc + 2) >> 2).clamp(0, max_val) as u16;
                }
                for y in 1..n {
                    pred[y * n] = ((left[y] + 3 * dc + 2) >> 2).clamp(0, max_val) as u16;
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
                        pred[y * n + x] = val.clamp(0, max_val) as u16;
                    }
                }
                if mode == 26 && c_idx == 0 && n < 32 {
                    for y in 0..n {
                        pred[y * n] = (top[0] + ((left[y] - corner) >> 1)).clamp(0, max_val) as u16;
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
                        pred[y * n + x] = val.clamp(0, max_val) as u16;
                    }
                }
                if mode == 10 && c_idx == 0 && n < 32 {
                    for x in 0..n {
                        pred[x] = (left[0] + ((top[x] - corner) >> 1)).clamp(0, max_val) as u16;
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

    /// Computes ITU-T H.265 Section 8.7.2.4 boundary strength (`0, 1, or 2`).
    #[inline]
    fn calc_boundary_strength(&self, p: &MotionInfo, q: &MotionInfo, is_tu_edge: bool) -> i32 {
        if p.is_intra || q.is_intra {
            return 2;
        }
        if is_tu_edge && (p.cbf_luma || q.cbf_luma) {
            return 1;
        }
        let n_p = u8::from(p.pred_flag_l0) + u8::from(p.pred_flag_l1);
        let n_q = u8::from(q.pred_flag_l0) + u8::from(q.pred_flag_l1);
        if n_p != n_q {
            return 1;
        }
        if n_p == 1 {
            let (poc_p, lt_p, mv_p) = if p.pred_flag_l0 {
                (p.ref_poc_l0, p.ref_is_lt_l0, p.mv_l0)
            } else {
                (p.ref_poc_l1, p.ref_is_lt_l1, p.mv_l1)
            };
            let (poc_q, lt_q, mv_q) = if q.pred_flag_l0 {
                (q.ref_poc_l0, q.ref_is_lt_l0, q.mv_l0)
            } else {
                (q.ref_poc_l1, q.ref_is_lt_l1, q.mv_l1)
            };
            if poc_p != poc_q || lt_p != lt_q {
                return 1;
            }
            if mv_p.x.saturating_sub(mv_q.x).unsigned_abs() >= 4
                || mv_p.y.saturating_sub(mv_q.y).unsigned_abs() >= 4
            {
                return 1;
            }
            0
        } else {
            // Both bi-predicted.
            let same_straight = p.ref_poc_l0 == q.ref_poc_l0
                && p.ref_is_lt_l0 == q.ref_is_lt_l0
                && p.ref_poc_l1 == q.ref_poc_l1
                && p.ref_is_lt_l1 == q.ref_is_lt_l1;
            let same_swapped = p.ref_poc_l0 == q.ref_poc_l1
                && p.ref_is_lt_l0 == q.ref_is_lt_l1
                && p.ref_poc_l1 == q.ref_poc_l0
                && p.ref_is_lt_l1 == q.ref_is_lt_l0;
            if !same_straight && !same_swapped {
                return 1;
            }
            let diff_straight = p.mv_l0.x.saturating_sub(q.mv_l0.x).unsigned_abs() >= 4
                || p.mv_l0.y.saturating_sub(q.mv_l0.y).unsigned_abs() >= 4
                || p.mv_l1.x.saturating_sub(q.mv_l1.x).unsigned_abs() >= 4
                || p.mv_l1.y.saturating_sub(q.mv_l1.y).unsigned_abs() >= 4;
            let diff_swapped = p.mv_l0.x.saturating_sub(q.mv_l1.x).unsigned_abs() >= 4
                || p.mv_l0.y.saturating_sub(q.mv_l1.y).unsigned_abs() >= 4
                || p.mv_l1.x.saturating_sub(q.mv_l0.x).unsigned_abs() >= 4
                || p.mv_l1.y.saturating_sub(q.mv_l0.y).unsigned_abs() >= 4;
            if same_straight && same_swapped {
                if diff_straight && diff_swapped {
                    1
                } else {
                    0
                }
            } else if same_straight {
                i32::from(diff_straight)
            } else {
                i32::from(diff_swapped)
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
            let x4 = x >> 2;
            for y4 in 0..self.h4 {
                let y = y4 * 4;
                if y + 3 >= self.height {
                    break;
                }
                if !self.edge_ver_4x4[y4 * self.w4 + x4] {
                    continue;
                }
                if !self.can_filter_edge(x - 1, y, x, y) {
                    continue;
                }
                let p_mi = self.motion_4x4[y4 * self.w4 + (x4 - 1)];
                let q_mi = self.motion_4x4[y4 * self.w4 + x4];
                let is_tu = self.tu_edge_ver_4x4[y4 * self.w4 + x4];
                let bs = self.calc_boundary_strength(&p_mi, &q_mi, is_tu);
                if bs == 0 {
                    continue;
                }
                let tq_p = self.tq_bypass_8x8[(y >> 3) * self.w8 + (x8 - 1)];
                let tq_q = self.tq_bypass_8x8[(y >> 3) * self.w8 + x8];
                let qp_p = self.qp_y_8x8[(y >> 3) * self.w8 + (x8 - 1)];
                let qp_q = self.qp_y_8x8[(y >> 3) * self.w8 + x8];
                let qp = (qp_p + qp_q + 1) >> 1;
                let beta = DEBLOCK_BETA_TABLE
                    [(qp + (self.beta_offset_div2 << 1)).clamp(0, 51) as usize]
                    << (self.bit_depth_y - 8);
                let tc = DEBLOCK_TC_TABLE
                    [(qp + 2 * (bs - 1) + (self.tc_offset_div2 << 1)).clamp(0, 53) as usize]
                    << (self.bit_depth_y - 8);
                if beta == 0 && tc == 0 {
                    continue;
                }
                deblock_luma_edge(
                    &mut self.y,
                    self.width,
                    x,
                    y,
                    true,
                    beta,
                    tc,
                    tq_p,
                    tq_q,
                    self.bit_depth_y,
                );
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
            let xl4 = xl >> 2;
            for yc4 in 0..(self.c_height / 4) {
                let yc = yc4 * 4;
                if !self.edge_ver_c[(yc >> 3) * cw8 + xc8] {
                    continue;
                }
                let yl = yc * 2;
                if !self.can_filter_edge(xl - 1, yl, xl, yl) {
                    continue;
                }
                let yl4 = yl >> 2;
                let p_mi = self.motion_4x4[yl4 * self.w4 + (xl4 - 1)];
                let q_mi = self.motion_4x4[yl4 * self.w4 + xl4];
                if !p_mi.is_intra && !q_mi.is_intra {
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
                    [(qpc_cb + 2 + (self.tc_offset_div2 << 1)).clamp(0, 53) as usize]
                    << (self.bit_depth_c - 8);
                let tc_cr = DEBLOCK_TC_TABLE
                    [(qpc_cr + 2 + (self.tc_offset_div2 << 1)).clamp(0, 53) as usize]
                    << (self.bit_depth_c - 8);
                if tc_cb > 0 {
                    deblock_chroma_edge(
                        &mut self.u,
                        self.c_width,
                        xc,
                        yc,
                        true,
                        tc_cb,
                        tq_p,
                        tq_q,
                        self.bit_depth_c,
                    );
                }
                if tc_cr > 0 {
                    deblock_chroma_edge(
                        &mut self.v,
                        self.c_width,
                        xc,
                        yc,
                        true,
                        tc_cr,
                        tq_p,
                        tq_q,
                        self.bit_depth_c,
                    );
                }
            }
        }

        // Pass 2: Horizontal edges.
        for y8 in 1..self.h8 {
            let y = y8 * 8;
            if y >= self.height {
                break;
            }
            let y4 = y >> 2;
            for x4 in 0..self.w4 {
                let x = x4 * 4;
                if x + 3 >= self.width {
                    break;
                }
                if !self.edge_hor_4x4[y4 * self.w4 + x4] {
                    continue;
                }
                if !self.can_filter_edge(x, y - 1, x, y) {
                    continue;
                }
                let p_mi = self.motion_4x4[(y4 - 1) * self.w4 + x4];
                let q_mi = self.motion_4x4[y4 * self.w4 + x4];
                let is_tu = self.tu_edge_hor_4x4[y4 * self.w4 + x4];
                let bs = self.calc_boundary_strength(&p_mi, &q_mi, is_tu);
                if bs == 0 {
                    continue;
                }
                let tq_p = self.tq_bypass_8x8[(y8 - 1) * self.w8 + (x >> 3)];
                let tq_q = self.tq_bypass_8x8[y8 * self.w8 + (x >> 3)];
                let qp_p = self.qp_y_8x8[(y8 - 1) * self.w8 + (x >> 3)];
                let qp_q = self.qp_y_8x8[y8 * self.w8 + (x >> 3)];
                let qp = (qp_p + qp_q + 1) >> 1;
                let beta = DEBLOCK_BETA_TABLE
                    [(qp + (self.beta_offset_div2 << 1)).clamp(0, 51) as usize]
                    << (self.bit_depth_y - 8);
                let tc = DEBLOCK_TC_TABLE
                    [(qp + 2 * (bs - 1) + (self.tc_offset_div2 << 1)).clamp(0, 53) as usize]
                    << (self.bit_depth_y - 8);
                if beta == 0 && tc == 0 {
                    continue;
                }
                deblock_luma_edge(
                    &mut self.y,
                    self.width,
                    x,
                    y,
                    false,
                    beta,
                    tc,
                    tq_p,
                    tq_q,
                    self.bit_depth_y,
                );
            }
        }
        for yc8 in 1..ch8 {
            let yc = yc8 * 8;
            if yc >= self.c_height {
                break;
            }
            let yl = yc * 2;
            let yl4 = yl >> 2;
            for xc4 in 0..(self.c_width / 4) {
                let xc = xc4 * 4;
                if !self.edge_hor_c[yc8 * cw8 + (xc >> 3)] {
                    continue;
                }
                let xl = xc * 2;
                if !self.can_filter_edge(xl, yl - 1, xl, yl) {
                    continue;
                }
                let xl4 = xl >> 2;
                let p_mi = self.motion_4x4[(yl4 - 1) * self.w4 + xl4];
                let q_mi = self.motion_4x4[yl4 * self.w4 + xl4];
                if !p_mi.is_intra && !q_mi.is_intra {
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
                    [(qpc_cb + 2 + (self.tc_offset_div2 << 1)).clamp(0, 53) as usize]
                    << (self.bit_depth_c - 8);
                let tc_cr = DEBLOCK_TC_TABLE
                    [(qpc_cr + 2 + (self.tc_offset_div2 << 1)).clamp(0, 53) as usize]
                    << (self.bit_depth_c - 8);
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
                        self.bit_depth_c,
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
                        self.bit_depth_c,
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
                self.bit_depth_y,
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
                self.bit_depth_c,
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
                self.bit_depth_c,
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
        if self.bit_depth_y > 8 || self.bit_depth_c > 8 {
            let mut y16 = Vec::with_capacity(out_w * out_h);
            let mut u16 = Vec::with_capacity(out_cw * out_ch);
            let mut v16 = Vec::with_capacity(out_cw * out_ch);
            for row in 0..out_h {
                let off = (self.conf_top + row) * self.width + self.conf_left;
                y16.extend_from_slice(&self.y[off..off + out_w]);
            }
            for row in 0..out_ch {
                let off = (ct + row) * self.c_width + cl;
                u16.extend_from_slice(&self.u[off..off + out_cw]);
                v16.extend_from_slice(&self.v[off..off + out_cw]);
            }
            return DecodedVideoFrame::from_10bit(
                out_w as u32,
                out_h as u32,
                y16,
                u16,
                v16,
                self.full_range,
                self.matrix_coefficients,
            );
        }
        let mut y = Vec::with_capacity(out_w * out_h);
        let mut u = Vec::with_capacity(out_cw * out_ch);
        let mut v = Vec::with_capacity(out_cw * out_ch);
        for row in 0..out_h {
            let off = (self.conf_top + row) * self.width + self.conf_left;
            for &s in &self.y[off..off + out_w] {
                y.push(s as u8);
            }
        }
        for row in 0..out_ch {
            let off = (ct + row) * self.c_width + cl;
            for &s in &self.u[off..off + out_cw] {
                u.push(s as u8);
            }
            for &s in &self.v[off..off + out_cw] {
                v.push(s as u8);
            }
        }
        DecodedVideoFrame {
            width: out_w as u32,
            height: out_h as u32,
            y,
            u,
            v,
            full_range: self.full_range,
            matrix_coefficients: self.matrix_coefficients,
            bit_depth: 8,
            y16: None,
            u16: None,
            v16: None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn deblock_luma_edge(
    plane: &mut [u16],
    stride: usize,
    x: usize,
    y: usize,
    vertical: bool,
    beta: i32,
    tc: i32,
    tq_p: bool,
    tq_q: bool,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let get = |p: &[u16], k: usize, idx: i32| -> i32 {
        if vertical {
            i32::from(p[(y + k) * stride + (x as i32 + idx) as usize])
        } else {
            i32::from(p[(y as i32 + idx) as usize * stride + (x + k)])
        }
    };
    let set = |p: &mut [u16], k: usize, idx: i32, val: i32| {
        let clamped = val.clamp(0, max_val) as u16;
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
    plane: &mut [u16],
    stride: usize,
    x: usize,
    y: usize,
    vertical: bool,
    tc: i32,
    tq_p: bool,
    tq_q: bool,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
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
                plane[(y + k) * stride + x - 1] = (p0 + delta).clamp(0, max_val) as u16;
            }
            if !tq_q {
                plane[(y + k) * stride + x] = (q0 - delta).clamp(0, max_val) as u16;
            }
        } else {
            if !tq_p {
                plane[(y - 1) * stride + x + k] = (p0 + delta).clamp(0, max_val) as u16;
            }
            if !tq_q {
                plane[y * stride + x + k] = (q0 - delta).clamp(0, max_val) as u16;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_sao_plane(
    src: &[u16],
    dst: &mut [u16],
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
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let band_shift = u32::from(bit_depth - 5);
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
                        let off = band_lut[((c as usize) >> band_shift) & 31];
                        dst[row + x] = (c + off).clamp(0, max_val) as u16;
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
                            dst[row + x] = (c + off).clamp(0, max_val) as u16;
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

/// Interpolates a luma block into 14-bit signed intermediate samples (ITU-T H.265 Section 8.5.3.3.3.2).
#[allow(clippy::too_many_arguments)]
fn mc_luma_plane(
    ref_y: &[u16],
    rw: usize,
    rh: usize,
    x0: usize,
    y0: usize,
    pw: usize,
    ph: usize,
    mv: Mv,
    bit_depth: u8,
    dst: &mut [i32],
) {
    if rw == 0 || rh == 0 || ref_y.len() < rw.saturating_mul(rh) {
        dst.fill(0);
        return;
    }
    let shift1 = u32::from(bit_depth - 8);
    let int_shift = u32::from(14 - bit_depth);
    let x_frac = (mv.x & 3) as usize;
    let y_frac = (mv.y & 3) as usize;
    let x_base = (x0 as i32).saturating_add(mv.x >> 2);
    let y_base = (y0 as i32).saturating_add(mv.y >> 2);
    let rw_max = rw as i32 - 1;
    let rh_max = rh as i32 - 1;
    let sample = |x: i32, y: i32| -> i32 {
        let cx = x.clamp(0, rw_max) as usize;
        let cy = y.clamp(0, rh_max) as usize;
        i32::from(ref_y[cy * rw + cx])
    };

    if x_frac == 0 && y_frac == 0 {
        for dy in 0..ph {
            let cy = y_base.saturating_add(dy as i32).clamp(0, rh_max) as usize;
            let row = cy * rw;
            for dx in 0..pw {
                let cx = x_base.saturating_add(dx as i32).clamp(0, rw_max) as usize;
                dst[dy * pw + dx] = i32::from(ref_y[row + cx]) << int_shift;
            }
        }
    } else if y_frac == 0 {
        let f = &LUMA_INTERP_FILTER[x_frac];
        for dy in 0..ph {
            let y = y_base.saturating_add(dy as i32);
            for dx in 0..pw {
                let x = x_base.saturating_add(dx as i32);
                let mut sum = 0i32;
                for (t, &c) in f.iter().enumerate() {
                    sum += c * sample(x.saturating_add(t as i32).saturating_sub(3), y);
                }
                dst[dy * pw + dx] = sum >> shift1;
            }
        }
    } else if x_frac == 0 {
        let f = &LUMA_INTERP_FILTER[y_frac];
        for dy in 0..ph {
            let y = y_base.saturating_add(dy as i32);
            for dx in 0..pw {
                let x = x_base.saturating_add(dx as i32);
                let mut sum = 0i32;
                for (t, &c) in f.iter().enumerate() {
                    sum += c * sample(x, y.saturating_add(t as i32).saturating_sub(3));
                }
                dst[dy * pw + dx] = sum >> shift1;
            }
        }
    } else {
        let fx = &LUMA_INTERP_FILTER[x_frac];
        let fy = &LUMA_INTERP_FILTER[y_frac];
        let tmp_h = ph + 7;
        let mut tmp = vec![0i32; pw * tmp_h];
        for dy in 0..tmp_h {
            let y = y_base.saturating_add(dy as i32).saturating_sub(3);
            for dx in 0..pw {
                let x = x_base.saturating_add(dx as i32);
                let mut sum = 0i32;
                for (t, &c) in fx.iter().enumerate() {
                    sum += c * sample(x.saturating_add(t as i32).saturating_sub(3), y);
                }
                tmp[dy * pw + dx] = sum >> shift1;
            }
        }
        for dy in 0..ph {
            for dx in 0..pw {
                let mut sum = 0i32;
                for (t, &c) in fy.iter().enumerate() {
                    sum += c * tmp[(dy + t) * pw + dx];
                }
                dst[dy * pw + dx] = sum >> 6;
            }
        }
    }
}

/// Interpolates a chroma block into 14-bit signed intermediate samples (ITU-T H.265 Section 8.5.3.3.3.3).
#[allow(clippy::too_many_arguments)]
fn mc_chroma_plane(
    ref_c: &[u16],
    rw: usize,
    rh: usize,
    xc0: usize,
    yc0: usize,
    pw: usize,
    ph: usize,
    mv: Mv,
    bit_depth: u8,
    dst: &mut [i32],
) {
    if rw == 0 || rh == 0 || ref_c.len() < rw.saturating_mul(rh) {
        dst.fill(0);
        return;
    }
    let shift1 = u32::from(bit_depth - 8);
    let int_shift = u32::from(14 - bit_depth);
    let x_frac = (mv.x & 7) as usize;
    let y_frac = (mv.y & 7) as usize;
    let x_base = (xc0 as i32).saturating_add(mv.x >> 3);
    let y_base = (yc0 as i32).saturating_add(mv.y >> 3);
    let rw_max = rw as i32 - 1;
    let rh_max = rh as i32 - 1;
    let sample = |x: i32, y: i32| -> i32 {
        let cx = x.clamp(0, rw_max) as usize;
        let cy = y.clamp(0, rh_max) as usize;
        i32::from(ref_c[cy * rw + cx])
    };

    if x_frac == 0 && y_frac == 0 {
        for dy in 0..ph {
            let cy = y_base.saturating_add(dy as i32).clamp(0, rh_max) as usize;
            let row = cy * rw;
            for dx in 0..pw {
                let cx = x_base.saturating_add(dx as i32).clamp(0, rw_max) as usize;
                dst[dy * pw + dx] = i32::from(ref_c[row + cx]) << int_shift;
            }
        }
    } else if y_frac == 0 {
        let f = &CHROMA_INTERP_FILTER[x_frac];
        for dy in 0..ph {
            let y = y_base.saturating_add(dy as i32);
            for dx in 0..pw {
                let x = x_base.saturating_add(dx as i32);
                let mut sum = 0i32;
                for (t, &c) in f.iter().enumerate() {
                    sum += c * sample(x.saturating_add(t as i32).saturating_sub(1), y);
                }
                dst[dy * pw + dx] = sum >> shift1;
            }
        }
    } else if x_frac == 0 {
        let f = &CHROMA_INTERP_FILTER[y_frac];
        for dy in 0..ph {
            let y = y_base.saturating_add(dy as i32);
            for dx in 0..pw {
                let x = x_base.saturating_add(dx as i32);
                let mut sum = 0i32;
                for (t, &c) in f.iter().enumerate() {
                    sum += c * sample(x, y.saturating_add(t as i32).saturating_sub(1));
                }
                dst[dy * pw + dx] = sum >> shift1;
            }
        }
    } else {
        let fx = &CHROMA_INTERP_FILTER[x_frac];
        let fy = &CHROMA_INTERP_FILTER[y_frac];
        let tmp_h = ph + 3;
        let mut tmp = vec![0i32; pw * tmp_h];
        for dy in 0..tmp_h {
            let y = y_base.saturating_add(dy as i32).saturating_sub(1);
            for dx in 0..pw {
                let x = x_base.saturating_add(dx as i32);
                let mut sum = 0i32;
                for (t, &c) in fx.iter().enumerate() {
                    sum += c * sample(x.saturating_add(t as i32).saturating_sub(1), y);
                }
                tmp[dy * pw + dx] = sum >> shift1;
            }
        }
        for dy in 0..ph {
            for dx in 0..pw {
                let mut sum = 0i32;
                for (t, &c) in fy.iter().enumerate() {
                    sum += c * tmp[(dy + t) * pw + dx];
                }
                dst[dy * pw + dx] = sum >> 6;
            }
        }
    }
}

/// Applies default or explicit weighted prediction (ITU-T H.265 Section 8.5.3.3.4, 8/10-bit).
#[allow(clippy::too_many_arguments)]
fn combine_mc_samples(
    dst: &mut [u16],
    stride: usize,
    x0: usize,
    y0: usize,
    pw: usize,
    ph: usize,
    pred0: Option<&[i32]>,
    pred1: Option<&[i32]>,
    weight_denom: Option<i32>,
    w0: i32,
    o0: i32,
    w1: i32,
    o1: i32,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
    let shift1 = i32::from(14 - bit_depth);
    let off1 = 1i32 << (shift1 - 1);
    let shift2 = shift1 + 1;
    let off2 = 1i32 << (shift2 - 1);
    let max_h = dst.len() / stride;
    match (pred0, pred1, weight_denom) {
        (Some(p0), Some(p1), None) => {
            for dy in 0..ph {
                let py = y0 + dy;
                if py >= max_h {
                    break;
                }
                for dx in 0..pw {
                    let px = x0 + dx;
                    if px >= stride {
                        break;
                    }
                    let v = (p0[dy * pw + dx] + p1[dy * pw + dx] + off2) >> shift2;
                    dst[py * stride + px] = v.clamp(0, max_val) as u16;
                }
            }
        }
        (Some(p0), Some(p1), Some(wd)) => {
            let log2_wd = wd + shift2;
            let off = (o0 + o1 + 1) << (wd + shift1);
            for dy in 0..ph {
                let py = y0 + dy;
                if py >= max_h {
                    break;
                }
                for dx in 0..pw {
                    let px = x0 + dx;
                    if px >= stride {
                        break;
                    }
                    let v = (p0[dy * pw + dx] * w0 + p1[dy * pw + dx] * w1 + off) >> log2_wd;
                    dst[py * stride + px] = v.clamp(0, max_val) as u16;
                }
            }
        }
        (Some(p0), None, None) => {
            for dy in 0..ph {
                let py = y0 + dy;
                if py >= max_h {
                    break;
                }
                for dx in 0..pw {
                    let px = x0 + dx;
                    if px >= stride {
                        break;
                    }
                    let v = (p0[dy * pw + dx] + off1) >> shift1;
                    dst[py * stride + px] = v.clamp(0, max_val) as u16;
                }
            }
        }
        (Some(p0), None, Some(wd)) => {
            let log2_wd = wd + shift1;
            let off = 1i32 << (log2_wd - 1);
            for dy in 0..ph {
                let py = y0 + dy;
                if py >= max_h {
                    break;
                }
                for dx in 0..pw {
                    let px = x0 + dx;
                    if px >= stride {
                        break;
                    }
                    let v = ((p0[dy * pw + dx] * w0 + off) >> log2_wd) + o0;
                    dst[py * stride + px] = v.clamp(0, max_val) as u16;
                }
            }
        }
        (None, Some(p1), None) => {
            for dy in 0..ph {
                let py = y0 + dy;
                if py >= max_h {
                    break;
                }
                for dx in 0..pw {
                    let px = x0 + dx;
                    if px >= stride {
                        break;
                    }
                    let v = (p1[dy * pw + dx] + off1) >> shift1;
                    dst[py * stride + px] = v.clamp(0, max_val) as u16;
                }
            }
        }
        (None, Some(p1), Some(wd)) => {
            let log2_wd = wd + shift1;
            let off = 1i32 << (log2_wd - 1);
            for dy in 0..ph {
                let py = y0 + dy;
                if py >= max_h {
                    break;
                }
                for dx in 0..pw {
                    let px = x0 + dx;
                    if px >= stride {
                        break;
                    }
                    let v = ((p1[dy * pw + dx] * w1 + off) >> log2_wd) + o1;
                    dst[py * stride + px] = v.clamp(0, max_val) as u16;
                }
            }
        }
        _ => {}
    }
}

/// Dequantizes and inverse-transforms a residual coefficient block (`n x n`),
/// adding the result onto `plane[y0..y0+n, x0..x0+n]`.
#[allow(clippy::too_many_arguments)]
fn dequant_itransform_add(
    plane: &mut [u16],
    pw: usize,
    ph: usize,
    x0: usize,
    y0: usize,
    n: usize,
    log2_n: u8,
    c_idx: usize,
    is_inter: bool,
    coeffs: &[i32],
    qp: i32,
    scaling: &ScalingLists,
    transform_skip: bool,
    tq_bypass: bool,
    bit_depth: u8,
) {
    let max_val = (1i32 << bit_depth) - 1;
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
                plane[py * pw + px] = p.saturating_add(coeffs[y * n + x]).clamp(0, max_val) as u16;
            }
        }
        return;
    }

    // Dequantize (ITU-T H.265 Section 8.6.3, 8/10-bit).
    let qp = qp.clamp(-12, 87);
    let size_id = usize::from(log2_n - 2);
    let matrix_id = c_idx + if is_inter { 3 } else { 0 }; // 0..2 Intra, 3..5 Inter.
    let bd_shift = u32::from(bit_depth) + u32::from(log2_n) - 5;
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
        // 4x4 transform_skip (Section 8.6.4.1 Eq. 8-302):
        // shift = 13 - bit_depth (5 for 8-bit, 3 for 10-bit).
        let ts_shift = u32::from(13 - bit_depth);
        let ts_add = 1i32 << (ts_shift - 1);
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
                let r = (d[y * n + x] + ts_add) >> ts_shift;
                let p = i32::from(plane[py * pw + px]);
                plane[py * pw + px] = (p + r).clamp(0, max_val) as u16;
            }
        }
        return;
    }

    // 2D Inverse Transform (Section 8.6.4.2): stage 1 shift 7, clip to i16; stage 2 shift (20 - bit_depth).
    // 4x4 DST-VII is used ONLY for Intra luma; Inter 4x4 always uses DCT-II.
    let shift2 = u32::from(20 - bit_depth);
    let use_dst4 = n == 4 && c_idx == 0 && !is_inter;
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
            idst4_1d(&row_in, &mut row_out, shift2);
            for (x, &ro) in row_out.iter().enumerate() {
                let px = x0 + x;
                if px >= pw {
                    break;
                }
                let p = i32::from(plane[py * pw + px]);
                plane[py * pw + px] = (p + ro).clamp(0, max_val) as u16;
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
            idct_1d(n, row, &mut row_out, shift2);
            for (x, &ro) in row_out.iter().enumerate().take(n) {
                let px = x0 + x;
                if px >= pw {
                    break;
                }
                let p = i32::from(plane[py * pw + px]);
                plane[py * pw + px] = (p + ro).clamp(0, max_val) as u16;
            }
        }
    }
}

/// Pure-Rust HEVC / H.265 Main Profile decoder (Intra I + Inter P/B slices, DPB reordering).
pub struct HevcDecoder {
    vps_map: BTreeMap<u8, Vps>,
    sps_map: BTreeMap<u8, Sps>,
    pps_map: BTreeMap<u8, Pps>,
    nal_length_size: usize,
    current_pic: Option<HevcPicture>,
    dpb: Vec<DpbSlot>,
    prev_poc_msb: i32,
    prev_poc_lsb: u32,
    first_pic_decoded: bool,
    current_max_reorder: usize,
    current_max_buffering: usize,
    last_indep_sh: Option<SliceHeader>,
    current_ref_lists: RefLists,
    output_queue: Vec<DecodedVideoFrame>,
    slice_counter: u32,
}

impl Default for HevcDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for HevcDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HevcDecoder")
            .field("sps_count", &self.sps_map.len())
            .field("pps_count", &self.pps_map.len())
            .field("dpb_len", &self.dpb.len())
            .finish()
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
            dpb: Vec::new(),
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            first_pic_decoded: false,
            current_max_reorder: 0,
            current_max_buffering: 1,
            last_indep_sh: None,
            current_ref_lists: RefLists::default(),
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

    /// Resets active picture and DPB state while keeping loaded VPS/SPS/PPS sets.
    pub fn reset(&mut self) {
        self.current_pic = None;
        self.dpb.clear();
        self.prev_poc_msb = 0;
        self.prev_poc_lsb = 0;
        self.first_pic_decoded = false;
        self.current_max_reorder = 0;
        self.current_max_buffering = 1;
        self.last_indep_sh = None;
        self.current_ref_lists = RefLists::default();
        self.output_queue.clear();
        self.slice_counter = 0;
    }

    /// Returns the first parsed SPS, if any.
    pub fn first_sps(&self) -> Option<&Sps> {
        self.sps_map.values().next()
    }

    /// Feeds an Annex B H.265 access unit without flushing the DPB.
    /// Call [`Self::flush`] followed by [`Self::take_frames`] when draining.
    pub fn decode_annex_b_au(&mut self, data: &[u8]) -> Result<Vec<DecodedVideoFrame>, i32> {
        let nals = split_annex_b_nals(data);
        if nals.len() > MAX_HEVC_NALS_PER_AU {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        for nal in nals {
            if self.output_queue.len() >= MAX_HEVC_OUTPUT_QUEUE {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            self.decode_nal(nal)?;
        }
        Ok(std::mem::take(&mut self.output_queue))
    }

    /// Decodes a complete Annex B H.265 byte stream and returns all decoded frames in display order.
    #[cfg(test)]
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
        if nals.len() > MAX_HEVC_NALS_PER_AU {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        for nal in nals {
            if self.output_queue.len() >= MAX_HEVC_OUTPUT_QUEUE {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            self.decode_nal(nal)?;
        }
        Ok(std::mem::take(&mut self.output_queue))
    }

    /// Finalizes the active picture (deblock + SAO + store into DPB + bump if reorder exceeded).
    fn finalize_current_pic(&mut self) {
        if let Some(mut pic) = self.current_pic.take() {
            pic.apply_deblock_filter();
            pic.apply_sao_filter();
            let frame = pic.to_decoded_frame();
            let ref_pic = Arc::new(RefPicture {
                poc: pic.poc,
                width: pic.width,
                height: pic.height,
                c_width: pic.c_width,
                c_height: pic.c_height,
                w4: pic.w4,
                h4: pic.h4,
                y: pic.y,
                u: pic.u,
                v: pic.v,
                motion: pic.motion_4x4,
                frame,
            });
            if self.dpb.len() >= MAX_HEVC_DPB_SIZE {
                self.dpb.remove(0);
            }
            self.dpb.push(DpbSlot {
                pic: ref_pic,
                is_ref: RefStatus::ShortTerm,
                needed_for_output: pic.pic_output_flag,
            });
            self.bump_dpb(false);
        }
    }

    /// Outputs `needed_for_output` DPB pictures in ascending POC order.
    fn bump_dpb(&mut self, drain_all: bool) {
        loop {
            let needed = self.dpb.iter().filter(|p| p.needed_for_output).count();
            if needed == 0 {
                break;
            }
            if !drain_all
                && needed <= self.current_max_reorder
                && needed < self.current_max_buffering
            {
                break;
            }
            let min_idx = self
                .dpb
                .iter()
                .enumerate()
                .filter(|(_, p)| p.needed_for_output)
                .min_by_key(|(_, p)| p.pic.poc)
                .map(|(i, _)| i);
            let Some(idx) = min_idx else {
                break;
            };
            let frame = self.dpb[idx].pic.frame.clone();
            self.dpb[idx].needed_for_output = false;
            if self.output_queue.len() < MAX_HEVC_OUTPUT_QUEUE {
                self.output_queue.push(frame);
            }
        }
        self.dpb
            .retain(|p| p.is_ref != RefStatus::Unused || p.needed_for_output);
    }

    /// Finalizes the currently buffered picture (if any) and drains all remaining
    /// DPB frames in exact ascending POC display order.
    pub fn flush(&mut self) {
        self.finalize_current_pic();
        self.bump_dpb(true);
    }

    /// Drains all completed frames currently in the output queue.
    pub fn take_frames(&mut self) -> Vec<DecodedVideoFrame> {
        std::mem::take(&mut self.output_queue)
    }

    /// Derives `PicOrderCntVal` and updates `prev_poc_msb` / `prev_poc_lsb` (Section 8.3.1).
    fn derive_poc(&mut self, sps: &Sps, sh: &SliceHeader) -> (i32, i32) {
        let hdr = sh.hdr;
        let max_poc_lsb = 1i32 << sps.log2_max_pic_order_cnt_lsb;
        let no_rasl_output =
            hdr.is_idr() || hdr.is_bla() || (hdr.is_cra() && !self.first_pic_decoded);
        let (poc_msb, poc) = if no_rasl_output {
            if hdr.is_idr() {
                (0, 0)
            } else {
                (0, sh.poc_lsb as i32)
            }
        } else {
            let lsb = sh.poc_lsb as i32;
            let prev_lsb = self.prev_poc_lsb as i32;
            let msb = if lsb < prev_lsb && (prev_lsb - lsb) >= max_poc_lsb / 2 {
                self.prev_poc_msb.wrapping_add(max_poc_lsb)
            } else if lsb > prev_lsb && (lsb - prev_lsb) > max_poc_lsb / 2 {
                self.prev_poc_msb.wrapping_sub(max_poc_lsb)
            } else {
                self.prev_poc_msb
            };
            (msb, msb.wrapping_add(lsb))
        };
        if no_rasl_output || hdr.updates_prev_poc() {
            self.prev_poc_msb = poc_msb;
            self.prev_poc_lsb = if hdr.is_idr() { 0 } else { sh.poc_lsb };
        }
        (poc_msb, poc)
    }

    /// Applies RPS marking (Section 8.3.2) and constructs reference lists L0/L1 (Section 8.3.4).
    fn build_ref_lists(&mut self, sps: &Sps, sh: &SliceHeader, cur_poc: i32, cur_poc_msb: i32) {
        if sh.hdr.is_idr() {
            if sh.no_output_of_prior_pics {
                for p in &mut self.dpb {
                    p.needed_for_output = false;
                    p.is_ref = RefStatus::Unused;
                }
            } else {
                self.bump_dpb(true);
                for p in &mut self.dpb {
                    p.is_ref = RefStatus::Unused;
                }
            }
            self.dpb.retain(|p| p.needed_for_output);
            self.current_ref_lists = RefLists::default();
            return;
        }
        if sh.hdr.is_bla() && sh.no_output_of_prior_pics {
            for p in &mut self.dpb {
                p.needed_for_output = false;
            }
        } else if sh.hdr.is_bla() {
            self.bump_dpb(true);
        }

        // First mark all DPB pictures unused; RPS sets will re-mark referenced pictures.
        let mut status = vec![RefStatus::Unused; self.dpb.len()];
        let find_poc = |dpb: &[DpbSlot], target: i32| -> Option<usize> {
            dpb.iter()
                .position(|p| p.is_ref != RefStatus::Unused && p.pic.poc == target)
        };

        let mut st_curr_before: Vec<RefEntry> = Vec::new();
        let mut st_curr_after: Vec<RefEntry> = Vec::new();
        for i in 0..sh.st_rps.num_negative_pics {
            let target_poc = cur_poc.wrapping_add(sh.st_rps.delta_poc_s0[i]);
            if let Some(idx) = find_poc(&self.dpb, target_poc) {
                status[idx] = RefStatus::ShortTerm;
                if sh.st_rps.used_by_curr_pic_s0[i] {
                    st_curr_before.push(RefEntry {
                        pic: Arc::clone(&self.dpb[idx].pic),
                        is_long_term: false,
                    });
                }
            }
        }
        for i in 0..sh.st_rps.num_positive_pics {
            let target_poc = cur_poc.wrapping_add(sh.st_rps.delta_poc_s1[i]);
            if let Some(idx) = find_poc(&self.dpb, target_poc) {
                status[idx] = RefStatus::ShortTerm;
                if sh.st_rps.used_by_curr_pic_s1[i] {
                    st_curr_after.push(RefEntry {
                        pic: Arc::clone(&self.dpb[idx].pic),
                        is_long_term: false,
                    });
                }
            }
        }

        let max_poc_lsb = 1i32 << sps.log2_max_pic_order_cnt_lsb;
        let lsb_mask = (max_poc_lsb - 1) as u32;
        let mut lt_curr: Vec<RefEntry> = Vec::new();
        for lt in &sh.lt_entries {
            let found = if lt.delta_poc_msb_present {
                let target_poc = cur_poc_msb
                    .wrapping_sub((lt.delta_poc_msb_cycle_lt as i32).wrapping_mul(max_poc_lsb))
                    .wrapping_add(lt.poc_lsb as i32);
                find_poc(&self.dpb, target_poc)
            } else {
                self.dpb.iter().position(|p| {
                    p.is_ref != RefStatus::Unused && (p.pic.poc as u32 & lsb_mask) == lt.poc_lsb
                })
            };
            if let Some(idx) = found {
                status[idx] = RefStatus::LongTerm;
                if lt.used_by_curr {
                    lt_curr.push(RefEntry {
                        pic: Arc::clone(&self.dpb[idx].pic),
                        is_long_term: true,
                    });
                }
            }
        }

        for (p, st) in self.dpb.iter_mut().zip(status) {
            p.is_ref = st;
        }
        self.dpb
            .retain(|p| p.is_ref != RefStatus::Unused || p.needed_for_output);

        if sh.slice_type == SLICE_TYPE_I {
            self.current_ref_lists = RefLists::default();
            return;
        }

        // Build RefPicListTemp0 and RefPicList0 (Section 8.3.4).
        let num_l0 = sh.num_ref_idx_l0_active;
        let mut temp0: Vec<RefEntry> = Vec::new();
        let num_total_curr = st_curr_before.len() + st_curr_after.len() + lt_curr.len();
        if num_total_curr > 0 {
            while temp0.len() < num_l0.max(num_total_curr) {
                temp0.extend(st_curr_before.iter().cloned());
                temp0.extend(st_curr_after.iter().cloned());
                temp0.extend(lt_curr.iter().cloned());
            }
        }
        let mut l0 = Vec::with_capacity(num_l0);
        if let Some(mod0) = &sh.ref_pic_list_mod_l0 {
            for &entry_idx in mod0.iter().take(num_l0) {
                if let Some(e) = temp0.get(entry_idx) {
                    l0.push(e.clone());
                } else if let Some(first) = temp0.first() {
                    l0.push(first.clone());
                }
            }
        } else {
            l0.extend(temp0.iter().take(num_l0).cloned());
        }

        // Build RefPicListTemp1 and RefPicList1 (B-slices only).
        let mut l1 = Vec::new();
        if sh.slice_type == SLICE_TYPE_B {
            let num_l1 = sh.num_ref_idx_l1_active;
            let mut temp1: Vec<RefEntry> = Vec::new();
            if num_total_curr > 0 {
                while temp1.len() < num_l1.max(num_total_curr) {
                    temp1.extend(st_curr_after.iter().cloned());
                    temp1.extend(st_curr_before.iter().cloned());
                    temp1.extend(lt_curr.iter().cloned());
                }
            }
            if let Some(mod1) = &sh.ref_pic_list_mod_l1 {
                for &entry_idx in mod1.iter().take(num_l1) {
                    if let Some(e) = temp1.get(entry_idx) {
                        l1.push(e.clone());
                    } else if let Some(first) = temp1.first() {
                        l1.push(first.clone());
                    }
                }
            } else {
                l1.extend(temp1.iter().take(num_l1).cloned());
            }
        }

        let no_backward_pred =
            l0.iter().all(|e| e.pic.poc <= cur_poc) && l1.iter().all(|e| e.pic.poc <= cur_poc);

        self.current_ref_lists = RefLists {
            l0,
            l1,
            no_backward_pred,
        };
    }

    /// Feeds one raw NAL unit (without start code or length prefix).
    pub fn decode_nal(&mut self, raw_nal: &[u8]) -> Result<(), i32> {
        if raw_nal.len() < 2 {
            return Ok(());
        }
        if raw_nal.len() > MAX_HEVC_NAL_BYTES {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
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
                let (sh, sps_id) = SliceHeader::parse(
                    hdr,
                    &rbsp,
                    &self.sps_map,
                    &self.pps_map,
                    self.last_indep_sh.as_ref(),
                )?;
                if sh.data_byte_offset >= rbsp.len() {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                if sh.first_slice_segment_in_pic {
                    self.finalize_current_pic();
                }
                let sps = self.sps_map[&sps_id].clone();
                let pps = self.pps_map[&sh.pps_id].clone();
                if sh.first_slice_segment_in_pic {
                    self.current_max_reorder = sps.max_num_reorder_pics as usize;
                    self.current_max_buffering =
                        (sps.max_dec_pic_buffering_minus1 as usize).min(15) + 1;
                    let (poc_msb, poc) = self.derive_poc(&sps, &sh);
                    self.first_pic_decoded = true;
                    self.build_ref_lists(&sps, &sh, poc, poc_msb);
                    self.current_pic = Some(HevcPicture::new(&sps, &pps, &sh, poc));
                } else {
                    let Some(pic) = self.current_pic.as_ref() else {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    };
                    if pic.width != sps.pic_width_in_luma_samples as usize
                        || pic.height != sps.pic_height_in_luma_samples as usize
                        || pic.log2_ctb_size != sps.log2_ctb_size
                        || pic.bit_depth_y != sps.bit_depth_luma
                        || pic.bit_depth_c != sps.bit_depth_chroma
                    {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    if !sh.dependent_slice_segment {
                        // Non-first independent slice segment in same picture: rebuild ref lists.
                        let poc = pic.poc;
                        let max_poc_lsb = 1i32 << sps.log2_max_pic_order_cnt_lsb;
                        let poc_msb = poc & !(max_poc_lsb - 1);
                        self.build_ref_lists(&sps, &sh, poc, poc_msb);
                    }
                }
                if !sh.dependent_slice_segment {
                    self.last_indep_sh = Some(sh.clone());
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
        let init_type = sh.cabac_init_type();
        let mut cabac = HevcCabacDecoder::new(rbsp, sh.data_byte_offset, init_type, sh.slice_qp_y);
        let pic = self.current_pic.as_mut().ok_or(MF_E_INVALIDMEDIATYPE)?;
        let ref_lists = &self.current_ref_lists;
        if !sh.dependent_slice_segment {
            pic.qpy_prev = sh.slice_qp_y;
            pic.cur_qg_x = usize::MAX;
            pic.cur_qg_y = usize::MAX;
            pic.qg_qp_pred = sh.slice_qp_y;
        }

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
                    .unwrap_or_else(|| CabacContexts::init_slice(init_type, sh.slice_qp_y));
                cabac.reinit_with_ctx(next_offset, ctx);
                pic.qpy_prev = sh.slice_qp_y;
                pic.cur_qg_x = usize::MAX;
                pic.cur_qg_y = usize::MAX;
                pic.qg_qp_pred = sh.slice_qp_y;
            }

            // Tile boundary reset (when multiple tiles exist).
            if pps.tiles_enabled && ctb_addr > sh.slice_segment_address {
                let prev_tile = pic.tile_id_ctu[ctb_addr - 1];
                if pic.tile_id_ctu[ctb_addr] != prev_tile {
                    let next_offset =
                        if let Some(&ep_len) = sh.entry_point_offsets.get(wpp_entry_idx) {
                            wpp_raw_byte_offset = wpp_raw_byte_offset.saturating_add(ep_len);
                            wpp_entry_idx += 1;
                            raw_to_rbsp_offset(wpp_raw_byte_offset, ep_raw_offsets)
                        } else {
                            cabac.next_aligned_byte()
                        };
                    cabac.reinit_with_ctx(
                        next_offset,
                        CabacContexts::init_slice(init_type, sh.slice_qp_y),
                    );
                    pic.qpy_prev = sh.slice_qp_y;
                    pic.cur_qg_x = usize::MAX;
                    pic.cur_qg_y = usize::MAX;
                    pic.qg_qp_pred = sh.slice_qp_y;
                }
            }

            pic.slice_id_ctu[ctb_addr] = slice_id;

            // SAO syntax (Section 7.3.8.3).
            if sh.sao_luma_flag || sh.sao_chroma_flag {
                Self::decode_sao(&mut cabac, pic, sh, rx, ry, ctbs_w);
            }

            // Coding quadtree (Section 7.3.8.4).
            Self::decode_coding_quadtree(
                &mut cabac, pic, ref_lists, sps, pps, sh, scaling, x_ctb, y_ctb, log2_ctb, 0,
            );

            // Save CABAC context states right after CTB (1, ry) for the next WPP row.
            if pps.entropy_coding_sync_enabled && rx == 1 && ctbs_w > 1 {
                saved_wpp_ctx = Some(cabac.ctx.clone());
            }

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
                let bd = if c_idx == 0 {
                    pic.bit_depth_y
                } else {
                    pic.bit_depth_c
                };
                let mut offsets = [0i32; 4];
                for off in &mut offsets {
                    *off = cabac.decode_sao_offset_abs(bd);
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
                    *dst = off as i16;
                }
            }
            pic.sao[ctu_idx][c_idx] = sp;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_coding_quadtree(
        cabac: &mut HevcCabacDecoder<'_>,
        pic: &mut HevcPicture,
        ref_lists: &RefLists,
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
                && pic.is_avail_same_slice_tile(x0, y0, x0 as i32 - 1, y0 as i32)
                && pic.ct_depth_8x8[y8 * pic.w8 + (x8 - 1)] > cqt_depth;
            let cond_a = y0 > 0
                && pic.is_avail_same_slice_tile(x0, y0, x0 as i32, y0 as i32 - 1)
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
                cabac, pic, ref_lists, sps, pps, sh, scaling, x0, y0, next_log2, next_depth,
            );
            if x0 + half < pic.width {
                Self::decode_coding_quadtree(
                    cabac,
                    pic,
                    ref_lists,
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
                    ref_lists,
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
                    ref_lists,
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
            Self::decode_coding_unit(
                cabac,
                pic,
                ref_lists,
                sps,
                pps,
                sh,
                scaling,
                x0,
                y0,
                log2_cb_size,
                cqt_depth,
            );
        }
    }

    fn decode_inter_part_mode(
        cabac: &mut HevcCabacDecoder<'_>,
        sps: &Sps,
        log2_cb_size: u8,
    ) -> PartMode {
        if cabac.decode_bin(|c| &mut c.part_mode[0]) != 0 {
            return PartMode::P2Nx2N;
        }
        let b1 = cabac.decode_bin(|c| &mut c.part_mode[1]);
        if log2_cb_size > sps.log2_min_cb_size {
            if !sps.amp_enabled {
                if b1 != 0 {
                    PartMode::P2NxN
                } else {
                    PartMode::PNx2N
                }
            } else {
                let b2 = cabac.decode_bin(|c| &mut c.part_mode[3]);
                if b2 != 0 {
                    if b1 != 0 {
                        PartMode::P2NxN
                    } else {
                        PartMode::PNx2N
                    }
                } else {
                    let b3 = cabac.decode_bypass();
                    match (b1, b3) {
                        (1, 0) => PartMode::P2NxnU,
                        (1, _) => PartMode::P2NxnD,
                        (_, 0) => PartMode::PnLx2N,
                        _ => PartMode::PnRx2N,
                    }
                }
            }
        } else if b1 != 0 {
            PartMode::P2NxN
        } else if log2_cb_size == 3 {
            // 8x8 inter CU cannot use 4x4 PUs (Section 7.4.9.5).
            PartMode::PNx2N
        } else if cabac.decode_bin(|c| &mut c.part_mode[2]) != 0 {
            PartMode::PNx2N
        } else {
            PartMode::PNxN
        }
    }

    fn pu_geometry(
        part_mode: PartMode,
        x0: usize,
        y0: usize,
        n: usize,
    ) -> Vec<(usize, usize, usize, usize)> {
        let h = n >> 1;
        let q = n >> 2;
        match part_mode {
            PartMode::P2Nx2N => vec![(x0, y0, n, n)],
            PartMode::P2NxN => vec![(x0, y0, n, h), (x0, y0 + h, n, h)],
            PartMode::PNx2N => vec![(x0, y0, h, n), (x0 + h, y0, h, n)],
            PartMode::PNxN => vec![
                (x0, y0, h, h),
                (x0 + h, y0, h, h),
                (x0, y0 + h, h, h),
                (x0 + h, y0 + h, h, h),
            ],
            PartMode::P2NxnU => vec![(x0, y0, n, q), (x0, y0 + q, n, n - q)],
            PartMode::P2NxnD => vec![(x0, y0, n, n - q), (x0, y0 + n - q, n, q)],
            PartMode::PnLx2N => vec![(x0, y0, q, n), (x0 + q, y0, n - q, n)],
            PartMode::PnRx2N => vec![(x0, y0, n - q, n), (x0 + n - q, y0, q, n)],
        }
    }

    /// Derives a single collocated TMVP motion vector for target list `target_list` (`0` or `1`)
    /// and `target_ref_idx` (ITU-T H.265 Section 8.5.3.2.8).
    #[allow(clippy::too_many_arguments)]
    fn derive_tmvp_mv(
        pic: &HevcPicture,
        ref_lists: &RefLists,
        sh: &SliceHeader,
        xp: usize,
        yp: usize,
        pw: usize,
        ph: usize,
        target_list: usize,
        target_ref_idx: usize,
    ) -> Option<Mv> {
        if !sh.slice_temporal_mvp_enabled {
            return None;
        }
        let col_list = if sh.slice_type == SLICE_TYPE_B && !sh.collocated_from_l0_flag {
            &ref_lists.l1
        } else {
            &ref_lists.l0
        };
        let col_entry = col_list.get(sh.collocated_ref_idx)?;
        let col_pic = &col_entry.pic;

        let target_entry = if target_list == 0 {
            ref_lists.l0.get(target_ref_idx)?
        } else {
            ref_lists.l1.get(target_ref_idx)?
        };
        let cur_ref_poc = target_entry.pic.poc;
        let cur_ref_lt = target_entry.is_long_term;

        let try_col_pos = |cx: usize, cy: usize| -> Option<Mv> {
            let x16 = (cx & !15) >> 2;
            let y16 = (cy & !15) >> 2;
            if x16 >= col_pic.w4 || y16 >= col_pic.h4 {
                return None;
            }
            let mi = col_pic.motion[y16 * col_pic.w4 + x16];
            if mi.is_intra {
                return None;
            }
            let use_list = if !mi.pred_flag_l0 {
                1usize
            } else if !mi.pred_flag_l1 {
                0usize
            } else if ref_lists.no_backward_pred {
                target_list
            } else if sh.collocated_from_l0_flag {
                1usize
            } else {
                0usize
            };
            let (valid, mv_col, col_ref_poc, col_ref_lt) = if use_list == 0 {
                (mi.pred_flag_l0, mi.mv_l0, mi.ref_poc_l0, mi.ref_is_lt_l0)
            } else {
                (mi.pred_flag_l1, mi.mv_l1, mi.ref_poc_l1, mi.ref_is_lt_l1)
            };
            if !valid || cur_ref_lt != col_ref_lt {
                return None;
            }
            if cur_ref_lt {
                Some(mv_col)
            } else {
                Some(scale_mv(
                    mv_col,
                    pic.poc,
                    cur_ref_poc,
                    col_pic.poc,
                    col_ref_poc,
                ))
            }
        };

        // C0: bottom-right collocated (must stay within same CTB row).
        let x_br = xp + pw;
        let y_br = yp + ph;
        if (yp >> pic.log2_ctb_size) == (y_br >> pic.log2_ctb_size)
            && x_br < pic.width
            && y_br < pic.height
        {
            if let Some(mv) = try_col_pos(x_br, y_br) {
                return Some(mv);
            }
        }
        // C1: center collocated.
        try_col_pos(xp + (pw >> 1), yp + (ph >> 1))
    }

    /// Derives the spatial + temporal + combined bi-pred + zero-MV Merge candidate list
    /// (ITU-T H.265 Sections 8.5.3.2.2 - 8.5.3.2.4).
    #[allow(clippy::too_many_arguments)]
    fn derive_merge_candidates(
        pic: &HevcPicture,
        ref_lists: &RefLists,
        pps: &Pps,
        sh: &SliceHeader,
        cu_x0: usize,
        cu_y0: usize,
        cb_size: usize,
        part_mode: PartMode,
        part_idx: usize,
        xp: usize,
        yp: usize,
        pw: usize,
        ph: usize,
    ) -> [MotionInfo; 5] {
        let log2_par = pps.log2_parallel_merge_level;
        let single_mcl = log2_par > 2 && cb_size == 8;
        let (mx, my, mw, mh) = if single_mcl {
            (cu_x0, cu_y0, cb_size, cb_size)
        } else {
            (xp, yp, pw, ph)
        };
        let max_cand = sh.max_num_merge_cand.clamp(1, 5);
        let same_mer = |xn: i32, yn: i32| -> bool {
            if xn < 0 || yn < 0 {
                return false;
            }
            ((mx >> log2_par) == ((xn as usize) >> log2_par))
                && ((my >> log2_par) == ((yn as usize) >> log2_par))
        };
        let get_nb = |xn: i32, yn: i32| -> Option<MotionInfo> {
            if !pic.is_avail_same_slice_tile(mx, my, xn, yn) || same_mer(xn, yn) {
                return None;
            }
            let mi = pic.motion_4x4[((yn as usize) >> 2) * pic.w4 + ((xn as usize) >> 2)];
            if mi.is_intra {
                None
            } else {
                Some(mi)
            }
        };

        let is_vert_split = matches!(
            part_mode,
            PartMode::PNx2N | PartMode::PnLx2N | PartMode::PnRx2N
        );
        let is_horiz_split = matches!(
            part_mode,
            PartMode::P2NxN | PartMode::P2NxnU | PartMode::P2NxnD
        );
        let excl_a1 = !single_mcl && part_idx == 1 && is_vert_split;
        let excl_b1 = !single_mcl && part_idx == 1 && is_horiz_split;

        let a1 = if excl_a1 {
            None
        } else {
            get_nb(mx as i32 - 1, my as i32 + mh as i32 - 1)
        };
        let b1 = if excl_b1 {
            None
        } else {
            get_nb(mx as i32 + mw as i32 - 1, my as i32 - 1)
        };
        let b0 = get_nb(mx as i32 + mw as i32, my as i32 - 1);
        let a0 = get_nb(mx as i32 - 1, my as i32 + mh as i32);
        let b2 = get_nb(mx as i32 - 1, my as i32 - 1);

        let mut cands = [MotionInfo::default(); 5];
        let mut count = 0usize;

        if let Some(m) = a1 {
            if count < max_cand {
                cands[count] = m;
                count += 1;
            }
        }
        if let Some(m) = b1 {
            if count < max_cand && !a1.is_some_and(|a| a.same_merge_cand(&m)) {
                cands[count] = m;
                count += 1;
            }
        }
        if let Some(m) = b0 {
            if count < max_cand && !b1.is_some_and(|b| b.same_merge_cand(&m)) {
                cands[count] = m;
                count += 1;
            }
        }
        if let Some(m) = a0 {
            if count < max_cand && !a1.is_some_and(|a| a.same_merge_cand(&m)) {
                cands[count] = m;
                count += 1;
            }
        }
        if count < 4 && count < max_cand {
            if let Some(m) = b2 {
                let dup_a1 = a1.is_some_and(|a| a.same_merge_cand(&m));
                let dup_b1 = b1.is_some_and(|b| b.same_merge_cand(&m));
                if !dup_a1 && !dup_b1 {
                    cands[count] = m;
                    count += 1;
                }
            }
        }

        // Temporal MVP candidate (col).
        if count < max_cand && sh.slice_temporal_mvp_enabled {
            let l0_mv = Self::derive_tmvp_mv(pic, ref_lists, sh, mx, my, mw, mh, 0, 0);
            let l1_mv = if sh.slice_type == SLICE_TYPE_B {
                Self::derive_tmvp_mv(pic, ref_lists, sh, mx, my, mw, mh, 1, 0)
            } else {
                None
            };
            if l0_mv.is_some() || l1_mv.is_some() {
                let mut tm = MotionInfo {
                    is_intra: false,
                    cbf_luma: false,
                    ..MotionInfo::default()
                };
                if let Some(mv) = l0_mv {
                    if let Some(r0) = ref_lists.l0.first() {
                        tm.pred_flag_l0 = true;
                        tm.ref_idx_l0 = 0;
                        tm.mv_l0 = mv;
                        tm.ref_poc_l0 = r0.pic.poc;
                        tm.ref_is_lt_l0 = r0.is_long_term;
                    }
                }
                if let Some(mv) = l1_mv {
                    if let Some(r1) = ref_lists.l1.first() {
                        tm.pred_flag_l1 = true;
                        tm.ref_idx_l1 = 0;
                        tm.mv_l1 = mv;
                        tm.ref_poc_l1 = r1.pic.poc;
                        tm.ref_is_lt_l1 = r1.is_long_term;
                    }
                }
                if tm.pred_flag_l0 || tm.pred_flag_l1 {
                    cands[count] = tm;
                    count += 1;
                }
            }
        }

        // Combined bi-predictive merge candidates (B-slices only, Section 8.5.3.2.3).
        if sh.slice_type == SLICE_TYPE_B && count > 1 && count < max_cand {
            let orig_count = count;
            for &(l0_idx, l1_idx) in &COMB_MERGE_IDX {
                if count >= max_cand {
                    break;
                }
                if l0_idx >= orig_count || l1_idx >= orig_count {
                    continue;
                }
                let c0 = cands[l0_idx];
                let c1 = cands[l1_idx];
                if c0.pred_flag_l0
                    && c1.pred_flag_l1
                    && !(c0.ref_poc_l0 == c1.ref_poc_l1
                        && c0.ref_is_lt_l0 == c1.ref_is_lt_l1
                        && c0.mv_l0 == c1.mv_l1)
                {
                    let comb = MotionInfo {
                        is_intra: false,
                        cbf_luma: false,
                        pred_flag_l0: true,
                        pred_flag_l1: true,
                        ref_idx_l0: c0.ref_idx_l0,
                        ref_idx_l1: c1.ref_idx_l1,
                        mv_l0: c0.mv_l0,
                        mv_l1: c1.mv_l1,
                        ref_poc_l0: c0.ref_poc_l0,
                        ref_poc_l1: c1.ref_poc_l1,
                        ref_is_lt_l0: c0.ref_is_lt_l0,
                        ref_is_lt_l1: c1.ref_is_lt_l1,
                    };
                    cands[count] = comb;
                    count += 1;
                }
            }
        }

        // Zero-MV merge candidates (Section 8.5.3.2.4).
        let num_ref_comb = if sh.slice_type == SLICE_TYPE_B {
            ref_lists.l0.len().min(ref_lists.l1.len())
        } else {
            ref_lists.l0.len()
        };
        let mut zero_idx = 0usize;
        while count < max_cand {
            let ri = if zero_idx < num_ref_comb { zero_idx } else { 0 };
            let mut zm = MotionInfo {
                is_intra: false,
                cbf_luma: false,
                ..MotionInfo::default()
            };
            if let Some(r0) = ref_lists.l0.get(ri) {
                zm.pred_flag_l0 = true;
                zm.ref_idx_l0 = ri as i8;
                zm.ref_poc_l0 = r0.pic.poc;
                zm.ref_is_lt_l0 = r0.is_long_term;
            }
            if sh.slice_type == SLICE_TYPE_B {
                if let Some(r1) = ref_lists.l1.get(ri) {
                    zm.pred_flag_l1 = true;
                    zm.ref_idx_l1 = ri as i8;
                    zm.ref_poc_l1 = r1.pic.poc;
                    zm.ref_is_lt_l1 = r1.is_long_term;
                }
            }
            cands[count] = zm;
            count += 1;
            zero_idx += 1;
        }
        cands
    }

    /// Derives AMVP motion vector predictor (ITU-T H.265 Section 8.5.3.2.6).
    #[allow(clippy::too_many_arguments)]
    fn derive_amvp_mvp(
        pic: &HevcPicture,
        ref_lists: &RefLists,
        sh: &SliceHeader,
        xp: usize,
        yp: usize,
        pw: usize,
        ph: usize,
        target_list: usize,
        target_ref_idx: usize,
        mvp_flag: usize,
    ) -> Mv {
        let target_entry = if target_list == 0 {
            ref_lists.l0.get(target_ref_idx)
        } else {
            ref_lists.l1.get(target_ref_idx)
        };
        let Some(entry) = target_entry else {
            return Mv::default();
        };
        let cur_ref_poc = entry.pic.poc;
        let cur_ref_lt = entry.is_long_term;

        let get_nb = |xn: i32, yn: i32| -> Option<MotionInfo> {
            if !pic.is_avail_same_slice_tile(xp, yp, xn, yn) {
                return None;
            }
            let mi = pic.motion_4x4[((yn as usize) >> 2) * pic.w4 + ((xn as usize) >> 2)];
            if mi.is_intra {
                None
            } else {
                Some(mi)
            }
        };

        let check_unscaled = |mi: MotionInfo| -> Option<Mv> {
            for &l in &[target_list, 1 - target_list] {
                let (valid, mv, rpoc, rlt) = if l == 0 {
                    (mi.pred_flag_l0, mi.mv_l0, mi.ref_poc_l0, mi.ref_is_lt_l0)
                } else {
                    (mi.pred_flag_l1, mi.mv_l1, mi.ref_poc_l1, mi.ref_is_lt_l1)
                };
                if valid && rlt == cur_ref_lt && rpoc == cur_ref_poc {
                    return Some(mv);
                }
            }
            None
        };

        let check_scaled = |mi: MotionInfo| -> Option<Mv> {
            if cur_ref_lt {
                return None;
            }
            for &l in &[target_list, 1 - target_list] {
                let (valid, mv, rpoc, rlt) = if l == 0 {
                    (mi.pred_flag_l0, mi.mv_l0, mi.ref_poc_l0, mi.ref_is_lt_l0)
                } else {
                    (mi.pred_flag_l1, mi.mv_l1, mi.ref_poc_l1, mi.ref_is_lt_l1)
                };
                if valid && !rlt {
                    return Some(scale_mv(mv, pic.poc, cur_ref_poc, pic.poc, rpoc));
                }
            }
            None
        };

        let a_coords = [
            (xp as i32 - 1, yp as i32 + ph as i32),
            (xp as i32 - 1, yp as i32 + ph as i32 - 1),
        ];
        let b_coords = [
            (xp as i32 + pw as i32, yp as i32 - 1),
            (xp as i32 + pw as i32 - 1, yp as i32 - 1),
            (xp as i32 - 1, yp as i32 - 1),
        ];

        let mut cands = [Mv::default(); 2];
        let mut count = 0usize;

        // Spatial group A (A0, A1).
        let is_scaled_flag = a_coords.iter().any(|&(nx, ny)| get_nb(nx, ny).is_some());
        let mut mv_a: Option<Mv> = None;
        for &(nx, ny) in &a_coords {
            if let Some(mi) = get_nb(nx, ny) {
                if let Some(mv) = check_unscaled(mi) {
                    mv_a = Some(mv);
                    break;
                }
            }
        }
        if mv_a.is_none() && !cur_ref_lt {
            for &(nx, ny) in &a_coords {
                if let Some(mi) = get_nb(nx, ny) {
                    if let Some(mv) = check_scaled(mi) {
                        mv_a = Some(mv);
                        break;
                    }
                }
            }
        }

        // Spatial group B (B0, B1, B2).
        let mut mv_b: Option<Mv> = None;
        for &(nx, ny) in &b_coords {
            if let Some(mi) = get_nb(nx, ny) {
                if let Some(mv) = check_unscaled(mi) {
                    mv_b = Some(mv);
                    break;
                }
            }
        }
        // Per ITU-T H.265 Section 8.5.3.2.6: when neither A0 nor A1 is inter-coded
        // (isScaledFlagLX == 0), copy any unscaled B candidate into A and then search
        // B0, B1, B2 for a scaled candidate.
        if !is_scaled_flag {
            if mv_b.is_some() {
                mv_a = mv_b;
            }
            mv_b = None;
            if !cur_ref_lt {
                for &(nx, ny) in &b_coords {
                    if let Some(mi) = get_nb(nx, ny) {
                        if let Some(mv) = check_scaled(mi) {
                            mv_b = Some(mv);
                            break;
                        }
                    }
                }
            }
        }
        if let Some(mv) = mv_a {
            cands[count] = mv;
            count += 1;
        }
        if let Some(mv) = mv_b {
            if count == 0 || cands[0] != mv {
                cands[count] = mv;
                count += 1;
            }
        }

        // Temporal MVP candidate if fewer than 2 spatial candidates.
        if count < 2 {
            if let Some(tmv) = Self::derive_tmvp_mv(
                pic,
                ref_lists,
                sh,
                xp,
                yp,
                pw,
                ph,
                target_list,
                target_ref_idx,
            ) {
                cands[count] = tmv;
            }
        }
        cands[mvp_flag & 1]
    }

    /// Performs motion compensation for one prediction unit (Y, Cb, Cr).
    #[allow(clippy::too_many_arguments)]
    fn mc_pu(
        pic: &mut HevcPicture,
        ref_lists: &RefLists,
        sh: &SliceHeader,
        xp: usize,
        yp: usize,
        pw: usize,
        ph: usize,
        mi: &MotionInfo,
    ) {
        let pwt = sh.pred_weight_table.as_ref();
        let luma_wd = pwt.map(|t| t.luma_log2_weight_denom);
        let chroma_wd = pwt.map(|t| t.chroma_log2_weight_denom);

        let r0 = if mi.pred_flag_l0 {
            ref_lists.l0.get(mi.ref_idx_l0 as usize)
        } else {
            None
        };
        let r1 = if mi.pred_flag_l1 {
            ref_lists.l1.get(mi.ref_idx_l1 as usize)
        } else {
            None
        };
        let (lw0, lo0, cw0, co0) = if let (Some(t), true) = (pwt, r0.is_some()) {
            let ri = (mi.ref_idx_l0 as usize).min(15);
            (
                t.l0.luma_weight[ri],
                t.l0.luma_offset[ri],
                t.l0.chroma_weight[ri],
                t.l0.chroma_offset[ri],
            )
        } else {
            (0, 0, [0, 0], [0, 0])
        };
        let (lw1, lo1, cw1, co1) = if let (Some(t), true) = (pwt, r1.is_some()) {
            let ri = (mi.ref_idx_l1 as usize).min(15);
            (
                t.l1.luma_weight[ri],
                t.l1.luma_offset[ri],
                t.l1.chroma_weight[ri],
                t.l1.chroma_offset[ri],
            )
        } else {
            (0, 0, [0, 0], [0, 0])
        };

        // Luma.
        let mut p0_y = if r0.is_some() {
            vec![0i32; pw * ph]
        } else {
            Vec::new()
        };
        let mut p1_y = if r1.is_some() {
            vec![0i32; pw * ph]
        } else {
            Vec::new()
        };
        if let Some(e0) = r0 {
            mc_luma_plane(
                &e0.pic.y,
                e0.pic.width,
                e0.pic.height,
                xp,
                yp,
                pw,
                ph,
                mi.mv_l0,
                pic.bit_depth_y,
                &mut p0_y,
            );
        }
        if let Some(e1) = r1 {
            mc_luma_plane(
                &e1.pic.y,
                e1.pic.width,
                e1.pic.height,
                xp,
                yp,
                pw,
                ph,
                mi.mv_l1,
                pic.bit_depth_y,
                &mut p1_y,
            );
        }
        combine_mc_samples(
            &mut pic.y,
            pic.width,
            xp,
            yp,
            pw,
            ph,
            if r0.is_some() { Some(&p0_y) } else { None },
            if r1.is_some() { Some(&p1_y) } else { None },
            luma_wd,
            lw0,
            lo0,
            lw1,
            lo1,
            pic.bit_depth_y,
        );

        // Chroma (4:2:0).
        let xcp = xp >> 1;
        let ycp = yp >> 1;
        let cpw = pw >> 1;
        let cph = ph >> 1;
        if cpw == 0 || cph == 0 {
            return;
        }
        let mut p0_c = if r0.is_some() {
            vec![0i32; cpw * cph]
        } else {
            Vec::new()
        };
        let mut p1_c = if r1.is_some() {
            vec![0i32; cpw * cph]
        } else {
            Vec::new()
        };
        // Cb.
        if let Some(e0) = r0 {
            mc_chroma_plane(
                &e0.pic.u,
                e0.pic.c_width,
                e0.pic.c_height,
                xcp,
                ycp,
                cpw,
                cph,
                mi.mv_l0,
                pic.bit_depth_c,
                &mut p0_c,
            );
        }
        if let Some(e1) = r1 {
            mc_chroma_plane(
                &e1.pic.u,
                e1.pic.c_width,
                e1.pic.c_height,
                xcp,
                ycp,
                cpw,
                cph,
                mi.mv_l1,
                pic.bit_depth_c,
                &mut p1_c,
            );
        }
        combine_mc_samples(
            &mut pic.u,
            pic.c_width,
            xcp,
            ycp,
            cpw,
            cph,
            if r0.is_some() { Some(&p0_c) } else { None },
            if r1.is_some() { Some(&p1_c) } else { None },
            chroma_wd,
            cw0[0],
            co0[0],
            cw1[0],
            co1[0],
            pic.bit_depth_c,
        );
        // Cr.
        if let Some(e0) = r0 {
            mc_chroma_plane(
                &e0.pic.v,
                e0.pic.c_width,
                e0.pic.c_height,
                xcp,
                ycp,
                cpw,
                cph,
                mi.mv_l0,
                pic.bit_depth_c,
                &mut p0_c,
            );
        }
        if let Some(e1) = r1 {
            mc_chroma_plane(
                &e1.pic.v,
                e1.pic.c_width,
                e1.pic.c_height,
                xcp,
                ycp,
                cpw,
                cph,
                mi.mv_l1,
                pic.bit_depth_c,
                &mut p1_c,
            );
        }
        combine_mc_samples(
            &mut pic.v,
            pic.c_width,
            xcp,
            ycp,
            cpw,
            cph,
            if r0.is_some() { Some(&p0_c) } else { None },
            if r1.is_some() { Some(&p1_c) } else { None },
            chroma_wd,
            cw0[1],
            co0[1],
            cw1[1],
            co1[1],
            pic.bit_depth_c,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_coding_unit(
        cabac: &mut HevcCabacDecoder<'_>,
        pic: &mut HevcPicture,
        ref_lists: &RefLists,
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
        let tq_bypass = if pps.transquant_bypass_enabled {
            cabac.decode_bin(|c| &mut c.cu_transquant_bypass_flag[0]) != 0
        } else {
            false
        };

        // Quantization group tracking (shared by skip, inter, and intra CUs).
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
        let qp_bd_off_y = 6 * i32::from(sps.bit_depth_luma - 8);
        let qp_mod = 52 + qp_bd_off_y;
        let mut cu_qp = if pps.cu_qp_delta_enabled {
            (qp_pred + pic.cu_qp_delta_val + 52 + 2 * qp_bd_off_y).rem_euclid(qp_mod) - qp_bd_off_y
        } else {
            sh.slice_qp_y
        };

        let is_skip = if sh.slice_type != SLICE_TYPE_I {
            let cond_l = x0 > 0
                && pic.is_avail_same_slice_tile(x0, y0, x0 as i32 - 1, y0 as i32)
                && pic.is_skip_4x4(x0 as i32 - 1, y0 as i32);
            let cond_a = y0 > 0
                && pic.is_avail_same_slice_tile(x0, y0, x0 as i32, y0 as i32 - 1)
                && pic.is_skip_4x4(x0 as i32, y0 as i32 - 1);
            let ctx_inc = usize::from(cond_l) + usize::from(cond_a);
            cabac.decode_bin(|c| &mut c.cu_skip_flag[ctx_inc]) != 0
        } else {
            false
        };

        pic.set_cu_skip(x0, y0, cb_size, is_skip);

        if is_skip {
            let merge_idx = cabac.decode_merge_idx(sh.max_num_merge_cand);
            let cands = Self::derive_merge_candidates(
                pic,
                ref_lists,
                pps,
                sh,
                x0,
                y0,
                cb_size,
                PartMode::P2Nx2N,
                0,
                x0,
                y0,
                cb_size,
                cb_size,
            );
            let mut mi = cands[merge_idx.min(4)];
            mi.is_intra = false;
            mi.cbf_luma = false;
            Self::mc_pu(pic, ref_lists, sh, x0, y0, cb_size, cb_size, &mi);
            pic.set_motion_rect(x0, y0, cb_size, cb_size, mi);
            pic.set_pred_mode_y(x0, y0, cb_size, 255);
            pic.set_pu_edges_y(x0, y0, cb_size, cb_size);
            pic.set_qp_and_bypass(x0, y0, cb_size, cu_qp, tq_bypass);
            if pps.cu_qp_delta_enabled {
                pic.qpy_prev = cu_qp;
            }
            pic.mark_decoded(x0, y0, cb_size);
            return;
        }

        let is_intra = if sh.slice_type == SLICE_TYPE_I {
            true
        } else {
            cabac.decode_bin(|c| &mut c.pred_mode_flag[0]) != 0
        };

        if !is_intra {
            let part_mode = Self::decode_inter_part_mode(cabac, sps, log2_cb_size);
            let pus = Self::pu_geometry(part_mode, x0, y0, cb_size);
            let mut first_merge_flag = false;
            pic.set_pred_mode_y(x0, y0, cb_size, 255);

            for (part_idx, &(xp, yp, pw, ph)) in pus.iter().enumerate() {
                let merge_flag = cabac.decode_bin(|c| &mut c.merge_flag[0]) != 0;
                if part_idx == 0 {
                    first_merge_flag = merge_flag;
                }
                let mut mi = MotionInfo {
                    is_intra: false,
                    cbf_luma: false,
                    ..MotionInfo::default()
                };
                if merge_flag {
                    let merge_idx = cabac.decode_merge_idx(sh.max_num_merge_cand);
                    let cands = Self::derive_merge_candidates(
                        pic, ref_lists, pps, sh, x0, y0, cb_size, part_mode, part_idx, xp, yp, pw,
                        ph,
                    );
                    mi = cands[merge_idx.min(4)];
                    mi.is_intra = false;
                    mi.cbf_luma = false;
                } else {
                    let (pred_l0, pred_l1) = if sh.slice_type == SLICE_TYPE_B {
                        if pw + ph == 12 {
                            // Bi-pred is forbidden for 4x8 / 8x4 PUs.
                            let b = cabac.decode_bin(|c| &mut c.inter_pred_idc[4]);
                            (b == 0, b != 0)
                        } else {
                            let c0 = usize::from(cqt_depth).min(3);
                            if cabac.decode_bin(|c| &mut c.inter_pred_idc[c0]) != 0 {
                                (true, true)
                            } else {
                                let b1 = cabac.decode_bin(|c| &mut c.inter_pred_idc[4]);
                                (b1 == 0, b1 != 0)
                            }
                        }
                    } else {
                        (true, false)
                    };
                    if pred_l0 {
                        let ref_idx = cabac.decode_ref_idx(ref_lists.l0.len());
                        let (mvd_x, mvd_y) = cabac.decode_mvd_coding();
                        let mvp_flag = cabac.decode_bin(|c| &mut c.mvp_flag[0]) as usize;
                        let mvp = Self::derive_amvp_mvp(
                            pic, ref_lists, sh, xp, yp, pw, ph, 0, ref_idx, mvp_flag,
                        );
                        mi.pred_flag_l0 = true;
                        mi.ref_idx_l0 = ref_idx as i8;
                        mi.mv_l0 = Mv {
                            x: (mvp.x.wrapping_add(mvd_x) as i16) as i32,
                            y: (mvp.y.wrapping_add(mvd_y) as i16) as i32,
                        };
                        if let Some(r0) = ref_lists.l0.get(ref_idx) {
                            mi.ref_poc_l0 = r0.pic.poc;
                            mi.ref_is_lt_l0 = r0.is_long_term;
                        }
                    }
                    if pred_l1 {
                        let ref_idx = cabac.decode_ref_idx(ref_lists.l1.len());
                        let (mvd_x, mvd_y) = if sh.mvd_l1_zero_flag && pred_l0 && pred_l1 {
                            (0, 0)
                        } else {
                            cabac.decode_mvd_coding()
                        };
                        let mvp_flag = cabac.decode_bin(|c| &mut c.mvp_flag[0]) as usize;
                        let mvp = Self::derive_amvp_mvp(
                            pic, ref_lists, sh, xp, yp, pw, ph, 1, ref_idx, mvp_flag,
                        );
                        mi.pred_flag_l1 = true;
                        mi.ref_idx_l1 = ref_idx as i8;
                        mi.mv_l1 = Mv {
                            x: (mvp.x.wrapping_add(mvd_x) as i16) as i32,
                            y: (mvp.y.wrapping_add(mvd_y) as i16) as i32,
                        };
                        if let Some(r1) = ref_lists.l1.get(ref_idx) {
                            mi.ref_poc_l1 = r1.pic.poc;
                            mi.ref_is_lt_l1 = r1.is_long_term;
                        }
                    }
                }
                Self::mc_pu(pic, ref_lists, sh, xp, yp, pw, ph, &mi);
                pic.set_motion_rect(xp, yp, pw, ph, mi);
                pic.set_pu_edges_y(xp, yp, pw, ph);
            }

            let rqt_root_cbf = if part_mode == PartMode::P2Nx2N && first_merge_flag {
                true
            } else {
                cabac.decode_bin(|c| &mut c.rqt_root_cbf[0]) != 0
            };

            if rqt_root_cbf {
                let dummy_modes = [[0u8; 2]; 2];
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
                    true,
                    part_mode,
                    0,
                    &dummy_modes,
                    x0,
                    y0,
                    tq_bypass,
                    false,
                    false,
                    qp_pred,
                    &mut cu_qp,
                );
            }

            pic.set_qp_and_bypass(x0, y0, cb_size, cu_qp, tq_bypass);
            if pps.cu_qp_delta_enabled {
                pic.qpy_prev = cu_qp;
            }
            pic.mark_decoded(x0, y0, cb_size);
            return;
        }

        // Intra CU (I-slice, or Intra CU inside P/B-slice).
        let is_nxn = if log2_cb_size == sps.log2_min_cb_size {
            cabac.decode_bin(|c| &mut c.part_mode[0]) == 0
        } else {
            false
        };
        let part_mode = if is_nxn {
            PartMode::PNxN
        } else {
            PartMode::P2Nx2N
        };
        pic.set_motion_rect(x0, y0, cb_size, cb_size, MotionInfo::default());

        let pb_split = if is_nxn { 2usize } else { 1usize };
        let pb_size = cb_size / pb_split;
        let mut prev_flag = [[false; 2]; 2];
        let mut luma_modes = [[0u8; 2]; 2];

        for row in prev_flag.iter_mut().take(pb_split) {
            for cell in row.iter_mut().take(pb_split) {
                *cell = cabac.decode_bin(|c| &mut c.prev_intra_luma_pred_flag[0]) != 0;
            }
        }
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
            false,
            part_mode,
            chroma_mode,
            &luma_modes,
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
        is_inter: bool,
        part_mode: PartMode,
        chroma_mode: u8,
        luma_modes: &[[u8; 2]; 2],
        cu_x0: usize,
        cu_y0: usize,
        tq_bypass: bool,
        parent_cbf_cb: bool,
        parent_cbf_cr: bool,
        qp_pred: i32,
        cu_qp: &mut i32,
    ) {
        let intra_split = !is_inter && part_mode == PartMode::PNxN;
        let inter_split = is_inter
            && sps.max_transform_hierarchy_depth_inter == 0
            && part_mode != PartMode::P2Nx2N
            && trafo_depth == 0;
        let max_depth = if is_inter {
            sps.max_transform_hierarchy_depth_inter
        } else {
            sps.max_transform_hierarchy_depth_intra
        };

        let split_flag = if log2_trafo_size <= sps.log2_max_tb_size
            && log2_trafo_size > sps.log2_min_tb_size
            && trafo_depth < max_depth
            && !(intra_split && trafo_depth == 0)
        {
            let ctx_idx = (5 - usize::from(log2_trafo_size)).min(2);
            cabac.decode_bin(|c| &mut c.split_transform_flag[ctx_idx]) != 0
        } else {
            log2_trafo_size > sps.log2_max_tb_size
                || (intra_split && trafo_depth == 0)
                || (inter_split && log2_trafo_size > sps.log2_min_tb_size)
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
                    is_inter,
                    part_mode,
                    chroma_mode,
                    luma_modes,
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
            // ITU-T H.265 Section 7.3.8.8:
            // For Intra, cbf_luma is coded at every leaf.
            // For Inter, if trafo_depth == 0 && !cbf_cb && !cbf_cr, cbf_luma is inferred 1.
            let cbf_luma = if !is_inter || trafo_depth != 0 || cbf_cb || cbf_cr {
                let luma_ctx = usize::from(trafo_depth == 0);
                cabac.decode_bin(|c| &mut c.cbf_luma[luma_ctx]) != 0
            } else {
                true
            };

            let tu_size = 1usize << log2_trafo_size;
            let has_chroma = log2_trafo_size > 2 || blk_idx == 3;
            let chroma_cbf_cb = if has_chroma { cbf_cb } else { false };
            let chroma_cbf_cr = if has_chroma { cbf_cr } else { false };

            if (cbf_luma || cbf_cb || cbf_cr)
                && pps.cu_qp_delta_enabled
                && !pic.is_cu_qp_delta_coded
            {
                let qp_bd_off_y = 6 * i32::from(pic.bit_depth_y - 8);
                let qp_mod = 52 + qp_bd_off_y;
                let delta = cabac.decode_cu_qp_delta();
                pic.cu_qp_delta_val = delta;
                pic.is_cu_qp_delta_coded = true;
                *cu_qp = (qp_pred + delta + 52 + 2 * qp_bd_off_y).rem_euclid(qp_mod) - qp_bd_off_y;
                pic.qpy_prev = *cu_qp;
            }

            let li = if intra_split && x0 > cu_x0 { 1 } else { 0 };
            let lj = if intra_split && y0 > cu_y0 { 1 } else { 0 };
            let luma_mode = luma_modes[lj][li];

            // 1. Reconstruct luma TU.
            if !is_inter {
                pic.predict_intra_block(
                    0,
                    x0,
                    y0,
                    tu_size,
                    luma_mode,
                    sps.strong_intra_smoothing_enabled,
                );
            }
            if cbf_luma {
                let (coeffs, tskip) = Self::decode_residual_coding(
                    cabac,
                    pps,
                    log2_trafo_size,
                    0,
                    is_inter,
                    luma_mode,
                    tq_bypass,
                );
                let qp_bd_off_y = 6 * i32::from(pic.bit_depth_y - 8);
                dequant_itransform_add(
                    &mut pic.y,
                    pic.width,
                    pic.height,
                    x0,
                    y0,
                    tu_size,
                    log2_trafo_size,
                    0,
                    is_inter,
                    &coeffs,
                    *cu_qp + qp_bd_off_y,
                    scaling,
                    tskip,
                    tq_bypass,
                    pic.bit_depth_y,
                );
                pic.set_cbf_luma_rect(x0, y0, tu_size, true);
            }
            pic.set_tu_edges_y(x0, y0, tu_size);
            if !is_inter {
                pic.mark_decoded(x0, y0, tu_size);
            }

            // 2. Reconstruct chroma TUs (4:2:0: 4x4 chroma TU decoded at blk_idx == 3).
            if has_chroma {
                let (cx, cy, c_log2) = if log2_trafo_size == 2 {
                    (x_base >> 1, y_base >> 1, 2u8)
                } else {
                    (x0 >> 1, y0 >> 1, log2_trafo_size - 1)
                };
                let c_size = 1usize << c_log2;
                let qp_bd_off_c = 6 * i32::from(pic.bit_depth_c - 8);
                let qpi_cb = (*cu_qp + pic.cb_qp_offset).clamp(-qp_bd_off_c, 57);
                let qpi_cr = (*cu_qp + pic.cr_qp_offset).clamp(-qp_bd_off_c, 57);
                let qpc_cb = if qpi_cb < 30 {
                    qpi_cb
                } else {
                    CHROMA_QP_TABLE[qpi_cb as usize]
                } + qp_bd_off_c;
                let qpc_cr = if qpi_cr < 30 {
                    qpi_cr
                } else {
                    CHROMA_QP_TABLE[qpi_cr as usize]
                } + qp_bd_off_c;

                if !is_inter {
                    pic.predict_intra_block(1, cx, cy, c_size, chroma_mode, false);
                }
                if chroma_cbf_cb {
                    let (coeffs, tskip) = Self::decode_residual_coding(
                        cabac,
                        pps,
                        c_log2,
                        1,
                        is_inter,
                        chroma_mode,
                        tq_bypass,
                    );
                    dequant_itransform_add(
                        &mut pic.u,
                        pic.c_width,
                        pic.c_height,
                        cx,
                        cy,
                        c_size,
                        c_log2,
                        1,
                        is_inter,
                        &coeffs,
                        qpc_cb,
                        scaling,
                        tskip,
                        tq_bypass,
                        pic.bit_depth_c,
                    );
                }

                if !is_inter {
                    pic.predict_intra_block(2, cx, cy, c_size, chroma_mode, false);
                }
                if chroma_cbf_cr {
                    let (coeffs, tskip) = Self::decode_residual_coding(
                        cabac,
                        pps,
                        c_log2,
                        2,
                        is_inter,
                        chroma_mode,
                        tq_bypass,
                    );
                    dequant_itransform_add(
                        &mut pic.v,
                        pic.c_width,
                        pic.c_height,
                        cx,
                        cy,
                        c_size,
                        c_log2,
                        2,
                        is_inter,
                        &coeffs,
                        qpc_cr,
                        scaling,
                        tskip,
                        tq_bypass,
                        pic.bit_depth_c,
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
        is_inter: bool,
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

        // Scan order selection (Section 7.3.8.11): Inter always uses up-right diagonal (0).
        let scan_idx =
            if !is_inter && (log2_trafo_size == 2 || (log2_trafo_size == 3 && c_idx == 0)) {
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
                    let lvl = base_level.saturating_add(rem);
                    if lvl > (3 * (1 << c_rice_param)) {
                        c_rice_param = (c_rice_param + 1).min(4);
                    }
                    lvl
                } else {
                    base_level
                };
                sum_abs = sum_abs.saturating_add(abs_level);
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
pub(crate) mod tests {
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

    /// Compact 64x64 real libx265 Main Profile I+P+B stream (6 frames, POC reordering).
    pub(crate) const MINI_64X64_PB: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x40, 0x01, 0x0c, 0x01, 0xff, 0xff, 0x01, 0x60, 0x00, 0x00, 0x03,
        0x00, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x1e, 0x95, 0x94, 0x09, 0x00, 0x00,
        0x00, 0x01, 0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00, 0x03,
        0x00, 0x00, 0x03, 0x00, 0x1e, 0xa0, 0x20, 0x81, 0x05, 0x96, 0x56, 0x59, 0x24, 0xca, 0xf0,
        0x16, 0x80, 0x80, 0x00, 0x00, 0x03, 0x00, 0x80, 0x00, 0x00, 0x0f, 0x04, 0x00, 0x00, 0x00,
        0x01, 0x44, 0x01, 0xc1, 0x71, 0xb1, 0x89, 0x12, 0x00, 0x00, 0x01, 0x4e, 0x01, 0x05, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xe3, 0x2c, 0xa2, 0xde, 0x09, 0xb5, 0x17, 0x47,
        0xdb, 0xbb, 0x55, 0xa4, 0xfe, 0x7f, 0xc2, 0xfc, 0x4e, 0x78, 0x32, 0x36, 0x35, 0x20, 0x28,
        0x62, 0x75, 0x69, 0x6c, 0x64, 0x20, 0x32, 0x31, 0x35, 0x29, 0x20, 0x2d, 0x20, 0x34, 0x2e,
        0x31, 0x2b, 0x32, 0x31, 0x31, 0x2d, 0x39, 0x65, 0x35, 0x35, 0x31, 0x61, 0x39, 0x39, 0x34,
        0x3a, 0x5b, 0x57, 0x69, 0x6e, 0x64, 0x6f, 0x77, 0x73, 0x5d, 0x5b, 0x47, 0x43, 0x43, 0x20,
        0x31, 0x35, 0x2e, 0x32, 0x2e, 0x30, 0x5d, 0x5b, 0x36, 0x34, 0x20, 0x62, 0x69, 0x74, 0x5d,
        0x20, 0x38, 0x62, 0x69, 0x74, 0x2b, 0x31, 0x30, 0x62, 0x69, 0x74, 0x2b, 0x31, 0x32, 0x62,
        0x69, 0x74, 0x20, 0x2d, 0x20, 0x48, 0x2e, 0x32, 0x36, 0x35, 0x2f, 0x48, 0x45, 0x56, 0x43,
        0x20, 0x63, 0x6f, 0x64, 0x65, 0x63, 0x20, 0x2d, 0x20, 0x43, 0x6f, 0x70, 0x79, 0x72, 0x69,
        0x67, 0x68, 0x74, 0x20, 0x32, 0x30, 0x31, 0x33, 0x2d, 0x32, 0x30, 0x31, 0x38, 0x20, 0x28,
        0x63, 0x29, 0x20, 0x4d, 0x75, 0x6c, 0x74, 0x69, 0x63, 0x6f, 0x72, 0x65, 0x77, 0x61, 0x72,
        0x65, 0x2c, 0x20, 0x49, 0x6e, 0x63, 0x20, 0x2d, 0x20, 0x68, 0x74, 0x74, 0x70, 0x3a, 0x2f,
        0x2f, 0x78, 0x32, 0x36, 0x35, 0x2e, 0x6f, 0x72, 0x67, 0x20, 0x2d, 0x20, 0x6f, 0x70, 0x74,
        0x69, 0x6f, 0x6e, 0x73, 0x3a, 0x20, 0x63, 0x70, 0x75, 0x69, 0x64, 0x3d, 0x31, 0x31, 0x31,
        0x31, 0x30, 0x33, 0x39, 0x20, 0x66, 0x72, 0x61, 0x6d, 0x65, 0x2d, 0x74, 0x68, 0x72, 0x65,
        0x61, 0x64, 0x73, 0x3d, 0x31, 0x20, 0x6e, 0x75, 0x6d, 0x61, 0x2d, 0x70, 0x6f, 0x6f, 0x6c,
        0x73, 0x3d, 0x32, 0x34, 0x20, 0x6e, 0x6f, 0x2d, 0x77, 0x70, 0x70, 0x20, 0x6e, 0x6f, 0x2d,
        0x70, 0x6d, 0x6f, 0x64, 0x65, 0x20, 0x6e, 0x6f, 0x2d, 0x70, 0x6d, 0x65, 0x20, 0x6e, 0x6f,
        0x2d, 0x70, 0x73, 0x6e, 0x72, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x73, 0x69, 0x6d, 0x20, 0x6c,
        0x6f, 0x67, 0x2d, 0x6c, 0x65, 0x76, 0x65, 0x6c, 0x3d, 0x30, 0x20, 0x62, 0x69, 0x74, 0x64,
        0x65, 0x70, 0x74, 0x68, 0x3d, 0x38, 0x20, 0x69, 0x6e, 0x70, 0x75, 0x74, 0x2d, 0x63, 0x73,
        0x70, 0x3d, 0x31, 0x20, 0x66, 0x70, 0x73, 0x3d, 0x33, 0x30, 0x2f, 0x31, 0x20, 0x69, 0x6e,
        0x70, 0x75, 0x74, 0x2d, 0x72, 0x65, 0x73, 0x3d, 0x36, 0x34, 0x78, 0x36, 0x34, 0x20, 0x69,
        0x6e, 0x74, 0x65, 0x72, 0x6c, 0x61, 0x63, 0x65, 0x3d, 0x30, 0x20, 0x74, 0x6f, 0x74, 0x61,
        0x6c, 0x2d, 0x66, 0x72, 0x61, 0x6d, 0x65, 0x73, 0x3d, 0x30, 0x20, 0x6c, 0x65, 0x76, 0x65,
        0x6c, 0x2d, 0x69, 0x64, 0x63, 0x3d, 0x30, 0x20, 0x68, 0x69, 0x67, 0x68, 0x2d, 0x74, 0x69,
        0x65, 0x72, 0x3d, 0x31, 0x20, 0x75, 0x68, 0x64, 0x2d, 0x62, 0x64, 0x3d, 0x30, 0x20, 0x72,
        0x65, 0x66, 0x3d, 0x33, 0x20, 0x6e, 0x6f, 0x2d, 0x61, 0x6c, 0x6c, 0x6f, 0x77, 0x2d, 0x6e,
        0x6f, 0x6e, 0x2d, 0x63, 0x6f, 0x6e, 0x66, 0x6f, 0x72, 0x6d, 0x61, 0x6e, 0x63, 0x65, 0x20,
        0x72, 0x65, 0x70, 0x65, 0x61, 0x74, 0x2d, 0x68, 0x65, 0x61, 0x64, 0x65, 0x72, 0x73, 0x20,
        0x61, 0x6e, 0x6e, 0x65, 0x78, 0x62, 0x20, 0x6e, 0x6f, 0x2d, 0x61, 0x75, 0x64, 0x20, 0x6e,
        0x6f, 0x2d, 0x65, 0x6f, 0x62, 0x20, 0x6e, 0x6f, 0x2d, 0x65, 0x6f, 0x73, 0x20, 0x6e, 0x6f,
        0x2d, 0x68, 0x72, 0x64, 0x20, 0x69, 0x6e, 0x66, 0x6f, 0x20, 0x68, 0x61, 0x73, 0x68, 0x3d,
        0x30, 0x20, 0x74, 0x65, 0x6d, 0x70, 0x6f, 0x72, 0x61, 0x6c, 0x2d, 0x6c, 0x61, 0x79, 0x65,
        0x72, 0x73, 0x3d, 0x30, 0x20, 0x6f, 0x70, 0x65, 0x6e, 0x2d, 0x67, 0x6f, 0x70, 0x20, 0x6d,
        0x69, 0x6e, 0x2d, 0x6b, 0x65, 0x79, 0x69, 0x6e, 0x74, 0x3d, 0x36, 0x20, 0x6b, 0x65, 0x79,
        0x69, 0x6e, 0x74, 0x3d, 0x36, 0x30, 0x20, 0x67, 0x6f, 0x70, 0x2d, 0x6c, 0x6f, 0x6f, 0x6b,
        0x61, 0x68, 0x65, 0x61, 0x64, 0x3d, 0x30, 0x20, 0x62, 0x66, 0x72, 0x61, 0x6d, 0x65, 0x73,
        0x3d, 0x33, 0x20, 0x62, 0x2d, 0x61, 0x64, 0x61, 0x70, 0x74, 0x3d, 0x32, 0x20, 0x62, 0x2d,
        0x70, 0x79, 0x72, 0x61, 0x6d, 0x69, 0x64, 0x20, 0x62, 0x66, 0x72, 0x61, 0x6d, 0x65, 0x2d,
        0x62, 0x69, 0x61, 0x73, 0x3d, 0x30, 0x20, 0x72, 0x63, 0x2d, 0x6c, 0x6f, 0x6f, 0x6b, 0x61,
        0x68, 0x65, 0x61, 0x64, 0x3d, 0x32, 0x30, 0x20, 0x6c, 0x6f, 0x6f, 0x6b, 0x61, 0x68, 0x65,
        0x61, 0x64, 0x2d, 0x73, 0x6c, 0x69, 0x63, 0x65, 0x73, 0x3d, 0x30, 0x20, 0x73, 0x63, 0x65,
        0x6e, 0x65, 0x63, 0x75, 0x74, 0x3d, 0x34, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x68, 0x69, 0x73,
        0x74, 0x2d, 0x73, 0x63, 0x65, 0x6e, 0x65, 0x63, 0x75, 0x74, 0x20, 0x72, 0x61, 0x64, 0x6c,
        0x3d, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x70, 0x6c, 0x69, 0x63, 0x65, 0x20, 0x6e, 0x6f,
        0x2d, 0x69, 0x6e, 0x74, 0x72, 0x61, 0x2d, 0x72, 0x65, 0x66, 0x72, 0x65, 0x73, 0x68, 0x20,
        0x63, 0x74, 0x75, 0x3d, 0x36, 0x34, 0x20, 0x6d, 0x69, 0x6e, 0x2d, 0x63, 0x75, 0x2d, 0x73,
        0x69, 0x7a, 0x65, 0x3d, 0x38, 0x20, 0x6e, 0x6f, 0x2d, 0x72, 0x65, 0x63, 0x74, 0x20, 0x6e,
        0x6f, 0x2d, 0x61, 0x6d, 0x70, 0x20, 0x6d, 0x61, 0x78, 0x2d, 0x74, 0x75, 0x2d, 0x73, 0x69,
        0x7a, 0x65, 0x3d, 0x33, 0x32, 0x20, 0x74, 0x75, 0x2d, 0x69, 0x6e, 0x74, 0x65, 0x72, 0x2d,
        0x64, 0x65, 0x70, 0x74, 0x68, 0x3d, 0x31, 0x20, 0x74, 0x75, 0x2d, 0x69, 0x6e, 0x74, 0x72,
        0x61, 0x2d, 0x64, 0x65, 0x70, 0x74, 0x68, 0x3d, 0x31, 0x20, 0x6c, 0x69, 0x6d, 0x69, 0x74,
        0x2d, 0x74, 0x75, 0x3d, 0x30, 0x20, 0x72, 0x64, 0x6f, 0x71, 0x2d, 0x6c, 0x65, 0x76, 0x65,
        0x6c, 0x3d, 0x30, 0x20, 0x64, 0x79, 0x6e, 0x61, 0x6d, 0x69, 0x63, 0x2d, 0x72, 0x64, 0x3d,
        0x30, 0x2e, 0x30, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x73, 0x69, 0x6d, 0x2d, 0x72, 0x64,
        0x20, 0x73, 0x69, 0x67, 0x6e, 0x68, 0x69, 0x64, 0x65, 0x20, 0x6e, 0x6f, 0x2d, 0x74, 0x73,
        0x6b, 0x69, 0x70, 0x20, 0x6e, 0x72, 0x2d, 0x69, 0x6e, 0x74, 0x72, 0x61, 0x3d, 0x30, 0x20,
        0x6e, 0x72, 0x2d, 0x69, 0x6e, 0x74, 0x65, 0x72, 0x3d, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x63,
        0x6f, 0x6e, 0x73, 0x74, 0x72, 0x61, 0x69, 0x6e, 0x65, 0x64, 0x2d, 0x69, 0x6e, 0x74, 0x72,
        0x61, 0x20, 0x73, 0x74, 0x72, 0x6f, 0x6e, 0x67, 0x2d, 0x69, 0x6e, 0x74, 0x72, 0x61, 0x2d,
        0x73, 0x6d, 0x6f, 0x6f, 0x74, 0x68, 0x69, 0x6e, 0x67, 0x20, 0x6d, 0x61, 0x78, 0x2d, 0x6d,
        0x65, 0x72, 0x67, 0x65, 0x3d, 0x33, 0x20, 0x6c, 0x69, 0x6d, 0x69, 0x74, 0x2d, 0x72, 0x65,
        0x66, 0x73, 0x3d, 0x31, 0x20, 0x6e, 0x6f, 0x2d, 0x6c, 0x69, 0x6d, 0x69, 0x74, 0x2d, 0x6d,
        0x6f, 0x64, 0x65, 0x73, 0x20, 0x6d, 0x65, 0x3d, 0x31, 0x20, 0x73, 0x75, 0x62, 0x6d, 0x65,
        0x3d, 0x32, 0x20, 0x6d, 0x65, 0x72, 0x61, 0x6e, 0x67, 0x65, 0x3d, 0x35, 0x37, 0x20, 0x74,
        0x65, 0x6d, 0x70, 0x6f, 0x72, 0x61, 0x6c, 0x2d, 0x6d, 0x76, 0x70, 0x20, 0x6e, 0x6f, 0x2d,
        0x66, 0x72, 0x61, 0x6d, 0x65, 0x2d, 0x64, 0x75, 0x70, 0x20, 0x6e, 0x6f, 0x2d, 0x68, 0x6d,
        0x65, 0x20, 0x77, 0x65, 0x69, 0x67, 0x68, 0x74, 0x70, 0x20, 0x77, 0x65, 0x69, 0x67, 0x68,
        0x74, 0x62, 0x20, 0x6e, 0x6f, 0x2d, 0x61, 0x6e, 0x61, 0x6c, 0x79, 0x7a, 0x65, 0x2d, 0x73,
        0x72, 0x63, 0x2d, 0x70, 0x69, 0x63, 0x73, 0x20, 0x64, 0x65, 0x62, 0x6c, 0x6f, 0x63, 0x6b,
        0x3d, 0x31, 0x3a, 0x31, 0x20, 0x73, 0x61, 0x6f, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x61, 0x6f,
        0x2d, 0x6e, 0x6f, 0x6e, 0x2d, 0x64, 0x65, 0x62, 0x6c, 0x6f, 0x63, 0x6b, 0x20, 0x72, 0x64,
        0x3d, 0x33, 0x20, 0x73, 0x65, 0x6c, 0x65, 0x63, 0x74, 0x69, 0x76, 0x65, 0x2d, 0x73, 0x61,
        0x6f, 0x3d, 0x34, 0x20, 0x65, 0x61, 0x72, 0x6c, 0x79, 0x2d, 0x73, 0x6b, 0x69, 0x70, 0x20,
        0x72, 0x73, 0x6b, 0x69, 0x70, 0x20, 0x6e, 0x6f, 0x2d, 0x66, 0x61, 0x73, 0x74, 0x2d, 0x69,
        0x6e, 0x74, 0x72, 0x61, 0x20, 0x6e, 0x6f, 0x2d, 0x74, 0x73, 0x6b, 0x69, 0x70, 0x2d, 0x66,
        0x61, 0x73, 0x74, 0x20, 0x6e, 0x6f, 0x2d, 0x63, 0x75, 0x2d, 0x6c, 0x6f, 0x73, 0x73, 0x6c,
        0x65, 0x73, 0x73, 0x20, 0x62, 0x2d, 0x69, 0x6e, 0x74, 0x72, 0x61, 0x20, 0x6e, 0x6f, 0x2d,
        0x73, 0x70, 0x6c, 0x69, 0x74, 0x72, 0x64, 0x2d, 0x73, 0x6b, 0x69, 0x70, 0x20, 0x72, 0x64,
        0x70, 0x65, 0x6e, 0x61, 0x6c, 0x74, 0x79, 0x3d, 0x30, 0x20, 0x70, 0x73, 0x79, 0x2d, 0x72,
        0x64, 0x3d, 0x32, 0x2e, 0x30, 0x30, 0x20, 0x70, 0x73, 0x79, 0x2d, 0x72, 0x64, 0x6f, 0x71,
        0x3d, 0x30, 0x2e, 0x30, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x72, 0x64, 0x2d, 0x72, 0x65, 0x66,
        0x69, 0x6e, 0x65, 0x20, 0x6e, 0x6f, 0x2d, 0x6c, 0x6f, 0x73, 0x73, 0x6c, 0x65, 0x73, 0x73,
        0x20, 0x63, 0x62, 0x71, 0x70, 0x6f, 0x66, 0x66, 0x73, 0x3d, 0x30, 0x20, 0x63, 0x72, 0x71,
        0x70, 0x6f, 0x66, 0x66, 0x73, 0x3d, 0x30, 0x20, 0x72, 0x63, 0x3d, 0x63, 0x71, 0x70, 0x20,
        0x71, 0x70, 0x3d, 0x32, 0x38, 0x20, 0x69, 0x70, 0x72, 0x61, 0x74, 0x69, 0x6f, 0x3d, 0x31,
        0x2e, 0x34, 0x30, 0x20, 0x70, 0x62, 0x72, 0x61, 0x74, 0x69, 0x6f, 0x3d, 0x31, 0x2e, 0x33,
        0x30, 0x20, 0x61, 0x71, 0x2d, 0x6d, 0x6f, 0x64, 0x65, 0x3d, 0x30, 0x20, 0x61, 0x71, 0x2d,
        0x73, 0x74, 0x72, 0x65, 0x6e, 0x67, 0x74, 0x68, 0x3d, 0x30, 0x2e, 0x30, 0x30, 0x20, 0x6e,
        0x6f, 0x2d, 0x63, 0x75, 0x74, 0x72, 0x65, 0x65, 0x20, 0x7a, 0x6f, 0x6e, 0x65, 0x2d, 0x63,
        0x6f, 0x75, 0x6e, 0x74, 0x3d, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x74, 0x72, 0x69, 0x63,
        0x74, 0x2d, 0x63, 0x62, 0x72, 0x20, 0x71, 0x67, 0x2d, 0x73, 0x69, 0x7a, 0x65, 0x3d, 0x36,
        0x34, 0x20, 0x6e, 0x6f, 0x2d, 0x72, 0x63, 0x2d, 0x67, 0x72, 0x61, 0x69, 0x6e, 0x20, 0x71,
        0x70, 0x6d, 0x61, 0x78, 0x3d, 0x36, 0x39, 0x20, 0x71, 0x70, 0x6d, 0x69, 0x6e, 0x3d, 0x30,
        0x20, 0x6e, 0x6f, 0x2d, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x2d, 0x76, 0x62, 0x76, 0x20, 0x73,
        0x61, 0x72, 0x3d, 0x31, 0x20, 0x6f, 0x76, 0x65, 0x72, 0x73, 0x63, 0x61, 0x6e, 0x3d, 0x30,
        0x20, 0x76, 0x69, 0x64, 0x65, 0x6f, 0x66, 0x6f, 0x72, 0x6d, 0x61, 0x74, 0x3d, 0x35, 0x20,
        0x72, 0x61, 0x6e, 0x67, 0x65, 0x3d, 0x30, 0x20, 0x63, 0x6f, 0x6c, 0x6f, 0x72, 0x70, 0x72,
        0x69, 0x6d, 0x3d, 0x32, 0x20, 0x74, 0x72, 0x61, 0x6e, 0x73, 0x66, 0x65, 0x72, 0x3d, 0x32,
        0x20, 0x63, 0x6f, 0x6c, 0x6f, 0x72, 0x6d, 0x61, 0x74, 0x72, 0x69, 0x78, 0x3d, 0x32, 0x20,
        0x63, 0x68, 0x72, 0x6f, 0x6d, 0x61, 0x6c, 0x6f, 0x63, 0x3d, 0x30, 0x20, 0x64, 0x69, 0x73,
        0x70, 0x6c, 0x61, 0x79, 0x2d, 0x77, 0x69, 0x6e, 0x64, 0x6f, 0x77, 0x3d, 0x30, 0x20, 0x63,
        0x6c, 0x6c, 0x3d, 0x30, 0x2c, 0x30, 0x20, 0x6d, 0x69, 0x6e, 0x2d, 0x6c, 0x75, 0x6d, 0x61,
        0x3d, 0x30, 0x20, 0x6d, 0x61, 0x78, 0x2d, 0x6c, 0x75, 0x6d, 0x61, 0x3d, 0x32, 0x35, 0x35,
        0x20, 0x6c, 0x6f, 0x67, 0x32, 0x2d, 0x6d, 0x61, 0x78, 0x2d, 0x70, 0x6f, 0x63, 0x2d, 0x6c,
        0x73, 0x62, 0x3d, 0x38, 0x20, 0x76, 0x75, 0x69, 0x2d, 0x74, 0x69, 0x6d, 0x69, 0x6e, 0x67,
        0x2d, 0x69, 0x6e, 0x66, 0x6f, 0x20, 0x76, 0x75, 0x69, 0x2d, 0x68, 0x72, 0x64, 0x2d, 0x69,
        0x6e, 0x66, 0x6f, 0x20, 0x73, 0x6c, 0x69, 0x63, 0x65, 0x73, 0x3d, 0x31, 0x20, 0x6e, 0x6f,
        0x2d, 0x6f, 0x70, 0x74, 0x2d, 0x71, 0x70, 0x2d, 0x70, 0x70, 0x73, 0x20, 0x6e, 0x6f, 0x2d,
        0x6f, 0x70, 0x74, 0x2d, 0x72, 0x65, 0x66, 0x2d, 0x6c, 0x69, 0x73, 0x74, 0x2d, 0x6c, 0x65,
        0x6e, 0x67, 0x74, 0x68, 0x2d, 0x70, 0x70, 0x73, 0x20, 0x6e, 0x6f, 0x2d, 0x6d, 0x75, 0x6c,
        0x74, 0x69, 0x2d, 0x70, 0x61, 0x73, 0x73, 0x2d, 0x6f, 0x70, 0x74, 0x2d, 0x72, 0x70, 0x73,
        0x20, 0x73, 0x63, 0x65, 0x6e, 0x65, 0x63, 0x75, 0x74, 0x2d, 0x62, 0x69, 0x61, 0x73, 0x3d,
        0x30, 0x2e, 0x30, 0x35, 0x20, 0x6e, 0x6f, 0x2d, 0x6f, 0x70, 0x74, 0x2d, 0x63, 0x75, 0x2d,
        0x64, 0x65, 0x6c, 0x74, 0x61, 0x2d, 0x71, 0x70, 0x20, 0x6e, 0x6f, 0x2d, 0x61, 0x71, 0x2d,
        0x6d, 0x6f, 0x74, 0x69, 0x6f, 0x6e, 0x20, 0x6e, 0x6f, 0x2d, 0x68, 0x64, 0x72, 0x31, 0x30,
        0x20, 0x6e, 0x6f, 0x2d, 0x68, 0x64, 0x72, 0x31, 0x30, 0x2d, 0x6f, 0x70, 0x74, 0x20, 0x6e,
        0x6f, 0x2d, 0x64, 0x68, 0x64, 0x72, 0x31, 0x30, 0x2d, 0x6f, 0x70, 0x74, 0x20, 0x6e, 0x6f,
        0x2d, 0x69, 0x64, 0x72, 0x2d, 0x72, 0x65, 0x63, 0x6f, 0x76, 0x65, 0x72, 0x79, 0x2d, 0x73,
        0x65, 0x69, 0x20, 0x61, 0x6e, 0x61, 0x6c, 0x79, 0x73, 0x69, 0x73, 0x2d, 0x72, 0x65, 0x75,
        0x73, 0x65, 0x2d, 0x6c, 0x65, 0x76, 0x65, 0x6c, 0x3d, 0x30, 0x20, 0x61, 0x6e, 0x61, 0x6c,
        0x79, 0x73, 0x69, 0x73, 0x2d, 0x73, 0x61, 0x76, 0x65, 0x2d, 0x72, 0x65, 0x75, 0x73, 0x65,
        0x2d, 0x6c, 0x65, 0x76, 0x65, 0x6c, 0x3d, 0x30, 0x20, 0x61, 0x6e, 0x61, 0x6c, 0x79, 0x73,
        0x69, 0x73, 0x2d, 0x6c, 0x6f, 0x61, 0x64, 0x2d, 0x72, 0x65, 0x75, 0x73, 0x65, 0x2d, 0x6c,
        0x65, 0x76, 0x65, 0x6c, 0x3d, 0x30, 0x20, 0x73, 0x63, 0x61, 0x6c, 0x65, 0x2d, 0x66, 0x61,
        0x63, 0x74, 0x6f, 0x72, 0x3d, 0x30, 0x20, 0x72, 0x65, 0x66, 0x69, 0x6e, 0x65, 0x2d, 0x69,
        0x6e, 0x74, 0x72, 0x61, 0x3d, 0x30, 0x20, 0x72, 0x65, 0x66, 0x69, 0x6e, 0x65, 0x2d, 0x69,
        0x6e, 0x74, 0x65, 0x72, 0x3d, 0x30, 0x20, 0x72, 0x65, 0x66, 0x69, 0x6e, 0x65, 0x2d, 0x6d,
        0x76, 0x3d, 0x31, 0x20, 0x72, 0x65, 0x66, 0x69, 0x6e, 0x65, 0x2d, 0x63, 0x74, 0x75, 0x2d,
        0x64, 0x69, 0x73, 0x74, 0x6f, 0x72, 0x74, 0x69, 0x6f, 0x6e, 0x3d, 0x30, 0x20, 0x6e, 0x6f,
        0x2d, 0x6c, 0x69, 0x6d, 0x69, 0x74, 0x2d, 0x73, 0x61, 0x6f, 0x20, 0x63, 0x74, 0x75, 0x2d,
        0x69, 0x6e, 0x66, 0x6f, 0x3d, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x6c, 0x6f, 0x77, 0x70, 0x61,
        0x73, 0x73, 0x2d, 0x64, 0x63, 0x74, 0x20, 0x72, 0x65, 0x66, 0x69, 0x6e, 0x65, 0x2d, 0x61,
        0x6e, 0x61, 0x6c, 0x79, 0x73, 0x69, 0x73, 0x2d, 0x74, 0x79, 0x70, 0x65, 0x3d, 0x30, 0x20,
        0x63, 0x6f, 0x70, 0x79, 0x2d, 0x70, 0x69, 0x63, 0x3d, 0x31, 0x20, 0x6d, 0x61, 0x78, 0x2d,
        0x61, 0x75, 0x73, 0x69, 0x7a, 0x65, 0x2d, 0x66, 0x61, 0x63, 0x74, 0x6f, 0x72, 0x3d, 0x31,
        0x2e, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x64, 0x79, 0x6e, 0x61, 0x6d, 0x69, 0x63, 0x2d, 0x72,
        0x65, 0x66, 0x69, 0x6e, 0x65, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x69, 0x6e, 0x67, 0x6c, 0x65,
        0x2d, 0x73, 0x65, 0x69, 0x20, 0x6e, 0x6f, 0x2d, 0x68, 0x65, 0x76, 0x63, 0x2d, 0x61, 0x71,
        0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x76, 0x74, 0x20, 0x6e, 0x6f, 0x2d, 0x66, 0x69, 0x65, 0x6c,
        0x64, 0x20, 0x71, 0x70, 0x2d, 0x61, 0x64, 0x61, 0x70, 0x74, 0x61, 0x74, 0x69, 0x6f, 0x6e,
        0x2d, 0x72, 0x61, 0x6e, 0x67, 0x65, 0x3d, 0x31, 0x2e, 0x30, 0x30, 0x20, 0x73, 0x63, 0x65,
        0x6e, 0x65, 0x63, 0x75, 0x74, 0x2d, 0x61, 0x77, 0x61, 0x72, 0x65, 0x2d, 0x71, 0x70, 0x3d,
        0x30, 0x63, 0x6f, 0x6e, 0x66, 0x6f, 0x72, 0x6d, 0x61, 0x6e, 0x63, 0x65, 0x2d, 0x77, 0x69,
        0x6e, 0x64, 0x6f, 0x77, 0x2d, 0x6f, 0x66, 0x66, 0x73, 0x65, 0x74, 0x73, 0x20, 0x72, 0x69,
        0x67, 0x68, 0x74, 0x3d, 0x30, 0x20, 0x62, 0x6f, 0x74, 0x74, 0x6f, 0x6d, 0x3d, 0x30, 0x20,
        0x64, 0x65, 0x63, 0x6f, 0x64, 0x65, 0x72, 0x2d, 0x6d, 0x61, 0x78, 0x2d, 0x72, 0x61, 0x74,
        0x65, 0x3d, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x76, 0x62, 0x76, 0x2d, 0x6c, 0x69, 0x76, 0x65,
        0x2d, 0x6d, 0x75, 0x6c, 0x74, 0x69, 0x2d, 0x70, 0x61, 0x73, 0x73, 0x20, 0x6e, 0x6f, 0x2d,
        0x6d, 0x63, 0x73, 0x74, 0x66, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x62, 0x72, 0x63, 0x20, 0x6e,
        0x6f, 0x2d, 0x66, 0x72, 0x61, 0x6d, 0x65, 0x2d, 0x72, 0x63, 0x80, 0x00, 0x00, 0x01, 0x28,
        0x01, 0xaf, 0x78, 0x9d, 0x9e, 0x36, 0x65, 0x6e, 0x30, 0x32, 0xe9, 0x2d, 0x3a, 0x8f, 0x7a,
        0x5c, 0x7f, 0x83, 0x8c, 0xe6, 0xbc, 0xd7, 0x29, 0x68, 0xea, 0x01, 0xfd, 0x1b, 0xde, 0x39,
        0x3f, 0x41, 0x48, 0x34, 0x90, 0xcb, 0xbc, 0x33, 0xf0, 0x43, 0xbc, 0x48, 0x48, 0xbf, 0x9b,
        0x36, 0x61, 0x7a, 0x39, 0x0f, 0x0b, 0x2d, 0x87, 0x31, 0x25, 0x20, 0x68, 0x16, 0x94, 0x21,
        0x38, 0xfe, 0x1c, 0x2d, 0x33, 0xe1, 0xe8, 0xab, 0x58, 0xed, 0x72, 0xbc, 0x5f, 0x99, 0x8c,
        0x23, 0x1c, 0x30, 0xab, 0xff, 0xff, 0x2d, 0x51, 0x5c, 0xd7, 0x91, 0x1e, 0x2a, 0x0d, 0xb0,
        0x12, 0x57, 0x0f, 0xb2, 0x18, 0xd7, 0x0b, 0x50, 0x65, 0x92, 0x9f, 0x48, 0x1d, 0xfa, 0x16,
        0x2a, 0x15, 0x1d, 0x64, 0x2f, 0xd0, 0xf9, 0xfd, 0x4b, 0xfe, 0x9e, 0x69, 0xf2, 0xf6, 0xc5,
        0x7c, 0xcc, 0x36, 0x19, 0x08, 0x75, 0xb4, 0xf7, 0x5b, 0xe7, 0xe8, 0x0d, 0xf9, 0x6d, 0x94,
        0xc3, 0x93, 0xa8, 0xf9, 0x4d, 0x35, 0xb0, 0xbb, 0x2e, 0x6d, 0x67, 0x07, 0x75, 0xe2, 0x03,
        0xb4, 0xdc, 0x28, 0x69, 0x88, 0xcf, 0x24, 0xe8, 0xd9, 0x8b, 0x0a, 0x39, 0xde, 0x10, 0x0c,
        0xed, 0x82, 0x66, 0x40, 0x10, 0x78, 0x84, 0xb6, 0xc5, 0xaa, 0x14, 0xb6, 0x68, 0x9c, 0xf6,
        0xb7, 0x61, 0x48, 0xe8, 0xd3, 0x18, 0x3d, 0x31, 0xeb, 0x6b, 0xeb, 0xf2, 0x96, 0xe0, 0x24,
        0xb5, 0xa4, 0xc9, 0x23, 0xb4, 0xed, 0x54, 0x99, 0xc7, 0xfe, 0xe4, 0x55, 0x46, 0xea, 0x64,
        0x41, 0xc4, 0xc8, 0x53, 0xe9, 0xe2, 0xc1, 0xfb, 0xe5, 0x42, 0xe0, 0x82, 0xb0, 0x16, 0x7a,
        0x18, 0xcc, 0x41, 0x40, 0x60, 0x7d, 0x27, 0xe7, 0x7a, 0xda, 0xd9, 0xf2, 0x15, 0xba, 0xf6,
        0x95, 0xf1, 0x3e, 0xa2, 0x07, 0xae, 0x45, 0x36, 0x11, 0xeb, 0x70, 0x83, 0xf1, 0x4a, 0x2e,
        0xce, 0x26, 0x6a, 0x35, 0xdf, 0xff, 0x49, 0xa6, 0x38, 0x72, 0x2a, 0x46, 0xd6, 0x6a, 0xe7,
        0x53, 0x73, 0x4a, 0xca, 0x14, 0x29, 0x8b, 0x0e, 0x5e, 0x5e, 0x60, 0x02, 0xb0, 0x0d, 0x9d,
        0x6b, 0xa1, 0xdd, 0x65, 0x83, 0x5f, 0x21, 0x92, 0x7b, 0x6d, 0x1e, 0xf9, 0xca, 0x42, 0xb7,
        0x67, 0x12, 0x12, 0xf4, 0xd8, 0x86, 0x03, 0x9b, 0x26, 0x49, 0xb7, 0x53, 0xc3, 0xe7, 0xe7,
        0x24, 0xcb, 0xf2, 0x0c, 0x3f, 0x71, 0x33, 0x0e, 0x98, 0x0e, 0xd3, 0x32, 0xb2, 0x8e, 0x8e,
        0x18, 0xf2, 0x1d, 0x0d, 0xfa, 0xaf, 0xfb, 0x95, 0x64, 0x6f, 0x3f, 0xd3, 0x09, 0xed, 0xb4,
        0xff, 0xc7, 0x45, 0x3c, 0x56, 0x23, 0xca, 0xbc, 0x94, 0xa8, 0xa8, 0xbe, 0x6d, 0x82, 0x42,
        0x29, 0x63, 0x19, 0x86, 0xfd, 0xaf, 0x41, 0x1f, 0x8e, 0xb7, 0xe5, 0x59, 0x88, 0x3c, 0x9b,
        0x16, 0x1a, 0xbe, 0xbd, 0xc9, 0x9a, 0xe3, 0x8f, 0x34, 0x1a, 0x83, 0xd8, 0xf6, 0x99, 0x1c,
        0x0f, 0xb4, 0xea, 0x55, 0x8c, 0xf7, 0x58, 0x1d, 0x9e, 0xb6, 0x2e, 0x04, 0x37, 0x2d, 0xb9,
        0xe5, 0xb5, 0xbb, 0x0c, 0xe4, 0x02, 0x6e, 0xfc, 0x11, 0xc5, 0xb9, 0x8e, 0xca, 0x0b, 0x58,
        0xc7, 0xca, 0xed, 0xc8, 0x01, 0xe3, 0xd4, 0x0c, 0x15, 0xaa, 0xef, 0x6c, 0x10, 0x0e, 0x39,
        0x7a, 0xe9, 0x1d, 0x30, 0x9d, 0xec, 0xb2, 0x96, 0x02, 0x6e, 0x5a, 0x10, 0xdf, 0x39, 0x91,
        0x80, 0x2e, 0x14, 0x6c, 0x53, 0x33, 0x68, 0x8c, 0x73, 0xac, 0x70, 0x46, 0xf3, 0x4c, 0x6f,
        0x30, 0x44, 0x67, 0xfb, 0x38, 0x4f, 0x8a, 0x83, 0xa4, 0x1f, 0xa6, 0xbd, 0x99, 0x0c, 0x64,
        0x92, 0x8e, 0xbe, 0x26, 0xac, 0x30, 0x54, 0x36, 0xc3, 0x42, 0x7a, 0x24, 0x1b, 0x19, 0xab,
        0xc2, 0x43, 0x84, 0xec, 0x53, 0x6b, 0xc7, 0xaa, 0x41, 0xd9, 0x6f, 0x93, 0x4b, 0x9c, 0x92,
        0x79, 0x4d, 0x48, 0x84, 0x7c, 0xfe, 0xe0, 0x28, 0x28, 0x41, 0x2f, 0xd2, 0x9d, 0x05, 0x92,
        0x1d, 0x35, 0x2e, 0xba, 0x20, 0xa9, 0x69, 0xef, 0xc0, 0x46, 0x68, 0xe9, 0x68, 0x7b, 0x29,
        0x63, 0xd9, 0xab, 0xe1, 0xf8, 0xc9, 0x36, 0xef, 0xcf, 0xf4, 0x3d, 0x38, 0x48, 0xee, 0x6a,
        0x4b, 0xf1, 0x9f, 0x2c, 0x2b, 0x08, 0xb8, 0x99, 0x3c, 0x82, 0xc4, 0x69, 0xca, 0xb5, 0x71,
        0x17, 0x57, 0x79, 0xd9, 0xe6, 0x08, 0x03, 0x23, 0x74, 0xac, 0xd6, 0x89, 0x5b, 0x1c, 0x1f,
        0xb3, 0x1f, 0x69, 0x48, 0xb8, 0xa5, 0x55, 0x86, 0x01, 0x48, 0x2b, 0xfc, 0xfd, 0xbc, 0x01,
        0xc0, 0x3a, 0xbe, 0x17, 0xfa, 0x1a, 0x90, 0x3f, 0x98, 0xee, 0x8a, 0x73, 0x83, 0xf1, 0x77,
        0xa8, 0x99, 0x82, 0xe0, 0x41, 0x91, 0x02, 0x41, 0x24, 0xd9, 0xd2, 0x9a, 0xe2, 0x8d, 0x23,
        0x04, 0xcf, 0x97, 0x10, 0xf5, 0x7a, 0x2b, 0xcc, 0x88, 0xe7, 0x25, 0x5d, 0xb1, 0x53, 0xf1,
        0x6f, 0x7a, 0x86, 0xf1, 0x10, 0x5d, 0x48, 0x61, 0xbe, 0xbe, 0xb3, 0xfe, 0x5d, 0x67, 0x15,
        0xa4, 0x7e, 0x5f, 0x5c, 0xff, 0xb2, 0x8a, 0x09, 0x93, 0xe1, 0xa6, 0x6c, 0x65, 0xa0, 0x49,
        0x88, 0xc6, 0xf6, 0x05, 0x02, 0x1f, 0x72, 0x82, 0x1f, 0x54, 0x48, 0x9e, 0x5e, 0xdd, 0xdb,
        0x4e, 0x91, 0xd5, 0x87, 0x9a, 0x90, 0x2c, 0x8c, 0xae, 0x80, 0xd5, 0x77, 0xe5, 0xe2, 0x2b,
        0x2e, 0x09, 0x6f, 0x67, 0x8d, 0x81, 0x92, 0x86, 0x06, 0x9b, 0xeb, 0x4a, 0x02, 0x28, 0x25,
        0x1b, 0x63, 0x69, 0x93, 0x29, 0x77, 0x73, 0x1b, 0x8b, 0x28, 0x90, 0x7c, 0x04, 0xbb, 0xf1,
        0xbf, 0xc0, 0xbd, 0x94, 0xb5, 0x4a, 0xcb, 0x9a, 0xff, 0x31, 0x4c, 0x64, 0xc8, 0x2f, 0x27,
        0x20, 0x08, 0xa4, 0x05, 0x21, 0xec, 0xf6, 0x77, 0x4e, 0x5f, 0x87, 0xb2, 0x3f, 0xba, 0xa7,
        0xc2, 0xdc, 0xd3, 0x59, 0x10, 0x45, 0xb5, 0xa5, 0xdc, 0xf3, 0x4a, 0x4d, 0x0b, 0x2c, 0xd9,
        0x26, 0xc7, 0x33, 0x22, 0x3b, 0xfd, 0x74, 0x89, 0x0a, 0x97, 0x16, 0x9a, 0x51, 0xf5, 0xac,
        0x82, 0xce, 0x07, 0x64, 0x5b, 0x26, 0xb7, 0x38, 0x59, 0xda, 0x9c, 0x11, 0x58, 0x93, 0x78,
        0x0b, 0xde, 0xea, 0x0d, 0xc5, 0x81, 0x93, 0x5d, 0x68, 0xb5, 0x63, 0x60, 0x5d, 0xc0, 0x0d,
        0x97, 0xc1, 0x0f, 0xd7, 0x6d, 0x84, 0xe4, 0x5a, 0x7b, 0x4f, 0xb6, 0x99, 0x9e, 0x43, 0x22,
        0x83, 0x3f, 0x45, 0x74, 0xca, 0xc5, 0xd8, 0x3d, 0x96, 0x66, 0xd9, 0x4b, 0xdd, 0xc3, 0xb7,
        0x62, 0x2d, 0x96, 0xca, 0x15, 0xa9, 0x70, 0x4f, 0xd7, 0x48, 0x9a, 0x48, 0x3b, 0xc5, 0x30,
        0xdd, 0xd9, 0x84, 0x7b, 0x77, 0x7d, 0xd7, 0xbf, 0xda, 0xe2, 0x6d, 0xdb, 0xb9, 0x05, 0x13,
        0xf1, 0xb2, 0xf8, 0xcb, 0x88, 0x97, 0x37, 0x64, 0x5d, 0xc7, 0xf1, 0x75, 0xc4, 0x1f, 0xb5,
        0xee, 0x95, 0x6e, 0x52, 0x6d, 0x4c, 0xbc, 0x74, 0x91, 0x74, 0xc4, 0x06, 0x09, 0xc4, 0x08,
        0x82, 0x4b, 0x28, 0xe5, 0x7e, 0x76, 0xa1, 0x7c, 0xa0, 0x7c, 0x67, 0x8e, 0x6a, 0x0a, 0xd9,
        0x0d, 0x15, 0xc4, 0x1c, 0xfa, 0x5a, 0xac, 0x2e, 0xc1, 0xf9, 0xf3, 0x0d, 0x67, 0x57, 0x45,
        0xbf, 0xdc, 0x2f, 0x8c, 0x14, 0x02, 0xac, 0xa6, 0x75, 0x0f, 0x72, 0x03, 0x81, 0xdd, 0xbd,
        0xbf, 0xed, 0xf4, 0xcc, 0x70, 0x74, 0x1c, 0xa3, 0x13, 0x46, 0x77, 0x01, 0x8d, 0x1b, 0x64,
        0x81, 0x79, 0x18, 0x26, 0xaa, 0x02, 0x97, 0x4d, 0x3c, 0x52, 0xc3, 0x99, 0x5b, 0xd1, 0x0b,
        0x7b, 0x84, 0xdc, 0x05, 0x1e, 0xdc, 0x76, 0x2e, 0xf4, 0x86, 0x24, 0xac, 0x98, 0x87, 0xc2,
        0x6d, 0x0d, 0x6b, 0x84, 0x99, 0xd2, 0x23, 0x4f, 0xff, 0xee, 0xb2, 0x8f, 0xc6, 0x9e, 0x88,
        0xac, 0x1d, 0x92, 0xcf, 0xf1, 0x6a, 0x0a, 0xee, 0x39, 0xf8, 0x52, 0xce, 0xdc, 0x86, 0x9b,
        0x71, 0xf5, 0xd9, 0x31, 0x19, 0xf5, 0x4b, 0x3a, 0xbc, 0xff, 0x59, 0x20, 0xc0, 0x10, 0xf7,
        0x89, 0x5e, 0x9c, 0x1c, 0x07, 0xb6, 0xd7, 0x34, 0xa3, 0xcf, 0x18, 0x8f, 0xe6, 0xd4, 0x7a,
        0xce, 0xd8, 0x68, 0x73, 0xff, 0xf4, 0x35, 0x89, 0x57, 0x3f, 0xf7, 0xe3, 0x8a, 0x6b, 0x49,
        0xb0, 0x99, 0x03, 0x4d, 0xfa, 0x26, 0x24, 0x82, 0x37, 0x59, 0x63, 0x89, 0x73, 0x84, 0x24,
        0x1e, 0xe0, 0xa6, 0x05, 0xa4, 0x1e, 0x07, 0x8c, 0x22, 0xba, 0xc0, 0xd9, 0x66, 0x21, 0x13,
        0x69, 0x45, 0x0f, 0xea, 0xda, 0x16, 0x5f, 0x65, 0xc5, 0x88, 0x72, 0x64, 0x8f, 0xd9, 0x7d,
        0xb4, 0x7c, 0x58, 0x2f, 0xed, 0x0d, 0x0a, 0x17, 0xb7, 0x1c, 0x52, 0x82, 0x9f, 0x44, 0x95,
        0x99, 0x20, 0xd3, 0xba, 0x44, 0x4b, 0xe1, 0x57, 0x08, 0xf7, 0x4e, 0x87, 0x9f, 0xd6, 0x05,
        0xde, 0xdd, 0xdb, 0x31, 0xec, 0xaa, 0x29, 0x61, 0xdc, 0x0d, 0xf0, 0x73, 0x42, 0x42, 0xf6,
        0x8d, 0xed, 0x24, 0x3a, 0x03, 0xad, 0x7b, 0xc4, 0x5d, 0x29, 0x7d, 0xf1, 0x32, 0x46, 0xf4,
        0xf3, 0x1e, 0xcd, 0x66, 0xb2, 0xf7, 0xd4, 0x3e, 0xf4, 0x3e, 0x3a, 0x8b, 0xd9, 0x99, 0x48,
        0xb4, 0xc9, 0x47, 0x08, 0xe5, 0x2b, 0x38, 0xab, 0xa5, 0xc3, 0xf4, 0x30, 0xd0, 0x93, 0xc0,
        0x55, 0x47, 0xd0, 0x11, 0x7f, 0xe1, 0x69, 0x5e, 0x5e, 0x5f, 0x20, 0xff, 0x00, 0x00, 0x00,
        0x01, 0x02, 0x01, 0xd0, 0x21, 0x49, 0xe1, 0x11, 0x93, 0x13, 0x90, 0xce, 0x31, 0x7e, 0xa3,
        0x51, 0xaf, 0x0c, 0xab, 0xff, 0xff, 0xfd, 0xb2, 0x34, 0x2f, 0x3c, 0x0b, 0xd3, 0xa3, 0xd4,
        0x9d, 0xff, 0xea, 0x6f, 0x27, 0x47, 0xdc, 0x49, 0x44, 0x41, 0x77, 0x00, 0xe0, 0x47, 0x76,
        0x72, 0x10, 0xa1, 0x64, 0xf4, 0x42, 0x7d, 0xfe, 0x3c, 0x03, 0x33, 0xbf, 0x09, 0xa1, 0xe9,
        0xb8, 0xc0, 0x6b, 0x4a, 0x47, 0xfc, 0x92, 0xd2, 0x56, 0xc4, 0x01, 0x74, 0x75, 0x0f, 0xf8,
        0x26, 0x9e, 0xac, 0x71, 0x05, 0xd6, 0x6f, 0xe3, 0xfa, 0x92, 0xcc, 0xa2, 0x5e, 0xeb, 0xb4,
        0xc6, 0xd0, 0x40, 0x93, 0xa8, 0x64, 0x82, 0xc7, 0xa5, 0x2d, 0x44, 0xff, 0x40, 0x8b, 0x47,
        0x24, 0xa6, 0x0d, 0xb5, 0xfe, 0xde, 0xf7, 0x15, 0x1d, 0x64, 0xe5, 0x07, 0x53, 0xba, 0xd4,
        0x82, 0x93, 0x20, 0x58, 0x80, 0xdf, 0xfe, 0x91, 0xab, 0x7c, 0xfc, 0x40, 0xee, 0xa7, 0x04,
        0x7e, 0xc6, 0x39, 0x84, 0x53, 0xb5, 0xcb, 0x2d, 0x79, 0x59, 0xf0, 0xb0, 0xfa, 0x7e, 0xbc,
        0x63, 0xe4, 0xcd, 0x6c, 0x20, 0x41, 0xaf, 0x21, 0x57, 0x9b, 0x4d, 0x45, 0xba, 0x12, 0x31,
        0x35, 0x68, 0x86, 0xed, 0xfa, 0x1e, 0x05, 0xea, 0xa6, 0xd4, 0xa8, 0xbd, 0x5a, 0x13, 0x64,
        0xcb, 0xe2, 0x2c, 0x21, 0xfa, 0xed, 0x03, 0x5f, 0xff, 0xe5, 0xed, 0x38, 0xe0, 0xc2, 0x5c,
        0x14, 0x05, 0xca, 0x35, 0xb6, 0x5a, 0x0a, 0xe6, 0xaa, 0x85, 0xb4, 0x7c, 0x36, 0x93, 0xcf,
        0x75, 0x0d, 0x3b, 0xac, 0xa9, 0xdd, 0x87, 0x66, 0x8c, 0xd3, 0xb6, 0xb6, 0x34, 0x63, 0x63,
        0xc9, 0xa0, 0xaf, 0xba, 0xd3, 0xbb, 0x02, 0x73, 0x28, 0x53, 0xa0, 0xeb, 0x6f, 0x24, 0x3a,
        0x18, 0xb1, 0xf9, 0x6c, 0xb0, 0x1c, 0x84, 0x70, 0x3b, 0x38, 0x47, 0xbf, 0x26, 0xc3, 0xb9,
        0xf6, 0xe3, 0xd0, 0xd2, 0x3a, 0x9b, 0xb0, 0xc0, 0x00, 0x89, 0x5d, 0xae, 0x71, 0xea, 0x9a,
        0xee, 0xb8, 0x25, 0xd0, 0x18, 0xc3, 0xd0, 0x77, 0x54, 0xe1, 0x15, 0xe7, 0xbf, 0x60, 0xd8,
        0xff, 0xa8, 0xf6, 0xe5, 0x01, 0xb7, 0xa1, 0x4e, 0x43, 0x17, 0x77, 0xa9, 0x0a, 0x4b, 0xfc,
        0xc5, 0x58, 0x2c, 0x00, 0x00, 0x00, 0x01, 0x02, 0x01, 0xe0, 0x44, 0x95, 0x78, 0x11, 0x06,
        0x64, 0xfd, 0xf4, 0x13, 0xe1, 0xb7, 0x1e, 0x91, 0x87, 0x4e, 0x86, 0x89, 0x98, 0x0a, 0xf0,
        0xa0, 0xf4, 0x41, 0x55, 0x73, 0xb3, 0x4e, 0x42, 0x75, 0x57, 0x4a, 0xcc, 0x13, 0xa4, 0xa9,
        0x41, 0x42, 0x92, 0x54, 0xe5, 0x2e, 0x42, 0x39, 0x5b, 0x6c, 0x2c, 0x9a, 0xfa, 0x6d, 0xaf,
        0x3b, 0x52, 0x42, 0x6c, 0xf8, 0x7d, 0x7b, 0x62, 0x14, 0x5f, 0xf4, 0xfc, 0x7c, 0xeb, 0x90,
        0x27, 0x8f, 0xe7, 0x05, 0x55, 0xe1, 0xfe, 0xba, 0xdd, 0xe0, 0x4a, 0x08, 0x20, 0x70, 0x96,
        0x80, 0x29, 0x4c, 0x14, 0x37, 0x0f, 0xd1, 0x7a, 0xc4, 0x9c, 0x4f, 0x51, 0xe7, 0x10, 0x0a,
        0x33, 0x2b, 0x3b, 0x46, 0xd2, 0xb9, 0x9b, 0xe7, 0x7f, 0x88, 0xc0, 0x15, 0x99, 0xb7, 0xff,
        0xad, 0x59, 0x58, 0x71, 0x58, 0x1c, 0x60, 0xf5, 0x0e, 0xdb, 0x9a, 0x5b, 0xc7, 0xce, 0x54,
        0x6d, 0x70, 0xaa, 0xe4, 0x10, 0xcc, 0x61, 0x6f, 0x22, 0x74, 0x3a, 0x24, 0x20, 0x99, 0x92,
        0xa8, 0x52, 0x59, 0x44, 0x81, 0x47, 0x18, 0x0e, 0x6f, 0x0a, 0x10, 0x1b, 0x2e, 0x17, 0xf0,
        0xc2, 0x5a, 0x77, 0x38, 0xc4, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0xe0, 0x24, 0xfd, 0x7e,
        0x88, 0x88, 0x0c, 0x46, 0xfc, 0xfa, 0x3d, 0xe3, 0xa7, 0x54, 0xe0, 0x40, 0x03, 0xb5, 0xe2,
        0x6e, 0x7b, 0xd5, 0xdf, 0xe9, 0x99, 0x37, 0x56, 0xac, 0xcd, 0x67, 0x67, 0x37, 0x6d, 0x8b,
        0x14, 0xcf, 0x75, 0x08, 0x05, 0xc8, 0xab, 0x63, 0xa9, 0xb8, 0x6d, 0x5f, 0x85, 0x48, 0x5e,
        0x99, 0xe9, 0x72, 0x61, 0x5e, 0x96, 0x72, 0xb5, 0x0f, 0x8d, 0xde, 0x10, 0x0e, 0x0f, 0xaf,
        0xfc, 0x0f, 0xb7, 0x7c, 0x3b, 0x7d, 0xff, 0x56, 0x55, 0x27, 0x8a, 0x5c, 0xf3, 0x5b, 0xed,
        0x70, 0x4c, 0xe9, 0x69, 0x45, 0x4a, 0x85, 0x14, 0xe2, 0x91, 0x7c, 0x2e, 0x45, 0x5d, 0x8d,
        0xfd, 0x36, 0xb2, 0x98, 0x26, 0xdd, 0x42, 0xa8, 0x01, 0x9f, 0x3e, 0x61, 0xdc, 0x5e, 0x8a,
        0xbc, 0xbf, 0xda, 0xf2, 0x08, 0xa4, 0xc2, 0xfd, 0xab, 0x51, 0x84, 0x7f, 0x51, 0x4f, 0xdd,
        0x96, 0xdf, 0xdb, 0xba, 0xd9, 0x3b, 0x4f, 0xc2, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01,
        0xe0, 0x66, 0xb5, 0xfd, 0x41, 0x0c, 0x06, 0x21, 0xfd, 0xf6, 0x53, 0xd4, 0xdf, 0x1c, 0x75,
        0x66, 0x59, 0x3e, 0xe1, 0x08, 0x8a, 0xd8, 0x15, 0xae, 0x92, 0x35, 0xd1, 0x9f, 0xd3, 0x18,
        0x01, 0x18, 0x90, 0x3f, 0x6d, 0x80, 0xc4, 0xf9, 0xb8, 0xcf, 0x19, 0xdf, 0xd6, 0x7b, 0x64,
        0x7b, 0xfc, 0x26, 0x50, 0x59, 0x5f, 0xd9, 0xaf, 0xba, 0x6c, 0x79, 0x2f, 0xcc, 0xca, 0x50,
        0xb1, 0xca, 0x86, 0xb1, 0x13, 0x06, 0x92, 0xbe, 0x56, 0xf7, 0xfb, 0x7f, 0x50, 0x32, 0x70,
        0x5d, 0xfa, 0x47, 0x4e, 0x9a, 0x4b, 0x9c, 0x63, 0x15, 0x13, 0x80, 0x8b, 0x44, 0x69, 0x54,
        0x44, 0xfd, 0xd5, 0x48, 0xc6, 0xc6, 0x7f, 0x4e, 0x31, 0x20, 0x5b, 0x51, 0x65, 0x08, 0xa3,
        0x9d, 0xb4, 0xf9, 0xad, 0x95, 0x32, 0x9c, 0xe4, 0xf6, 0x84, 0x03, 0x7e, 0xd2, 0x1f, 0x29,
        0xb6, 0xf8, 0xf4, 0xb0, 0xc2, 0x5a, 0x6b, 0xe8, 0x1e, 0x09, 0xea, 0xfc, 0xaa, 0x81, 0x67,
        0x30, 0xf9, 0x27, 0x93, 0x8d, 0x70, 0x5c, 0x5d, 0xbe, 0x50, 0xf4, 0x6f, 0xf6, 0xa0, 0xf7,
        0xa9, 0x4b, 0xe5, 0x5a, 0x17, 0x90, 0x4f, 0xcc, 0x74, 0x98, 0xca, 0x01, 0x48, 0x0b, 0xc0,
        0x00, 0x00, 0x00, 0x01, 0x02, 0x01, 0xd0, 0x28, 0x9d, 0x57, 0xdc, 0x43, 0x01, 0x91, 0x93,
        0xe5, 0x31, 0x79, 0xe5, 0xa1, 0xc1, 0xe9, 0x4a, 0x35, 0xb8, 0xd6, 0x99, 0x22, 0xa3, 0xbf,
        0xfe, 0x33, 0x8d, 0x56, 0xfb, 0x4f, 0x6a, 0x55, 0x37, 0x40, 0xf8, 0x0f, 0x7e, 0x2b, 0xc1,
        0xf3, 0x5b, 0x8d, 0x55, 0x59, 0xeb, 0x95, 0x92, 0xd4, 0xe6, 0x0b, 0x30, 0x79, 0xaa, 0x1f,
        0x54, 0xb9, 0x3c, 0xbf, 0x00, 0x7c, 0xf6, 0x0a, 0x87, 0x06, 0xce, 0xd6, 0xbf, 0xd2, 0x56,
        0x36, 0xfb, 0x67, 0xce, 0xb0, 0x91, 0x25, 0xa1, 0x22, 0xff, 0xc7, 0x79, 0x92, 0x6c, 0x1e,
        0xda, 0x63, 0xba, 0xd8, 0x2d, 0x1e, 0x9a, 0xae, 0x96, 0x4d, 0xc4, 0x12, 0x1a, 0x77, 0x38,
        0x03, 0xff, 0x14, 0x9c, 0x82, 0x15, 0x4d, 0x8d, 0x8b, 0x1a, 0xa6, 0xea, 0x9a, 0x8a, 0xc3,
        0x45, 0x6d, 0x22, 0x76, 0x99, 0x6c, 0x43, 0x99, 0x12, 0x78, 0x53, 0x9d, 0xd5, 0xef, 0x5d,
        0xee, 0xbe, 0x0c, 0xf9, 0x7c, 0x92, 0x04, 0xc5, 0x91, 0x94, 0xf1, 0x10, 0xe9, 0xdf, 0x70,
        0xae, 0x1e, 0x71, 0xe5, 0x1b, 0x36, 0xdc, 0xa5, 0xf5, 0x9a, 0x96, 0xf8, 0x0d, 0x08, 0x60,
        0xed, 0x02, 0xa5, 0x56, 0x90, 0xe6, 0x3e, 0xee, 0x06, 0xa7, 0x10, 0xcc, 0x5e, 0x5d, 0x93,
        0x75, 0xf1, 0xec, 0x62, 0x57, 0x7a, 0x19, 0x17, 0xdf, 0x17, 0x09, 0x59, 0xac, 0x63, 0xde,
        0xb9, 0x2b, 0x82, 0xd9, 0x03, 0x5c, 0x7b, 0xd7, 0x9f, 0x55, 0x23, 0xf4, 0x11, 0x5c, 0x8e,
        0xd5, 0xd2, 0x73, 0xb9, 0x79, 0x6d, 0xdd, 0x38, 0x03, 0xd4, 0x6e, 0x42, 0x26, 0x35, 0x22,
        0x2c, 0x67, 0xd5, 0xe0, 0x7a, 0x8f, 0x0c, 0x3c, 0x93, 0xa4, 0x9d, 0xdf, 0x8b, 0x3d, 0xbe,
        0x4c, 0x6a, 0xf0, 0xee, 0x74, 0x57,
    ];

    /// Exact FNV-1a 64-bit hashes for each I420 frame of `MINI_64X64_PB` in display order.
    pub(crate) const MINI_64X64_PB_HASHES: &[u64] = &[
        0x065b1c8d56037f23,
        0x4924465f2bbabb2b,
        0xb5f1dd8f6b4ca3bd,
        0xa20b55816d6e1fcd,
        0x0ae61d8c8a784f01,
        0x6cd392643b24cee5,
    ];

    /// Compact 160x128 real libx265 Main Profile MP4 `hvc1`/`hvcC` P+B stream (12 frames).
    pub(crate) const MP4_PB_160X128: &[u8] = &[
        0x00, 0x00, 0x00, 0x1c, 0x66, 0x74, 0x79, 0x70, 0x69, 0x73, 0x6f, 0x6d, 0x00, 0x00, 0x02,
        0x00, 0x69, 0x73, 0x6f, 0x6d, 0x69, 0x73, 0x6f, 0x32, 0x6d, 0x70, 0x34, 0x31, 0x00, 0x00,
        0x00, 0x08, 0x66, 0x72, 0x65, 0x65, 0x00, 0x00, 0x1a, 0xef, 0x6d, 0x64, 0x61, 0x74, 0x00,
        0x00, 0x08, 0x01, 0x28, 0x01, 0xaf, 0x08, 0x50, 0xbb, 0x6f, 0x63, 0xf6, 0x9a, 0xf0, 0x57,
        0xe1, 0x9a, 0x3c, 0x86, 0x6b, 0x8e, 0xba, 0x03, 0xf4, 0x9b, 0xde, 0x46, 0xd1, 0x47, 0x5b,
        0x17, 0xac, 0x4e, 0x76, 0x99, 0xb7, 0xd2, 0x2c, 0xd4, 0xcb, 0x42, 0x4c, 0x37, 0x78, 0x63,
        0x17, 0x31, 0x74, 0x8f, 0x37, 0x2a, 0x3a, 0x9d, 0x36, 0x73, 0x37, 0x13, 0xa3, 0x31, 0x5c,
        0x13, 0xf9, 0xa1, 0x42, 0x11, 0x4b, 0xdd, 0x4c, 0x5b, 0x81, 0x7c, 0xd7, 0xc3, 0x16, 0x92,
        0xb2, 0x33, 0xf7, 0x9e, 0x76, 0x24, 0xe0, 0xc8, 0x15, 0x3f, 0x1b, 0xfb, 0x2f, 0xff, 0xea,
        0x2b, 0xf6, 0xf6, 0x40, 0xd6, 0xf1, 0x35, 0x8f, 0xd1, 0x7f, 0x54, 0x6a, 0x77, 0xae, 0x70,
        0x55, 0xf7, 0x22, 0x3a, 0x33, 0x35, 0x1d, 0x8f, 0x2a, 0xbc, 0x66, 0x12, 0xc5, 0x4b, 0xbb,
        0x8b, 0x59, 0x31, 0x95, 0x67, 0xde, 0x55, 0xdf, 0x63, 0x33, 0x11, 0x4b, 0x41, 0xf3, 0x84,
        0xb7, 0xc7, 0x80, 0x1f, 0xad, 0x00, 0x8e, 0x89, 0x52, 0xd6, 0x45, 0x87, 0x44, 0xd7, 0x38,
        0x59, 0x7e, 0x1d, 0xbf, 0x89, 0xd9, 0xae, 0xa4, 0xd9, 0xe5, 0xb4, 0x7f, 0x70, 0x93, 0xbf,
        0x0f, 0xcc, 0x66, 0xcb, 0x91, 0x68, 0xd5, 0x16, 0x78, 0x9e, 0xc3, 0x8b, 0xed, 0x70, 0x4e,
        0xfe, 0x68, 0xb0, 0xc6, 0x6f, 0x44, 0x31, 0x38, 0xdd, 0x16, 0xd7, 0xe6, 0xaf, 0x6e, 0x7f,
        0xfa, 0xe7, 0x64, 0xb4, 0x69, 0xbc, 0xb7, 0x5a, 0x9a, 0x8d, 0xcb, 0x78, 0x71, 0x88, 0xe8,
        0x40, 0x84, 0x42, 0x1c, 0x15, 0x17, 0x5b, 0x04, 0xb7, 0xb9, 0xe3, 0xaf, 0x36, 0xe8, 0x88,
        0x87, 0x07, 0x2d, 0xb2, 0x8f, 0x76, 0xe2, 0x12, 0x32, 0x07, 0x3e, 0x41, 0x91, 0xec, 0xd2,
        0x87, 0xe4, 0xd0, 0x47, 0xb6, 0x4d, 0x82, 0xfa, 0xde, 0xaa, 0x64, 0x7e, 0x7c, 0xfb, 0x9d,
        0x33, 0xa6, 0xf0, 0x07, 0xc6, 0xb8, 0x47, 0x1d, 0x63, 0x42, 0xfd, 0xd9, 0x92, 0xfd, 0x38,
        0xfc, 0x18, 0x11, 0xb5, 0xfc, 0xf0, 0xad, 0x8d, 0x40, 0x71, 0xbb, 0x00, 0xa0, 0xb9, 0x51,
        0xaa, 0xf4, 0x50, 0x07, 0xd9, 0x2b, 0xff, 0x21, 0xe0, 0x42, 0x80, 0x17, 0x88, 0xbd, 0xdb,
        0x5f, 0x83, 0xfc, 0x4f, 0x9f, 0x39, 0x37, 0x28, 0x64, 0xf3, 0x3a, 0xc9, 0x37, 0xc3, 0xa4,
        0x41, 0xec, 0xda, 0x26, 0x66, 0x24, 0x26, 0x21, 0x31, 0x7a, 0xee, 0x4a, 0x76, 0x9a, 0x91,
        0x4c, 0xcf, 0xde, 0xee, 0xd2, 0x6e, 0x54, 0x06, 0x89, 0xd4, 0xb0, 0x2b, 0x38, 0xb0, 0x1f,
        0x3c, 0x67, 0x37, 0x28, 0x13, 0xd3, 0x90, 0x89, 0x70, 0xbd, 0x1d, 0x32, 0x5e, 0x36, 0xff,
        0xa3, 0xa8, 0x54, 0x09, 0xdf, 0xfe, 0xb5, 0x8a, 0x84, 0xae, 0x44, 0x2c, 0x69, 0xf9, 0x4a,
        0xde, 0x41, 0xdc, 0xa9, 0xb1, 0xa9, 0xc4, 0xb7, 0x2f, 0x84, 0x99, 0x66, 0x52, 0xe2, 0xf5,
        0x1f, 0x41, 0x53, 0x38, 0xda, 0xf4, 0x3b, 0x6f, 0x92, 0xe8, 0x7e, 0x6f, 0xfa, 0xea, 0xa2,
        0xb5, 0xe0, 0x8e, 0x6d, 0xcd, 0x20, 0xcf, 0x30, 0x20, 0xbe, 0x37, 0x76, 0xb2, 0xf6, 0x6f,
        0xd1, 0xba, 0x6a, 0x8b, 0xe9, 0x1d, 0x08, 0x2b, 0x9a, 0x51, 0x9e, 0xb7, 0xca, 0xef, 0xfb,
        0x99, 0x95, 0x4e, 0xa5, 0x12, 0x2d, 0xf2, 0x43, 0x08, 0xc0, 0x62, 0x45, 0x80, 0xcb, 0xc6,
        0x93, 0xae, 0x70, 0x6f, 0x36, 0x0f, 0xd1, 0x65, 0xaf, 0x61, 0xed, 0x3a, 0xc1, 0xf1, 0x7b,
        0x89, 0xc0, 0x62, 0xc3, 0x29, 0x88, 0xb0, 0x48, 0xbd, 0x6c, 0xfe, 0xdb, 0x35, 0x62, 0x2f,
        0x41, 0x7c, 0xec, 0x32, 0xcf, 0x8a, 0x5f, 0x9d, 0x13, 0x52, 0x93, 0xc2, 0x75, 0x60, 0x25,
        0x27, 0x98, 0x38, 0xd3, 0x1b, 0x49, 0x50, 0x3b, 0x79, 0x92, 0xce, 0xf0, 0x6e, 0x52, 0x3b,
        0x4d, 0x84, 0x54, 0xf9, 0xf6, 0x7f, 0x7e, 0xcd, 0x09, 0x84, 0xbd, 0x17, 0xee, 0xcf, 0xe2,
        0xcf, 0xef, 0x77, 0x2b, 0x7b, 0x39, 0x4a, 0xc7, 0x8f, 0xcb, 0x3c, 0x05, 0xa2, 0x46, 0x27,
        0x98, 0x0d, 0x8b, 0x9b, 0xbc, 0x5b, 0x8f, 0x80, 0xe8, 0x16, 0x16, 0x6f, 0xa1, 0xf5, 0xc5,
        0xbf, 0xd5, 0x97, 0xd6, 0x18, 0x86, 0x44, 0x2a, 0x18, 0x92, 0x2d, 0xd2, 0x0a, 0x60, 0x14,
        0xc5, 0x9f, 0xce, 0x8e, 0xe8, 0x17, 0x46, 0x16, 0xe4, 0xd1, 0xcb, 0x4e, 0xa6, 0x90, 0xf2,
        0x95, 0x04, 0x93, 0xe2, 0x69, 0x6d, 0x7a, 0xe6, 0x3e, 0xdb, 0x95, 0x3b, 0x40, 0xcb, 0xad,
        0x7a, 0x21, 0x4f, 0x75, 0xe8, 0xd2, 0xe4, 0xbb, 0x9c, 0xae, 0xcf, 0x09, 0x9b, 0x56, 0xec,
        0xa4, 0xde, 0x0d, 0x9f, 0x66, 0x99, 0x20, 0xa3, 0xc0, 0x80, 0x5f, 0x83, 0x6d, 0x6e, 0x56,
        0x52, 0x5e, 0x14, 0xb7, 0x92, 0x39, 0xa0, 0x97, 0x62, 0xec, 0x80, 0x93, 0x90, 0x24, 0x0c,
        0xb8, 0x76, 0xfd, 0xb8, 0x67, 0x9b, 0x4c, 0x58, 0x57, 0x42, 0xd5, 0x17, 0xef, 0x4e, 0x5a,
        0xb4, 0xb3, 0x80, 0x6c, 0xfe, 0x60, 0x3d, 0x52, 0xfa, 0x43, 0x91, 0x72, 0x8f, 0x5e, 0x88,
        0x29, 0x4c, 0x90, 0xf2, 0x41, 0xee, 0xea, 0xda, 0x77, 0x22, 0xb3, 0xf3, 0xdf, 0xad, 0x70,
        0x74, 0xac, 0xb0, 0x16, 0x4d, 0xf4, 0xe7, 0x5b, 0x50, 0xeb, 0x36, 0x1a, 0x66, 0xb1, 0x61,
        0x95, 0xdd, 0x79, 0xdb, 0x41, 0x29, 0xa6, 0x43, 0xe6, 0x69, 0xab, 0x6a, 0x05, 0xbc, 0xf0,
        0x2f, 0x13, 0x7f, 0x0c, 0x17, 0x33, 0x71, 0x5a, 0x59, 0xa7, 0x0e, 0x83, 0xec, 0x32, 0xe5,
        0x52, 0xf5, 0x05, 0x29, 0x05, 0x58, 0xef, 0x21, 0xd1, 0x14, 0x29, 0x23, 0x27, 0x9f, 0x0a,
        0x29, 0xc9, 0xf0, 0x46, 0x4b, 0x20, 0xf2, 0x95, 0xd0, 0xe9, 0xed, 0x51, 0x28, 0xa4, 0xee,
        0x27, 0x87, 0xbc, 0x1b, 0x2d, 0x80, 0x8f, 0x8a, 0x9f, 0xff, 0xdf, 0x73, 0x47, 0x2f, 0x3c,
        0x80, 0x90, 0x97, 0x65, 0x3d, 0x6c, 0xb3, 0x29, 0x4a, 0x21, 0x93, 0x66, 0x51, 0x69, 0x5d,
        0x8c, 0x6b, 0xd1, 0xc2, 0x5f, 0x9e, 0x47, 0xd3, 0x7a, 0x83, 0x64, 0xd8, 0xc4, 0x11, 0x3b,
        0x98, 0x48, 0xef, 0xd0, 0xa7, 0xc1, 0x7c, 0x95, 0x1c, 0x82, 0x1b, 0xe2, 0x08, 0x56, 0x83,
        0x27, 0xa4, 0xf2, 0x8b, 0x22, 0x20, 0x6c, 0xf9, 0x61, 0x83, 0x7e, 0x12, 0x9c, 0xc6, 0xdf,
        0xa2, 0x78, 0xd6, 0x92, 0x29, 0xae, 0x39, 0xe5, 0x4e, 0x08, 0x46, 0x2e, 0x76, 0x5e, 0x37,
        0xf9, 0xa6, 0x9d, 0xa7, 0x96, 0xb7, 0x35, 0xf2, 0x87, 0x40, 0x19, 0xfd, 0xaa, 0x21, 0x71,
        0x52, 0xe5, 0xcd, 0xca, 0x46, 0xc3, 0x7e, 0x20, 0xbf, 0x87, 0x7e, 0x62, 0xb4, 0x22, 0xb7,
        0xeb, 0x94, 0xdf, 0x0a, 0xe9, 0xdd, 0xb5, 0x22, 0x0c, 0x1b, 0xcc, 0xc8, 0x73, 0x95, 0xa3,
        0xe2, 0xaa, 0x52, 0x55, 0x67, 0x66, 0x68, 0x1e, 0x7e, 0xab, 0x46, 0x92, 0x10, 0xcf, 0x72,
        0x3e, 0x4b, 0xa2, 0x61, 0x46, 0xa7, 0x13, 0x9d, 0x15, 0x48, 0xcc, 0x8f, 0xfe, 0xbc, 0xc7,
        0xee, 0xdd, 0xab, 0x30, 0xb3, 0xe4, 0x7e, 0x55, 0x04, 0x54, 0x91, 0x97, 0x3c, 0x65, 0xfa,
        0x97, 0x71, 0x03, 0xc5, 0x33, 0x70, 0xe3, 0xb8, 0x92, 0xe0, 0xb2, 0x7e, 0x1b, 0x5c, 0x30,
        0xd0, 0x40, 0x2f, 0xf1, 0x49, 0x94, 0x4b, 0x02, 0x72, 0x8e, 0x1d, 0xce, 0x70, 0x19, 0x77,
        0xe3, 0xeb, 0x1c, 0x16, 0x3b, 0x03, 0x03, 0xac, 0xf1, 0x47, 0x9b, 0x21, 0xba, 0xd4, 0xb9,
        0xdb, 0x1b, 0x49, 0x8b, 0xfc, 0x1f, 0xfd, 0x53, 0x8a, 0x84, 0x59, 0xe5, 0xc2, 0x26, 0x8a,
        0xb6, 0x47, 0x53, 0xd8, 0x08, 0xf3, 0x0a, 0x41, 0x88, 0x9c, 0x1e, 0x09, 0x7f, 0x41, 0x8d,
        0x4d, 0xc6, 0xb9, 0x73, 0xde, 0x0a, 0x56, 0x83, 0x30, 0x69, 0xd6, 0xbe, 0x0e, 0xfd, 0x32,
        0x7d, 0xed, 0xd9, 0xd2, 0x6f, 0x03, 0x9d, 0xbb, 0x19, 0x9b, 0xbf, 0xc4, 0xe5, 0xce, 0xe3,
        0x64, 0x21, 0x08, 0xdf, 0xd6, 0x38, 0xae, 0xf6, 0xe5, 0xb9, 0xc3, 0x31, 0x62, 0xba, 0xe2,
        0x5b, 0xf8, 0xd9, 0x19, 0xcd, 0xe6, 0xb0, 0xfc, 0x9e, 0x90, 0x95, 0xf5, 0x33, 0x3e, 0x72,
        0xba, 0x1d, 0x9f, 0x71, 0x5a, 0x1c, 0xf1, 0x06, 0x68, 0xef, 0xea, 0xa5, 0x7b, 0x4e, 0x82,
        0xcd, 0x8e, 0x3c, 0x73, 0xc6, 0x66, 0xa1, 0x41, 0x04, 0xc7, 0x97, 0x0e, 0x4e, 0xe5, 0x38,
        0x6d, 0xc4, 0x51, 0x0d, 0x6a, 0xec, 0x5f, 0xa2, 0x94, 0x80, 0x8e, 0xca, 0xa2, 0x8d, 0x81,
        0xd9, 0x81, 0x69, 0x53, 0x01, 0x73, 0x28, 0x02, 0xc0, 0x92, 0x14, 0x3e, 0xbd, 0x71, 0x21,
        0xd4, 0xe3, 0x02, 0xd0, 0x1d, 0xe1, 0x1b, 0x65, 0x5a, 0x2f, 0xbf, 0x70, 0x86, 0xb0, 0x33,
        0xb7, 0xd1, 0xd5, 0xf3, 0xd8, 0x14, 0xee, 0x69, 0x8c, 0xac, 0x5c, 0x1f, 0x3b, 0x64, 0xb3,
        0xa7, 0xae, 0x9b, 0xe6, 0x47, 0xfb, 0xbd, 0x91, 0x92, 0x26, 0x35, 0x04, 0xea, 0x1d, 0xfc,
        0x4a, 0x1b, 0x5b, 0x13, 0x0f, 0x20, 0xc9, 0x27, 0x3a, 0x4a, 0xf2, 0xb6, 0x6f, 0xc4, 0x31,
        0x1a, 0xff, 0xda, 0x92, 0x33, 0x5e, 0x1c, 0x59, 0xa7, 0xcf, 0x26, 0x24, 0x33, 0x25, 0x16,
        0xe5, 0x68, 0xb0, 0x5a, 0xc2, 0x39, 0x2f, 0xf7, 0x08, 0x3c, 0xb8, 0x81, 0x42, 0x89, 0x14,
        0xbe, 0x8e, 0x0a, 0x15, 0xec, 0x9c, 0x70, 0x4f, 0xdf, 0x50, 0x5b, 0x0b, 0xab, 0x7e, 0x1e,
        0x8d, 0x9a, 0x25, 0x15, 0xa7, 0x3d, 0xe0, 0x08, 0x09, 0xa4, 0x22, 0xac, 0x23, 0xff, 0xe1,
        0xdb, 0x22, 0x5b, 0x19, 0xc5, 0x79, 0x8f, 0xc1, 0x03, 0xaa, 0x0d, 0x85, 0x4b, 0x51, 0xc8,
        0xe4, 0x3a, 0x28, 0xf2, 0x9b, 0x84, 0x1a, 0x28, 0xae, 0x80, 0xf3, 0x6c, 0xfc, 0x21, 0x39,
        0x4a, 0xd7, 0x7c, 0x16, 0x7c, 0x13, 0x23, 0xad, 0x55, 0x5d, 0xce, 0x33, 0xb2, 0xa3, 0x74,
        0x50, 0xd3, 0xe6, 0x21, 0x19, 0xc9, 0x17, 0x4b, 0x34, 0x4a, 0xec, 0x13, 0xc1, 0x0f, 0x57,
        0xda, 0x57, 0xf6, 0xb2, 0xd0, 0x48, 0x9c, 0x81, 0xfc, 0x04, 0xca, 0xd2, 0xde, 0x93, 0xb3,
        0x33, 0xfe, 0x1a, 0xef, 0x23, 0x9f, 0x9c, 0xc0, 0xc5, 0xe7, 0xce, 0xf9, 0xff, 0x17, 0xc5,
        0x11, 0x89, 0xd9, 0x08, 0x14, 0xf4, 0x1e, 0x4c, 0x76, 0x86, 0x47, 0x88, 0xc9, 0x64, 0x2a,
        0x7b, 0x6a, 0x85, 0xda, 0x0f, 0x44, 0x3e, 0x76, 0xb3, 0xfa, 0xa6, 0x4f, 0xb8, 0x96, 0x58,
        0xc1, 0x10, 0xd0, 0xee, 0x26, 0x7c, 0x3f, 0xa1, 0xdc, 0xb2, 0x71, 0xd4, 0x19, 0xb9, 0x42,
        0x5b, 0xf7, 0x52, 0x49, 0x3d, 0xc0, 0x52, 0x7a, 0x4e, 0xd8, 0x9a, 0x24, 0xdb, 0xf5, 0xf9,
        0x2f, 0x50, 0x86, 0xd7, 0x26, 0xf5, 0xa5, 0xf2, 0x24, 0x42, 0xf1, 0x96, 0x97, 0xc6, 0xeb,
        0xe0, 0xdf, 0x77, 0x92, 0xf0, 0x28, 0x44, 0x62, 0x51, 0x43, 0x91, 0xed, 0xfd, 0x90, 0xb3,
        0x5d, 0x9a, 0x44, 0x0d, 0x67, 0x7e, 0xbb, 0xa3, 0x74, 0xaf, 0xe8, 0x1b, 0x14, 0x14, 0x73,
        0xb6, 0x56, 0xe3, 0x7c, 0x75, 0x1a, 0x4d, 0x1c, 0xb1, 0x3c, 0x39, 0x1f, 0x4c, 0x7f, 0x94,
        0xc6, 0x70, 0xc8, 0xe3, 0x80, 0xc3, 0x6f, 0x6b, 0x1f, 0xbc, 0xc3, 0x76, 0x40, 0xa2, 0xb2,
        0xc4, 0xcd, 0x54, 0x4f, 0x22, 0x8c, 0x9b, 0x7f, 0x7e, 0xe8, 0xeb, 0x72, 0x07, 0x75, 0xf5,
        0x5f, 0x02, 0xc0, 0x24, 0x2a, 0x68, 0xa9, 0xb7, 0x6d, 0xa1, 0x71, 0x8f, 0x2a, 0x97, 0xd5,
        0x3e, 0x47, 0x69, 0x75, 0x8e, 0x51, 0xea, 0x27, 0x08, 0x88, 0xa2, 0x01, 0x23, 0x23, 0xf1,
        0x58, 0x20, 0x69, 0x8a, 0xd6, 0x53, 0xe5, 0x42, 0x91, 0xbe, 0x06, 0x90, 0xbc, 0x1a, 0x2f,
        0x82, 0x0c, 0x9d, 0x56, 0x2d, 0x8d, 0x4f, 0x39, 0x55, 0x62, 0xb3, 0x62, 0x5e, 0x34, 0x0b,
        0x7c, 0x3d, 0x05, 0x68, 0xba, 0xb0, 0x70, 0x40, 0x79, 0xba, 0xd5, 0x4d, 0x93, 0x22, 0xe0,
        0x10, 0xd2, 0xf8, 0xe7, 0x0a, 0x70, 0x01, 0x7a, 0x53, 0x64, 0x28, 0xbd, 0xdf, 0xd8, 0xfb,
        0xbd, 0x17, 0x00, 0xbf, 0x03, 0xaa, 0x61, 0xaa, 0x1e, 0xac, 0x58, 0xaf, 0xdd, 0x14, 0x0e,
        0x2b, 0x8c, 0xe4, 0xe7, 0x6c, 0x41, 0x3f, 0x75, 0xa6, 0x63, 0x57, 0x99, 0x72, 0x1c, 0x5e,
        0xa2, 0x2b, 0x7a, 0xe2, 0xe8, 0xad, 0xdd, 0xff, 0x8b, 0x64, 0xe5, 0x49, 0x3b, 0x6c, 0x35,
        0xc1, 0x19, 0xda, 0x1f, 0x46, 0xe1, 0x3f, 0x30, 0xfb, 0x7a, 0xdb, 0xd8, 0xc6, 0x03, 0x38,
        0xd6, 0x20, 0xca, 0x51, 0xb2, 0x60, 0xf4, 0xd0, 0x17, 0x86, 0x4a, 0x2c, 0x91, 0x06, 0x53,
        0x8d, 0x7e, 0x09, 0x02, 0x31, 0x42, 0x31, 0x62, 0xc8, 0x9b, 0xd2, 0xf3, 0x81, 0x4b, 0x89,
        0x2f, 0x48, 0x77, 0x66, 0x0b, 0x31, 0xbb, 0x5c, 0x02, 0xb5, 0x7b, 0x9b, 0xd6, 0xa6, 0x88,
        0xc5, 0x77, 0xe1, 0x55, 0xc7, 0xa5, 0x7b, 0x18, 0x23, 0x5c, 0x29, 0x87, 0x9d, 0x42, 0x48,
        0x82, 0xce, 0xa8, 0x85, 0x39, 0x98, 0xd7, 0x0b, 0xce, 0x1f, 0x10, 0x07, 0x64, 0xc1, 0xf5,
        0xa4, 0x85, 0x0e, 0x5f, 0xb8, 0xd2, 0x00, 0x17, 0xaf, 0x39, 0xba, 0x3b, 0xd3, 0x98, 0xed,
        0xdc, 0xd7, 0xb2, 0x1c, 0xb1, 0x51, 0xe2, 0x8c, 0x5a, 0xc4, 0xf6, 0xc2, 0x2d, 0x0f, 0x31,
        0xa8, 0x10, 0x63, 0xdf, 0x4a, 0x94, 0x6e, 0xde, 0xe2, 0x42, 0x6b, 0x7c, 0xe9, 0x36, 0x30,
        0x82, 0xa3, 0xd5, 0xf3, 0xf1, 0xa3, 0x1d, 0xc0, 0x38, 0xaf, 0x16, 0x0f, 0x61, 0x66, 0x5a,
        0xd6, 0x6b, 0xb5, 0x30, 0x7b, 0x28, 0x27, 0xa8, 0xc9, 0x15, 0xec, 0xdf, 0x3b, 0x25, 0xd8,
        0xd9, 0x9a, 0x23, 0xd5, 0x24, 0x48, 0x97, 0xe5, 0x38, 0xf3, 0x5d, 0x86, 0xf9, 0xb1, 0xfe,
        0x57, 0xae, 0xc0, 0x27, 0x94, 0x5d, 0xea, 0xa2, 0x36, 0xd4, 0x9f, 0xc6, 0x55, 0x08, 0xe6,
        0xee, 0xbc, 0xeb, 0x49, 0x70, 0x54, 0x15, 0xde, 0x00, 0x21, 0x76, 0x49, 0xca, 0xd6, 0xd8,
        0x94, 0xac, 0xa4, 0x7d, 0x76, 0x31, 0x27, 0x27, 0x6c, 0x95, 0x2b, 0xf3, 0x7c, 0x39, 0x5d,
        0xd6, 0x83, 0x76, 0xbf, 0xb5, 0x1d, 0x10, 0x27, 0x73, 0xc4, 0xf8, 0x9d, 0xa2, 0x70, 0x37,
        0x79, 0xfe, 0x53, 0x62, 0x5d, 0xa1, 0xf3, 0x17, 0xf8, 0xf5, 0xcc, 0xce, 0x90, 0x8f, 0xdd,
        0xf0, 0x7f, 0x51, 0x75, 0xb4, 0x1d, 0x72, 0xbd, 0x26, 0xc5, 0x38, 0x9e, 0xfa, 0xfa, 0xc5,
        0xdc, 0xcb, 0x99, 0xee, 0x7d, 0xee, 0x76, 0xe8, 0x34, 0xf4, 0xf4, 0x12, 0xb1, 0xa2, 0x05,
        0x7a, 0x5d, 0x0b, 0x12, 0x74, 0x9a, 0xf9, 0x7a, 0xb7, 0x52, 0x8f, 0x66, 0xee, 0x89, 0xbd,
        0xa6, 0x24, 0x0f, 0x81, 0x11, 0x27, 0x33, 0xbc, 0xfb, 0x70, 0x53, 0x6d, 0x84, 0xfd, 0x15,
        0x23, 0x81, 0x46, 0xc9, 0x1b, 0xd9, 0x60, 0x5e, 0xb5, 0xdb, 0x48, 0xab, 0x51, 0x1c, 0x3b,
        0xb1, 0x33, 0x36, 0x50, 0xe4, 0xa3, 0x05, 0xb6, 0x7a, 0x0d, 0xb6, 0x83, 0x10, 0x5a, 0x81,
        0x6d, 0xa8, 0x75, 0x1d, 0xea, 0xc4, 0x6d, 0x7c, 0x9b, 0xb6, 0xeb, 0x03, 0x7b, 0xca, 0xf5,
        0x49, 0x3c, 0x43, 0x51, 0x2f, 0x64, 0xd5, 0x66, 0x57, 0xed, 0x1b, 0x44, 0x43, 0x54, 0xc7,
        0xaa, 0xea, 0x1b, 0xc3, 0x5f, 0x28, 0x5c, 0xc7, 0x05, 0x49, 0x2a, 0x67, 0x0d, 0xd9, 0x09,
        0xf5, 0x1e, 0x72, 0xc1, 0xe5, 0x22, 0xca, 0x70, 0xfd, 0x5a, 0x26, 0x92, 0xb7, 0xe0, 0xc8,
        0x20, 0xe6, 0xb3, 0x6a, 0x18, 0x36, 0x51, 0xc9, 0x3e, 0xac, 0xd6, 0xdc, 0x00, 0x00, 0x05,
        0x14, 0x02, 0x01, 0xd0, 0x29, 0x4b, 0xe1, 0x0c, 0x61, 0x02, 0x15, 0x49, 0xc0, 0xb9, 0x82,
        0x24, 0x93, 0xbc, 0x83, 0x2d, 0xaf, 0x4d, 0xff, 0xff, 0xd9, 0xb8, 0x23, 0x4a, 0xd3, 0x9e,
        0x2a, 0x21, 0xfc, 0x46, 0xa2, 0x49, 0x66, 0x4c, 0x02, 0xc1, 0xce, 0x85, 0xe9, 0x70, 0x74,
        0xbb, 0x4b, 0xd4, 0x99, 0x33, 0x61, 0xd2, 0x33, 0xb2, 0x99, 0xfc, 0x1b, 0x31, 0x37, 0x01,
        0x87, 0x3e, 0x54, 0xe4, 0xde, 0xa8, 0xf8, 0x8a, 0x1c, 0xd3, 0xe0, 0x29, 0x49, 0x5f, 0x65,
        0xe9, 0x01, 0x64, 0xe3, 0x1b, 0x0d, 0xfc, 0xb4, 0x07, 0x28, 0xdb, 0x57, 0x1b, 0xf0, 0x76,
        0xeb, 0xe7, 0xea, 0x55, 0x87, 0x82, 0x32, 0xf3, 0xb4, 0x1e, 0xcd, 0x7e, 0x2a, 0x54, 0x87,
        0xc3, 0xad, 0x92, 0xe5, 0x1b, 0x4d, 0x27, 0x15, 0xac, 0xab, 0xb9, 0x07, 0xd7, 0x63, 0xcb,
        0x5f, 0x8f, 0x9f, 0x7b, 0x0d, 0x6e, 0x6e, 0x4f, 0x3c, 0x91, 0xdc, 0x17, 0xf8, 0xe7, 0x7c,
        0x37, 0x83, 0x0a, 0x7d, 0xde, 0x41, 0x61, 0xe7, 0x1d, 0x8a, 0xfc, 0x85, 0x00, 0xbe, 0x76,
        0x74, 0x69, 0xc1, 0x84, 0x97, 0x6b, 0xc1, 0x92, 0x6c, 0x30, 0x89, 0x59, 0x8d, 0xd2, 0xc8,
        0x7a, 0x92, 0x25, 0x84, 0x57, 0xf4, 0x16, 0x9e, 0x69, 0x85, 0x1d, 0x71, 0x6d, 0x0e, 0x47,
        0xb4, 0x09, 0x9b, 0xb3, 0x8d, 0x7c, 0xa9, 0xab, 0x8f, 0xd6, 0xd1, 0x8f, 0xb6, 0x5a, 0x44,
        0x1e, 0x5d, 0x39, 0x66, 0x4b, 0xe0, 0xaa, 0x55, 0x7f, 0x2f, 0xba, 0x64, 0x29, 0x91, 0x4b,
        0xd5, 0x20, 0xab, 0xe3, 0xa4, 0xc6, 0xbf, 0x09, 0x0e, 0x62, 0xef, 0xbe, 0x90, 0xc8, 0xb4,
        0x1d, 0xc9, 0xe4, 0x1b, 0x70, 0x25, 0x76, 0x0e, 0x16, 0x0c, 0xe3, 0x3e, 0x13, 0x53, 0x7c,
        0x9a, 0x64, 0xad, 0xbe, 0xa6, 0xad, 0xf9, 0x5f, 0xe3, 0xf8, 0x73, 0xe3, 0x20, 0x42, 0xdb,
        0x3c, 0xec, 0x09, 0x05, 0xa8, 0x04, 0x8d, 0x4f, 0x5a, 0x15, 0x9c, 0x52, 0x8c, 0xce, 0x16,
        0xbb, 0xfb, 0x18, 0xc8, 0xd5, 0xc3, 0x0b, 0xcc, 0xbf, 0xff, 0xc5, 0x26, 0x1c, 0x8f, 0x4e,
        0x8b, 0xf6, 0x1f, 0xa9, 0x4f, 0x14, 0xe0, 0xbd, 0xa5, 0xeb, 0x88, 0x8e, 0xf0, 0x4e, 0xf8,
        0x69, 0x82, 0xcd, 0x00, 0xcb, 0x0c, 0xa3, 0xb5, 0x55, 0x54, 0xa0, 0x8f, 0x5d, 0xb7, 0x34,
        0x48, 0xc5, 0xb0, 0x55, 0xdc, 0xe4, 0xe6, 0x0c, 0x56, 0x2b, 0x97, 0xa0, 0x1e, 0x8c, 0x19,
        0x7c, 0x02, 0xf4, 0xaf, 0x2e, 0xa8, 0x67, 0x52, 0x3e, 0x4e, 0xb1, 0x8d, 0x70, 0x81, 0x80,
        0xa3, 0x9c, 0x08, 0xc8, 0xd5, 0xdb, 0x59, 0x52, 0xee, 0xd4, 0xdd, 0xd0, 0x95, 0x5c, 0x89,
        0x43, 0x5d, 0xf9, 0x50, 0xda, 0x73, 0x21, 0x18, 0x20, 0xb3, 0x1f, 0x00, 0x56, 0xd8, 0x26,
        0x55, 0x70, 0x7a, 0x14, 0xc0, 0x20, 0xc1, 0xc7, 0x1e, 0xea, 0x98, 0x51, 0xd1, 0xa7, 0x19,
        0x7c, 0x99, 0xfa, 0x44, 0xf1, 0xfb, 0xd5, 0xe3, 0x55, 0xcf, 0xcf, 0x4e, 0x1a, 0xba, 0x95,
        0x08, 0x38, 0x43, 0x4a, 0x0f, 0x74, 0x50, 0x03, 0x2f, 0x80, 0x95, 0x7e, 0x73, 0x25, 0xa2,
        0x89, 0xd1, 0xb1, 0x7a, 0x7d, 0x2c, 0xc3, 0xef, 0x56, 0xcd, 0x2b, 0x31, 0xfc, 0xca, 0x79,
        0x06, 0xa0, 0xf1, 0xa8, 0xa7, 0xeb, 0xf5, 0xe0, 0xee, 0xb8, 0x41, 0x40, 0x9f, 0x14, 0x66,
        0x9b, 0x80, 0xde, 0x53, 0x3b, 0x87, 0x5b, 0x3b, 0x58, 0xb8, 0xa4, 0xf7, 0x25, 0x66, 0x6d,
        0x3e, 0x7a, 0xed, 0x35, 0xb0, 0x57, 0xb3, 0x1a, 0x9a, 0x3f, 0xf1, 0xda, 0xea, 0xd9, 0x27,
        0x6a, 0x58, 0x80, 0xd5, 0x27, 0xdf, 0x79, 0x07, 0x60, 0x1f, 0x11, 0xfd, 0xf4, 0x97, 0xd3,
        0x59, 0xd8, 0x30, 0x6b, 0x94, 0x73, 0xac, 0x22, 0x90, 0xe0, 0x27, 0x21, 0xab, 0xb5, 0xf7,
        0x5d, 0x04, 0xa1, 0xdd, 0xec, 0xdb, 0x63, 0x9e, 0x9a, 0xdc, 0xf4, 0x41, 0xa3, 0xe9, 0x56,
        0xbe, 0x87, 0xe2, 0x23, 0xe2, 0x2e, 0x75, 0xa3, 0x57, 0x3b, 0xeb, 0xcd, 0xd7, 0x57, 0x4c,
        0xa5, 0x40, 0x35, 0xbe, 0x68, 0x46, 0x66, 0x56, 0x56, 0x93, 0x04, 0xbe, 0x84, 0xd4, 0x7f,
        0x3c, 0x91, 0xcb, 0x32, 0x9b, 0xc8, 0x3a, 0xb6, 0xd1, 0xd6, 0x03, 0x0d, 0x77, 0x32, 0x47,
        0xb1, 0xf4, 0x39, 0x05, 0xa3, 0x56, 0x6e, 0x76, 0x33, 0x79, 0x86, 0x63, 0x28, 0xdc, 0x0a,
        0x97, 0x62, 0x87, 0x81, 0xb7, 0x2d, 0xb7, 0x6a, 0x7f, 0x58, 0x3b, 0x3b, 0xf8, 0x99, 0xec,
        0x0f, 0xf0, 0x76, 0x64, 0xf2, 0xac, 0x75, 0x88, 0x47, 0x67, 0xbb, 0xc4, 0xf6, 0x84, 0x01,
        0x52, 0x2d, 0xa0, 0x4a, 0x4f, 0xce, 0x6b, 0x12, 0xcd, 0x12, 0xf3, 0x34, 0x4a, 0x92, 0x8f,
        0x49, 0xef, 0xbf, 0x41, 0x7a, 0x09, 0xde, 0x11, 0x73, 0x72, 0x7f, 0x96, 0xe5, 0xf0, 0x56,
        0x17, 0x27, 0x60, 0xf7, 0x6d, 0x85, 0xd1, 0xe2, 0xa9, 0xb3, 0x37, 0x66, 0x7d, 0xd2, 0xe1,
        0x80, 0x10, 0x04, 0x1f, 0x9d, 0x5f, 0x4c, 0x89, 0x14, 0x28, 0xac, 0x68, 0x80, 0x45, 0xff,
        0x70, 0x03, 0x41, 0xff, 0xfe, 0x0e, 0xff, 0xe0, 0x7a, 0xb2, 0x71, 0xe5, 0xf8, 0xa9, 0x14,
        0x99, 0xfb, 0xb8, 0x27, 0x65, 0x29, 0xb1, 0x0a, 0x20, 0x9b, 0x01, 0x41, 0xcf, 0xc0, 0x66,
        0x82, 0x3a, 0xfa, 0x88, 0x3e, 0x54, 0x16, 0x05, 0x87, 0x06, 0xde, 0x93, 0x8d, 0x93, 0xcf,
        0xcb, 0x98, 0xc4, 0x56, 0x4f, 0xfa, 0x16, 0x32, 0x71, 0xdb, 0xe2, 0x81, 0x72, 0xf3, 0x23,
        0xe1, 0x28, 0xa8, 0x94, 0xbb, 0x2a, 0x96, 0x74, 0xea, 0x6e, 0x6d, 0x1b, 0x6f, 0xa7, 0x19,
        0xe2, 0x7b, 0x2e, 0xe2, 0xea, 0x54, 0x30, 0x3e, 0x9a, 0xa8, 0xc5, 0x3b, 0xcd, 0x51, 0xdf,
        0xf2, 0x79, 0x13, 0x4c, 0xae, 0x9e, 0x41, 0xb1, 0x17, 0x47, 0x1a, 0x4e, 0x63, 0x7f, 0x12,
        0x10, 0x1b, 0x63, 0x1d, 0x11, 0xf3, 0xca, 0x2c, 0xff, 0xb2, 0xa0, 0x54, 0xa3, 0x5f, 0xbf,
        0x54, 0xf3, 0xcc, 0xa5, 0xf3, 0xf0, 0xc5, 0x48, 0xf8, 0xbe, 0x02, 0x88, 0x0f, 0x23, 0xad,
        0x77, 0x04, 0x0a, 0xdc, 0xfc, 0xbd, 0x10, 0x1c, 0x53, 0x7d, 0x2e, 0x92, 0xb2, 0x96, 0xbd,
        0x9e, 0xbc, 0x5e, 0x3f, 0x2b, 0xc0, 0x94, 0xc3, 0x07, 0xc0, 0x3c, 0xdd, 0x42, 0x1d, 0x80,
        0xb3, 0x05, 0x1a, 0xff, 0x3b, 0xc4, 0xdd, 0x85, 0xd0, 0xec, 0xca, 0x48, 0x73, 0x67, 0x00,
        0xf0, 0xd4, 0x86, 0x53, 0xdd, 0xef, 0x4a, 0x97, 0x4d, 0x90, 0x0e, 0x26, 0x1f, 0x0e, 0x66,
        0x79, 0x99, 0xd6, 0xc8, 0x4a, 0xf2, 0x07, 0xe1, 0xfd, 0x7e, 0x92, 0xbf, 0x74, 0xe5, 0x71,
        0xcb, 0x6a, 0x13, 0x7e, 0x65, 0xb4, 0x53, 0x0f, 0x03, 0xfe, 0xcf, 0x20, 0xd3, 0xd0, 0xe3,
        0x1e, 0x0e, 0x54, 0xcc, 0xe8, 0x6d, 0xa3, 0xbf, 0xcd, 0xdc, 0xb7, 0xf9, 0x5c, 0xe6, 0xb9,
        0x82, 0xc1, 0xb4, 0xf9, 0xbf, 0x28, 0xb2, 0x20, 0x23, 0x37, 0xbb, 0xd8, 0x07, 0xb2, 0x08,
        0x1a, 0x4d, 0x7b, 0xed, 0x31, 0x48, 0x55, 0x91, 0x2a, 0x06, 0x1c, 0x9f, 0x38, 0x97, 0x24,
        0xf9, 0xad, 0x19, 0x7a, 0x6e, 0x8f, 0x18, 0x4b, 0x24, 0xb2, 0x3b, 0xe1, 0xee, 0xb2, 0xd2,
        0x14, 0x39, 0x74, 0x48, 0x49, 0xbb, 0x62, 0x3d, 0x9c, 0x70, 0x50, 0x3b, 0x6f, 0x95, 0x8d,
        0xb7, 0xfc, 0x57, 0x14, 0x16, 0x63, 0xb3, 0xd5, 0x69, 0x76, 0xbb, 0x77, 0x90, 0x05, 0x2e,
        0x69, 0x8f, 0xb4, 0x2f, 0x3a, 0xc0, 0x03, 0x30, 0x4e, 0x17, 0x0f, 0x1d, 0x81, 0x09, 0x5a,
        0x19, 0x5e, 0x52, 0x93, 0xff, 0x3b, 0xc5, 0xcb, 0x4e, 0x53, 0x13, 0xe7, 0xd5, 0xe9, 0x9b,
        0x8b, 0xf2, 0x5c, 0xd1, 0x92, 0xa1, 0xb2, 0xc8, 0xf4, 0xab, 0x36, 0x6e, 0x10, 0xe5, 0x7e,
        0xc7, 0x64, 0xcb, 0xf3, 0x9d, 0x9d, 0x95, 0x3e, 0x51, 0x27, 0x68, 0x96, 0xcc, 0x91, 0x8d,
        0x5f, 0x12, 0xe5, 0xf4, 0xfb, 0x08, 0x95, 0x7d, 0xd9, 0x6f, 0x83, 0x58, 0x87, 0x17, 0xfd,
        0x8c, 0xf3, 0x75, 0x61, 0xac, 0xc7, 0xdb, 0xa7, 0x77, 0xac, 0x12, 0x08, 0x13, 0xbf, 0x7e,
        0x40, 0x58, 0x9c, 0xb0, 0x51, 0x05, 0x37, 0xb4, 0x24, 0x54, 0xbe, 0x1f, 0xd8, 0x8d, 0x20,
        0x66, 0x36, 0x93, 0x94, 0x06, 0xc6, 0xa6, 0x97, 0xc5, 0xfd, 0xd1, 0x3d, 0x07, 0x7f, 0xd6,
        0xd5, 0x66, 0xc7, 0xca, 0x03, 0x2d, 0xd6, 0x3f, 0x3a, 0x80, 0x15, 0xf9, 0x1c, 0x61, 0xd2,
        0x06, 0xcd, 0x74, 0x81, 0xae, 0x0c, 0xae, 0x1e, 0x13, 0x6a, 0xdb, 0x88, 0x7f, 0x08, 0x40,
        0x99, 0x24, 0x34, 0x3f, 0x6d, 0x67, 0xf0, 0x45, 0xfc, 0xa6, 0xf8, 0xaf, 0x4d, 0x01, 0xb0,
        0x4c, 0x3e, 0x1a, 0xd2, 0x97, 0xdc, 0x30, 0xa3, 0x07, 0xca, 0xb8, 0x68, 0x92, 0x12, 0xe5,
        0x75, 0x6c, 0x01, 0x64, 0x81, 0x76, 0x70, 0x6c, 0x34, 0x4e, 0x72, 0xaa, 0xa0, 0x15, 0xf4,
        0xcf, 0x98, 0x9c, 0x6a, 0x53, 0x36, 0x10, 0xcc, 0x2a, 0x4d, 0x68, 0x71, 0xb7, 0x83, 0x2b,
        0x59, 0x0c, 0xc6, 0x54, 0x3d, 0x90, 0xb6, 0x23, 0x85, 0xb5, 0xb6, 0x61, 0x0b, 0xfb, 0xd2,
        0x5f, 0xea, 0xb3, 0xd3, 0x94, 0x42, 0x2c, 0xe4, 0xf3, 0xdb, 0xea, 0xe4, 0x29, 0x27, 0x18,
        0x45, 0x0e, 0x47, 0x07, 0x4e, 0x4f, 0xb0, 0x51, 0xcc, 0x3f, 0xfe, 0xbb, 0x09, 0x72, 0x37,
        0xf9, 0xce, 0xcb, 0x59, 0xbb, 0x58, 0xdf, 0x89, 0xb1, 0x1d, 0xe0, 0xd9, 0x3b, 0xa3, 0xda,
        0xed, 0x6c, 0x0c, 0xda, 0xf2, 0x5b, 0xd7, 0xd9, 0x11, 0x3f, 0x50, 0x2a, 0x16, 0x6f, 0x24,
        0x8f, 0xc2, 0x89, 0xeb, 0x0d, 0x4d, 0x5d, 0xe3, 0x11, 0x08, 0x2f, 0x9f, 0x2f, 0x28, 0x23,
        0x55, 0xfd, 0xbd, 0xbf, 0xcc, 0x23, 0xa4, 0x18, 0x93, 0x97, 0xbd, 0x00, 0x00, 0x01, 0x0f,
        0x02, 0x01, 0xe0, 0x64, 0x9d, 0x78, 0x10, 0xc1, 0x84, 0x88, 0x44, 0x6c, 0xfc, 0xbf, 0xc8,
        0xfb, 0x82, 0xbe, 0xff, 0x8d, 0xc7, 0xfe, 0xcc, 0xea, 0xe0, 0xe6, 0x11, 0x3f, 0x39, 0xbb,
        0x7b, 0x73, 0x90, 0xc2, 0x38, 0xcd, 0xb7, 0x2d, 0x1a, 0xf1, 0x6a, 0x63, 0x5b, 0x19, 0x1a,
        0xe9, 0xbe, 0xd3, 0x4f, 0x94, 0xa2, 0x16, 0x53, 0x97, 0xa5, 0x8e, 0xb2, 0xe0, 0x1f, 0xb3,
        0x11, 0xfe, 0x2f, 0xb1, 0x7a, 0x3c, 0xbd, 0x17, 0x77, 0xcf, 0x82, 0x24, 0xde, 0x6a, 0xc0,
        0x15, 0xf2, 0xdc, 0x17, 0x44, 0x38, 0xcc, 0x8c, 0x89, 0x70, 0x45, 0x1c, 0x55, 0x64, 0xac,
        0xb8, 0x7c, 0x9f, 0xd1, 0xd8, 0x8f, 0xff, 0x0c, 0x1b, 0x4f, 0xef, 0x68, 0x6c, 0x17, 0x14,
        0xb6, 0xfd, 0x24, 0x84, 0x11, 0x00, 0xc0, 0xcd, 0xc1, 0x6f, 0x9a, 0x08, 0x4f, 0xdc, 0x16,
        0x09, 0x9c, 0x8a, 0xe5, 0xef, 0x1b, 0xbb, 0x4e, 0xe9, 0x7d, 0x9c, 0x1d, 0xa5, 0x48, 0x5e,
        0x4c, 0x7e, 0x25, 0x80, 0xd9, 0xec, 0xae, 0xd3, 0x8f, 0xf1, 0x69, 0x84, 0xc2, 0xda, 0x8d,
        0x5b, 0x70, 0xf0, 0x28, 0x9a, 0xff, 0xff, 0xfb, 0x60, 0x9c, 0x3f, 0xe6, 0x34, 0x7f, 0xff,
        0xf4, 0x64, 0xc3, 0x69, 0xa4, 0x9d, 0xeb, 0xd2, 0x1b, 0x9c, 0x80, 0x7c, 0x85, 0x6f, 0x6f,
        0x9a, 0x39, 0xe1, 0x7f, 0xb9, 0x5b, 0xb0, 0xd1, 0x72, 0x28, 0x62, 0x46, 0x4d, 0xd7, 0x23,
        0xff, 0xca, 0xd9, 0x55, 0x1e, 0x90, 0x9e, 0x66, 0x60, 0xb1, 0x87, 0x22, 0x0f, 0xee, 0xc6,
        0x79, 0x20, 0x1b, 0x44, 0xa0, 0xf4, 0xbc, 0x74, 0x38, 0x9a, 0x45, 0x29, 0xe0, 0x02, 0x94,
        0xca, 0x64, 0x8d, 0xe7, 0xb2, 0x6c, 0x6b, 0x88, 0x2b, 0x23, 0xdd, 0xc3, 0xab, 0x02, 0x97,
        0x87, 0xc3, 0xac, 0xa5, 0x59, 0xb4, 0x0f, 0xba, 0x30, 0x82, 0x11, 0x31, 0x49, 0x25, 0xf9,
        0xcd, 0xc9, 0xfc, 0x22, 0x3f, 0xf7, 0x91, 0x3d, 0x47, 0xc1, 0xdb, 0x23, 0xb2, 0xb0, 0xf9,
        0x4c, 0x00, 0x00, 0x00, 0xf4, 0x00, 0x01, 0xe0, 0x24, 0xf5, 0x5f, 0xa2, 0x21, 0x80, 0xc2,
        0x94, 0x22, 0x92, 0xf4, 0xf3, 0x1f, 0x78, 0x89, 0x80, 0x3d, 0x74, 0xdc, 0x74, 0xa7, 0x64,
        0x3f, 0x52, 0x26, 0x55, 0x47, 0xe1, 0xa0, 0x4a, 0x93, 0xff, 0xc1, 0x73, 0x5e, 0x62, 0xc8,
        0xb1, 0x77, 0x3d, 0xfb, 0x14, 0x37, 0x3a, 0x37, 0xb5, 0x6a, 0x02, 0xf3, 0xaa, 0xd7, 0xe9,
        0xd6, 0x5e, 0x6a, 0xfa, 0x8b, 0x16, 0x0e, 0xbe, 0x86, 0x0a, 0x03, 0xde, 0xa0, 0xa4, 0x5e,
        0x51, 0xd1, 0xfe, 0x95, 0xbd, 0x6d, 0x59, 0xd3, 0x5e, 0x63, 0x1e, 0x72, 0xfc, 0xd3, 0xcf,
        0xb1, 0x68, 0x6f, 0x31, 0xaa, 0xc3, 0x71, 0xa6, 0x91, 0xa3, 0xd5, 0x86, 0x35, 0x14, 0xe0,
        0xbe, 0x70, 0x7b, 0x8c, 0x1c, 0x44, 0x86, 0x66, 0x24, 0x5e, 0xfe, 0xb6, 0xd3, 0x7c, 0x5e,
        0x8f, 0xb3, 0xfe, 0x63, 0x7d, 0xca, 0x05, 0xaf, 0x60, 0x9e, 0x05, 0x41, 0x21, 0xb4, 0xa0,
        0x66, 0x07, 0x43, 0x03, 0xe5, 0x96, 0x18, 0xca, 0xa4, 0x86, 0xdc, 0xd3, 0x48, 0x28, 0xfc,
        0xfd, 0x30, 0x92, 0x5b, 0xb8, 0x3c, 0xb0, 0xfd, 0x47, 0xd2, 0xe3, 0x49, 0x5d, 0xef, 0x61,
        0xe9, 0xb9, 0xc5, 0x27, 0x35, 0xe3, 0xb4, 0x48, 0x06, 0x90, 0xf3, 0x95, 0x73, 0xe7, 0x50,
        0x71, 0x6c, 0x8a, 0x8f, 0x3f, 0xff, 0xe6, 0xff, 0xff, 0xff, 0xff, 0x2d, 0x27, 0x95, 0xac,
        0xb5, 0x69, 0xaf, 0xca, 0xfc, 0xef, 0xb8, 0x94, 0x77, 0x64, 0x0c, 0x61, 0x44, 0xb5, 0xa9,
        0x0c, 0xf6, 0x0d, 0xa1, 0xbd, 0xd1, 0x9f, 0x8a, 0x06, 0x88, 0xb8, 0xd1, 0x8e, 0xf2, 0x6c,
        0xbb, 0x40, 0xde, 0x89, 0x87, 0xbd, 0x2f, 0xe9, 0xc8, 0xac, 0x67, 0x0b, 0xdc, 0x8c, 0xf5,
        0x16, 0x67, 0xae, 0xe3, 0x8a, 0x53, 0x78, 0x4a, 0xc0, 0x00, 0x00, 0x00, 0x99, 0x00, 0x01,
        0xe0, 0x44, 0xd7, 0x5f, 0xa2, 0x21, 0x80, 0xc2, 0x84, 0x7e, 0xd0, 0xfe, 0x13, 0xb7, 0x3f,
        0xff, 0x6e, 0xd7, 0xff, 0x6e, 0x55, 0x32, 0x17, 0x30, 0xde, 0x48, 0x01, 0x2c, 0x7e, 0xd2,
        0xb8, 0x23, 0x1b, 0xa5, 0x9f, 0x4b, 0x98, 0x30, 0x42, 0x99, 0xa8, 0x39, 0x33, 0x00, 0x1a,
        0x5a, 0x81, 0xe1, 0x73, 0x52, 0xb6, 0x35, 0x6d, 0x29, 0x39, 0xd3, 0xfd, 0xa4, 0x71, 0xc4,
        0x3b, 0x79, 0xb1, 0xbc, 0x86, 0xa8, 0xd3, 0x5e, 0x05, 0x40, 0x34, 0x5d, 0x50, 0x96, 0x6b,
        0x01, 0x4f, 0x5f, 0x1a, 0x89, 0xe2, 0x22, 0x45, 0xe4, 0xb7, 0xb2, 0x8b, 0x4e, 0x9a, 0x36,
        0xdd, 0x66, 0x87, 0x7d, 0x34, 0xdf, 0x58, 0x19, 0x36, 0xc9, 0xdd, 0x00, 0xcf, 0x2e, 0x11,
        0xed, 0x91, 0x7e, 0x53, 0xa7, 0x6e, 0x16, 0xca, 0x87, 0x9d, 0xb7, 0xa6, 0x53, 0xc9, 0xc4,
        0xab, 0x44, 0x16, 0x6e, 0x32, 0x0a, 0x59, 0xea, 0x5d, 0x50, 0x74, 0xa6, 0xa7, 0x6c, 0x1d,
        0x47, 0xb0, 0xfb, 0xe1, 0xc5, 0xbc, 0x14, 0xbb, 0x82, 0xf1, 0xcb, 0xc6, 0xdc, 0x45, 0x99,
        0x48, 0x00, 0x00, 0x00, 0xcd, 0x00, 0x01, 0xe0, 0x86, 0xb7, 0xfd, 0x41, 0x0c, 0x06, 0x14,
        0xa1, 0x12, 0x30, 0xfe, 0x12, 0x01, 0x8a, 0x03, 0x4c, 0xaa, 0xff, 0xe4, 0xc1, 0xff, 0x3e,
        0x0b, 0xb4, 0xdb, 0xda, 0xc7, 0x3f, 0x4b, 0xf4, 0x5c, 0x28, 0xd6, 0x8c, 0x33, 0xbf, 0x69,
        0xdc, 0x8a, 0xa8, 0xef, 0x41, 0x2c, 0x6f, 0x36, 0xf2, 0x2b, 0x66, 0xdc, 0x28, 0x36, 0xe8,
        0xce, 0x23, 0xd9, 0x8b, 0xb9, 0x7e, 0x70, 0xb4, 0x35, 0x5e, 0x7e, 0x1b, 0x18, 0x8f, 0x35,
        0x48, 0x6d, 0x35, 0xf4, 0x78, 0x80, 0xd8, 0x2e, 0x08, 0xe6, 0x3f, 0x25, 0x28, 0x48, 0x47,
        0xec, 0xc9, 0x0b, 0x33, 0xd7, 0x5f, 0xd6, 0x12, 0x3b, 0x1a, 0x75, 0x3c, 0x0e, 0xd8, 0x3b,
        0x48, 0xca, 0x34, 0xb6, 0x8c, 0xa7, 0xeb, 0x23, 0xf6, 0x5d, 0xb0, 0x04, 0x74, 0x81, 0x87,
        0xc5, 0xde, 0x12, 0xfa, 0xd6, 0x53, 0xed, 0x80, 0xd1, 0x4d, 0xc2, 0x62, 0x6e, 0xbc, 0x8e,
        0x77, 0x57, 0x45, 0xa0, 0x4e, 0x14, 0xc2, 0xcc, 0xa5, 0xef, 0x58, 0x62, 0xf8, 0x3e, 0x4f,
        0xac, 0x87, 0xf3, 0x3f, 0x8c, 0x66, 0x2b, 0xc5, 0xfb, 0xea, 0xa7, 0x6e, 0x88, 0xfa, 0xa1,
        0xea, 0x80, 0x28, 0x68, 0x7f, 0xd4, 0xda, 0xff, 0xff, 0x51, 0xeb, 0x17, 0x1a, 0x59, 0xcc,
        0xd3, 0xd4, 0x1f, 0xe0, 0xc7, 0x8e, 0x9a, 0x72, 0x12, 0x16, 0x43, 0x72, 0xc2, 0x19, 0x4a,
        0x73, 0x74, 0xfc, 0xc3, 0x39, 0xc6, 0x8e, 0xe4, 0xba, 0xa9, 0xe5, 0x6f, 0x3a, 0x79, 0x18,
        0x00, 0x00, 0x03, 0xe5, 0x02, 0x01, 0xd0, 0x40, 0x97, 0x57, 0xf7, 0x10, 0xc0, 0x61, 0x02,
        0x13, 0x91, 0x80, 0xb0, 0xc2, 0x74, 0x6e, 0x7d, 0xd9, 0x0b, 0x9b, 0xb1, 0x47, 0xf0, 0x93,
        0xc6, 0x76, 0x36, 0xec, 0x0c, 0xc0, 0x93, 0x9f, 0x97, 0x75, 0x5a, 0x55, 0x7c, 0xc1, 0xbb,
        0x50, 0x48, 0xef, 0xcb, 0x9a, 0x89, 0x2b, 0xb9, 0xbf, 0x4e, 0x04, 0xdf, 0x59, 0x2e, 0x78,
        0x99, 0xe3, 0x16, 0xe7, 0xd6, 0x28, 0x2f, 0xca, 0x45, 0x00, 0x81, 0xd5, 0x74, 0x6d, 0x1e,
        0x3d, 0x31, 0x44, 0x73, 0x5c, 0xb6, 0x96, 0xac, 0xea, 0xe5, 0x30, 0xa0, 0xae, 0xde, 0xf0,
        0x10, 0x43, 0x44, 0xb3, 0x29, 0xf2, 0xe2, 0x51, 0xf1, 0x42, 0x01, 0x89, 0x2f, 0xa3, 0x8c,
        0x0c, 0x3a, 0x02, 0x52, 0x0e, 0xd5, 0xa6, 0x2e, 0x7a, 0x2c, 0xe6, 0xe4, 0x5f, 0xff, 0x56,
        0xfd, 0x55, 0xd2, 0xda, 0x3e, 0x9c, 0xe3, 0x78, 0xab, 0xd7, 0x26, 0x11, 0x9e, 0x97, 0x6a,
        0x9e, 0xf2, 0xbe, 0x83, 0xf8, 0xb1, 0xfe, 0x42, 0x39, 0x96, 0x3f, 0x89, 0xf8, 0x4e, 0x72,
        0xc5, 0x83, 0x51, 0xaa, 0xb4, 0x15, 0x73, 0x7a, 0x3e, 0xa2, 0x5f, 0x3c, 0xed, 0xef, 0xd9,
        0x08, 0x84, 0x08, 0xd7, 0xfb, 0x4f, 0x81, 0xbf, 0xa7, 0xcc, 0x8b, 0xdb, 0x9f, 0xc5, 0x9d,
        0x88, 0xb5, 0x7e, 0x5a, 0xc3, 0x7b, 0xc2, 0x8f, 0xc6, 0x22, 0x2b, 0xb4, 0xa1, 0xb3, 0x69,
        0xcb, 0x8b, 0x15, 0x9c, 0xba, 0xc4, 0x11, 0x86, 0x85, 0x03, 0x07, 0xd5, 0x22, 0xa2, 0x8f,
        0x71, 0xf9, 0x39, 0xf3, 0xd9, 0x12, 0xed, 0x6b, 0xa1, 0xb0, 0xb0, 0x0c, 0x9b, 0x22, 0x95,
        0xee, 0x2d, 0x01, 0x4e, 0x4e, 0xea, 0x6b, 0xd8, 0x7e, 0x91, 0x3b, 0x6a, 0x70, 0x0a, 0x73,
        0x9c, 0x04, 0xa1, 0x79, 0x76, 0x7b, 0x28, 0x5f, 0xbc, 0xeb, 0xe6, 0xe6, 0x3a, 0x9d, 0xce,
        0xfc, 0x6a, 0x23, 0xea, 0xbd, 0xe1, 0x72, 0x45, 0x43, 0x80, 0x66, 0x89, 0x7f, 0x81, 0x80,
        0xb5, 0x89, 0x36, 0x56, 0x0a, 0xcd, 0x22, 0xa8, 0x61, 0xca, 0xc8, 0x87, 0xad, 0x11, 0x01,
        0x65, 0x78, 0xf0, 0x8c, 0x30, 0x82, 0x87, 0x30, 0xeb, 0xa5, 0xc9, 0xf0, 0xb4, 0x2a, 0xf6,
        0x3f, 0xc4, 0xb8, 0xba, 0xc3, 0xcc, 0x10, 0x7c, 0x2a, 0x5f, 0x95, 0x26, 0x31, 0xb3, 0xd9,
        0x85, 0x27, 0xd0, 0x9d, 0x39, 0x8d, 0x12, 0x63, 0x75, 0xec, 0xfa, 0x90, 0x62, 0xd4, 0x5e,
        0x8e, 0xe7, 0x82, 0xd3, 0x0a, 0xc7, 0x84, 0xe6, 0xa1, 0x33, 0x5f, 0x30, 0x6b, 0x03, 0x6e,
        0xc4, 0x5a, 0xcb, 0x7a, 0x34, 0xdd, 0x44, 0xe0, 0x97, 0x1b, 0xff, 0x00, 0xa1, 0x83, 0x8a,
        0xf9, 0x67, 0xba, 0xf6, 0xab, 0xa9, 0xdc, 0x05, 0xb2, 0x5e, 0x22, 0xb2, 0xff, 0x97, 0xbc,
        0x74, 0x04, 0x5a, 0x3e, 0x15, 0x1c, 0x96, 0x91, 0xa1, 0xe0, 0x6e, 0xce, 0x9d, 0x1b, 0x94,
        0x95, 0xbc, 0xed, 0xd0, 0x56, 0x01, 0x17, 0xd1, 0x9a, 0x08, 0xf0, 0x6e, 0x2d, 0x33, 0x30,
        0x47, 0x7f, 0x07, 0x27, 0xca, 0xb5, 0x65, 0x04, 0xb4, 0x81, 0xf1, 0x8a, 0x8b, 0x03, 0x60,
        0x41, 0xbf, 0xff, 0xff, 0x10, 0x55, 0xef, 0xfd, 0xc3, 0xd9, 0xc9, 0x66, 0xd2, 0xbc, 0x0c,
        0x30, 0xf2, 0x93, 0x93, 0x0b, 0xcf, 0x19, 0x61, 0x43, 0x1b, 0xd9, 0x00, 0x6f, 0x34, 0xcd,
        0x8a, 0xdc, 0x75, 0x03, 0x57, 0xff, 0x56, 0x0b, 0xb7, 0xdf, 0xa4, 0x5d, 0xc7, 0xdb, 0xe9,
        0x51, 0x46, 0xbb, 0x34, 0xa8, 0xb1, 0x2f, 0x91, 0xca, 0x8b, 0x04, 0x54, 0xcd, 0x14, 0x76,
        0xc0, 0xd3, 0x3b, 0xf4, 0xa5, 0xab, 0x9c, 0xd7, 0x9f, 0x01, 0x1a, 0x00, 0x01, 0x75, 0x5a,
        0x4b, 0x6a, 0x41, 0x36, 0x32, 0x33, 0xa7, 0xf9, 0x88, 0xdb, 0x8f, 0xa5, 0xa8, 0x08, 0x02,
        0x76, 0x0a, 0xd1, 0xf4, 0xa8, 0x5d, 0x6f, 0xaa, 0x76, 0x29, 0x4b, 0x7c, 0xcf, 0x0a, 0xb1,
        0x6f, 0x6c, 0x4a, 0x37, 0xef, 0xf6, 0x2c, 0x8b, 0x61, 0x20, 0x92, 0xa8, 0x9e, 0x93, 0x4d,
        0x91, 0x47, 0x7c, 0x3f, 0xcc, 0xba, 0x5c, 0xcd, 0xe6, 0x1f, 0x7a, 0x4c, 0x7a, 0xf8, 0x27,
        0x87, 0x7d, 0xe8, 0xca, 0xb0, 0x0a, 0x35, 0x6f, 0x5f, 0x30, 0x1d, 0xdf, 0xe3, 0x12, 0xda,
        0xe3, 0x46, 0x94, 0xdd, 0xbe, 0xdf, 0xb3, 0xae, 0x10, 0x95, 0x01, 0xcc, 0x68, 0x14, 0x69,
        0xd8, 0x0b, 0x30, 0x9d, 0xcf, 0x70, 0x2e, 0x71, 0xa4, 0x10, 0x9d, 0xce, 0x1f, 0xdd, 0x36,
        0x1a, 0x46, 0x92, 0xf1, 0xfb, 0x37, 0x16, 0x2f, 0x59, 0x45, 0x32, 0x76, 0x7d, 0x16, 0xfd,
        0x02, 0x28, 0xd6, 0x7e, 0x60, 0x1f, 0x72, 0xf7, 0xd9, 0xad, 0xd9, 0x99, 0x33, 0x6f, 0xfe,
        0x52, 0x71, 0xf1, 0x8c, 0xdb, 0x4c, 0x2b, 0x7a, 0xb7, 0xe5, 0x34, 0x6b, 0x26, 0x17, 0xe1,
        0x04, 0x7a, 0x99, 0xe2, 0x00, 0x18, 0xa4, 0x22, 0x41, 0x35, 0x3d, 0x06, 0x6e, 0x1a, 0x94,
        0xbc, 0x54, 0x88, 0x69, 0x0b, 0xd7, 0xea, 0x1f, 0xd5, 0x29, 0xa3, 0x4b, 0x23, 0x64, 0x06,
        0x46, 0x82, 0x7d, 0xfe, 0xbe, 0x5c, 0xe1, 0x2d, 0x1e, 0xd5, 0x7f, 0x62, 0xe9, 0x12, 0xac,
        0xbd, 0x2e, 0xb4, 0x50, 0x0c, 0x75, 0x41, 0x54, 0x51, 0x32, 0x79, 0x88, 0x37, 0x10, 0xec,
        0x57, 0x02, 0xa3, 0xab, 0xf4, 0x28, 0x39, 0xf3, 0xa5, 0x2e, 0x5f, 0x47, 0x10, 0x22, 0xad,
        0x27, 0x12, 0xa4, 0x63, 0xd2, 0x14, 0xf2, 0x36, 0x11, 0xc9, 0x78, 0x5b, 0x3d, 0x1b, 0x55,
        0xfd, 0xf1, 0x76, 0xf3, 0xe9, 0x58, 0x80, 0x11, 0xc0, 0x03, 0x72, 0xa0, 0xd0, 0xb5, 0xad,
        0xa5, 0xa1, 0x4d, 0x3b, 0x91, 0xe4, 0x41, 0x82, 0xf4, 0xff, 0x5e, 0xce, 0x77, 0x50, 0x86,
        0xaa, 0x2d, 0x8d, 0xa5, 0x2c, 0x8e, 0x0d, 0xf7, 0x82, 0xa2, 0xf9, 0xbf, 0x2d, 0xb9, 0x68,
        0x59, 0xfc, 0x94, 0xac, 0x1d, 0x86, 0xe3, 0x34, 0x96, 0x48, 0x2d, 0x3c, 0xbb, 0xb4, 0xb6,
        0xf8, 0xb7, 0xbd, 0xf1, 0x6c, 0xcb, 0x14, 0x32, 0xe5, 0x66, 0x4a, 0x5f, 0xde, 0xcb, 0x40,
        0x20, 0x23, 0xae, 0xfa, 0x1e, 0x2a, 0xe6, 0x9a, 0x66, 0x65, 0x14, 0xe2, 0x8f, 0x9e, 0x7d,
        0xf5, 0x6e, 0x7b, 0xca, 0xaf, 0x16, 0xf0, 0xe6, 0x47, 0xf5, 0x60, 0x4b, 0x75, 0xf1, 0x0c,
        0xac, 0x30, 0xa0, 0x99, 0x35, 0x75, 0xb2, 0x4f, 0x77, 0xe5, 0x20, 0x30, 0x71, 0x69, 0xad,
        0x1c, 0xa9, 0x92, 0x92, 0x73, 0x6b, 0x62, 0x8a, 0xcc, 0xd7, 0x79, 0x55, 0x0f, 0x81, 0x5b,
        0x09, 0x37, 0x32, 0xac, 0xbf, 0x28, 0xd4, 0x6a, 0xe9, 0xcf, 0x42, 0xfa, 0x8f, 0x0d, 0x1b,
        0x75, 0xdb, 0x67, 0x35, 0x15, 0x5c, 0x08, 0x9c, 0xb8, 0x18, 0xa2, 0x61, 0x1f, 0x7d, 0x02,
        0x0a, 0x5f, 0xe3, 0x25, 0x07, 0x42, 0x98, 0x42, 0x91, 0x9f, 0x76, 0x5d, 0xff, 0x07, 0x44,
        0xb2, 0x21, 0x63, 0x1e, 0x27, 0x92, 0xd2, 0x6b, 0x0c, 0x62, 0x62, 0x41, 0x47, 0xb4, 0x4f,
        0x93, 0x86, 0x87, 0x9b, 0xda, 0xd4, 0x70, 0xfa, 0x70, 0xfd, 0xad, 0x86, 0xb4, 0xa7, 0x55,
        0xcd, 0x61, 0xd8, 0x32, 0xd4, 0x87, 0x66, 0xfc, 0xdf, 0xcb, 0xf6, 0x58, 0xe1, 0x76, 0x40,
        0x2a, 0xcc, 0xb1, 0x8e, 0x05, 0x4b, 0x2e, 0xf3, 0x7d, 0xd6, 0xff, 0xb3, 0x5a, 0xf2, 0xc5,
        0x76, 0x74, 0x2a, 0x4e, 0x38, 0xd5, 0x10, 0x6a, 0x64, 0x47, 0xdc, 0x48, 0xfb, 0xeb, 0x87,
        0x91, 0xc1, 0xaf, 0x57, 0x57, 0x13, 0x03, 0xc2, 0x67, 0xc6, 0x93, 0x00, 0x00, 0x01, 0x36,
        0x02, 0x01, 0xe0, 0xe2, 0x25, 0x57, 0xfd, 0xc1, 0x0c, 0x01, 0x84, 0x88, 0x44, 0x94, 0xd4,
        0xcf, 0xaf, 0x33, 0x96, 0x8f, 0x06, 0x84, 0x63, 0xce, 0xe1, 0x3d, 0x8d, 0x71, 0x1a, 0xa9,
        0xa7, 0x48, 0xa3, 0x33, 0xc0, 0x3f, 0x66, 0xd9, 0xfd, 0xcf, 0xec, 0xf4, 0x53, 0xb3, 0x69,
        0xf8, 0x09, 0x35, 0xc5, 0x8e, 0x3d, 0xeb, 0xf2, 0x6f, 0xd0, 0x81, 0x2a, 0x4c, 0x4c, 0xd8,
        0x72, 0x86, 0xc6, 0x43, 0x68, 0x3b, 0xb9, 0xc2, 0x0e, 0x93, 0x56, 0x3d, 0x19, 0xd7, 0x8e,
        0x2e, 0xe7, 0xe5, 0xe4, 0x05, 0x4e, 0x62, 0x55, 0xf7, 0x7a, 0xe0, 0xe3, 0x33, 0xdb, 0x06,
        0xe7, 0xad, 0x7c, 0xf5, 0xd5, 0x6b, 0x03, 0xec, 0x53, 0xc9, 0x55, 0xd1, 0xed, 0x3e, 0x2e,
        0xc1, 0xb3, 0xac, 0xc3, 0x6d, 0x86, 0x8d, 0x4f, 0x1f, 0x3e, 0xb6, 0xca, 0x47, 0xbc, 0x8b,
        0xed, 0x48, 0xf9, 0x6e, 0xec, 0x14, 0x04, 0x07, 0x39, 0x20, 0x3e, 0x47, 0x5e, 0x70, 0xbb,
        0x21, 0xb1, 0xae, 0x35, 0x8c, 0x69, 0x21, 0x26, 0x22, 0xb9, 0x4d, 0x91, 0x4b, 0x48, 0xa1,
        0x18, 0x61, 0x04, 0x61, 0xbe, 0xd1, 0x29, 0x82, 0xf9, 0xb9, 0xf4, 0xa5, 0xbf, 0xfa, 0x91,
        0xad, 0x31, 0xfd, 0xd4, 0xf9, 0xff, 0xff, 0xf9, 0xa3, 0x73, 0x2d, 0x6a, 0xaa, 0xdb, 0x07,
        0xaa, 0xed, 0x81, 0xa9, 0xf3, 0x98, 0x95, 0xcb, 0xcb, 0x15, 0x2a, 0x66, 0x8c, 0x41, 0xd2,
        0xe6, 0x48, 0x29, 0x20, 0xc4, 0x69, 0xed, 0x24, 0x42, 0x78, 0xcb, 0x70, 0xd0, 0x0b, 0x0c,
        0xc5, 0x41, 0x65, 0xfa, 0x93, 0x97, 0x61, 0x03, 0xa3, 0x02, 0x14, 0x78, 0x6a, 0x21, 0x38,
        0x59, 0x3e, 0x01, 0x2e, 0x43, 0xd8, 0x1e, 0xaa, 0x19, 0xe7, 0x6f, 0x28, 0xbc, 0x84, 0x99,
        0xa1, 0x07, 0x0e, 0x5a, 0x55, 0xb1, 0xf5, 0x8f, 0x01, 0x3b, 0x99, 0xfe, 0x6f, 0xc8, 0xfe,
        0xb1, 0x7e, 0xc5, 0xd3, 0x22, 0x83, 0xc2, 0x73, 0x22, 0x01, 0x18, 0x41, 0xbb, 0xd8, 0x09,
        0x02, 0x84, 0x0c, 0xb6, 0x37, 0x32, 0xa1, 0x5d, 0x70, 0x2a, 0x36, 0xf2, 0xf0, 0xb4, 0x06,
        0x25, 0x56, 0x30, 0x89, 0x2b, 0x4e, 0x0a, 0xe6, 0x60, 0xfe, 0xfc, 0x80, 0xb0, 0x03, 0x65,
        0x99, 0xa4, 0x1d, 0x36, 0xa2, 0x49, 0x3d, 0x81, 0xa8, 0x46, 0x00, 0x00, 0x00, 0x9d, 0x00,
        0x01, 0xe0, 0xc6, 0xf5, 0xff, 0x48, 0x88, 0x60, 0x0c, 0x29, 0x46, 0xce, 0xfc, 0xbf, 0xfb,
        0x7e, 0x3c, 0xd6, 0x40, 0x84, 0x07, 0x23, 0x9e, 0x37, 0xc1, 0xa6, 0x1e, 0xf1, 0xa5, 0xf3,
        0xae, 0xa8, 0xd4, 0xe4, 0xdb, 0xcd, 0x46, 0xa6, 0xb7, 0x04, 0x9f, 0xc0, 0xa0, 0x3d, 0x90,
        0xb4, 0x8c, 0x87, 0x53, 0x4c, 0xae, 0xb8, 0xbe, 0x8f, 0x80, 0x7a, 0x98, 0xba, 0xe2, 0xeb,
        0x48, 0xdc, 0xd5, 0x40, 0xad, 0xb2, 0x3e, 0xc9, 0x48, 0xc5, 0x32, 0xe9, 0x7f, 0xfe, 0xf4,
        0xcf, 0x54, 0x1b, 0xe2, 0x83, 0xf4, 0xf5, 0x6e, 0x44, 0xb7, 0xcc, 0x38, 0x09, 0xbb, 0xc8,
        0x07, 0x25, 0x34, 0x18, 0x11, 0xcf, 0x3f, 0xf0, 0x83, 0xc8, 0xbf, 0x42, 0xd5, 0x6a, 0x94,
        0xe4, 0xb1, 0x98, 0x9f, 0x4d, 0xf1, 0xa0, 0x4f, 0x00, 0xa0, 0xec, 0x12, 0xe8, 0xcc, 0x0c,
        0xc9, 0x3d, 0x56, 0xff, 0x31, 0x26, 0xc9, 0xbc, 0xa8, 0xab, 0x9a, 0x5c, 0x09, 0xaf, 0x57,
        0xe3, 0x5b, 0xb6, 0x34, 0x4a, 0x5d, 0xef, 0x91, 0x4c, 0x33, 0x35, 0x51, 0xa1, 0xcf, 0xbf,
        0x69, 0xf3, 0x7f, 0xfd, 0x5f, 0x36, 0x00, 0x00, 0x02, 0x82, 0x02, 0x01, 0xd0, 0x58, 0xb7,
        0xd5, 0x7d, 0xc4, 0x30, 0x18, 0x42, 0x84, 0xcb, 0x60, 0x52, 0x72, 0xef, 0xf4, 0x23, 0x77,
        0x76, 0x2b, 0xc3, 0x5c, 0x61, 0x6f, 0xff, 0xc4, 0xd3, 0x0e, 0x4a, 0x74, 0x07, 0xcd, 0xff,
        0xe3, 0x97, 0x24, 0xa1, 0x13, 0xaa, 0x6b, 0x81, 0x20, 0x20, 0xab, 0xdd, 0x26, 0x1c, 0xfb,
        0x13, 0x9b, 0x88, 0xde, 0xe5, 0x9d, 0x45, 0x75, 0x9f, 0x82, 0x0f, 0x3c, 0x2a, 0x34, 0x30,
        0x16, 0x3b, 0xb6, 0x60, 0x71, 0x9d, 0xe0, 0x90, 0xd6, 0x64, 0x9d, 0x9c, 0xd7, 0xb5, 0xaf,
        0x17, 0x29, 0xb9, 0xb1, 0x8f, 0xa8, 0x5d, 0x2c, 0xf2, 0x26, 0x4e, 0xf1, 0xe9, 0x27, 0x4c,
        0xd1, 0xb3, 0xb9, 0x83, 0x5e, 0x15, 0x38, 0xe7, 0x38, 0x56, 0x96, 0xe3, 0xef, 0xb4, 0x1d,
        0xa0, 0x00, 0xca, 0xee, 0x72, 0xa5, 0x10, 0xe2, 0xba, 0x59, 0xe1, 0x80, 0x84, 0xee, 0x3d,
        0xaa, 0x4b, 0x25, 0x17, 0x11, 0xa1, 0x5a, 0xdc, 0x09, 0xe2, 0xd1, 0x1f, 0x7c, 0x47, 0xe2,
        0x35, 0x85, 0xeb, 0x48, 0x78, 0x7c, 0xc9, 0x7b, 0x41, 0x12, 0xc4, 0x1e, 0x6b, 0x32, 0xff,
        0x08, 0x66, 0xe1, 0x0c, 0xd2, 0x0e, 0xee, 0xd3, 0xd3, 0x9e, 0xf0, 0xec, 0x61, 0x6e, 0x84,
        0x30, 0x06, 0x72, 0x32, 0x63, 0x8a, 0xe7, 0x0c, 0x9d, 0x4d, 0x0c, 0x6c, 0xb7, 0xa4, 0x49,
        0xbb, 0xd9, 0xba, 0x84, 0xb4, 0xeb, 0x62, 0xe5, 0x08, 0x71, 0xd8, 0x18, 0xb1, 0x3f, 0xd1,
        0xc9, 0xc1, 0xf0, 0xd3, 0x40, 0x37, 0xcc, 0x41, 0x68, 0x1d, 0x79, 0x4d, 0xf3, 0x03, 0x00,
        0x56, 0x8d, 0xa5, 0x0e, 0x97, 0x17, 0x0f, 0x85, 0x63, 0x5f, 0x76, 0xe6, 0xc9, 0x2e, 0xe0,
        0xe0, 0x5e, 0x7f, 0x94, 0xfd, 0x6b, 0x65, 0x77, 0xe4, 0xb0, 0x43, 0xd9, 0x99, 0xfb, 0x48,
        0xa3, 0x1c, 0x07, 0xc9, 0x00, 0xc8, 0x27, 0x36, 0x51, 0x39, 0xe5, 0x11, 0x6e, 0x43, 0xa5,
        0x59, 0xd3, 0x57, 0x32, 0x54, 0x20, 0x3c, 0x64, 0x6e, 0x9b, 0x60, 0x4f, 0x50, 0xa4, 0x0b,
        0x77, 0x67, 0xa7, 0x02, 0x16, 0x03, 0xe0, 0x82, 0xa5, 0xa1, 0xcc, 0x80, 0x04, 0xae, 0x8d,
        0xe5, 0xb1, 0x89, 0xa9, 0x7f, 0x72, 0xb9, 0x00, 0xdd, 0x00, 0xea, 0xdf, 0x81, 0xa1, 0x33,
        0x2b, 0xf5, 0x1c, 0xfb, 0x65, 0x33, 0xaf, 0x2b, 0x3f, 0x61, 0x9b, 0x45, 0xb9, 0xff, 0x80,
        0xd1, 0x22, 0x72, 0x8c, 0x16, 0x4a, 0x20, 0x46, 0x26, 0xe5, 0x03, 0x66, 0x81, 0xa6, 0x35,
        0x9a, 0x89, 0xaf, 0xac, 0xc0, 0x3f, 0x9f, 0x3e, 0xb9, 0xca, 0x2d, 0x27, 0x33, 0xc1, 0x1f,
        0x3a, 0xed, 0xcf, 0x02, 0xfe, 0x3c, 0x92, 0x71, 0xd0, 0xee, 0xc5, 0x6e, 0x22, 0x7a, 0x07,
        0x28, 0x3b, 0x7e, 0x83, 0xa1, 0x81, 0x46, 0x4c, 0xb9, 0x41, 0x2b, 0x58, 0xc0, 0x76, 0xe8,
        0x0d, 0xbe, 0x7b, 0xae, 0x42, 0x11, 0xa9, 0x27, 0x01, 0x58, 0x5a, 0x6b, 0x2d, 0xae, 0x0e,
        0x0f, 0x5e, 0x84, 0x2c, 0xf9, 0x35, 0x0c, 0x8c, 0xc7, 0x21, 0x8f, 0x80, 0xb0, 0x7f, 0x8a,
        0x3a, 0xeb, 0x4c, 0x5a, 0x61, 0xc7, 0x3a, 0xeb, 0xc4, 0xcd, 0x3c, 0xb4, 0xff, 0x02, 0x50,
        0x26, 0x46, 0x75, 0xee, 0xbb, 0x41, 0xd4, 0xd4, 0x04, 0x43, 0xf2, 0x7d, 0xd7, 0x5c, 0xb9,
        0x0a, 0x40, 0x21, 0x7f, 0x5a, 0x51, 0xf4, 0xa3, 0x63, 0xc7, 0x5b, 0x8d, 0xbc, 0xcf, 0x13,
        0x06, 0x35, 0xd4, 0x52, 0xfd, 0x07, 0xbb, 0xae, 0xda, 0x1b, 0x1d, 0xab, 0xa8, 0xb4, 0xa1,
        0x79, 0x8f, 0xe2, 0xde, 0xf1, 0x37, 0xda, 0x5f, 0xa3, 0xf9, 0x24, 0x3f, 0xb4, 0x67, 0x63,
        0x16, 0xae, 0xf0, 0x36, 0x03, 0x39, 0xff, 0xff, 0x98, 0x3d, 0x24, 0x7d, 0x75, 0x43, 0x12,
        0xe7, 0x70, 0x80, 0x57, 0x52, 0x66, 0xfa, 0x20, 0x08, 0x0a, 0x87, 0x8b, 0x0c, 0x80, 0x00,
        0x3f, 0x0d, 0xe2, 0x1c, 0x9e, 0xc9, 0x16, 0x28, 0x72, 0x55, 0x95, 0x70, 0x87, 0xca, 0xbf,
        0xdd, 0x58, 0x4c, 0xa2, 0x00, 0x71, 0xfd, 0x95, 0x8f, 0x22, 0x13, 0xdb, 0xec, 0xf3, 0x8b,
        0x9d, 0xcc, 0xbc, 0xdc, 0x90, 0xc3, 0x52, 0xf5, 0x5e, 0xd1, 0xb6, 0xdd, 0xce, 0x55, 0x81,
        0xfe, 0xec, 0x36, 0x5b, 0x8f, 0xbd, 0xe8, 0xea, 0xf2, 0x50, 0x4f, 0x25, 0x41, 0xc7, 0x5a,
        0x62, 0x02, 0xc9, 0x8f, 0x83, 0x80, 0x30, 0x56, 0xc4, 0x13, 0xc8, 0xe0, 0x0e, 0xd4, 0x91,
        0x74, 0x91, 0xee, 0xf6, 0x22, 0x58, 0x16, 0x5e, 0xcf, 0x5c, 0x61, 0x88, 0x63, 0x68, 0x7d,
        0xdd, 0x0f, 0x0b, 0x54, 0x32, 0x11, 0xd5, 0xb0, 0x16, 0x2b, 0x09, 0xf1, 0x35, 0xf2, 0x69,
        0x5c, 0xff, 0xc6, 0x12, 0xf8, 0x73, 0xf1, 0x5a, 0x22, 0x8b, 0x7a, 0x1a, 0x16, 0xd8, 0x1c,
        0x0c, 0x0f, 0x00, 0x03, 0x52, 0x87, 0xa0, 0x00, 0x00, 0x01, 0x10, 0x02, 0x01, 0xe1, 0x42,
        0x25, 0xc9, 0xfd, 0xc1, 0x0c, 0x01, 0x84, 0x88, 0x44, 0x64, 0xfc, 0xbf, 0xe2, 0xf7, 0x19,
        0x00, 0xf1, 0x67, 0x89, 0x26, 0xe0, 0x44, 0x97, 0xdf, 0xe5, 0xca, 0xc6, 0xd2, 0xb6, 0xb0,
        0x11, 0x0d, 0xd6, 0x98, 0x47, 0x5f, 0x7d, 0x89, 0x71, 0xbc, 0x39, 0x71, 0x98, 0x40, 0xa2,
        0x8b, 0x67, 0x1c, 0xed, 0x6a, 0xee, 0xec, 0x8c, 0x1c, 0xd0, 0x95, 0x95, 0x4b, 0xc7, 0x3e,
        0x1e, 0x4c, 0x2e, 0x22, 0xe9, 0xe9, 0xc4, 0x25, 0x6d, 0x27, 0xfe, 0xb8, 0x14, 0x5f, 0x7e,
        0x6e, 0xaa, 0x87, 0xeb, 0xf6, 0xac, 0xf9, 0x2e, 0x2c, 0x8f, 0xa3, 0x80, 0xc8, 0x89, 0x85,
        0x5d, 0x43, 0x41, 0x6b, 0xf7, 0x9f, 0x66, 0xe3, 0x6c, 0xbe, 0x5e, 0x56, 0x97, 0xef, 0x88,
        0xd6, 0x14, 0x10, 0xd3, 0x97, 0x40, 0x18, 0xc0, 0x1f, 0xf1, 0x23, 0x00, 0x6f, 0xe4, 0x7e,
        0x88, 0xc5, 0x1f, 0x9f, 0x1b, 0xac, 0x2b, 0x67, 0xbd, 0x7e, 0xbf, 0x32, 0x12, 0x09, 0x90,
        0xce, 0x57, 0xfd, 0x65, 0x3f, 0x87, 0x8a, 0x5e, 0x82, 0x20, 0x90, 0x26, 0xbb, 0x59, 0x07,
        0x60, 0x9e, 0xbf, 0xff, 0xff, 0xc1, 0x66, 0xfb, 0xd7, 0x1e, 0xdf, 0xb5, 0xb3, 0x86, 0xf8,
        0x31, 0xdb, 0xb7, 0x89, 0x66, 0x84, 0x94, 0x2e, 0x31, 0xce, 0xaf, 0x26, 0xac, 0x3a, 0x9c,
        0xe0, 0x21, 0x34, 0x71, 0xca, 0x36, 0x1f, 0x04, 0xd2, 0x1f, 0x2f, 0x42, 0x2d, 0xe6, 0x9e,
        0x11, 0x10, 0xa9, 0xd1, 0x9a, 0x88, 0x8a, 0xd6, 0x7e, 0xd3, 0x0d, 0x2c, 0x19, 0x90, 0xa5,
        0xb5, 0xcb, 0xd5, 0xfd, 0xe6, 0xe6, 0xf6, 0x9e, 0xd7, 0x5d, 0x87, 0x11, 0x84, 0x74, 0xcc,
        0x64, 0x22, 0xef, 0x0b, 0x54, 0xdd, 0x0e, 0xda, 0xa5, 0x0f, 0xf3, 0x33, 0x12, 0xe7, 0x1a,
        0x41, 0xe6, 0xd1, 0xc4, 0xca, 0x28, 0x71, 0x99, 0xf6, 0x69, 0x3d, 0xf0, 0x57, 0xf5, 0xe4,
        0x8c, 0x38, 0x07, 0xd0, 0x4b, 0xba, 0x64, 0x6b, 0x43, 0xe0, 0x0f, 0x33, 0x6e, 0x00, 0x00,
        0x00, 0xef, 0x00, 0x01, 0xe1, 0x26, 0xff, 0xfd, 0x22, 0x21, 0x80, 0x30, 0xa5, 0x08, 0x90,
        0x80, 0xfc, 0xbd, 0xbf, 0x98, 0x2f, 0x49, 0x82, 0xce, 0xe9, 0xd9, 0xc8, 0xb5, 0x5f, 0xc1,
        0xcd, 0xe3, 0x41, 0x4a, 0xdb, 0x59, 0xef, 0x61, 0x17, 0x9b, 0x4e, 0x8f, 0x61, 0x0f, 0x98,
        0x20, 0xe6, 0x1b, 0xff, 0x2e, 0xfb, 0xff, 0xfc, 0x8f, 0xd6, 0xdd, 0xe5, 0xfb, 0x94, 0xbf,
        0x55, 0xf0, 0x90, 0x8a, 0x4d, 0xcd, 0xd6, 0x70, 0x22, 0xd6, 0x17, 0xf2, 0x91, 0xd1, 0xed,
        0xa5, 0x54, 0x69, 0x76, 0x6d, 0x20, 0x1d, 0x79, 0xcd, 0x89, 0x87, 0xab, 0x4f, 0x4c, 0x7e,
        0x9b, 0xf6, 0x65, 0xd5, 0x63, 0xb3, 0xf1, 0xb2, 0xe7, 0x52, 0x7c, 0x53, 0xa7, 0x2e, 0x25,
        0xda, 0xc6, 0xcb, 0x76, 0x81, 0xa1, 0xd5, 0x11, 0x6d, 0xb9, 0xd9, 0x21, 0x56, 0xe2, 0xc2,
        0xd9, 0xbc, 0xd2, 0xc5, 0x72, 0xec, 0xe2, 0x46, 0x1e, 0xa0, 0x24, 0xaa, 0x1f, 0x1c, 0x27,
        0xac, 0x07, 0x8b, 0x14, 0x4e, 0x42, 0x12, 0xf5, 0xd7, 0xa7, 0x75, 0xdc, 0xf4, 0x90, 0xd2,
        0xcf, 0xfa, 0x8e, 0xde, 0xaa, 0x8c, 0x3e, 0xdf, 0x8e, 0x1d, 0x80, 0xad, 0xb0, 0x7d, 0x97,
        0xc8, 0xc4, 0xc5, 0xf1, 0x7f, 0x59, 0x8b, 0x09, 0x4a, 0xd9, 0x49, 0xaa, 0x51, 0xb3, 0x81,
        0x48, 0xb0, 0x67, 0x08, 0xaf, 0xf8, 0xb5, 0x48, 0xa2, 0x2d, 0x6c, 0x79, 0xbc, 0x7e, 0x26,
        0x1e, 0xc1, 0xc8, 0x62, 0x9b, 0xeb, 0xb3, 0x11, 0xae, 0x48, 0xce, 0xf7, 0xac, 0x07, 0x4f,
        0x56, 0x4d, 0x0b, 0x4f, 0xaa, 0x1f, 0x03, 0x81, 0xe3, 0x2a, 0xe3, 0x3a, 0x2a, 0xad, 0xe9,
        0x90, 0xc3, 0xdb, 0xe0, 0x05, 0xd0, 0x2e, 0x60, 0x62, 0x72, 0xfe, 0x52, 0xa9, 0xa5, 0xd2,
        0x30, 0x00, 0x00, 0x0d, 0x45, 0x6d, 0x6f, 0x6f, 0x76, 0x00, 0x00, 0x00, 0x6c, 0x6d, 0x76,
        0x68, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x03, 0xe8, 0x00, 0x00, 0x01, 0x90, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x0c,
        0x70, 0x74, 0x72, 0x61, 0x6b, 0x00, 0x00, 0x00, 0x5c, 0x74, 0x6b, 0x68, 0x64, 0x00, 0x00,
        0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x90, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00,
        0xa0, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x24, 0x65, 0x64, 0x74, 0x73,
        0x00, 0x00, 0x00, 0x1c, 0x65, 0x6c, 0x73, 0x74, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x01, 0x90, 0x00, 0x00, 0x04, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x0b, 0xe8, 0x6d, 0x64, 0x69, 0x61, 0x00, 0x00, 0x00, 0x20, 0x6d, 0x64, 0x68, 0x64, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3c, 0x00,
        0x00, 0x00, 0x18, 0x00, 0x55, 0xc4, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2d, 0x68, 0x64, 0x6c,
        0x72, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x76, 0x69, 0x64, 0x65, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x56, 0x69, 0x64, 0x65, 0x6f,
        0x48, 0x61, 0x6e, 0x64, 0x6c, 0x65, 0x72, 0x00, 0x00, 0x00, 0x0b, 0x93, 0x6d, 0x69, 0x6e,
        0x66, 0x00, 0x00, 0x00, 0x14, 0x76, 0x6d, 0x68, 0x64, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x24, 0x64, 0x69, 0x6e, 0x66, 0x00,
        0x00, 0x00, 0x1c, 0x64, 0x72, 0x65, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
        0x00, 0x00, 0x00, 0x0c, 0x75, 0x72, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x0b,
        0x53, 0x73, 0x74, 0x62, 0x6c, 0x00, 0x00, 0x0a, 0x2b, 0x73, 0x74, 0x73, 0x64, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x0a, 0x1b, 0x68, 0x76, 0x63, 0x31, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xa0, 0x00, 0x80, 0x00, 0x48, 0x00,
        0x00, 0x00, 0x48, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x15, 0x4c, 0x61, 0x76,
        0x63, 0x36, 0x32, 0x2e, 0x31, 0x31, 0x2e, 0x31, 0x30, 0x30, 0x20, 0x6c, 0x69, 0x62, 0x78,
        0x32, 0x36, 0x35, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18,
        0xff, 0xff, 0x00, 0x00, 0x09, 0x97, 0x68, 0x76, 0x63, 0x43, 0x01, 0x01, 0x60, 0x00, 0x00,
        0x00, 0x90, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3c, 0xf0, 0x00, 0xfc, 0xfd, 0xf8, 0xf8, 0x00,
        0x00, 0x0f, 0x04, 0xa0, 0x00, 0x01, 0x00, 0x18, 0x40, 0x01, 0x0c, 0x01, 0xff, 0xff, 0x01,
        0x60, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x3c, 0x95,
        0x98, 0x09, 0xa1, 0x00, 0x01, 0x00, 0x2a, 0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03,
        0x00, 0x90, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x3c, 0xa0, 0x14, 0x20, 0x20, 0x59,
        0x65, 0x66, 0x92, 0x4c, 0xaf, 0x01, 0x68, 0x08, 0x00, 0x00, 0x03, 0x00, 0x08, 0x00, 0x00,
        0x03, 0x00, 0xf0, 0x40, 0xa2, 0x00, 0x01, 0x00, 0x08, 0x44, 0x01, 0xc1, 0x72, 0xb6, 0x71,
        0x22, 0x40, 0x27, 0x00, 0x01, 0x09, 0x1a, 0x4e, 0x01, 0x05, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0x15, 0x2c, 0xa2, 0xde, 0x09, 0xb5, 0x17, 0x47, 0xdb, 0xbb, 0x55,
        0xa4, 0xfe, 0x7f, 0xc2, 0xfc, 0x4e, 0x78, 0x32, 0x36, 0x35, 0x20, 0x28, 0x62, 0x75, 0x69,
        0x6c, 0x64, 0x20, 0x32, 0x31, 0x35, 0x29, 0x20, 0x2d, 0x20, 0x34, 0x2e, 0x31, 0x2b, 0x32,
        0x31, 0x31, 0x2d, 0x39, 0x65, 0x35, 0x35, 0x31, 0x61, 0x39, 0x39, 0x34, 0x3a, 0x5b, 0x57,
        0x69, 0x6e, 0x64, 0x6f, 0x77, 0x73, 0x5d, 0x5b, 0x47, 0x43, 0x43, 0x20, 0x31, 0x35, 0x2e,
        0x32, 0x2e, 0x30, 0x5d, 0x5b, 0x36, 0x34, 0x20, 0x62, 0x69, 0x74, 0x5d, 0x20, 0x38, 0x62,
        0x69, 0x74, 0x2b, 0x31, 0x30, 0x62, 0x69, 0x74, 0x2b, 0x31, 0x32, 0x62, 0x69, 0x74, 0x20,
        0x2d, 0x20, 0x48, 0x2e, 0x32, 0x36, 0x35, 0x2f, 0x48, 0x45, 0x56, 0x43, 0x20, 0x63, 0x6f,
        0x64, 0x65, 0x63, 0x20, 0x2d, 0x20, 0x43, 0x6f, 0x70, 0x79, 0x72, 0x69, 0x67, 0x68, 0x74,
        0x20, 0x32, 0x30, 0x31, 0x33, 0x2d, 0x32, 0x30, 0x31, 0x38, 0x20, 0x28, 0x63, 0x29, 0x20,
        0x4d, 0x75, 0x6c, 0x74, 0x69, 0x63, 0x6f, 0x72, 0x65, 0x77, 0x61, 0x72, 0x65, 0x2c, 0x20,
        0x49, 0x6e, 0x63, 0x20, 0x2d, 0x20, 0x68, 0x74, 0x74, 0x70, 0x3a, 0x2f, 0x2f, 0x78, 0x32,
        0x36, 0x35, 0x2e, 0x6f, 0x72, 0x67, 0x20, 0x2d, 0x20, 0x6f, 0x70, 0x74, 0x69, 0x6f, 0x6e,
        0x73, 0x3a, 0x20, 0x63, 0x70, 0x75, 0x69, 0x64, 0x3d, 0x31, 0x31, 0x31, 0x31, 0x30, 0x33,
        0x39, 0x20, 0x66, 0x72, 0x61, 0x6d, 0x65, 0x2d, 0x74, 0x68, 0x72, 0x65, 0x61, 0x64, 0x73,
        0x3d, 0x34, 0x20, 0x6e, 0x75, 0x6d, 0x61, 0x2d, 0x70, 0x6f, 0x6f, 0x6c, 0x73, 0x3d, 0x32,
        0x34, 0x20, 0x77, 0x70, 0x70, 0x20, 0x6e, 0x6f, 0x2d, 0x70, 0x6d, 0x6f, 0x64, 0x65, 0x20,
        0x6e, 0x6f, 0x2d, 0x70, 0x6d, 0x65, 0x20, 0x6e, 0x6f, 0x2d, 0x70, 0x73, 0x6e, 0x72, 0x20,
        0x6e, 0x6f, 0x2d, 0x73, 0x73, 0x69, 0x6d, 0x20, 0x6c, 0x6f, 0x67, 0x2d, 0x6c, 0x65, 0x76,
        0x65, 0x6c, 0x3d, 0x30, 0x20, 0x62, 0x69, 0x74, 0x64, 0x65, 0x70, 0x74, 0x68, 0x3d, 0x38,
        0x20, 0x69, 0x6e, 0x70, 0x75, 0x74, 0x2d, 0x63, 0x73, 0x70, 0x3d, 0x31, 0x20, 0x66, 0x70,
        0x73, 0x3d, 0x33, 0x30, 0x2f, 0x31, 0x20, 0x69, 0x6e, 0x70, 0x75, 0x74, 0x2d, 0x72, 0x65,
        0x73, 0x3d, 0x31, 0x36, 0x30, 0x78, 0x31, 0x32, 0x38, 0x20, 0x69, 0x6e, 0x74, 0x65, 0x72,
        0x6c, 0x61, 0x63, 0x65, 0x3d, 0x30, 0x20, 0x74, 0x6f, 0x74, 0x61, 0x6c, 0x2d, 0x66, 0x72,
        0x61, 0x6d, 0x65, 0x73, 0x3d, 0x30, 0x20, 0x6c, 0x65, 0x76, 0x65, 0x6c, 0x2d, 0x69, 0x64,
        0x63, 0x3d, 0x30, 0x20, 0x68, 0x69, 0x67, 0x68, 0x2d, 0x74, 0x69, 0x65, 0x72, 0x3d, 0x31,
        0x20, 0x75, 0x68, 0x64, 0x2d, 0x62, 0x64, 0x3d, 0x30, 0x20, 0x72, 0x65, 0x66, 0x3d, 0x33,
        0x20, 0x6e, 0x6f, 0x2d, 0x61, 0x6c, 0x6c, 0x6f, 0x77, 0x2d, 0x6e, 0x6f, 0x6e, 0x2d, 0x63,
        0x6f, 0x6e, 0x66, 0x6f, 0x72, 0x6d, 0x61, 0x6e, 0x63, 0x65, 0x20, 0x6e, 0x6f, 0x2d, 0x72,
        0x65, 0x70, 0x65, 0x61, 0x74, 0x2d, 0x68, 0x65, 0x61, 0x64, 0x65, 0x72, 0x73, 0x20, 0x61,
        0x6e, 0x6e, 0x65, 0x78, 0x62, 0x20, 0x6e, 0x6f, 0x2d, 0x61, 0x75, 0x64, 0x20, 0x6e, 0x6f,
        0x2d, 0x65, 0x6f, 0x62, 0x20, 0x6e, 0x6f, 0x2d, 0x65, 0x6f, 0x73, 0x20, 0x6e, 0x6f, 0x2d,
        0x68, 0x72, 0x64, 0x20, 0x69, 0x6e, 0x66, 0x6f, 0x20, 0x68, 0x61, 0x73, 0x68, 0x3d, 0x30,
        0x20, 0x74, 0x65, 0x6d, 0x70, 0x6f, 0x72, 0x61, 0x6c, 0x2d, 0x6c, 0x61, 0x79, 0x65, 0x72,
        0x73, 0x3d, 0x30, 0x20, 0x6f, 0x70, 0x65, 0x6e, 0x2d, 0x67, 0x6f, 0x70, 0x20, 0x6d, 0x69,
        0x6e, 0x2d, 0x6b, 0x65, 0x79, 0x69, 0x6e, 0x74, 0x3d, 0x36, 0x20, 0x6b, 0x65, 0x79, 0x69,
        0x6e, 0x74, 0x3d, 0x36, 0x30, 0x20, 0x67, 0x6f, 0x70, 0x2d, 0x6c, 0x6f, 0x6f, 0x6b, 0x61,
        0x68, 0x65, 0x61, 0x64, 0x3d, 0x30, 0x20, 0x62, 0x66, 0x72, 0x61, 0x6d, 0x65, 0x73, 0x3d,
        0x34, 0x20, 0x62, 0x2d, 0x61, 0x64, 0x61, 0x70, 0x74, 0x3d, 0x32, 0x20, 0x62, 0x2d, 0x70,
        0x79, 0x72, 0x61, 0x6d, 0x69, 0x64, 0x20, 0x62, 0x66, 0x72, 0x61, 0x6d, 0x65, 0x2d, 0x62,
        0x69, 0x61, 0x73, 0x3d, 0x30, 0x20, 0x72, 0x63, 0x2d, 0x6c, 0x6f, 0x6f, 0x6b, 0x61, 0x68,
        0x65, 0x61, 0x64, 0x3d, 0x32, 0x30, 0x20, 0x6c, 0x6f, 0x6f, 0x6b, 0x61, 0x68, 0x65, 0x61,
        0x64, 0x2d, 0x73, 0x6c, 0x69, 0x63, 0x65, 0x73, 0x3d, 0x30, 0x20, 0x73, 0x63, 0x65, 0x6e,
        0x65, 0x63, 0x75, 0x74, 0x3d, 0x34, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x68, 0x69, 0x73, 0x74,
        0x2d, 0x73, 0x63, 0x65, 0x6e, 0x65, 0x63, 0x75, 0x74, 0x20, 0x72, 0x61, 0x64, 0x6c, 0x3d,
        0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x70, 0x6c, 0x69, 0x63, 0x65, 0x20, 0x6e, 0x6f, 0x2d,
        0x69, 0x6e, 0x74, 0x72, 0x61, 0x2d, 0x72, 0x65, 0x66, 0x72, 0x65, 0x73, 0x68, 0x20, 0x63,
        0x74, 0x75, 0x3d, 0x36, 0x34, 0x20, 0x6d, 0x69, 0x6e, 0x2d, 0x63, 0x75, 0x2d, 0x73, 0x69,
        0x7a, 0x65, 0x3d, 0x38, 0x20, 0x6e, 0x6f, 0x2d, 0x72, 0x65, 0x63, 0x74, 0x20, 0x6e, 0x6f,
        0x2d, 0x61, 0x6d, 0x70, 0x20, 0x6d, 0x61, 0x78, 0x2d, 0x74, 0x75, 0x2d, 0x73, 0x69, 0x7a,
        0x65, 0x3d, 0x33, 0x32, 0x20, 0x74, 0x75, 0x2d, 0x69, 0x6e, 0x74, 0x65, 0x72, 0x2d, 0x64,
        0x65, 0x70, 0x74, 0x68, 0x3d, 0x31, 0x20, 0x74, 0x75, 0x2d, 0x69, 0x6e, 0x74, 0x72, 0x61,
        0x2d, 0x64, 0x65, 0x70, 0x74, 0x68, 0x3d, 0x31, 0x20, 0x6c, 0x69, 0x6d, 0x69, 0x74, 0x2d,
        0x74, 0x75, 0x3d, 0x30, 0x20, 0x72, 0x64, 0x6f, 0x71, 0x2d, 0x6c, 0x65, 0x76, 0x65, 0x6c,
        0x3d, 0x30, 0x20, 0x64, 0x79, 0x6e, 0x61, 0x6d, 0x69, 0x63, 0x2d, 0x72, 0x64, 0x3d, 0x30,
        0x2e, 0x30, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x73, 0x69, 0x6d, 0x2d, 0x72, 0x64, 0x20,
        0x73, 0x69, 0x67, 0x6e, 0x68, 0x69, 0x64, 0x65, 0x20, 0x6e, 0x6f, 0x2d, 0x74, 0x73, 0x6b,
        0x69, 0x70, 0x20, 0x6e, 0x72, 0x2d, 0x69, 0x6e, 0x74, 0x72, 0x61, 0x3d, 0x30, 0x20, 0x6e,
        0x72, 0x2d, 0x69, 0x6e, 0x74, 0x65, 0x72, 0x3d, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x63, 0x6f,
        0x6e, 0x73, 0x74, 0x72, 0x61, 0x69, 0x6e, 0x65, 0x64, 0x2d, 0x69, 0x6e, 0x74, 0x72, 0x61,
        0x20, 0x73, 0x74, 0x72, 0x6f, 0x6e, 0x67, 0x2d, 0x69, 0x6e, 0x74, 0x72, 0x61, 0x2d, 0x73,
        0x6d, 0x6f, 0x6f, 0x74, 0x68, 0x69, 0x6e, 0x67, 0x20, 0x6d, 0x61, 0x78, 0x2d, 0x6d, 0x65,
        0x72, 0x67, 0x65, 0x3d, 0x33, 0x20, 0x6c, 0x69, 0x6d, 0x69, 0x74, 0x2d, 0x72, 0x65, 0x66,
        0x73, 0x3d, 0x31, 0x20, 0x6e, 0x6f, 0x2d, 0x6c, 0x69, 0x6d, 0x69, 0x74, 0x2d, 0x6d, 0x6f,
        0x64, 0x65, 0x73, 0x20, 0x6d, 0x65, 0x3d, 0x31, 0x20, 0x73, 0x75, 0x62, 0x6d, 0x65, 0x3d,
        0x32, 0x20, 0x6d, 0x65, 0x72, 0x61, 0x6e, 0x67, 0x65, 0x3d, 0x35, 0x37, 0x20, 0x74, 0x65,
        0x6d, 0x70, 0x6f, 0x72, 0x61, 0x6c, 0x2d, 0x6d, 0x76, 0x70, 0x20, 0x6e, 0x6f, 0x2d, 0x66,
        0x72, 0x61, 0x6d, 0x65, 0x2d, 0x64, 0x75, 0x70, 0x20, 0x6e, 0x6f, 0x2d, 0x68, 0x6d, 0x65,
        0x20, 0x77, 0x65, 0x69, 0x67, 0x68, 0x74, 0x70, 0x20, 0x77, 0x65, 0x69, 0x67, 0x68, 0x74,
        0x62, 0x20, 0x6e, 0x6f, 0x2d, 0x61, 0x6e, 0x61, 0x6c, 0x79, 0x7a, 0x65, 0x2d, 0x73, 0x72,
        0x63, 0x2d, 0x70, 0x69, 0x63, 0x73, 0x20, 0x64, 0x65, 0x62, 0x6c, 0x6f, 0x63, 0x6b, 0x3d,
        0x31, 0x3a, 0x31, 0x20, 0x73, 0x61, 0x6f, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x61, 0x6f, 0x2d,
        0x6e, 0x6f, 0x6e, 0x2d, 0x64, 0x65, 0x62, 0x6c, 0x6f, 0x63, 0x6b, 0x20, 0x72, 0x64, 0x3d,
        0x33, 0x20, 0x73, 0x65, 0x6c, 0x65, 0x63, 0x74, 0x69, 0x76, 0x65, 0x2d, 0x73, 0x61, 0x6f,
        0x3d, 0x34, 0x20, 0x65, 0x61, 0x72, 0x6c, 0x79, 0x2d, 0x73, 0x6b, 0x69, 0x70, 0x20, 0x72,
        0x73, 0x6b, 0x69, 0x70, 0x20, 0x6e, 0x6f, 0x2d, 0x66, 0x61, 0x73, 0x74, 0x2d, 0x69, 0x6e,
        0x74, 0x72, 0x61, 0x20, 0x6e, 0x6f, 0x2d, 0x74, 0x73, 0x6b, 0x69, 0x70, 0x2d, 0x66, 0x61,
        0x73, 0x74, 0x20, 0x6e, 0x6f, 0x2d, 0x63, 0x75, 0x2d, 0x6c, 0x6f, 0x73, 0x73, 0x6c, 0x65,
        0x73, 0x73, 0x20, 0x62, 0x2d, 0x69, 0x6e, 0x74, 0x72, 0x61, 0x20, 0x6e, 0x6f, 0x2d, 0x73,
        0x70, 0x6c, 0x69, 0x74, 0x72, 0x64, 0x2d, 0x73, 0x6b, 0x69, 0x70, 0x20, 0x72, 0x64, 0x70,
        0x65, 0x6e, 0x61, 0x6c, 0x74, 0x79, 0x3d, 0x30, 0x20, 0x70, 0x73, 0x79, 0x2d, 0x72, 0x64,
        0x3d, 0x32, 0x2e, 0x30, 0x30, 0x20, 0x70, 0x73, 0x79, 0x2d, 0x72, 0x64, 0x6f, 0x71, 0x3d,
        0x30, 0x2e, 0x30, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x72, 0x64, 0x2d, 0x72, 0x65, 0x66, 0x69,
        0x6e, 0x65, 0x20, 0x6e, 0x6f, 0x2d, 0x6c, 0x6f, 0x73, 0x73, 0x6c, 0x65, 0x73, 0x73, 0x20,
        0x63, 0x62, 0x71, 0x70, 0x6f, 0x66, 0x66, 0x73, 0x3d, 0x30, 0x20, 0x63, 0x72, 0x71, 0x70,
        0x6f, 0x66, 0x66, 0x73, 0x3d, 0x30, 0x20, 0x72, 0x63, 0x3d, 0x63, 0x72, 0x66, 0x20, 0x63,
        0x72, 0x66, 0x3d, 0x32, 0x38, 0x2e, 0x30, 0x20, 0x71, 0x63, 0x6f, 0x6d, 0x70, 0x3d, 0x30,
        0x2e, 0x36, 0x30, 0x20, 0x71, 0x70, 0x73, 0x74, 0x65, 0x70, 0x3d, 0x34, 0x20, 0x73, 0x74,
        0x61, 0x74, 0x73, 0x2d, 0x77, 0x72, 0x69, 0x74, 0x65, 0x3d, 0x30, 0x20, 0x73, 0x74, 0x61,
        0x74, 0x73, 0x2d, 0x72, 0x65, 0x61, 0x64, 0x3d, 0x30, 0x20, 0x69, 0x70, 0x72, 0x61, 0x74,
        0x69, 0x6f, 0x3d, 0x31, 0x2e, 0x34, 0x30, 0x20, 0x70, 0x62, 0x72, 0x61, 0x74, 0x69, 0x6f,
        0x3d, 0x31, 0x2e, 0x33, 0x30, 0x20, 0x61, 0x71, 0x2d, 0x6d, 0x6f, 0x64, 0x65, 0x3d, 0x32,
        0x20, 0x61, 0x71, 0x2d, 0x73, 0x74, 0x72, 0x65, 0x6e, 0x67, 0x74, 0x68, 0x3d, 0x31, 0x2e,
        0x30, 0x30, 0x20, 0x63, 0x75, 0x74, 0x72, 0x65, 0x65, 0x20, 0x7a, 0x6f, 0x6e, 0x65, 0x2d,
        0x63, 0x6f, 0x75, 0x6e, 0x74, 0x3d, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x74, 0x72, 0x69,
        0x63, 0x74, 0x2d, 0x63, 0x62, 0x72, 0x20, 0x71, 0x67, 0x2d, 0x73, 0x69, 0x7a, 0x65, 0x3d,
        0x33, 0x32, 0x20, 0x6e, 0x6f, 0x2d, 0x72, 0x63, 0x2d, 0x67, 0x72, 0x61, 0x69, 0x6e, 0x20,
        0x71, 0x70, 0x6d, 0x61, 0x78, 0x3d, 0x36, 0x39, 0x20, 0x71, 0x70, 0x6d, 0x69, 0x6e, 0x3d,
        0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x2d, 0x76, 0x62, 0x76, 0x20,
        0x73, 0x61, 0x72, 0x3d, 0x31, 0x20, 0x6f, 0x76, 0x65, 0x72, 0x73, 0x63, 0x61, 0x6e, 0x3d,
        0x30, 0x20, 0x76, 0x69, 0x64, 0x65, 0x6f, 0x66, 0x6f, 0x72, 0x6d, 0x61, 0x74, 0x3d, 0x35,
        0x20, 0x72, 0x61, 0x6e, 0x67, 0x65, 0x3d, 0x30, 0x20, 0x63, 0x6f, 0x6c, 0x6f, 0x72, 0x70,
        0x72, 0x69, 0x6d, 0x3d, 0x32, 0x20, 0x74, 0x72, 0x61, 0x6e, 0x73, 0x66, 0x65, 0x72, 0x3d,
        0x32, 0x20, 0x63, 0x6f, 0x6c, 0x6f, 0x72, 0x6d, 0x61, 0x74, 0x72, 0x69, 0x78, 0x3d, 0x32,
        0x20, 0x63, 0x68, 0x72, 0x6f, 0x6d, 0x61, 0x6c, 0x6f, 0x63, 0x3d, 0x30, 0x20, 0x64, 0x69,
        0x73, 0x70, 0x6c, 0x61, 0x79, 0x2d, 0x77, 0x69, 0x6e, 0x64, 0x6f, 0x77, 0x3d, 0x30, 0x20,
        0x63, 0x6c, 0x6c, 0x3d, 0x30, 0x2c, 0x30, 0x20, 0x6d, 0x69, 0x6e, 0x2d, 0x6c, 0x75, 0x6d,
        0x61, 0x3d, 0x30, 0x20, 0x6d, 0x61, 0x78, 0x2d, 0x6c, 0x75, 0x6d, 0x61, 0x3d, 0x32, 0x35,
        0x35, 0x20, 0x6c, 0x6f, 0x67, 0x32, 0x2d, 0x6d, 0x61, 0x78, 0x2d, 0x70, 0x6f, 0x63, 0x2d,
        0x6c, 0x73, 0x62, 0x3d, 0x38, 0x20, 0x76, 0x75, 0x69, 0x2d, 0x74, 0x69, 0x6d, 0x69, 0x6e,
        0x67, 0x2d, 0x69, 0x6e, 0x66, 0x6f, 0x20, 0x76, 0x75, 0x69, 0x2d, 0x68, 0x72, 0x64, 0x2d,
        0x69, 0x6e, 0x66, 0x6f, 0x20, 0x73, 0x6c, 0x69, 0x63, 0x65, 0x73, 0x3d, 0x31, 0x20, 0x6e,
        0x6f, 0x2d, 0x6f, 0x70, 0x74, 0x2d, 0x71, 0x70, 0x2d, 0x70, 0x70, 0x73, 0x20, 0x6e, 0x6f,
        0x2d, 0x6f, 0x70, 0x74, 0x2d, 0x72, 0x65, 0x66, 0x2d, 0x6c, 0x69, 0x73, 0x74, 0x2d, 0x6c,
        0x65, 0x6e, 0x67, 0x74, 0x68, 0x2d, 0x70, 0x70, 0x73, 0x20, 0x6e, 0x6f, 0x2d, 0x6d, 0x75,
        0x6c, 0x74, 0x69, 0x2d, 0x70, 0x61, 0x73, 0x73, 0x2d, 0x6f, 0x70, 0x74, 0x2d, 0x72, 0x70,
        0x73, 0x20, 0x73, 0x63, 0x65, 0x6e, 0x65, 0x63, 0x75, 0x74, 0x2d, 0x62, 0x69, 0x61, 0x73,
        0x3d, 0x30, 0x2e, 0x30, 0x35, 0x20, 0x6e, 0x6f, 0x2d, 0x6f, 0x70, 0x74, 0x2d, 0x63, 0x75,
        0x2d, 0x64, 0x65, 0x6c, 0x74, 0x61, 0x2d, 0x71, 0x70, 0x20, 0x6e, 0x6f, 0x2d, 0x61, 0x71,
        0x2d, 0x6d, 0x6f, 0x74, 0x69, 0x6f, 0x6e, 0x20, 0x6e, 0x6f, 0x2d, 0x68, 0x64, 0x72, 0x31,
        0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x68, 0x64, 0x72, 0x31, 0x30, 0x2d, 0x6f, 0x70, 0x74, 0x20,
        0x6e, 0x6f, 0x2d, 0x64, 0x68, 0x64, 0x72, 0x31, 0x30, 0x2d, 0x6f, 0x70, 0x74, 0x20, 0x6e,
        0x6f, 0x2d, 0x69, 0x64, 0x72, 0x2d, 0x72, 0x65, 0x63, 0x6f, 0x76, 0x65, 0x72, 0x79, 0x2d,
        0x73, 0x65, 0x69, 0x20, 0x61, 0x6e, 0x61, 0x6c, 0x79, 0x73, 0x69, 0x73, 0x2d, 0x72, 0x65,
        0x75, 0x73, 0x65, 0x2d, 0x6c, 0x65, 0x76, 0x65, 0x6c, 0x3d, 0x30, 0x20, 0x61, 0x6e, 0x61,
        0x6c, 0x79, 0x73, 0x69, 0x73, 0x2d, 0x73, 0x61, 0x76, 0x65, 0x2d, 0x72, 0x65, 0x75, 0x73,
        0x65, 0x2d, 0x6c, 0x65, 0x76, 0x65, 0x6c, 0x3d, 0x30, 0x20, 0x61, 0x6e, 0x61, 0x6c, 0x79,
        0x73, 0x69, 0x73, 0x2d, 0x6c, 0x6f, 0x61, 0x64, 0x2d, 0x72, 0x65, 0x75, 0x73, 0x65, 0x2d,
        0x6c, 0x65, 0x76, 0x65, 0x6c, 0x3d, 0x30, 0x20, 0x73, 0x63, 0x61, 0x6c, 0x65, 0x2d, 0x66,
        0x61, 0x63, 0x74, 0x6f, 0x72, 0x3d, 0x30, 0x20, 0x72, 0x65, 0x66, 0x69, 0x6e, 0x65, 0x2d,
        0x69, 0x6e, 0x74, 0x72, 0x61, 0x3d, 0x30, 0x20, 0x72, 0x65, 0x66, 0x69, 0x6e, 0x65, 0x2d,
        0x69, 0x6e, 0x74, 0x65, 0x72, 0x3d, 0x30, 0x20, 0x72, 0x65, 0x66, 0x69, 0x6e, 0x65, 0x2d,
        0x6d, 0x76, 0x3d, 0x31, 0x20, 0x72, 0x65, 0x66, 0x69, 0x6e, 0x65, 0x2d, 0x63, 0x74, 0x75,
        0x2d, 0x64, 0x69, 0x73, 0x74, 0x6f, 0x72, 0x74, 0x69, 0x6f, 0x6e, 0x3d, 0x30, 0x20, 0x6e,
        0x6f, 0x2d, 0x6c, 0x69, 0x6d, 0x69, 0x74, 0x2d, 0x73, 0x61, 0x6f, 0x20, 0x63, 0x74, 0x75,
        0x2d, 0x69, 0x6e, 0x66, 0x6f, 0x3d, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x6c, 0x6f, 0x77, 0x70,
        0x61, 0x73, 0x73, 0x2d, 0x64, 0x63, 0x74, 0x20, 0x72, 0x65, 0x66, 0x69, 0x6e, 0x65, 0x2d,
        0x61, 0x6e, 0x61, 0x6c, 0x79, 0x73, 0x69, 0x73, 0x2d, 0x74, 0x79, 0x70, 0x65, 0x3d, 0x30,
        0x20, 0x63, 0x6f, 0x70, 0x79, 0x2d, 0x70, 0x69, 0x63, 0x3d, 0x31, 0x20, 0x6d, 0x61, 0x78,
        0x2d, 0x61, 0x75, 0x73, 0x69, 0x7a, 0x65, 0x2d, 0x66, 0x61, 0x63, 0x74, 0x6f, 0x72, 0x3d,
        0x31, 0x2e, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x64, 0x79, 0x6e, 0x61, 0x6d, 0x69, 0x63, 0x2d,
        0x72, 0x65, 0x66, 0x69, 0x6e, 0x65, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x69, 0x6e, 0x67, 0x6c,
        0x65, 0x2d, 0x73, 0x65, 0x69, 0x20, 0x6e, 0x6f, 0x2d, 0x68, 0x65, 0x76, 0x63, 0x2d, 0x61,
        0x71, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x76, 0x74, 0x20, 0x6e, 0x6f, 0x2d, 0x66, 0x69, 0x65,
        0x6c, 0x64, 0x20, 0x71, 0x70, 0x2d, 0x61, 0x64, 0x61, 0x70, 0x74, 0x61, 0x74, 0x69, 0x6f,
        0x6e, 0x2d, 0x72, 0x61, 0x6e, 0x67, 0x65, 0x3d, 0x31, 0x2e, 0x30, 0x30, 0x20, 0x73, 0x63,
        0x65, 0x6e, 0x65, 0x63, 0x75, 0x74, 0x2d, 0x61, 0x77, 0x61, 0x72, 0x65, 0x2d, 0x71, 0x70,
        0x3d, 0x30, 0x63, 0x6f, 0x6e, 0x66, 0x6f, 0x72, 0x6d, 0x61, 0x6e, 0x63, 0x65, 0x2d, 0x77,
        0x69, 0x6e, 0x64, 0x6f, 0x77, 0x2d, 0x6f, 0x66, 0x66, 0x73, 0x65, 0x74, 0x73, 0x20, 0x72,
        0x69, 0x67, 0x68, 0x74, 0x3d, 0x30, 0x20, 0x62, 0x6f, 0x74, 0x74, 0x6f, 0x6d, 0x3d, 0x30,
        0x20, 0x64, 0x65, 0x63, 0x6f, 0x64, 0x65, 0x72, 0x2d, 0x6d, 0x61, 0x78, 0x2d, 0x72, 0x61,
        0x74, 0x65, 0x3d, 0x30, 0x20, 0x6e, 0x6f, 0x2d, 0x76, 0x62, 0x76, 0x2d, 0x6c, 0x69, 0x76,
        0x65, 0x2d, 0x6d, 0x75, 0x6c, 0x74, 0x69, 0x2d, 0x70, 0x61, 0x73, 0x73, 0x20, 0x6e, 0x6f,
        0x2d, 0x6d, 0x63, 0x73, 0x74, 0x66, 0x20, 0x6e, 0x6f, 0x2d, 0x73, 0x62, 0x72, 0x63, 0x20,
        0x6e, 0x6f, 0x2d, 0x66, 0x72, 0x61, 0x6d, 0x65, 0x2d, 0x72, 0x63, 0x80, 0x00, 0x00, 0x00,
        0x0a, 0x66, 0x69, 0x65, 0x6c, 0x01, 0x00, 0x00, 0x00, 0x00, 0x10, 0x70, 0x61, 0x73, 0x70,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x14, 0x62, 0x74, 0x72,
        0x74, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x1a, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x18, 0x73, 0x74, 0x74, 0x73, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
        0x00, 0x00, 0x0c, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x14, 0x73, 0x74, 0x73, 0x73,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x18, 0x73, 0x64, 0x74, 0x70, 0x00, 0x00, 0x00, 0x00, 0x20, 0x10, 0x10, 0x18, 0x18, 0x18,
        0x10, 0x10, 0x18, 0x10, 0x10, 0x18, 0x00, 0x00, 0x00, 0x68, 0x63, 0x74, 0x74, 0x73, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x04, 0x00,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x06,
        0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
        0x02, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
        0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
        0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1c, 0x73, 0x74, 0x73, 0x63, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x0c, 0x00,
        0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x44, 0x73, 0x74, 0x73, 0x7a, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x08, 0x05, 0x00, 0x00, 0x05,
        0x18, 0x00, 0x00, 0x01, 0x13, 0x00, 0x00, 0x00, 0xf8, 0x00, 0x00, 0x00, 0x9d, 0x00, 0x00,
        0x00, 0xd1, 0x00, 0x00, 0x03, 0xe9, 0x00, 0x00, 0x01, 0x3a, 0x00, 0x00, 0x00, 0xa1, 0x00,
        0x00, 0x02, 0x86, 0x00, 0x00, 0x01, 0x14, 0x00, 0x00, 0x00, 0xf3, 0x00, 0x00, 0x00, 0x14,
        0x73, 0x74, 0x63, 0x6f, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x2c, 0x00, 0x00, 0x00, 0x61, 0x75, 0x64, 0x74, 0x61, 0x00, 0x00, 0x00, 0x59, 0x6d, 0x65,
        0x74, 0x61, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x68, 0x64, 0x6c, 0x72, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x6d, 0x64, 0x69, 0x72, 0x61, 0x70, 0x70, 0x6c,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2c, 0x69, 0x6c,
        0x73, 0x74, 0x00, 0x00, 0x00, 0x24, 0xa9, 0x74, 0x6f, 0x6f, 0x00, 0x00, 0x00, 0x1c, 0x64,
        0x61, 0x74, 0x61, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x4c, 0x61, 0x76, 0x66,
        0x36, 0x32, 0x2e, 0x33, 0x2e, 0x31, 0x30, 0x30,
    ];

    /// Exact FNV-1a 64-bit hashes for each I420 frame of `MP4_PB_160X128` in display order.
    pub(crate) const MP4_PB_160X128_HASHES: &[u64] = &[
        0x5f33b24ddb109386,
        0x0fa117e0841d9962,
        0xedc2d3e5e05d0a2e,
        0x8879d95a16d54882,
        0xb89de6b6b7029b46,
        0x53f24d61a9633e03,
        0x22eed91a277ccf93,
        0x6f7d23cb5ca4a812,
        0xc74ec45cb064e3f3,
        0x22e528b574e17282,
        0x19e0aae84582ff90,
        0xc54d3fd2e4c37fe0,
    ];

    fn test_fnv1a64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    #[test]
    fn hevc_mini_64x64_pb_bit_exact() {
        let mut dec = HevcDecoder::new();
        let frames = dec.decode_annex_b(MINI_64X64_PB).unwrap();
        assert_eq!(frames.len(), MINI_64X64_PB_HASHES.len());
        for (i, (f, &exp_hash)) in frames.iter().zip(MINI_64X64_PB_HASHES.iter()).enumerate() {
            assert_eq!((f.width, f.height), (64, 64), "frame {i} dims");
            assert_eq!(test_fnv1a64(&f.to_i420()), exp_hash, "frame {i} hash");
        }
    }

    #[test]
    fn hevc_mini_mp4_hvcc_pb_bit_exact() {
        let (hvcc, samples) = extract_mp4_hevc_samples(MP4_PB_160X128).unwrap();
        let mut dec = HevcDecoder::new();
        dec.configure_hvcc(&hvcc).unwrap();
        assert_eq!(dec.first_sps().unwrap().cropped_dimensions(), (160, 128));
        let mut frames = Vec::new();
        for s in &samples {
            frames.extend(dec.decode_mp4_sample(s).unwrap());
        }
        dec.flush();
        frames.extend(dec.take_frames());
        assert_eq!(frames.len(), MP4_PB_160X128_HASHES.len());
        for (i, (f, &exp_hash)) in frames.iter().zip(MP4_PB_160X128_HASHES.iter()).enumerate() {
            assert_eq!((f.width, f.height), (160, 128), "mp4 frame {i} dims");
            assert_eq!(test_fnv1a64(&f.to_i420()), exp_hash, "mp4 frame {i} hash");
        }
    }

    /// Embedded 64x64 HEVC Main10 (`yuv420p10le`, `hvc1`) I+P+B MP4 clip (6 frames, `libx265`).
    pub(crate) const HEVC10_IPB_MP4_HEX: &str = concat!(
        "0000001c6674797069736f6d0000020069736f6d69736f326d7034310000000866726565000012606d646174000009154e01",
        "05ffffffffffffffffff102ca2de09b51747dbbb55a4fe7fc2fc4e7832363520286275696c642032313529202d20342e312b",
        "3231312d3965353531613939343a5b57696e646f77735d5b4743432031352e322e305d5b3634206269745d20313062697420",
        "2d20482e3236352f4845564320636f646563202d20436f7079726967687420323031332d3230313820286329204d756c7469",
        "636f7265776172652c20496e63202d20687474703a2f2f783236352e6f7267202d206f7074696f6e733a2063707569643d31",
        "313131303339206672616d652d746872656164733d31206e756d612d706f6f6c733d3234206e6f2d777070206e6f2d706d6f",
        "6465206e6f2d706d65206e6f2d70736e72206e6f2d7373696d206c6f672d6c6576656c3d302062697464657074683d313020",
        "696e7075742d6373703d31206670733d33302f3120696e7075742d7265733d363478363420696e7465726c6163653d302074",
        "6f74616c2d6672616d65733d30206c6576656c2d6964633d3020686967682d746965723d31207568642d62643d3020726566",
        "3d32206e6f2d616c6c6f772d6e6f6e2d636f6e666f726d616e6365207265706561742d6865616465727320616e6e65786220",
        "6e6f2d617564206e6f2d656f62206e6f2d656f73206e6f2d68726420696e666f20686173683d302074656d706f72616c2d6c",
        "61796572733d30206f70656e2d676f70206d696e2d6b6579696e743d33206b6579696e743d333020676f702d6c6f6f6b6168",
        "6561643d3020626672616d65733d3220622d61646170743d3020622d707972616d696420626672616d652d626961733d3020",
        "72632d6c6f6f6b61686561643d3130206c6f6f6b61686561642d736c696365733d30207363656e656375743d3430206e6f2d",
        "686973742d7363656e65637574207261646c3d30206e6f2d73706c696365206e6f2d696e7472612d72656672657368206374",
        "753d3634206d696e2d63752d73697a653d38206e6f2d72656374206e6f2d616d70206d61782d74752d73697a653d33322074",
        "752d696e7465722d64657074683d312074752d696e7472612d64657074683d31206c696d69742d74753d302072646f712d6c",
        "6576656c3d302064796e616d69632d72643d302e3030206e6f2d7373696d2d7264207369676e68696465206e6f2d74736b69",
        "70206e722d696e7472613d30206e722d696e7465723d30206e6f2d636f6e73747261696e65642d696e747261207374726f6e",
        "672d696e7472612d736d6f6f7468696e67206d61782d6d657267653d33206c696d69742d726566733d31206e6f2d6c696d69",
        "742d6d6f646573206d653d31207375626d653d32206d6572616e67653d35372074656d706f72616c2d6d7670206e6f2d6672",
        "616d652d647570206e6f2d686d65206e6f2d77656967687470206e6f2d77656967687462206e6f2d616e616c797a652d7372",
        "632d70696373206465626c6f636b3d303a302073616f206e6f2d73616f2d6e6f6e2d6465626c6f636b2072643d332073656c",
        "6563746976652d73616f3d34206561726c792d736b69702072736b6970206e6f2d666173742d696e747261206e6f2d74736b",
        "69702d66617374206e6f2d63752d6c6f73736c65737320622d696e747261206e6f2d73706c697472642d736b697020726470",
        "656e616c74793d30207073792d72643d322e3030207073792d72646f713d302e3030206e6f2d72642d726566696e65206e6f",
        "2d6c6f73736c65737320636271706f6666733d3020637271706f6666733d302072633d637266206372663d32322e30207163",
        "6f6d703d302e3630207170737465703d342073746174732d77726974653d302073746174732d726561643d30206970726174",
        "696f3d312e3430207062726174696f3d312e33302061712d6d6f64653d312061712d737472656e6774683d302e3030206375",
        "74726565207a6f6e652d636f756e743d30206e6f2d7374726963742d6362722071672d73697a653d3332206e6f2d72632d67",
        "7261696e2071706d61783d36392071706d696e3d30206e6f2d636f6e73742d766276207361723d31206f7665727363616e3d",
        "3020766964656f666f726d61743d352072616e67653d3020636f6c6f727072696d3d32207472616e736665723d3220636f6c",
        "6f726d61747269783d32206368726f6d616c6f633d3020646973706c61792d77696e646f773d3020636c6c3d302c30206d69",
        "6e2d6c756d613d30206d61782d6c756d613d31303233206c6f67322d6d61782d706f632d6c73623d38207675692d74696d69",
        "6e672d696e666f207675692d6872642d696e666f20736c696365733d31206e6f2d6f70742d71702d707073206e6f2d6f7074",
        "2d7265662d6c6973742d6c656e6774682d707073206e6f2d6d756c74692d706173732d6f70742d727073207363656e656375",
        "742d626961733d302e3035206e6f2d6f70742d63752d64656c74612d7170206e6f2d61712d6d6f74696f6e206e6f2d686472",
        "3130206e6f2d68647231302d6f7074206e6f2d6468647231302d6f7074206e6f2d6964722d7265636f766572792d73656920",
        "616e616c797369732d72657573652d6c6576656c3d3020616e616c797369732d736176652d72657573652d6c6576656c3d30",
        "20616e616c797369732d6c6f61642d72657573652d6c6576656c3d30207363616c652d666163746f723d3020726566696e65",
        "2d696e7472613d3020726566696e652d696e7465723d3020726566696e652d6d763d3120726566696e652d6374752d646973",
        "746f7274696f6e3d30206e6f2d6c696d69742d73616f206374752d696e666f3d30206e6f2d6c6f77706173732d6463742072",
        "6566696e652d616e616c797369732d747970653d3020636f70792d7069633d31206d61782d617573697a652d666163746f72",
        "3d312e30206e6f2d64796e616d69632d726566696e65206e6f2d73696e676c652d736569206e6f2d686576632d6171206e6f",
        "2d737674206e6f2d6669656c642071702d61646170746174696f6e2d72616e67653d312e3030207363656e656375742d6177",
        "6172652d71703d30636f6e666f726d616e63652d77696e646f772d6f6666736574732072696768743d3020626f74746f6d3d",
        "30206465636f6465722d6d61782d726174653d30206e6f2d7662762d6c6976652d6d756c74692d70617373206e6f2d6d6373",
        "7466206e6f2d73627263206e6f2d6672616d652d726380000004fd2801af26b5a8ddc2d464e4774793e2c83ef1021c4b1ed8",
        "9008e76507f9a344cffef1afd2021c7056d0c1bd2909d95fda39045428301a67443c0c24dcacc436b14f57e362e864d28cf3",
        "9e1ac856d4e65a608ca64caab629bfffbeeff69254e7575ba0a3c92e1d3d827a116eca077725b1db295ebc54e7ed62274716",
        "6fabb9c1eb2d5a9f8849b3a944bc1bf3af02b1af9f6f8b418db901c1c60c18c1ec0490dd4de625b9717f3700e240d31dfe2b",
        "70ccadcb26556a3f59ad061b499de7dd68f0cb2395271b48d779a93b697c876e1adee78fe0854d6e143048a2b1bcc13054b8",
        "987626015942475eb5d0a36bd3456bba265f67b5b8e6e416b5ed406566d2d3626540d9fcbf9de49e2e8c1545400e26952a4b",
        "7031e541695191553ae343caf534835f20eedd61d75e045eee0f36ab6f14bd7551f84294006d4b51f30406137dbe62d20046",
        "369f6e100ecf2d3a6a458e32f3f30577b086fe615e516aeaaff034b852bc1ad649f4f71a6314d98f77702982db654eaad49c",
        "71a0faf1d3a2f99d79d2a165aa79931bdc5f75122fb48142fe26aacb105f1413cbe82107d961c851dc3d3ca9c260a1767d81",
        "6a03b268a9795c87353e939e30fd6568226e6399df15601eba3331d832956cb73fbafc3104ce79b13e210f0a0d444e9d0301",
        "e7a305472111f2b91bd73d08805c04aa72e28955b3838682f2c8d1863b1370b9b0bc04959f4614514c6f967d4e2a46880f13",
        "9c508b8b4475f173513bef84ade33a063b4cd94b55968c29ad2b5301b7d6a73fd3d992fb2b49b158f003d00a067e0bf769ab",
        "7e3fd74b687eb6caba220e0b5847f1ca4d105a453286befd82a527944e0091ff94d8888ca2a1b3c2217da482e24f06ba3a4c",
        "0bb28f72c281535c8ceac3df2f33dc9666b93ba1ff22f1caa20f47472d46079d950d6325fa1768339fd3db9e44ccfb5a24bf",
        "b5af541c782c0440772ca1bf2cc4177e4020967a12d5f38fa1c07964dbbb1993ad82aa37ecbaa237206653cfb48bbc466eb5",
        "302e52f1f1df81e108cdb2805817620a6259ba311df4fd3713d4525b9c0889e2912d9c246e2e222f0f7029138e1ec028b9f5",
        "26b47116a05f88f4c3ff910602107b183492c83a76a8c9dd7c3ca8630bf7401319027f0dc898532cb834efad13048ca05fe1",
        "44cefa96799fffbe38d5fe48dac11def45730b559c6ab427f697e40abcd028bf9c4ca98f98cd0cc96d7b897255959db38112",
        "95c62ce15eda3063e7cb63358de743df85a97a717ef46e95d7795b6690ed8c58d2069ca1acdee78557e8b740b4d66b81c04f",
        "d6015891d3a7b1e2f638aa61bea3d14015fc47f0af0860f055344eb37f53b919c464b395930a967bd18e27bcdbbaf464ab60",
        "8fa379bb959f7a9caed85d8b9ace2b374bb1bad485d9ca9bb470f3281892f7eb6ce1b26f28abce6c2211647ea5f3fb89cf70",
        "debf0e919e94b09d3cf578bf9215ac3a30c13e26844950491d92d1dc6c3dc09c42fd3bb4097a69fb13091dffc96036001315",
        "8f743280e53565ef136871a90c947ca95952afe1f0bf72371b7eb08f81521441d9f458ac83d7aa8a94cfff17af9aaf517704",
        "f33945913c5f8c0b919485dfd536f05f1ce4810a32249e893254a862426815150926c3cb7cd31b43e2c637acec0dea18db57",
        "ea5951befe00d7119e3efa67e0664ac2abcf80bcca541f790e7960c7be733afdb22219ee56b49e681c40936533aafc58ea20",
        "bdae48be06862f30646c707f181e39a466798b1d50319f8873854d30b43825d0ebffa3e592fcb7e534f2041885218502b844",
        "06a49f800000014a0201d0195f991059f626b0cb8e3efd467f09829098db9357ef5b7d33d22418d74555817769520f9c899f",
        "f69f7277473feb940166e46ef637f48335ae853831fa34fad096587137dde25458dfb62b5165cc4c479d11da619c3a12a83e",
        "19fea7d5ca045d2a64779acaa89583a45e07d02d6c23e6aef41f695c7006520a8844b9fa79d32eb69fa8892e42c44b857515",
        "c7cc07c86609041391935070b7b258a47a15f307461ce4c16ffda7f51bb6f65ff0fd6d4f11ec8c4b1468bdd8b504478247e8",
        "a2a5d5b71096fe03a1da34ee7d77af422e7c25bc7aeda245a970484e7a4b67f596e563ee162a4bb31b9f58eb10b95d3891f0",
        "95c4630165691beaa3d3a708a5ffefb6b123505cc50ad9efa60930b07a8706037c56e15f2243d4761c6097890decbeddbf77",
        "3fcf8c11fce6a57b855635e35c4efdbae8602413330a9172a73f21c1c2da52e4bdefed07942a000000940201e04497e199fe",
        "e0404f86cb27cc7a28cb63b0e355fafea4f73cdb26a10b7dfdf42d5c571262252341593e37fe31ee240f2325504bcd159ae6",
        "c1de97fafa5a3e99e5ca9bafe921bde8e854e8fbdbfe145b3401c1ee946ce9d8c7fa5d2ec2b50836ee3f8badd410d22680e4",
        "d2f0047b74afab76a75976fff3a0869c33fb236dd8ff406491bfc6dfcf1f89e1f9ea2700466bee9c000000860001e024fffa",
        "2c46e4b3186ba001e8075caad708387fa049b1d0ba661e8edb16289f589eeb45d98ea6e1b57e15217b9685c52e7752353afe",
        "b94c33653776cbe6418f97623819fc817695b917e5d2dc7aac9a7eecc89ed5dc9178d38a369b4f107048b3824efb2c2177c6",
        "11a185660ce65c9bd77bd679ec3a4ec9685cf240fb7c9c4627545460000001240201d02895d7d591af02331f1bcf317a0796",
        "eb8fed34f12467432b43c9c3cfff7c218ad6fadb456dd8991242b8a02b2297252371314b0295f5813f5086219d3aa4e67c33",
        "030a4811c99505eb5af94248cc7f9c9c2a26afbeb20d1bfcc395f37a5512177f2f7a19fedee4a5e672a295fac3d3ae7203ff",
        "d4b9e2bd59a09de19447f0df70ddc95e28b077ccafbcf2c9b9df1ac1a12c17ef27b8ed47a92e4d0053ff99fb179ad9831035",
        "1fc1587965c2ee0d2299a0cf61a3b94c7d67a2895365b3829981cf3a9b9c61954703c49fe5c2f00c659b2e625cfb9f9f3434",
        "578703fd6dc286479b6fe0ee2f6c5df617ca0a415190ecef6fbc1b02c2a672d352e9d1567be77bf81508b4411a2e2074ce06",
        "fa1c6ce87cb91e29d6c24a39b7f63bf238eb20739bfb0280000000a20001e0822f5fd46230fac7f80c34ffe8ed30db61500a",
        "3de87de28b2680fc08e25bf1adb71cc1f2794d5645eaba9052cb6fd75d6da606f2b8eae15e1520402b8adfff974e7f54f824",
        "ce13a31b3baa2c985c2f64c7f685241345e914d778638313c5294129c54bb101950c8f387d4a3a29b8887e6908510a416e6d",
        "53ea556fb8896882a99d19f3d12bec6d69ac3e9a5621d697e9e58968439a8817a4c82e92adfda57e000003a36d6f6f760000",
        "006c6d766864000000000000000000000000000003e800000078000100000100000000000000000000000001000000000000",
        "0000000000000000000100000000000000000000000000004000000000000000000000000000000000000000000000000000",
        "000000000002000002ce7472616b0000005c746b686400000003000000000000000000000001000000000000007800000000",
        "0000000000000000000000000001000000000000000000000000000000010000000000000000000000000000400000000040",
        "00000040000000000024656474730000001c656c73740000000000000001000000780001770000010000000002466d646961",
        "000000206d64686400000000000000000000000000124f800003a97e55c400000000002d68646c7200000000000000007669",
        "6465000000000000000000000000566964656f48616e646c657200000001f16d696e6600000014766d686400000001000000",
        "00000000000000002464696e660000001c6472656600000000000000010000000c75726c2000000001000001b17374626c00",
        "000101737473640000000000000001000000f168766331000000000000000100000000000000000000000000000000004000",
        "40004800000048000000000000000100000000000000000000000000000000000000000000000000000000000000000018ff",
        "ff00000077687663430102200000009000000000001ef000fcfdfafa00000f03a00001001840010c01ffff02200000030090",
        "000003000003001e959009a10001002a42010102200000030090000003000003001ea0208104d96564924caf016808000003",
        "000800000300f040a2000100074401c172b02240000000107061737000000001000000010000001462747274000000000002",
        "ddc10002ddc1000000387374747300000000000000050000000100009c400000000100009c3f0000000100009c4000000001",
        "00009c3f0000000200009c4000000014737473730000000000000001000000010000001c7374736300000000000000010000",
        "000100000006000000010000002c7374737a00000000000000000000000600000e1a0000014e000000980000008a00000128",
        "000000a6000000147374636f00000000000000010000002c0000006175647461000000596d65746100000000000000216864",
        "6c7200000000000000006d6469726170706c0000000000000000000000002c696c737400000024a9746f6f0000001c646174",
        "6100000001000000004c61766636322e332e313030",
    );

    /// Exact FNV-1a 64-bit hashes for each YUV420P10LE frame of `HEVC10_IPB_MP4_HEX`.
    pub(crate) const HEVC10_IPB_MP4_HASHES: &[u64] = &[
        0x8c5d40b1b89ccb35,
        0xf8b8061f418e33a0,
        0xea658ac1b6bbed09,
        0xfa3df8d5e32ce0d2,
        0x6a4d8797ebd9519d,
        0xa3420a765ce5b767,
    ];

    /// Embedded 64x64 HEVC Main10 Annex B weighted-P fade clip (4 frames, `libx265`).
    const HEVC10_WP_H265_HEX: &str = concat!(
        "0000000140010c01ffff02200000030090000003000003001e9280900000000142010102200000030090000003000003001e",
        "a0208104d964a924caf0168080000003008000000f04000000014401c171a1120000014e0105ffffffffffffffffd32ca2de",
        "09b51747dbbb55a4fe7fc2fc4e7832363520286275696c642032313529202d20342e312b3231312d3965353531613939343a",
        "5b57696e646f77735d5b4743432031352e322e305d5b3634206269745d203130626974202d20482e3236352f484556432063",
        "6f646563202d20436f7079726967687420323031332d3230313820286329204d756c7469636f7265776172652c20496e6320",
        "2d20687474703a2f2f783236352e6f7267202d206f7074696f6e733a2063707569643d31313131303339206672616d652d74",
        "6872656164733d31206e756d612d706f6f6c733d3234206e6f2d777070206e6f2d706d6f6465206e6f2d706d65206e6f2d70",
        "736e72206e6f2d7373696d206c6f672d6c6576656c3d302062697464657074683d313020696e7075742d6373703d31206670",
        "733d33302f3120696e7075742d7265733d363478363420696e7465726c6163653d3020746f74616c2d6672616d65733d3020",
        "6c6576656c2d6964633d3020686967682d746965723d31207568642d62643d30207265663d33206e6f2d616c6c6f772d6e6f",
        "6e2d636f6e666f726d616e6365207265706561742d6865616465727320616e6e657862206e6f2d617564206e6f2d656f6220",
        "6e6f2d656f73206e6f2d68726420696e666f20686173683d302074656d706f72616c2d6c61796572733d30206f70656e2d67",
        "6f70206d696e2d6b6579696e743d33206b6579696e743d333020676f702d6c6f6f6b61686561643d3020626672616d65733d",
        "3020622d61646170743d32206e6f2d622d707972616d696420626672616d652d626961733d302072632d6c6f6f6b61686561",
        "643d3230206c6f6f6b61686561642d736c696365733d30207363656e656375743d3430206e6f2d686973742d7363656e6563",
        "7574207261646c3d30206e6f2d73706c696365206e6f2d696e7472612d72656672657368206374753d3634206d696e2d6375",
        "2d73697a653d38206e6f2d72656374206e6f2d616d70206d61782d74752d73697a653d33322074752d696e7465722d646570",
        "74683d312074752d696e7472612d64657074683d31206c696d69742d74753d302072646f712d6c6576656c3d302064796e61",
        "6d69632d72643d302e3030206e6f2d7373696d2d7264207369676e68696465206e6f2d74736b6970206e722d696e7472613d",
        "30206e722d696e7465723d30206e6f2d636f6e73747261696e65642d696e747261207374726f6e672d696e7472612d736d6f",
        "6f7468696e67206d61782d6d657267653d33206c696d69742d726566733d31206e6f2d6c696d69742d6d6f646573206d653d",
        "31207375626d653d32206d6572616e67653d35372074656d706f72616c2d6d7670206e6f2d6672616d652d647570206e6f2d",
        "686d652077656967687470206e6f2d77656967687462206e6f2d616e616c797a652d7372632d70696373206465626c6f636b",
        "3d303a302073616f206e6f2d73616f2d6e6f6e2d6465626c6f636b2072643d332073656c6563746976652d73616f3d342065",
        "61726c792d736b69702072736b6970206e6f2d666173742d696e747261206e6f2d74736b69702d66617374206e6f2d63752d",
        "6c6f73736c65737320622d696e747261206e6f2d73706c697472642d736b697020726470656e616c74793d30207073792d72",
        "643d322e3030207073792d72646f713d302e3030206e6f2d72642d726566696e65206e6f2d6c6f73736c6573732063627170",
        "6f6666733d3020637271706f6666733d302072633d6371702071703d3232206970726174696f3d312e34302061712d6d6f64",
        "653d302061712d737472656e6774683d302e3030206e6f2d637574726565207a6f6e652d636f756e743d30206e6f2d737472",
        "6963742d6362722071672d73697a653d3634206e6f2d72632d677261696e2071706d61783d36392071706d696e3d30206e6f",
        "2d636f6e73742d766276207361723d31206f7665727363616e3d3020766964656f666f726d61743d352072616e67653d3020",
        "636f6c6f727072696d3d32207472616e736665723d3220636f6c6f726d61747269783d32206368726f6d616c6f633d302064",
        "6973706c61792d77696e646f773d3020636c6c3d302c30206d696e2d6c756d613d30206d61782d6c756d613d31303233206c",
        "6f67322d6d61782d706f632d6c73623d38207675692d74696d696e672d696e666f207675692d6872642d696e666f20736c69",
        "6365733d31206e6f2d6f70742d71702d707073206e6f2d6f70742d7265662d6c6973742d6c656e6774682d707073206e6f2d",
        "6d756c74692d706173732d6f70742d727073207363656e656375742d626961733d302e3035206e6f2d6f70742d63752d6465",
        "6c74612d7170206e6f2d61712d6d6f74696f6e206e6f2d6864723130206e6f2d68647231302d6f7074206e6f2d6468647231",
        "302d6f7074206e6f2d6964722d7265636f766572792d73656920616e616c797369732d72657573652d6c6576656c3d302061",
        "6e616c797369732d736176652d72657573652d6c6576656c3d3020616e616c797369732d6c6f61642d72657573652d6c6576",
        "656c3d30207363616c652d666163746f723d3020726566696e652d696e7472613d3020726566696e652d696e7465723d3020",
        "726566696e652d6d763d3120726566696e652d6374752d646973746f7274696f6e3d30206e6f2d6c696d69742d73616f2063",
        "74752d696e666f3d30206e6f2d6c6f77706173732d64637420726566696e652d616e616c797369732d747970653d3020636f",
        "70792d7069633d31206d61782d617573697a652d666163746f723d312e30206e6f2d64796e616d69632d726566696e65206e",
        "6f2d73696e676c652d736569206e6f2d686576632d6171206e6f2d737674206e6f2d6669656c642071702d61646170746174",
        "696f6e2d72616e67653d312e3030207363656e656375742d61776172652d71703d30636f6e666f726d616e63652d77696e64",
        "6f772d6f6666736574732072696768743d3020626f74746f6d3d30206465636f6465722d6d61782d726174653d30206e6f2d",
        "7662762d6c6976652d6d756c74692d70617373206e6f2d6d63737466206e6f2d73627263206e6f2d6672616d652d72638000",
        "00012801af1f80e0eb5fff11df7bfa7fe0000000010201d0097e29361420a29d89c0f43a000000010201d011ffd632a1230c",
        "29d894f43a000000010201d0189ffdca491852299d8940f43a",
    );

    const HEVC10_WP_HASHES: &[u64] = &[
        0xbe390a8681f42325,
        0x2601e6a3b3a40325,
        0xaabbf470b514db25,
        0xf3732bd4af828b25,
    ];

    pub(crate) fn decode_hex_bytes(s: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(s.len() / 2);
        let b = s.as_bytes();
        let mut i = 0;
        while i + 1 < b.len() {
            let hi = (b[i] as char).to_digit(16).expect("hex") as u8;
            let lo = (b[i + 1] as char).to_digit(16).expect("hex") as u8;
            out.push((hi << 4) | lo);
            i += 2;
        }
        out
    }

    #[test]
    fn hevc_main10_embedded_bit_exact_p010_and_nv12() {
        let mp4 = decode_hex_bytes(HEVC10_IPB_MP4_HEX);
        let (hvcc, samples) = extract_mp4_hevc_samples(&mp4).unwrap();
        let mut dec = HevcDecoder::new();
        dec.configure_hvcc(&hvcc).unwrap();
        let sps = dec.first_sps().unwrap();
        assert_eq!((sps.bit_depth_luma, sps.bit_depth_chroma), (10, 10));
        assert_eq!(sps.cropped_dimensions(), (64, 64));
        let mut frames = Vec::new();
        for s in &samples {
            frames.extend(dec.decode_mp4_sample(s).unwrap());
        }
        dec.flush();
        frames.extend(dec.take_frames());
        assert_eq!(frames.len(), HEVC10_IPB_MP4_HASHES.len());
        let mut saw_low2_nonzero = false;
        for (i, (f, &exp_hash)) in frames.iter().zip(HEVC10_IPB_MP4_HASHES.iter()).enumerate() {
            assert_eq!(f.bit_depth, 10);
            let p10 = f.to_yuv420p10le();
            assert_eq!(test_fnv1a64(&p10), exp_hash, "hevc10 mp4 f{i}");
            // Verify P010 packs the exact 10-bit value into the upper 10 bits (low 6 bits zero).
            let p010 = f.to_p010();
            assert_eq!(p010.len(), 64 * 64 * 3);
            let y16 = f.y16.as_ref().unwrap();
            let u16p = f.u16.as_ref().unwrap();
            let v16p = f.v16.as_ref().unwrap();
            for (idx, &sample) in y16.iter().enumerate() {
                if (sample & 3) != 0 {
                    saw_low2_nonzero = true;
                }
                let word = u16::from_le_bytes([p010[idx * 2], p010[idx * 2 + 1]]);
                assert_eq!(word & 0x3F, 0);
                assert_eq!(word >> 6, sample);
            }
            let uv_off = y16.len() * 2;
            for idx in 0..u16p.len() {
                let uw = u16::from_le_bytes([p010[uv_off + idx * 4], p010[uv_off + idx * 4 + 1]]);
                let vw =
                    u16::from_le_bytes([p010[uv_off + idx * 4 + 2], p010[uv_off + idx * 4 + 3]]);
                assert_eq!(uw, u16p[idx] << 6);
                assert_eq!(vw, v16p[idx] << 6);
            }
            // Verify rounded 10->8 NV12 and direct 10-bit BGRA32 output.
            let nv12 = f.to_nv12();
            assert_eq!(nv12.len(), 64 * 64 * 3 / 2);
            assert_eq!(nv12[0], ((u32::from(y16[0]) + 2) >> 2).min(255) as u8);
            let bgra = f.to_bgra32();
            assert_eq!(bgra.len(), 64 * 64 * 4);
            assert_eq!(bgra[3], 0xFF);
        }
        assert!(
            saw_low2_nonzero,
            "fixture must exercise non-zero low 2 bits"
        );

        // Weighted-P Main10 Annex B clip (4 frames).
        let wp = decode_hex_bytes(HEVC10_WP_H265_HEX);
        let mut wp_dec = HevcDecoder::new();
        let wp_frames = wp_dec.decode_annex_b(&wp).unwrap();
        assert_eq!(wp_frames.len(), HEVC10_WP_HASHES.len());
        for (i, (f, &exp_hash)) in wp_frames.iter().zip(HEVC10_WP_HASHES.iter()).enumerate() {
            assert_eq!(f.bit_depth, 10);
            assert_eq!(
                test_fnv1a64(&f.to_yuv420p10le()),
                exp_hash,
                "hevc10 wp f{i}"
            );
        }
    }

    #[test]
    fn hevc_main10_malformed_and_truncated_fuzz_safe() {
        let wp = decode_hex_bytes(HEVC10_WP_H265_HEX);
        for cut in (0..wp.len()).step_by(37) {
            let mut dec = HevcDecoder::new();
            let _ = dec.decode_annex_b(&wp[..cut]);
            dec.flush();
            let _ = dec.take_frames();
        }
        // Flip bytes across the SPS and slice payloads to ensure zero panics.
        let mut state = 0x2510_cafe_u64;
        for _ in 0..64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut mutated = wp.clone();
            let idx = (state as usize) % mutated.len();
            mutated[idx] ^= ((state >> 24) as u8) | 1;
            let mut dec = HevcDecoder::new();
            let _ = dec.decode_annex_b(&mutated);
            dec.flush();
            let _ = dec.take_frames();
        }
    }

    #[test]
    fn entry807_hevc_nal_size_cap_and_lt_poc_wrapping() {
        let mut dec = HevcDecoder::new();
        let oversized = vec![0u8; MAX_HEVC_NAL_BYTES + 1];
        assert!(dec.decode_nal(&oversized).is_err());
        let mut many_nals = Vec::with_capacity((MAX_HEVC_NALS_PER_AU + 16) * 6);
        for _ in 0..(MAX_HEVC_NALS_PER_AU + 16) {
            many_nals.extend_from_slice(&[0x00, 0x00, 0x01, 0x4E, 0x01, 0x80]);
        }
        assert!(dec.decode_annex_b_au(&many_nals).is_err());
    }
}
