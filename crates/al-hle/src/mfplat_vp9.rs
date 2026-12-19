//! Pure-Rust VP9 Profile 0 (8-bit 4:2:0) Intra + Inter video decoder for Media
//! Foundation `IMFTransform` and `IMFSourceReader`.
//!
//! Written strictly from the public VP9 Bitstream & Decoding Process
//! Specification v0.6 (Google/WebM Project, March 31, 2016) and the public
//! WebM ISOBMFF `vpcC` binding specification using Rust `std` only.

#[path = "mfplat_vp9_tables.rs"]
mod tables;

use crate::mfplat_com::MF_E_UNSUPPORTED_BYTESTREAM_TYPE;
use crate::mfplat_h264::DecodedVideoFrame;
use tables::*;

const MAX_FRAME_WIDTH: u32 = 8192;
const MAX_FRAME_HEIGHT: u32 = 8192;
const MAX_TILE_WIDTH_B64: usize = 64;
const MIN_TILE_WIDTH_B64: usize = 4;
const INTERP_EXTEND: i32 = 4;
const BORDER_IN_PIXELS: i32 = 160;
const MV_BORDER: i32 = 128;
const COMPANDED_MVREF_THRESH: i32 = 8;
const REF_SCALE_SHIFT: i32 = 14;
const SUBPEL_BITS: i32 = 4;
const SUBPEL_SHIFTS: i32 = 1 << SUBPEL_BITS;
const SUBPEL_MASK: i32 = SUBPEL_SHIFTS - 1;
const MAX_LOOP_FILTER: i32 = 63;

/// Parsed ISOBMFF `vpcC` (`VPCodecConfigurationRecord`) payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vp9VpcCConfig {
    pub profile: u8,
    pub level: u8,
    pub bit_depth: u8,
    pub chroma_subsampling: u8,
    pub full_range: bool,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub codec_init_data: Vec<u8>,
}

/// Parses an ISOBMFF `vpcC` FullBox payload (version 1 header + record).
pub fn parse_vpcc_config(data: &[u8]) -> Result<Vp9VpcCConfig, i32> {
    if data.len() < 12 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let version = data[0];
    if version != 1 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let profile = data[4];
    if profile != 0 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let level = data[5];
    let packed = data[6];
    let bit_depth = packed >> 4;
    let chroma_subsampling = (packed >> 1) & 0x07;
    let full_range = (packed & 1) != 0;
    if bit_depth != 8 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let color_primaries = data[7];
    let transfer_characteristics = data[8];
    let matrix_coefficients = data[9];
    let init_len = u16::from_be_bytes([data[10], data[11]]) as usize;
    if data.len() < 12 + init_len {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    Ok(Vp9VpcCConfig {
        profile,
        level,
        bit_depth,
        chroma_subsampling,
        full_range,
        color_primaries,
        transfer_characteristics,
        matrix_coefficients,
        codec_init_data: data[12..12 + init_len].to_vec(),
    })
}

/// Splits a VP9 packet into its constituent coded frames using Annex B
/// superframe indexing when present.
#[must_use]
pub fn parse_superframe(data: &[u8]) -> Vec<&[u8]> {
    let Some(&marker) = data.last() else {
        return Vec::new();
    };
    if (marker & 0xE0) != 0xC0 {
        return vec![data];
    }
    let bytes_per_size = (((marker >> 3) & 0x03) + 1) as usize;
    let num_frames = ((marker & 0x07) + 1) as usize;
    let index_size = 2 + num_frames * bytes_per_size;
    if data.len() < index_size {
        return vec![data];
    }
    let index_start = data.len() - index_size;
    if data[index_start] != marker {
        return vec![data];
    }
    let mut frames = Vec::with_capacity(num_frames);
    let mut pos = 0usize;
    let mut idx = index_start + 1;
    for _ in 0..num_frames {
        let mut sz = 0usize;
        for b in 0..bytes_per_size {
            sz |= (data[idx + b] as usize) << (b * 8);
        }
        idx += bytes_per_size;
        if pos.saturating_add(sz) > index_start {
            return vec![data];
        }
        frames.push(&data[pos..pos + sz]);
        pos += sz;
    }
    frames
}

#[inline]
fn round2(x: i64, n: u32) -> i64 {
    if n == 0 {
        x
    } else {
        (x + (1i64 << (n - 1))) >> n
    }
}

#[inline]
fn round2_i32(x: i32, n: u32) -> i32 {
    if n == 0 {
        x
    } else {
        (x + (1i32 << (n - 1))) >> n
    }
}

#[inline]
fn clip1(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

#[inline]
fn clip3(lo: i32, hi: i32, x: i32) -> i32 {
    x.clamp(lo, hi)
}

#[inline]
fn round_mv_comp_q4(value: i32) -> i32 {
    (if value < 0 { value - 2 } else { value + 2 }) / 4
}

#[inline]
fn coefband_8x8plus(c: usize) -> usize {
    if c == 0 {
        0
    } else if c <= 2 {
        1
    } else if c <= 5 {
        2
    } else if c <= 9 {
        3
    } else if c <= 20 {
        4
    } else {
        5
    }
}

#[inline]
fn coefband(tx_sz: usize, c: usize) -> usize {
    if tx_sz == TX_4X4 {
        COEFBAND_4X4[c] as usize
    } else {
        coefband_8x8plus(c)
    }
}

/// MSB-first bit reader for VP9 uncompressed headers (Section 9.1).
struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bit(&mut self) -> Result<u32, i32> {
        let byte_idx = self.bit_pos >> 3;
        if byte_idx >= self.data.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(((self.data[byte_idx] >> shift) & 1) as u32)
    }

    fn f(&mut self, n: u8) -> Result<u32, i32> {
        let mut x = 0u32;
        for _ in 0..n {
            x = (x << 1) | self.read_bit()?;
        }
        Ok(x)
    }

    fn s(&mut self, n: u8) -> Result<i32, i32> {
        let val = self.f(n)? as i32;
        let sign = self.read_bit()?;
        Ok(if sign != 0 { -val } else { val })
    }

    fn trailing_bits(&mut self) -> Result<(), i32> {
        while (self.bit_pos & 7) != 0 {
            let _ = self.read_bit()?;
        }
        Ok(())
    }

    fn byte_pos(&self) -> usize {
        self.bit_pos >> 3
    }
}

/// VP9 Section 9.2 Boolean Arithmetic Decoder.
struct BoolDecoder<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u8,
    bits_left: u8,
    range: u32,
    value: u32,
    max_bits: i64,
}

impl<'a> BoolDecoder<'a> {
    fn new(data: &'a [u8]) -> Result<Self, i32> {
        if data.is_empty() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let first = data[0] as u32;
        let mut dec = Self {
            data,
            byte_pos: 1,
            bit_buf: 0,
            bits_left: 0,
            range: 255,
            value: first,
            max_bits: (data.len() as i64) * 8 - 8,
        };
        let _marker = dec.read_bool(128);
        Ok(dec)
    }

    #[inline]
    fn next_bit(&mut self) -> u32 {
        if self.max_bits <= 0 {
            return 0;
        }
        self.max_bits -= 1;
        if self.bits_left == 0 {
            self.bit_buf = self.data.get(self.byte_pos).copied().unwrap_or(0);
            self.byte_pos += 1;
            self.bits_left = 8;
        }
        self.bits_left -= 1;
        ((self.bit_buf >> self.bits_left) & 1) as u32
    }

    #[inline]
    fn read_bool(&mut self, p: u8) -> u32 {
        let split = 1 + (((self.range - 1) * (p as u32)) >> 8);
        let bit = if self.value < split {
            self.range = split;
            0
        } else {
            self.range -= split;
            self.value -= split;
            1
        };
        while self.range < 128 {
            let new_bit = self.next_bit();
            self.range <<= 1;
            self.value = (self.value << 1) | new_bit;
        }
        bit
    }

    #[inline]
    fn read_literal(&mut self, n: u8) -> u32 {
        let mut x = 0u32;
        for _ in 0..n {
            x = (x << 1) | self.read_bool(128);
        }
        x
    }

    #[inline]
    fn read_tree<F>(&mut self, tree: &[i8], mut prob_fn: F) -> usize
    where
        F: FnMut(usize) -> u8,
    {
        let mut n: i8 = 0;
        loop {
            let idx = n as usize;
            let b = self.read_bool(prob_fn(idx >> 1)) as usize;
            n = tree[idx + b];
            if n <= 0 {
                return (-n) as usize;
            }
        }
    }
}

fn decode_term_subexp(br: &mut BoolDecoder<'_>) -> u32 {
    if br.read_literal(1) == 0 {
        return br.read_literal(4);
    }
    if br.read_literal(1) == 0 {
        return br.read_literal(4) + 16;
    }
    if br.read_literal(1) == 0 {
        return br.read_literal(5) + 32;
    }
    let v = br.read_literal(7);
    if v < 65 {
        return v + 64;
    }
    (v << 1) - 1 + br.read_literal(1)
}

#[inline]
fn inv_recenter_nonneg(v: u32, m: u32) -> u32 {
    if v > 2 * m {
        v
    } else if (v & 1) != 0 {
        m - ((v + 1) >> 1)
    } else {
        m + (v >> 1)
    }
}

fn inv_remap_prob(delta_prob: u32, prob: u8) -> u8 {
    let v = INV_MAP_TABLE[delta_prob.min(254) as usize] as u32;
    let m = (prob as u32).saturating_sub(1);
    let out = if (m << 1) <= 255 {
        1 + inv_recenter_nonneg(v, m)
    } else {
        255 - inv_recenter_nonneg(v, 254 - m)
    };
    out.clamp(1, 255) as u8
}

#[inline]
fn diff_update_prob(br: &mut BoolDecoder<'_>, prob: u8) -> u8 {
    if br.read_bool(252) != 0 {
        let delta = decode_term_subexp(br);
        inv_remap_prob(delta, prob)
    } else {
        prob
    }
}

#[inline]
fn update_mv_prob(br: &mut BoolDecoder<'_>, prob: u8) -> u8 {
    if br.read_bool(252) != 0 {
        let v = br.read_literal(7) as u8;
        (v << 1) | 1
    } else {
        prob
    }
}

#[inline]
fn pareto(node: usize, prob: u8) -> u8 {
    if node < 2 {
        return prob;
    }
    let col = node - 2;
    let p = prob as usize;
    let x = (p.saturating_sub(1)) / 2;
    if (p & 1) != 0 {
        PARETO_TABLE[x.min(127)][col]
    } else {
        let a = PARETO_TABLE[x.min(127)][col] as u16;
        let b = PARETO_TABLE[(x + 1).min(127)][col] as u16;
        ((a + b) >> 1) as u8
    }
}

/// Persistent VP9 frame probability context (4 slots).
#[derive(Debug, Clone)]
struct FrameProbs {
    partition: [[u8; 3]; 16],
    y_mode: [[u8; 9]; 4],
    uv_mode: [[u8; 9]; 10],
    skip: [u8; 3],
    is_inter: [u8; 4],
    comp_mode: [u8; 5],
    comp_ref: [u8; 5],
    single_ref: [[u8; 2]; 5],
    tx_probs: [[[u8; 3]; 2]; 4],
    inter_mode: [[u8; 3]; 7],
    interp_filter: [[u8; 2]; 4],
    mv_joint: [u8; 3],
    mv_sign: [u8; 2],
    mv_class: [[u8; 10]; 2],
    mv_class0_bit: [u8; 2],
    mv_bits: [[u8; 10]; 2],
    mv_class0_fr: [[[u8; 3]; 2]; 2],
    mv_fr: [[u8; 3]; 2],
    mv_class0_hp: [u8; 2],
    mv_hp: [u8; 2],
    coef: Box<CoefProbsTable>,
}

impl Default for FrameProbs {
    fn default() -> Self {
        Self::new_default()
    }
}

impl FrameProbs {
    fn new_default() -> Self {
        Self {
            partition: DEFAULT_PARTITION_PROBS,
            y_mode: DEFAULT_Y_MODE_PROBS,
            uv_mode: DEFAULT_UV_MODE_PROBS,
            skip: DEFAULT_SKIP_PROB,
            is_inter: DEFAULT_IS_INTER_PROB,
            comp_mode: DEFAULT_COMP_MODE_PROB,
            comp_ref: DEFAULT_COMP_REF_PROB,
            single_ref: DEFAULT_SINGLE_REF_PROB,
            tx_probs: DEFAULT_TX_PROBS,
            inter_mode: DEFAULT_INTER_MODE_PROBS,
            interp_filter: DEFAULT_INTERP_FILTER_PROBS,
            mv_joint: DEFAULT_MV_JOINT_PROBS,
            mv_sign: DEFAULT_MV_SIGN_PROB,
            mv_class: DEFAULT_MV_CLASS_PROBS,
            mv_class0_bit: DEFAULT_MV_CLASS0_BIT_PROB,
            mv_bits: DEFAULT_MV_BITS_PROB,
            mv_class0_fr: DEFAULT_MV_CLASS0_FR_PROBS,
            mv_fr: DEFAULT_MV_FR_PROBS,
            mv_class0_hp: DEFAULT_MV_CLASS0_HP_PROB,
            mv_hp: DEFAULT_MV_HP_PROB,
            coef: Box::new(DEFAULT_COEF_PROBS),
        }
    }

    fn load_non_tx_skip_from(&mut self, src: &Self) {
        self.partition = src.partition;
        self.y_mode = src.y_mode;
        self.uv_mode = src.uv_mode;
        self.is_inter = src.is_inter;
        self.comp_mode = src.comp_mode;
        self.comp_ref = src.comp_ref;
        self.single_ref = src.single_ref;
        self.inter_mode = src.inter_mode;
        self.interp_filter = src.interp_filter;
        self.mv_joint = src.mv_joint;
        self.mv_sign = src.mv_sign;
        self.mv_class = src.mv_class;
        self.mv_class0_bit = src.mv_class0_bit;
        self.mv_bits = src.mv_bits;
        self.mv_class0_fr = src.mv_class0_fr;
        self.mv_fr = src.mv_fr;
        self.mv_class0_hp = src.mv_class0_hp;
        self.mv_hp = src.mv_hp;
        *self.coef = *src.coef;
    }

    fn load_tx_skip_from(&mut self, src: &Self) {
        self.tx_probs = src.tx_probs;
        self.skip = src.skip;
    }
}

/// Syntax element frequency counters for backward probability adaptation (Section 8.3).
#[derive(Debug, Clone)]
struct FrameCounts {
    intra_mode: [[u32; 10]; 4],
    uv_mode: [[u32; 10]; 10],
    partition: [[u32; 4]; 16],
    interp_filter: [[u32; 3]; 4],
    inter_mode: [[u32; 4]; 7],
    tx_size: [[[u32; 4]; 2]; 4],
    skip: [[u32; 2]; 3],
    is_inter: [[u32; 2]; 4],
    comp_mode: [[u32; 2]; 5],
    comp_ref: [[u32; 2]; 5],
    single_ref: [[[u32; 2]; 2]; 5],
    mv_joint: [u32; 4],
    mv_sign: [[u32; 2]; 2],
    mv_class: [[u32; 11]; 2],
    mv_class0_bit: [[u32; 2]; 2],
    mv_bits: [[[u32; 2]; 10]; 2],
    mv_class0_fr: [[[u32; 4]; 2]; 2],
    mv_fr: [[u32; 4]; 2],
    mv_class0_hp: [[u32; 2]; 2],
    mv_hp: [[u32; 2]; 2],
    token: Box<CoefTokenCounts>,
    more_coefs: Box<CoefMoreCounts>,
}

type CoefTokenCounts = [[[[[[u32; 3]; 6]; 6]; 2]; 2]; 4];
type CoefMoreCounts = [[[[[[u32; 2]; 6]; 6]; 2]; 2]; 4];

impl Default for FrameCounts {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameCounts {
    fn new() -> Self {
        Self {
            intra_mode: [[0; 10]; 4],
            uv_mode: [[0; 10]; 10],
            partition: [[0; 4]; 16],
            interp_filter: [[0; 3]; 4],
            inter_mode: [[0; 4]; 7],
            tx_size: [[[0; 4]; 2]; 4],
            skip: [[0; 2]; 3],
            is_inter: [[0; 2]; 4],
            comp_mode: [[0; 2]; 5],
            comp_ref: [[0; 2]; 5],
            single_ref: [[[0; 2]; 2]; 5],
            mv_joint: [0; 4],
            mv_sign: [[0; 2]; 2],
            mv_class: [[0; 11]; 2],
            mv_class0_bit: [[0; 2]; 2],
            mv_bits: [[[0; 2]; 10]; 2],
            mv_class0_fr: [[[0; 4]; 2]; 2],
            mv_fr: [[0; 4]; 2],
            mv_class0_hp: [[0; 2]; 2],
            mv_hp: [[0; 2]; 2],
            token: Box::new([[[[[[0; 3]; 6]; 6]; 2]; 2]; 4]),
            more_coefs: Box::new([[[[[[0; 2]; 6]; 6]; 2]; 2]; 4]),
        }
    }

    fn clear(&mut self) {
        self.intra_mode = [[0; 10]; 4];
        self.uv_mode = [[0; 10]; 10];
        self.partition = [[0; 4]; 16];
        self.interp_filter = [[0; 3]; 4];
        self.inter_mode = [[0; 4]; 7];
        self.tx_size = [[[0; 4]; 2]; 4];
        self.skip = [[0; 2]; 3];
        self.is_inter = [[0; 2]; 4];
        self.comp_mode = [[0; 2]; 5];
        self.comp_ref = [[0; 2]; 5];
        self.single_ref = [[[0; 2]; 2]; 5];
        self.mv_joint = [0; 4];
        self.mv_sign = [[0; 2]; 2];
        self.mv_class = [[0; 11]; 2];
        self.mv_class0_bit = [[0; 2]; 2];
        self.mv_bits = [[[0; 2]; 10]; 2];
        self.mv_class0_fr = [[[0; 4]; 2]; 2];
        self.mv_fr = [[0; 4]; 2];
        self.mv_class0_hp = [[0; 2]; 2];
        self.mv_hp = [[0; 2]; 2];
        *self.token = [[[[[[0; 3]; 6]; 6]; 2]; 2]; 4];
        *self.more_coefs = [[[[[[0; 2]; 6]; 6]; 2]; 2]; 4];
    }
}

#[inline]
fn merge_prob(pre_prob: u8, ct0: u32, ct1: u32, count_sat: u32, max_update_factor: u32) -> u8 {
    let den = ct0 + ct1;
    let prob = (ct0 * 256 + (den >> 1))
        .checked_div(den)
        .map_or(128u32, |v| v.clamp(1, 255));
    let count = den.min(count_sat);
    let factor = (max_update_factor * count) / count_sat;
    let out = ((pre_prob as u32) * (256 - factor) + prob * factor + 128) >> 8;
    out as u8
}

fn merge_probs(
    tree: &[i8],
    i: usize,
    probs: &mut [u8],
    counts: &[u32],
    count_sat: u32,
    max_update_factor: u32,
) -> u32 {
    let s = tree[i];
    let left_count = if s <= 0 {
        counts[(-s) as usize]
    } else {
        merge_probs(
            tree,
            s as usize,
            probs,
            counts,
            count_sat,
            max_update_factor,
        )
    };
    let r = tree[i + 1];
    let right_count = if r <= 0 {
        counts[(-r) as usize]
    } else {
        merge_probs(
            tree,
            r as usize,
            probs,
            counts,
            count_sat,
            max_update_factor,
        )
    };
    probs[i >> 1] = merge_prob(
        probs[i >> 1],
        left_count,
        right_count,
        count_sat,
        max_update_factor,
    );
    left_count + right_count
}

#[inline]
fn adapt_prob(prob: u8, counts: [u32; 2]) -> u8 {
    merge_prob(prob, counts[0], counts[1], COUNT_SAT, MAX_UPDATE_FACTOR)
}

#[inline]
fn adapt_probs(tree: &[i8], probs: &mut [u8], counts: &[u32]) {
    let _ = merge_probs(tree, 0, probs, counts, COUNT_SAT, MAX_UPDATE_FACTOR);
}

#[derive(Debug, Clone)]
struct RefSlot {
    width: u32,
    height: u32,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    color_space: u8,
    full_range: bool,
}

#[inline]
fn color_space_to_matrix(cs: u8) -> u8 {
    match cs {
        2 => 1, // BT.709
        4 => 7, // SMPTE 240M
        5 => 9, // BT.2020
        _ => 5, // BT.601 / unknown
    }
}

/// Pure-Rust VP9 Profile 0 (8-bit 4:2:0) decoder state machine.
#[derive(Debug)]
pub struct Vp9Decoder {
    refs: [Option<RefSlot>; 8],
    contexts: [FrameProbs; 4],
    probs: FrameProbs,
    counts: FrameCounts,
    vpcc: Option<Vp9VpcCConfig>,

    // Cross-frame header state
    last_frame_type: u8,
    last_show_frame: bool,
    has_decoded_frame: bool,
    prev_width: u32,
    prev_height: u32,
    color_space: u8,
    full_range: bool,

    // Loop filter persistent state
    loop_filter_level: i32,
    loop_filter_sharpness: i32,
    loop_filter_delta_enabled: bool,
    loop_filter_delta_update: bool,
    loop_filter_ref_deltas: [i32; 4],
    loop_filter_mode_deltas: [i32; 2],

    // Segmentation persistent state
    segmentation_enabled: bool,
    segmentation_update_map: bool,
    segmentation_temporal_update: bool,
    segmentation_abs_or_delta: bool,
    segmentation_tree_probs: [u8; 7],
    segmentation_pred_prob: [u8; 3],
    feature_enabled: [[bool; 4]; 8],
    feature_data: [[i32; 4]; 8],
    prev_segment_ids: Vec<u8>,

    // Prev-frame MV state
    prev_ref_frames: Vec<[u8; 2]>,
    prev_mvs: Vec<[[i16; 2]; 2]>,

    // Per-frame geometry
    frame_width: u32,
    frame_height: u32,
    mi_cols: usize,
    mi_rows: usize,
    sb64_cols: usize,
    sb64_rows: usize,
    y_stride: usize,
    uv_stride: usize,
    y_buf_h: usize,
    uv_buf_h: usize,

    // Per-frame header params
    frame_type: u8,
    frame_is_intra: bool,
    show_frame: bool,
    error_resilient_mode: bool,
    refresh_frame_flags: u8,
    refresh_frame_context: bool,
    frame_parallel_decoding_mode: bool,
    frame_context_idx: usize,
    ref_frame_idx: [usize; 3],
    ref_frame_sign_bias: [u8; 4],
    allow_high_precision_mv: bool,
    interpolation_filter: usize,
    reference_mode: usize,
    comp_fixed_ref: usize,
    comp_var_ref: [usize; 2],
    use_prev_frame_mvs: bool,
    tile_cols_log2: usize,
    tile_rows_log2: usize,
    tx_mode: usize,
    base_q_idx: i32,
    delta_q_y_dc: i32,
    delta_q_uv_dc: i32,
    delta_q_uv_ac: i32,
    lossless: bool,

    // Per-frame pixel buffers (sized to mi_cols*8 x mi_rows*8)
    curr_y: Vec<u8>,
    curr_u: Vec<u8>,
    curr_v: Vec<u8>,

    // Per-MI (8x8) maps
    skips: Vec<bool>,
    tx_sizes: Vec<u8>,
    mi_sizes: Vec<u8>,
    y_modes: Vec<u8>,
    sub_modes_map: Vec<[u8; 4]>,
    segment_ids: Vec<u8>,
    ref_frames_map: Vec<[u8; 2]>,
    interp_filters_map: Vec<u8>,
    mvs_map: Vec<[[i16; 2]; 2]>,
    sub_mvs_map: Vec<[[[i16; 2]; 4]; 2]>,

    // Entropy neighbor contexts
    above_part_ctx: Vec<u8>,
    left_part_ctx: Vec<u8>,
    above_seg_pred_ctx: Vec<u8>,
    left_seg_pred_ctx: Vec<u8>,
    above_nz_ctx: [Vec<u8>; 3],
    left_nz_ctx: [Vec<u8>; 3],

    // Loop filter strength table
    lvl_lookup: [[[i32; 2]; 4]; 8],

    // Current block scratch state
    mi_row: usize,
    mi_col: usize,
    mi_col_start: usize,
    mi_col_end: usize,
    mi_size: usize,
    avail_u: bool,
    avail_l: bool,
    segment_id: usize,
    skip: bool,
    tx_size: usize,
    is_inter: bool,
    ref_frame: [usize; 2],
    y_mode: usize,
    uv_mode: usize,
    sub_modes: [usize; 4],
    block_interp_filter: usize,
    block_mvs: [[[i32; 2]; 4]; 2],
    mv: [[i32; 2]; 2],
    nearest_mv: [[i32; 2]; 2],
    near_mv: [[i32; 2]; 2],
    best_mv: [[i32; 2]; 2],
    ref_list_mv: [[i32; 2]; 2],
    mode_context: [usize; 4],
    use_hp: bool,
    eob_total: usize,
    tx_type: usize,
    tokens: [i32; 1024],
    token_cache: [u8; 1024],
}

impl Default for Vp9Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp9Decoder {
    /// Creates a new VP9 Profile 0 decoder with empty reference slots.
    #[must_use]
    pub fn new() -> Self {
        Self {
            refs: Default::default(),
            contexts: [
                FrameProbs::new_default(),
                FrameProbs::new_default(),
                FrameProbs::new_default(),
                FrameProbs::new_default(),
            ],
            probs: FrameProbs::new_default(),
            counts: FrameCounts::new(),
            vpcc: None,
            last_frame_type: 0,
            last_show_frame: false,
            has_decoded_frame: false,
            prev_width: 0,
            prev_height: 0,
            color_space: 0,
            full_range: false,
            loop_filter_level: 0,
            loop_filter_sharpness: 0,
            loop_filter_delta_enabled: true,
            loop_filter_delta_update: false,
            loop_filter_ref_deltas: [1, 0, -1, -1],
            loop_filter_mode_deltas: [0, 0],
            segmentation_enabled: false,
            segmentation_update_map: false,
            segmentation_temporal_update: false,
            segmentation_abs_or_delta: false,
            segmentation_tree_probs: [255; 7],
            segmentation_pred_prob: [255; 3],
            feature_enabled: [[false; 4]; 8],
            feature_data: [[0; 4]; 8],
            prev_segment_ids: Vec::new(),
            prev_ref_frames: Vec::new(),
            prev_mvs: Vec::new(),
            frame_width: 0,
            frame_height: 0,
            mi_cols: 0,
            mi_rows: 0,
            sb64_cols: 0,
            sb64_rows: 0,
            y_stride: 0,
            uv_stride: 0,
            y_buf_h: 0,
            uv_buf_h: 0,
            frame_type: 0,
            frame_is_intra: true,
            show_frame: false,
            error_resilient_mode: false,
            refresh_frame_flags: 0,
            refresh_frame_context: false,
            frame_parallel_decoding_mode: false,
            frame_context_idx: 0,
            ref_frame_idx: [0; 3],
            ref_frame_sign_bias: [0; 4],
            allow_high_precision_mv: false,
            interpolation_filter: EIGHTTAP,
            reference_mode: SINGLE_REFERENCE,
            comp_fixed_ref: ALTREF_FRAME,
            comp_var_ref: [LAST_FRAME, GOLDEN_FRAME],
            use_prev_frame_mvs: false,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            tx_mode: ONLY_4X4,
            base_q_idx: 0,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
            curr_y: Vec::new(),
            curr_u: Vec::new(),
            curr_v: Vec::new(),
            skips: Vec::new(),
            tx_sizes: Vec::new(),
            mi_sizes: Vec::new(),
            y_modes: Vec::new(),
            sub_modes_map: Vec::new(),
            segment_ids: Vec::new(),
            ref_frames_map: Vec::new(),
            interp_filters_map: Vec::new(),
            mvs_map: Vec::new(),
            sub_mvs_map: Vec::new(),
            above_part_ctx: Vec::new(),
            left_part_ctx: Vec::new(),
            above_seg_pred_ctx: Vec::new(),
            left_seg_pred_ctx: Vec::new(),
            above_nz_ctx: [Vec::new(), Vec::new(), Vec::new()],
            left_nz_ctx: [Vec::new(), Vec::new(), Vec::new()],
            lvl_lookup: [[[0; 2]; 4]; 8],
            mi_row: 0,
            mi_col: 0,
            mi_col_start: 0,
            mi_col_end: 0,
            mi_size: BLOCK_8X8,
            avail_u: false,
            avail_l: false,
            segment_id: 0,
            skip: false,
            tx_size: TX_4X4,
            is_inter: false,
            ref_frame: [INTRA_FRAME, NONE_FRAME],
            y_mode: DC_PRED,
            uv_mode: DC_PRED,
            sub_modes: [DC_PRED; 4],
            block_interp_filter: EIGHTTAP,
            block_mvs: [[[0; 2]; 4]; 2],
            mv: [[0; 2]; 2],
            nearest_mv: [[0; 2]; 2],
            near_mv: [[0; 2]; 2],
            best_mv: [[0; 2]; 2],
            ref_list_mv: [[0; 2]; 2],
            mode_context: [0; 4],
            use_hp: false,
            eob_total: 0,
            tx_type: DCT_DCT,
            tokens: [0; 1024],
            token_cache: [0; 1024],
        }
    }

    /// Resets reference buffers and probability contexts for seeking or flush.
    pub fn reset(&mut self) {
        self.refs = Default::default();
        self.contexts = [
            FrameProbs::new_default(),
            FrameProbs::new_default(),
            FrameProbs::new_default(),
            FrameProbs::new_default(),
        ];
        self.probs = FrameProbs::new_default();
        self.last_frame_type = 0;
        self.last_show_frame = false;
        self.has_decoded_frame = false;
        self.prev_width = 0;
        self.prev_height = 0;
        self.prev_segment_ids.clear();
        self.prev_ref_frames.clear();
        self.prev_mvs.clear();
        self.feature_enabled = [[false; 4]; 8];
        self.feature_data = [[0; 4]; 8];
    }

    /// Stores optional container `vpcC` color hints.
    pub fn set_vpcc_config(&mut self, cfg: Vp9VpcCConfig) {
        self.vpcc = Some(cfg);
    }

    /// Decodes a VP9 packet (single frame or Annex B superframe) and returns all
    /// displayed frames (`show_frame == 1` or `show_existing_frame == 1`).
    pub fn decode_packet(&mut self, data: &[u8]) -> Result<Vec<DecodedVideoFrame>, i32> {
        let mut out = Vec::new();
        for frame_bytes in parse_superframe(data) {
            if let Some(frame) = self.decode_frame(frame_bytes)? {
                out.push(frame);
            }
        }
        Ok(out)
    }

    /// Decodes a single raw VP9 coded frame.
    pub fn decode_frame(&mut self, data: &[u8]) -> Result<Option<DecodedVideoFrame>, i32> {
        if data.is_empty() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut br = BitReader::new(data);
        let frame_marker = br.f(2)?;
        if frame_marker != 2 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let profile_low = br.f(1)?;
        let profile_high = br.f(1)?;
        let profile = (profile_high << 1) | profile_low;
        if profile != 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let show_existing_frame = br.f(1)?;
        if show_existing_frame != 0 {
            let map_idx = br.f(3)? as usize;
            let slot = self.refs[map_idx]
                .as_ref()
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let frame = self.slot_to_output(slot);
            return Ok(Some(frame));
        }

        let last_frame_type = self.frame_type;
        self.last_frame_type = last_frame_type;
        let frame_type = br.f(1)? as u8;
        self.frame_type = frame_type;
        self.show_frame = br.f(1)? != 0;
        self.error_resilient_mode = br.f(1)? != 0;

        let mut reset_frame_context = 0u32;
        if frame_type == 0 {
            self.read_frame_sync(&mut br)?;
            self.read_color_config(&mut br)?;
            let (w, h) = self.read_frame_size(&mut br)?;
            self.compute_image_size(w, h);
            self.skip_render_size(&mut br)?;
            self.refresh_frame_flags = 0xFF;
            self.frame_is_intra = true;
        } else {
            let intra_only = if !self.show_frame {
                br.f(1)? != 0
            } else {
                false
            };
            self.frame_is_intra = intra_only;
            reset_frame_context = if !self.error_resilient_mode {
                br.f(2)?
            } else {
                0
            };
            if intra_only {
                self.read_frame_sync(&mut br)?;
                self.color_space = 1; // CS_BT_601
                self.full_range = false;
                self.refresh_frame_flags = br.f(8)? as u8;
                let (w, h) = self.read_frame_size(&mut br)?;
                self.compute_image_size(w, h);
                self.skip_render_size(&mut br)?;
            } else {
                self.refresh_frame_flags = br.f(8)? as u8;
                for i in 0..3 {
                    self.ref_frame_idx[i] = br.f(3)? as usize;
                    self.ref_frame_sign_bias[LAST_FRAME + i] = br.f(1)? as u8;
                }
                self.read_frame_size_with_refs(&mut br)?;
                self.allow_high_precision_mv = br.f(1)? != 0;
                self.interpolation_filter = if br.f(1)? != 0 {
                    SWITCHABLE
                } else {
                    LITERAL_TO_TYPE[br.f(2)? as usize]
                };
            }
        }

        if !self.error_resilient_mode {
            self.refresh_frame_context = br.f(1)? != 0;
            self.frame_parallel_decoding_mode = br.f(1)? != 0;
        } else {
            self.refresh_frame_context = false;
            self.frame_parallel_decoding_mode = true;
        }
        self.frame_context_idx = br.f(2)? as usize;

        if self.frame_is_intra || self.error_resilient_mode {
            self.setup_past_independence();
            if self.frame_type == 0 || self.error_resilient_mode || reset_frame_context == 3 {
                for ctx in &mut self.contexts {
                    *ctx = self.probs.clone();
                }
            } else if reset_frame_context == 2 {
                self.contexts[self.frame_context_idx] = self.probs.clone();
            }
            self.frame_context_idx = 0;
        }

        self.read_loop_filter_params(&mut br)?;
        self.read_quantization_params(&mut br)?;
        self.read_segmentation_params(&mut br)?;
        self.read_tile_info(&mut br)?;
        let header_size_in_bytes = br.f(16)? as usize;
        br.trailing_bits()?;

        let comp_start = br.byte_pos();
        if comp_start + header_size_in_bytes > data.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        // Load frame context probabilities and clear counters.
        self.probs
            .load_non_tx_skip_from(&self.contexts[self.frame_context_idx]);
        self.probs
            .load_tx_skip_from(&self.contexts[self.frame_context_idx]);
        self.counts.clear();

        // Parse compressed header.
        let mut hdr_bc = BoolDecoder::new(&data[comp_start..comp_start + header_size_in_bytes])?;
        self.read_compressed_header(&mut hdr_bc);

        // Allocate/zero per-frame buffers.
        self.alloc_frame_buffers();

        // Decode tiles.
        let tile_data = &data[comp_start + header_size_in_bytes..];
        self.decode_tiles(tile_data)?;

        // Refresh probabilities (Section 6.1.2).
        if !self.error_resilient_mode && !self.frame_parallel_decoding_mode {
            self.probs
                .load_non_tx_skip_from(&self.contexts[self.frame_context_idx]);
            self.adapt_coef_probs();
            if !self.frame_is_intra {
                self.probs
                    .load_tx_skip_from(&self.contexts[self.frame_context_idx]);
                self.adapt_noncoef_probs();
            }
        }
        if self.refresh_frame_context {
            self.contexts[self.frame_context_idx] = self.probs.clone();
        }

        // Loop filter (Section 8.8).
        if self.loop_filter_level != 0 {
            self.apply_loop_filter();
        }

        // Persist segmentation map (Section 8.1 step 3).
        if self.segmentation_enabled && self.segmentation_update_map {
            self.prev_segment_ids.copy_from_slice(&self.segment_ids);
        }

        // Output frame if show_frame == 1.
        let output = if self.show_frame {
            Some(self.curr_to_output())
        } else {
            None
        };

        // Update reference frame slots and prev MVs (Section 8.10).
        self.update_reference_frames();

        self.has_decoded_frame = true;
        self.last_show_frame = self.show_frame;
        self.prev_width = self.frame_width;
        self.prev_height = self.frame_height;

        Ok(output)
    }

    fn read_frame_sync(&self, br: &mut BitReader<'_>) -> Result<(), i32> {
        let b0 = br.f(8)?;
        let b1 = br.f(8)?;
        let b2 = br.f(8)?;
        if b0 != 0x49 || b1 != 0x83 || b2 != 0x42 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        Ok(())
    }

    fn read_color_config(&mut self, br: &mut BitReader<'_>) -> Result<(), i32> {
        let cs = br.f(3)? as u8;
        if cs == 7 {
            // CS_RGB is invalid for Profile 0.
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let color_range = br.f(1)? != 0;
        self.color_space = cs;
        self.full_range = color_range;
        Ok(())
    }

    fn read_frame_size(&self, br: &mut BitReader<'_>) -> Result<(u32, u32), i32> {
        let w = br.f(16)? + 1;
        let h = br.f(16)? + 1;
        if w > MAX_FRAME_WIDTH || h > MAX_FRAME_HEIGHT {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        Ok((w, h))
    }

    fn skip_render_size(&self, br: &mut BitReader<'_>) -> Result<(), i32> {
        if br.f(1)? != 0 {
            let _rw = br.f(16)?;
            let _rh = br.f(16)?;
        }
        Ok(())
    }

    fn read_frame_size_with_refs(&mut self, br: &mut BitReader<'_>) -> Result<(), i32> {
        let mut found = false;
        let mut w = 0u32;
        let mut h = 0u32;
        for i in 0..3 {
            if br.f(1)? != 0 {
                let slot = self.refs[self.ref_frame_idx[i]]
                    .as_ref()
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                w = slot.width;
                h = slot.height;
                found = true;
                break;
            }
        }
        if !found {
            let (fw, fh) = self.read_frame_size(br)?;
            w = fw;
            h = fh;
        }
        self.compute_image_size(w, h);
        self.skip_render_size(br)?;
        Ok(())
    }

    fn compute_image_size(&mut self, w: u32, h: u32) {
        self.frame_width = w;
        self.frame_height = h;
        self.mi_cols = (w as usize + 7) >> 3;
        self.mi_rows = (h as usize + 7) >> 3;
        self.sb64_cols = (self.mi_cols + 7) >> 3;
        self.sb64_rows = (self.mi_rows + 7) >> 3;
        self.y_stride = self.sb64_cols * 64;
        self.y_buf_h = self.sb64_rows * 64;
        self.uv_stride = self.sb64_cols * 32;
        self.uv_buf_h = self.sb64_rows * 32;

        let mi_total = self.mi_rows * self.mi_cols;
        let size_changed = !self.has_decoded_frame || w != self.prev_width || h != self.prev_height;
        if size_changed {
            self.prev_segment_ids = vec![0u8; mi_total];
            self.segment_ids = vec![0u8; mi_total];
        }
        self.use_prev_frame_mvs = self.has_decoded_frame
            && !size_changed
            && self.last_show_frame
            && !self.error_resilient_mode
            && !self.frame_is_intra
            && self.prev_ref_frames.len() == mi_total;
    }

    fn setup_past_independence(&mut self) {
        self.feature_enabled = [[false; 4]; 8];
        self.feature_data = [[0; 4]; 8];
        self.segmentation_abs_or_delta = false;
        self.prev_segment_ids.fill(0);
        self.loop_filter_delta_enabled = true;
        self.loop_filter_ref_deltas = [1, 0, -1, -1];
        self.loop_filter_mode_deltas = [0, 0];
        self.ref_frame_sign_bias = [0; 4];
        self.probs = FrameProbs::new_default();
    }

    fn read_loop_filter_params(&mut self, br: &mut BitReader<'_>) -> Result<(), i32> {
        self.loop_filter_level = br.f(6)? as i32;
        self.loop_filter_sharpness = br.f(3)? as i32;
        self.loop_filter_delta_enabled = br.f(1)? != 0;
        self.loop_filter_delta_update = false;
        if self.loop_filter_delta_enabled {
            self.loop_filter_delta_update = br.f(1)? != 0;
            if self.loop_filter_delta_update {
                for delta in &mut self.loop_filter_ref_deltas {
                    if br.f(1)? != 0 {
                        *delta = br.s(6)?;
                    }
                }
                for delta in &mut self.loop_filter_mode_deltas {
                    if br.f(1)? != 0 {
                        *delta = br.s(6)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn read_delta_q(br: &mut BitReader<'_>) -> Result<i32, i32> {
        if br.f(1)? != 0 {
            br.s(4)
        } else {
            Ok(0)
        }
    }

    fn read_quantization_params(&mut self, br: &mut BitReader<'_>) -> Result<(), i32> {
        self.base_q_idx = br.f(8)? as i32;
        self.delta_q_y_dc = Self::read_delta_q(br)?;
        self.delta_q_uv_dc = Self::read_delta_q(br)?;
        self.delta_q_uv_ac = Self::read_delta_q(br)?;
        self.lossless = self.base_q_idx == 0
            && self.delta_q_y_dc == 0
            && self.delta_q_uv_dc == 0
            && self.delta_q_uv_ac == 0;
        Ok(())
    }

    fn read_prob(br: &mut BitReader<'_>) -> Result<u8, i32> {
        if br.f(1)? != 0 {
            Ok(br.f(8)? as u8)
        } else {
            Ok(255)
        }
    }

    fn read_segmentation_params(&mut self, br: &mut BitReader<'_>) -> Result<(), i32> {
        self.segmentation_enabled = br.f(1)? != 0;
        self.segmentation_update_map = false;
        self.segmentation_temporal_update = false;
        if self.segmentation_enabled {
            self.segmentation_update_map = br.f(1)? != 0;
            if self.segmentation_update_map {
                for prob in &mut self.segmentation_tree_probs {
                    *prob = Self::read_prob(br)?;
                }
                self.segmentation_temporal_update = br.f(1)? != 0;
                for i in 0..3 {
                    self.segmentation_pred_prob[i] = if self.segmentation_temporal_update {
                        Self::read_prob(br)?
                    } else {
                        255
                    };
                }
            }
            let update_data = br.f(1)? != 0;
            if update_data {
                self.segmentation_abs_or_delta = br.f(1)? != 0;
                for i in 0..8 {
                    for j in 0..4 {
                        let enabled = br.f(1)? != 0;
                        self.feature_enabled[i][j] = enabled;
                        let mut val = 0i32;
                        if enabled {
                            let bits = SEG_FEATURE_BITS[j];
                            val = br.f(bits)? as i32;
                            if SEG_FEATURE_SIGNED[j] && br.f(1)? != 0 {
                                val = -val;
                            }
                        }
                        self.feature_data[i][j] = val;
                    }
                }
            }
        }
        Ok(())
    }

    fn read_tile_info(&mut self, br: &mut BitReader<'_>) -> Result<(), i32> {
        let mut min_log2 = 0usize;
        while (MAX_TILE_WIDTH_B64 << min_log2) < self.sb64_cols {
            min_log2 += 1;
        }
        let mut max_log2 = 1usize;
        while (self.sb64_cols >> max_log2) >= MIN_TILE_WIDTH_B64 {
            max_log2 += 1;
        }
        max_log2 = max_log2.saturating_sub(1);

        let mut tile_cols_log2 = min_log2;
        while tile_cols_log2 < max_log2 {
            if br.f(1)? != 0 {
                tile_cols_log2 += 1;
            } else {
                break;
            }
        }
        let mut tile_rows_log2 = br.f(1)? as usize;
        if tile_rows_log2 != 0 {
            tile_rows_log2 += br.f(1)? as usize;
        }
        self.tile_cols_log2 = tile_cols_log2;
        self.tile_rows_log2 = tile_rows_log2;
        Ok(())
    }

    fn read_compressed_header(&mut self, bc: &mut BoolDecoder<'_>) {
        // 6.3.1 tx_mode
        if self.lossless {
            self.tx_mode = ONLY_4X4;
        } else {
            let mut m = bc.read_literal(2) as usize;
            if m == ALLOW_32X32 {
                m += bc.read_literal(1) as usize;
            }
            self.tx_mode = m;
        }
        // 6.3.2 tx_mode_probs
        if self.tx_mode == TX_MODE_SELECT {
            for row in &mut self.probs.tx_probs[TX_8X8] {
                row[0] = diff_update_prob(bc, row[0]);
            }
            for row in &mut self.probs.tx_probs[TX_16X16] {
                for p in row.iter_mut().take(2) {
                    *p = diff_update_prob(bc, *p);
                }
            }
            for row in &mut self.probs.tx_probs[TX_32X32] {
                for p in row {
                    *p = diff_update_prob(bc, *p);
                }
            }
        }
        // 6.3.7 coef_probs
        let max_tx = TX_MODE_TO_BIGGEST[self.tx_mode];
        for tx in 0..=max_tx {
            if bc.read_literal(1) != 0 {
                for plane_probs in &mut self.probs.coef[tx] {
                    for ref_probs in plane_probs {
                        for (k, band_probs) in ref_probs.iter_mut().enumerate() {
                            let max_l = if k == 0 { 3 } else { 6 };
                            for ctx_probs in band_probs.iter_mut().take(max_l) {
                                for p in ctx_probs {
                                    *p = diff_update_prob(bc, *p);
                                }
                            }
                        }
                    }
                }
            }
        }
        // 6.3.8 skip_probs
        for p in &mut self.probs.skip {
            *p = diff_update_prob(bc, *p);
        }
        if !self.frame_is_intra {
            // 6.3.9 inter_mode_probs
            for row in &mut self.probs.inter_mode {
                for p in row {
                    *p = diff_update_prob(bc, *p);
                }
            }
            // 6.3.10 interp_filter_probs
            if self.interpolation_filter == SWITCHABLE {
                for row in &mut self.probs.interp_filter {
                    for p in row {
                        *p = diff_update_prob(bc, *p);
                    }
                }
            }
            // 6.3.11 is_inter_probs
            for p in &mut self.probs.is_inter {
                *p = diff_update_prob(bc, *p);
            }
            // 6.3.12 frame_reference_mode
            let compound_allowed = self.ref_frame_sign_bias[GOLDEN_FRAME]
                != self.ref_frame_sign_bias[LAST_FRAME]
                || self.ref_frame_sign_bias[ALTREF_FRAME] != self.ref_frame_sign_bias[LAST_FRAME];
            if compound_allowed {
                if bc.read_literal(1) == 0 {
                    self.reference_mode = SINGLE_REFERENCE;
                } else {
                    self.reference_mode = if bc.read_literal(1) == 0 {
                        COMPOUND_REFERENCE
                    } else {
                        REFERENCE_MODE_SELECT
                    };
                    self.setup_compound_reference_mode();
                }
            } else {
                self.reference_mode = SINGLE_REFERENCE;
            }
            // 6.3.13 frame_reference_mode_probs
            if self.reference_mode == REFERENCE_MODE_SELECT {
                for p in &mut self.probs.comp_mode {
                    *p = diff_update_prob(bc, *p);
                }
            }
            if self.reference_mode != COMPOUND_REFERENCE {
                for pair in &mut self.probs.single_ref {
                    pair[0] = diff_update_prob(bc, pair[0]);
                    pair[1] = diff_update_prob(bc, pair[1]);
                }
            }
            if self.reference_mode != SINGLE_REFERENCE {
                for p in &mut self.probs.comp_ref {
                    *p = diff_update_prob(bc, *p);
                }
            }
            // 6.3.14 y_mode_probs
            for row in &mut self.probs.y_mode {
                for p in row {
                    *p = diff_update_prob(bc, *p);
                }
            }
            // 6.3.15 partition_probs
            for row in &mut self.probs.partition {
                for p in row {
                    *p = diff_update_prob(bc, *p);
                }
            }
            // 6.3.16 mv_probs
            for p in &mut self.probs.mv_joint {
                *p = update_mv_prob(bc, *p);
            }
            for i in 0..2 {
                self.probs.mv_sign[i] = update_mv_prob(bc, self.probs.mv_sign[i]);
                for p in &mut self.probs.mv_class[i] {
                    *p = update_mv_prob(bc, *p);
                }
                self.probs.mv_class0_bit[i] = update_mv_prob(bc, self.probs.mv_class0_bit[i]);
                for p in &mut self.probs.mv_bits[i] {
                    *p = update_mv_prob(bc, *p);
                }
            }
            for i in 0..2 {
                for row in &mut self.probs.mv_class0_fr[i] {
                    for p in row {
                        *p = update_mv_prob(bc, *p);
                    }
                }
                for p in &mut self.probs.mv_fr[i] {
                    *p = update_mv_prob(bc, *p);
                }
            }
            if self.allow_high_precision_mv {
                for i in 0..2 {
                    self.probs.mv_class0_hp[i] = update_mv_prob(bc, self.probs.mv_class0_hp[i]);
                    self.probs.mv_hp[i] = update_mv_prob(bc, self.probs.mv_hp[i]);
                }
            }
        }
    }

    fn setup_compound_reference_mode(&mut self) {
        if self.ref_frame_sign_bias[LAST_FRAME] == self.ref_frame_sign_bias[GOLDEN_FRAME] {
            self.comp_fixed_ref = ALTREF_FRAME;
            self.comp_var_ref = [LAST_FRAME, GOLDEN_FRAME];
        } else if self.ref_frame_sign_bias[LAST_FRAME] == self.ref_frame_sign_bias[ALTREF_FRAME] {
            self.comp_fixed_ref = GOLDEN_FRAME;
            self.comp_var_ref = [LAST_FRAME, ALTREF_FRAME];
        } else {
            self.comp_fixed_ref = LAST_FRAME;
            self.comp_var_ref = [GOLDEN_FRAME, ALTREF_FRAME];
        }
    }

    fn alloc_frame_buffers(&mut self) {
        let mi_total = self.mi_rows * self.mi_cols;
        self.curr_y.resize(self.y_stride * self.y_buf_h, 0);
        self.curr_y.fill(0);
        self.curr_u.resize(self.uv_stride * self.uv_buf_h, 0);
        self.curr_u.fill(0);
        self.curr_v.resize(self.uv_stride * self.uv_buf_h, 0);
        self.curr_v.fill(0);

        self.skips.resize(mi_total, false);
        self.skips.fill(false);
        self.tx_sizes.resize(mi_total, 0);
        self.tx_sizes.fill(0);
        self.mi_sizes.resize(mi_total, 0);
        self.mi_sizes.fill(0);
        self.y_modes.resize(mi_total, 0);
        self.y_modes.fill(0);
        self.sub_modes_map.resize(mi_total, [0; 4]);
        self.sub_modes_map.fill([0; 4]);
        self.segment_ids.resize(mi_total, 0);
        self.segment_ids.fill(0);
        self.ref_frames_map.resize(mi_total, [0, NONE_FRAME as u8]);
        self.ref_frames_map.fill([0, NONE_FRAME as u8]);
        self.interp_filters_map.resize(mi_total, 0);
        self.interp_filters_map.fill(0);
        self.mvs_map.resize(mi_total, [[0; 2]; 2]);
        self.mvs_map.fill([[0; 2]; 2]);
        self.sub_mvs_map.resize(mi_total, [[[0; 2]; 4]; 2]);
        self.sub_mvs_map.fill([[[0; 2]; 4]; 2]);

        let pad_cols = self.sb64_cols * 8;
        let pad_rows = self.sb64_rows * 8;
        self.above_part_ctx.resize(pad_cols, 0);
        self.left_part_ctx.resize(pad_rows, 0);
        self.above_seg_pred_ctx.resize(pad_cols, 0);
        self.left_seg_pred_ctx.resize(pad_rows, 0);
        for p in 0..3 {
            self.above_nz_ctx[p].resize(pad_cols * 2 + 16, 0);
            self.left_nz_ctx[p].resize(pad_rows * 2 + 16, 0);
        }
    }

    fn clear_above_context(&mut self) {
        self.above_part_ctx.fill(0);
        self.above_seg_pred_ctx.fill(0);
        for ctx in &mut self.above_nz_ctx {
            ctx.fill(0);
        }
    }

    fn clear_left_context(&mut self) {
        self.left_part_ctx.fill(0);
        self.left_seg_pred_ctx.fill(0);
        for ctx in &mut self.left_nz_ctx {
            ctx.fill(0);
        }
    }

    #[inline]
    fn get_tile_offset(tile_num: usize, mis: usize, tile_sz_log2: usize) -> usize {
        let sbs = (mis + 7) >> 3;
        let offset = ((tile_num * sbs) >> tile_sz_log2) << 3;
        offset.min(mis)
    }

    fn decode_tiles(&mut self, mut data: &[u8]) -> Result<(), i32> {
        let tile_cols = 1usize << self.tile_cols_log2;
        let tile_rows = 1usize << self.tile_rows_log2;
        self.clear_above_context();
        for tile_row in 0..tile_rows {
            for tile_col in 0..tile_cols {
                let last_tile = tile_row == tile_rows - 1 && tile_col == tile_cols - 1;
                let tile_slice = if last_tile {
                    data
                } else {
                    if data.len() < 4 {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    let sz = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
                    if 4 + sz > data.len() {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    let sl = &data[4..4 + sz];
                    data = &data[4 + sz..];
                    sl
                };
                let mi_row_start =
                    Self::get_tile_offset(tile_row, self.mi_rows, self.tile_rows_log2);
                let mi_row_end =
                    Self::get_tile_offset(tile_row + 1, self.mi_rows, self.tile_rows_log2);
                self.mi_col_start =
                    Self::get_tile_offset(tile_col, self.mi_cols, self.tile_cols_log2);
                self.mi_col_end =
                    Self::get_tile_offset(tile_col + 1, self.mi_cols, self.tile_cols_log2);

                let mut bc = BoolDecoder::new(tile_slice)?;
                let mut r = mi_row_start;
                while r < mi_row_end {
                    self.clear_left_context();
                    let mut c = self.mi_col_start;
                    while c < self.mi_col_end {
                        self.decode_partition(&mut bc, r, c, BLOCK_64X64)?;
                        c += 8;
                    }
                    r += 8;
                }
            }
        }
        Ok(())
    }

    fn decode_partition(
        &mut self,
        bc: &mut BoolDecoder<'_>,
        r: usize,
        c: usize,
        bsize: usize,
    ) -> Result<(), i32> {
        if r >= self.mi_rows || c >= self.mi_cols {
            return Ok(());
        }
        let num8x8 = NUM_8X8_W[bsize];
        let half = num8x8 >> 1;
        let has_rows = r + half < self.mi_rows;
        let has_cols = c + half < self.mi_cols;

        let bsl = MI_WIDTH_LOG2[bsize] as usize;
        let boffset = (MI_WIDTH_LOG2[BLOCK_64X64] as usize) - bsl;
        let mut above = 0u8;
        let mut left = 0u8;
        for i in 0..num8x8 {
            above |= self.above_part_ctx[c + i];
            left |= self.left_part_ctx[r + i];
        }
        let a_bit = usize::from((above & (1u8 << boffset)) != 0);
        let l_bit = usize::from((left & (1u8 << boffset)) != 0);
        let ctx = bsl * 4 + l_bit * 2 + a_bit;

        let part_probs = if self.frame_is_intra {
            KF_PARTITION_PROBS[ctx]
        } else {
            self.probs.partition[ctx]
        };
        let partition = if has_rows && has_cols {
            bc.read_tree(&PARTITION_TREE, |node| part_probs[node])
        } else if has_cols {
            bc.read_tree(&COLS_PARTITION_TREE, |_| part_probs[1])
        } else if has_rows {
            bc.read_tree(&ROWS_PARTITION_TREE, |_| part_probs[2])
        } else {
            PARTITION_SPLIT
        };
        if !self.frame_is_intra {
            self.counts.partition[ctx][partition] += 1;
        }

        let subsize = SUBSIZE_LOOKUP[partition][bsize];
        if subsize == BLOCK_INVALID {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if subsize < BLOCK_8X8 || partition == PARTITION_NONE {
            self.decode_block(bc, r, c, subsize)?;
        } else if partition == PARTITION_HORZ {
            self.decode_block(bc, r, c, subsize)?;
            if has_rows {
                self.decode_block(bc, r + half, c, subsize)?;
            }
        } else if partition == PARTITION_VERT {
            self.decode_block(bc, r, c, subsize)?;
            if has_cols {
                self.decode_block(bc, r, c + half, subsize)?;
            }
        } else {
            self.decode_partition(bc, r, c, subsize)?;
            self.decode_partition(bc, r, c + half, subsize)?;
            self.decode_partition(bc, r + half, c, subsize)?;
            self.decode_partition(bc, r + half, c + half, subsize)?;
        }

        if bsize == BLOCK_8X8 || partition != PARTITION_SPLIT {
            let mask = 15u8 >> B_WIDTH_LOG2[subsize];
            let lmask = 15u8 >> B_HEIGHT_LOG2[subsize];
            for i in 0..num8x8 {
                self.above_part_ctx[c + i] = mask;
                self.left_part_ctx[r + i] = lmask;
            }
        }
        Ok(())
    }

    #[inline]
    fn mi_idx(&self, r: usize, c: usize) -> usize {
        r * self.mi_cols + c
    }

    #[inline]
    fn seg_feature_active(&self, seg: usize, feat: usize) -> bool {
        self.segmentation_enabled && self.feature_enabled[seg][feat]
    }

    fn decode_block(
        &mut self,
        bc: &mut BoolDecoder<'_>,
        r: usize,
        c: usize,
        subsize: usize,
    ) -> Result<(), i32> {
        self.mi_row = r;
        self.mi_col = c;
        self.mi_size = subsize;
        self.avail_u = r > 0;
        self.avail_l = c > self.mi_col_start;
        self.block_mvs = [[[0; 2]; 4]; 2];
        self.sub_modes = [DC_PRED; 4];

        if self.frame_is_intra {
            self.intra_frame_mode_info(bc);
        } else {
            self.inter_frame_mode_info(bc);
        }

        self.eob_total = 0;
        self.decode_residual(bc)?;

        if self.is_inter && subsize >= BLOCK_8X8 && self.eob_total == 0 {
            self.skip = true;
        }

        let bh = NUM_8X8_H[subsize];
        let bw = NUM_8X8_W[subsize];
        for y in 0..bh {
            for x in 0..bw {
                if r + y >= self.mi_rows || c + x >= self.mi_cols {
                    continue;
                }
                let idx = self.mi_idx(r + y, c + x);
                self.skips[idx] = self.skip;
                self.tx_sizes[idx] = self.tx_size as u8;
                self.mi_sizes[idx] = subsize as u8;
                self.y_modes[idx] = self.y_mode as u8;
                self.segment_ids[idx] = self.segment_id as u8;
                self.ref_frames_map[idx] = [self.ref_frame[0] as u8, self.ref_frame[1] as u8];
                if self.is_inter {
                    self.interp_filters_map[idx] = self.block_interp_filter as u8;
                    for rl in 0..2 {
                        self.mvs_map[idx][rl] = [
                            self.block_mvs[rl][3][0] as i16,
                            self.block_mvs[rl][3][1] as i16,
                        ];
                        for b in 0..4 {
                            self.sub_mvs_map[idx][rl][b] = [
                                self.block_mvs[rl][b][0] as i16,
                                self.block_mvs[rl][b][1] as i16,
                            ];
                        }
                    }
                } else {
                    for b in 0..4 {
                        self.sub_modes_map[idx][b] = self.sub_modes[b] as u8;
                    }
                }
            }
        }
        Ok(())
    }

    fn read_skip(&mut self, bc: &mut BoolDecoder<'_>) {
        if self.seg_feature_active(self.segment_id, SEG_LVL_SKIP) {
            self.skip = true;
        } else {
            let mut ctx = 0usize;
            if self.avail_u && self.skips[self.mi_idx(self.mi_row - 1, self.mi_col)] {
                ctx += 1;
            }
            if self.avail_l && self.skips[self.mi_idx(self.mi_row, self.mi_col - 1)] {
                ctx += 1;
            }
            let s = bc.read_bool(self.probs.skip[ctx]);
            self.counts.skip[ctx][s as usize] += 1;
            self.skip = s != 0;
        }
    }

    fn read_tx_size(&mut self, bc: &mut BoolDecoder<'_>, allow_select: bool) {
        let max_tx = MAX_TXSIZE[self.mi_size];
        if allow_select && self.tx_mode == TX_MODE_SELECT && self.mi_size >= BLOCK_8X8 {
            let mut above = max_tx;
            let mut left = max_tx;
            if self.avail_u {
                let ui = self.mi_idx(self.mi_row - 1, self.mi_col);
                if !self.skips[ui] {
                    above = self.tx_sizes[ui] as usize;
                }
            }
            if self.avail_l {
                let li = self.mi_idx(self.mi_row, self.mi_col - 1);
                if !self.skips[li] {
                    left = self.tx_sizes[li] as usize;
                }
            }
            if !self.avail_l {
                left = above;
            }
            if !self.avail_u {
                above = left;
            }
            let ctx = usize::from(above + left > max_tx);
            let tp = self.probs.tx_probs[max_tx][ctx];
            let tree: &[i8] = match max_tx {
                TX_32X32 => &TX_SIZE_32_TREE,
                TX_16X16 => &TX_SIZE_16_TREE,
                _ => &TX_SIZE_8_TREE,
            };
            let tx = bc.read_tree(tree, |node| tp[node]);
            self.counts.tx_size[max_tx][ctx][tx] += 1;
            self.tx_size = tx;
        } else {
            self.tx_size = max_tx.min(TX_MODE_TO_BIGGEST[self.tx_mode]);
        }
    }

    fn intra_frame_mode_info(&mut self, bc: &mut BoolDecoder<'_>) {
        // intra_segment_id
        if self.segmentation_enabled && self.segmentation_update_map {
            let tp = self.segmentation_tree_probs;
            self.segment_id = bc.read_tree(&SEGMENT_TREE, |node| tp[node]);
        } else {
            self.segment_id = 0;
        }
        self.read_skip(bc);
        self.read_tx_size(bc, true);
        self.ref_frame = [INTRA_FRAME, NONE_FRAME];
        self.is_inter = false;

        if self.mi_size >= BLOCK_8X8 {
            let above_mode = if self.avail_u {
                self.sub_modes_map[self.mi_idx(self.mi_row - 1, self.mi_col)][2] as usize
            } else {
                DC_PRED
            };
            let left_mode = if self.avail_l {
                self.sub_modes_map[self.mi_idx(self.mi_row, self.mi_col - 1)][1] as usize
            } else {
                DC_PRED
            };
            let p = KF_Y_MODE_PROBS[above_mode][left_mode];
            let m = bc.read_tree(&INTRA_MODE_TREE, |node| p[node]);
            self.y_mode = m;
            self.sub_modes = [m; 4];
        } else {
            let nw = NUM_4X4_W[self.mi_size];
            let nh = NUM_4X4_H[self.mi_size];
            let mut last_m = DC_PRED;
            let mut idy = 0;
            while idy < 2 {
                let mut idx = 0;
                while idx < 2 {
                    let above_mode = if idy != 0 {
                        self.sub_modes[idx]
                    } else if self.avail_u {
                        self.sub_modes_map[self.mi_idx(self.mi_row - 1, self.mi_col)][2 + idx]
                            as usize
                    } else {
                        DC_PRED
                    };
                    let left_mode = if idx != 0 {
                        self.sub_modes[idy * 2]
                    } else if self.avail_l {
                        self.sub_modes_map[self.mi_idx(self.mi_row, self.mi_col - 1)][1 + idy * 2]
                            as usize
                    } else {
                        DC_PRED
                    };
                    let p = KF_Y_MODE_PROBS[above_mode][left_mode];
                    last_m = bc.read_tree(&INTRA_MODE_TREE, |node| p[node]);
                    for y2 in 0..nh {
                        for x2 in 0..nw {
                            self.sub_modes[(idy + y2) * 2 + idx + x2] = last_m;
                        }
                    }
                    idx += nw;
                }
                idy += nh;
            }
            self.y_mode = last_m;
        }
        let uvp = KF_UV_MODE_PROBS[self.y_mode];
        self.uv_mode = bc.read_tree(&INTRA_MODE_TREE, |node| uvp[node]);
    }

    fn get_segment_id(&self) -> usize {
        let bw = NUM_8X8_W[self.mi_size];
        let bh = NUM_8X8_H[self.mi_size];
        let xmis = (self.mi_cols - self.mi_col).min(bw);
        let ymis = (self.mi_rows - self.mi_row).min(bh);
        let mut seg = 7usize;
        for y in 0..ymis {
            for x in 0..xmis {
                let s =
                    self.prev_segment_ids[self.mi_idx(self.mi_row + y, self.mi_col + x)] as usize;
                seg = seg.min(s);
            }
        }
        seg
    }

    fn inter_frame_mode_info(&mut self, bc: &mut BoolDecoder<'_>) {
        let (left_ref, above_ref) = (
            if self.avail_l {
                let rf = self.ref_frames_map[self.mi_idx(self.mi_row, self.mi_col - 1)];
                [rf[0] as usize, rf[1] as usize]
            } else {
                [INTRA_FRAME, NONE_FRAME]
            },
            if self.avail_u {
                let rf = self.ref_frames_map[self.mi_idx(self.mi_row - 1, self.mi_col)];
                [rf[0] as usize, rf[1] as usize]
            } else {
                [INTRA_FRAME, NONE_FRAME]
            },
        );
        let left_intra = left_ref[0] == INTRA_FRAME;
        let above_intra = above_ref[0] == INTRA_FRAME;
        let left_single = left_ref[1] == NONE_FRAME;
        let above_single = above_ref[1] == NONE_FRAME;

        // inter_segment_id
        if self.segmentation_enabled {
            let pred_seg = self.get_segment_id();
            if self.segmentation_update_map {
                if self.segmentation_temporal_update {
                    let ctx = (self.left_seg_pred_ctx[self.mi_row]
                        + self.above_seg_pred_ctx[self.mi_col])
                        as usize;
                    let predicted = bc.read_bool(self.segmentation_pred_prob[ctx]);
                    if predicted != 0 {
                        self.segment_id = pred_seg;
                    } else {
                        let tp = self.segmentation_tree_probs;
                        self.segment_id = bc.read_tree(&SEGMENT_TREE, |node| tp[node]);
                    }
                    let pb = predicted as u8;
                    for i in 0..NUM_8X8_W[self.mi_size] {
                        self.above_seg_pred_ctx[self.mi_col + i] = pb;
                    }
                    for i in 0..NUM_8X8_H[self.mi_size] {
                        self.left_seg_pred_ctx[self.mi_row + i] = pb;
                    }
                } else {
                    let tp = self.segmentation_tree_probs;
                    self.segment_id = bc.read_tree(&SEGMENT_TREE, |node| tp[node]);
                }
            } else {
                self.segment_id = pred_seg;
            }
        } else {
            self.segment_id = 0;
        }

        self.read_skip(bc);

        // read_is_inter
        if self.seg_feature_active(self.segment_id, SEG_LVL_REF_FRAME) {
            self.is_inter =
                (self.feature_data[self.segment_id][SEG_LVL_REF_FRAME] as usize) != INTRA_FRAME;
        } else {
            let ctx = if self.avail_u && self.avail_l {
                if left_intra && above_intra {
                    3
                } else {
                    usize::from(left_intra || above_intra)
                }
            } else if self.avail_u || self.avail_l {
                2 * usize::from(if self.avail_u {
                    above_intra
                } else {
                    left_intra
                })
            } else {
                0
            };
            let v = bc.read_bool(self.probs.is_inter[ctx]);
            self.counts.is_inter[ctx][v as usize] += 1;
            self.is_inter = v != 0;
        }

        self.read_tx_size(bc, !self.skip || !self.is_inter);

        if self.is_inter {
            self.inter_block_mode_info(
                bc,
                left_ref,
                above_ref,
                left_intra,
                above_intra,
                left_single,
                above_single,
            );
        } else {
            self.ref_frame = [INTRA_FRAME, NONE_FRAME];
            if self.mi_size >= BLOCK_8X8 {
                let sg = SIZE_GROUP[self.mi_size];
                let p = self.probs.y_mode[sg];
                let m = bc.read_tree(&INTRA_MODE_TREE, |node| p[node]);
                self.counts.intra_mode[sg][m] += 1;
                self.y_mode = m;
                self.sub_modes = [m; 4];
            } else {
                let nw = NUM_4X4_W[self.mi_size];
                let nh = NUM_4X4_H[self.mi_size];
                let p = self.probs.y_mode[0];
                let mut last_m = DC_PRED;
                let mut idy = 0;
                while idy < 2 {
                    let mut idx = 0;
                    while idx < 2 {
                        last_m = bc.read_tree(&INTRA_MODE_TREE, |node| p[node]);
                        self.counts.intra_mode[0][last_m] += 1;
                        for y2 in 0..nh {
                            for x2 in 0..nw {
                                self.sub_modes[(idy + y2) * 2 + idx + x2] = last_m;
                            }
                        }
                        idx += nw;
                    }
                    idy += nh;
                }
                self.y_mode = last_m;
            }
            let uvp = self.probs.uv_mode[self.y_mode];
            let uv = bc.read_tree(&INTRA_MODE_TREE, |node| uvp[node]);
            self.counts.uv_mode[self.y_mode][uv] += 1;
            self.uv_mode = uv;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn inter_block_mode_info(
        &mut self,
        bc: &mut BoolDecoder<'_>,
        left_ref: [usize; 2],
        above_ref: [usize; 2],
        left_intra: bool,
        above_intra: bool,
        left_single: bool,
        above_single: bool,
    ) {
        self.read_ref_frames(
            bc,
            left_ref,
            above_ref,
            left_intra,
            above_intra,
            left_single,
            above_single,
        );
        for j in 0..2 {
            if self.ref_frame[j] != INTRA_FRAME && self.ref_frame[j] != NONE_FRAME {
                self.find_mv_refs(self.ref_frame[j], -1);
                self.find_best_ref_mvs(j);
            }
        }
        let is_compound = self.ref_frame[1] != NONE_FRAME && self.ref_frame[1] != INTRA_FRAME;
        if self.seg_feature_active(self.segment_id, SEG_LVL_SKIP) {
            self.y_mode = ZEROMV;
        } else if self.mi_size >= BLOCK_8X8 {
            let ctx = self.mode_context[self.ref_frame[0]];
            let p = self.probs.inter_mode[ctx];
            let im = bc.read_tree(&INTER_MODE_TREE, |node| p[node]);
            self.counts.inter_mode[ctx][im] += 1;
            self.y_mode = NEARESTMV + im;
        }

        if self.interpolation_filter == SWITCHABLE {
            let left_interp = if self.avail_l && left_ref[0] != INTRA_FRAME {
                self.interp_filters_map[self.mi_idx(self.mi_row, self.mi_col - 1)] as usize
            } else {
                3
            };
            let above_interp = if self.avail_u && above_ref[0] != INTRA_FRAME {
                self.interp_filters_map[self.mi_idx(self.mi_row - 1, self.mi_col)] as usize
            } else {
                3
            };
            let ctx = if left_interp == above_interp {
                left_interp
            } else if left_interp == 3 {
                above_interp
            } else if above_interp == 3 {
                left_interp
            } else {
                3
            };
            let p = self.probs.interp_filter[ctx];
            let f = bc.read_tree(&INTERP_FILTER_TREE, |node| p[node]);
            self.counts.interp_filter[ctx][f] += 1;
            self.block_interp_filter = f;
        } else {
            self.block_interp_filter = self.interpolation_filter;
        }

        if self.mi_size < BLOCK_8X8 {
            let nw = NUM_4X4_W[self.mi_size];
            let nh = NUM_4X4_H[self.mi_size];
            let mut idy = 0;
            while idy < 2 {
                let mut idx = 0;
                while idx < 2 {
                    let ctx = self.mode_context[self.ref_frame[0]];
                    let p = self.probs.inter_mode[ctx];
                    let im = bc.read_tree(&INTER_MODE_TREE, |node| p[node]);
                    self.counts.inter_mode[ctx][im] += 1;
                    self.y_mode = NEARESTMV + im;
                    if self.y_mode == NEARESTMV || self.y_mode == NEARMV {
                        for j in 0..usize::from(is_compound) + 1 {
                            self.append_sub8x8_mvs(idy * 2 + idx, j);
                        }
                    }
                    self.assign_mv(bc, is_compound);
                    for y2 in 0..nh {
                        for x2 in 0..nw {
                            let b = (idy + y2) * 2 + idx + x2;
                            for rl in 0..usize::from(is_compound) + 1 {
                                self.block_mvs[rl][b] = self.mv[rl];
                            }
                        }
                    }
                    idx += nw;
                }
                idy += nh;
            }
        } else {
            self.assign_mv(bc, is_compound);
            for rl in 0..usize::from(is_compound) + 1 {
                for b in 0..4 {
                    self.block_mvs[rl][b] = self.mv[rl];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn read_ref_frames(
        &mut self,
        bc: &mut BoolDecoder<'_>,
        left_ref: [usize; 2],
        above_ref: [usize; 2],
        left_intra: bool,
        above_intra: bool,
        left_single: bool,
        above_single: bool,
    ) {
        if self.seg_feature_active(self.segment_id, SEG_LVL_REF_FRAME) {
            self.ref_frame = [
                self.feature_data[self.segment_id][SEG_LVL_REF_FRAME] as usize,
                NONE_FRAME,
            ];
            return;
        }
        let comp_mode = if self.reference_mode == REFERENCE_MODE_SELECT {
            let fixed = self.comp_fixed_ref;
            let ctx = if self.avail_u && self.avail_l {
                if above_single && left_single {
                    usize::from((above_ref[0] == fixed) != (left_ref[0] == fixed))
                } else if above_single {
                    2 + usize::from(above_ref[0] == fixed || above_intra)
                } else if left_single {
                    2 + usize::from(left_ref[0] == fixed || left_intra)
                } else {
                    4
                }
            } else if self.avail_u {
                if above_single {
                    usize::from(above_ref[0] == fixed)
                } else {
                    3
                }
            } else if self.avail_l {
                if left_single {
                    usize::from(left_ref[0] == fixed)
                } else {
                    3
                }
            } else {
                1
            };
            let v = bc.read_bool(self.probs.comp_mode[ctx]) as usize;
            self.counts.comp_mode[ctx][v] += 1;
            v
        } else {
            self.reference_mode
        };

        if comp_mode == COMPOUND_REFERENCE {
            let fixed = self.comp_fixed_ref;
            let var1 = self.comp_var_ref[1];
            let fix_idx = self.ref_frame_sign_bias[fixed] as usize;
            let var_idx = 1 - fix_idx;
            let ctx = if self.avail_u && self.avail_l {
                if above_intra && left_intra {
                    2
                } else if left_intra {
                    let r = if above_single {
                        above_ref[0]
                    } else {
                        above_ref[var_idx]
                    };
                    1 + 2 * usize::from(r != var1)
                } else if above_intra {
                    let r = if left_single {
                        left_ref[0]
                    } else {
                        left_ref[var_idx]
                    };
                    1 + 2 * usize::from(r != var1)
                } else {
                    let vrfa = if above_single {
                        above_ref[0]
                    } else {
                        above_ref[var_idx]
                    };
                    let vrfl = if left_single {
                        left_ref[0]
                    } else {
                        left_ref[var_idx]
                    };
                    if vrfa == vrfl && var1 == vrfa {
                        0
                    } else if left_single && above_single {
                        if (vrfa == fixed && vrfl == self.comp_var_ref[0])
                            || (vrfl == fixed && vrfa == self.comp_var_ref[0])
                        {
                            4
                        } else if vrfa == vrfl {
                            3
                        } else {
                            1
                        }
                    } else if left_single || above_single {
                        let vrfc = if left_single { vrfa } else { vrfl };
                        let rfs = if above_single { vrfa } else { vrfl };
                        if vrfc == var1 && rfs != var1 {
                            1
                        } else if rfs == var1 && vrfc != var1 {
                            2
                        } else {
                            4
                        }
                    } else if vrfa == vrfl {
                        4
                    } else {
                        2
                    }
                }
            } else if self.avail_u {
                if above_intra {
                    2
                } else if above_single {
                    3 * usize::from(above_ref[0] != var1)
                } else {
                    4 * usize::from(above_ref[var_idx] != var1)
                }
            } else if self.avail_l {
                if left_intra {
                    2
                } else if left_single {
                    3 * usize::from(left_ref[0] != var1)
                } else {
                    4 * usize::from(left_ref[var_idx] != var1)
                }
            } else {
                2
            };
            let comp_ref = bc.read_bool(self.probs.comp_ref[ctx]) as usize;
            self.counts.comp_ref[ctx][comp_ref] += 1;
            self.ref_frame[fix_idx] = fixed;
            self.ref_frame[var_idx] = self.comp_var_ref[comp_ref];
        } else {
            // single_ref_p1
            let ctx1 = if self.avail_u && self.avail_l {
                if above_intra && left_intra {
                    2
                } else if left_intra {
                    if above_single {
                        4 * usize::from(above_ref[0] == LAST_FRAME)
                    } else {
                        1 + usize::from(above_ref[0] == LAST_FRAME || above_ref[1] == LAST_FRAME)
                    }
                } else if above_intra {
                    if left_single {
                        4 * usize::from(left_ref[0] == LAST_FRAME)
                    } else {
                        1 + usize::from(left_ref[0] == LAST_FRAME || left_ref[1] == LAST_FRAME)
                    }
                } else if above_single && left_single {
                    2 * usize::from(above_ref[0] == LAST_FRAME)
                        + 2 * usize::from(left_ref[0] == LAST_FRAME)
                } else if !above_single && !left_single {
                    1 + usize::from(
                        above_ref[0] == LAST_FRAME
                            || above_ref[1] == LAST_FRAME
                            || left_ref[0] == LAST_FRAME
                            || left_ref[1] == LAST_FRAME,
                    )
                } else {
                    let rfs = if above_single {
                        above_ref[0]
                    } else {
                        left_ref[0]
                    };
                    let crf1 = if above_single {
                        left_ref[0]
                    } else {
                        above_ref[0]
                    };
                    let crf2 = if above_single {
                        left_ref[1]
                    } else {
                        above_ref[1]
                    };
                    if rfs == LAST_FRAME {
                        3 + usize::from(crf1 == LAST_FRAME || crf2 == LAST_FRAME)
                    } else {
                        usize::from(crf1 == LAST_FRAME || crf2 == LAST_FRAME)
                    }
                }
            } else if self.avail_u {
                if above_intra {
                    2
                } else if above_single {
                    4 * usize::from(above_ref[0] == LAST_FRAME)
                } else {
                    1 + usize::from(above_ref[0] == LAST_FRAME || above_ref[1] == LAST_FRAME)
                }
            } else if self.avail_l {
                if left_intra {
                    2
                } else if left_single {
                    4 * usize::from(left_ref[0] == LAST_FRAME)
                } else {
                    1 + usize::from(left_ref[0] == LAST_FRAME || left_ref[1] == LAST_FRAME)
                }
            } else {
                2
            };
            let p1 = bc.read_bool(self.probs.single_ref[ctx1][0]) as usize;
            self.counts.single_ref[ctx1][0][p1] += 1;
            if p1 != 0 {
                let ctx2 = if self.avail_u && self.avail_l {
                    if above_intra && left_intra {
                        2
                    } else if left_intra {
                        if above_single {
                            if above_ref[0] == LAST_FRAME {
                                3
                            } else {
                                4 * usize::from(above_ref[0] == GOLDEN_FRAME)
                            }
                        } else {
                            1 + 2 * usize::from(
                                above_ref[0] == GOLDEN_FRAME || above_ref[1] == GOLDEN_FRAME,
                            )
                        }
                    } else if above_intra {
                        if left_single {
                            if left_ref[0] == LAST_FRAME {
                                3
                            } else {
                                4 * usize::from(left_ref[0] == GOLDEN_FRAME)
                            }
                        } else {
                            1 + 2 * usize::from(
                                left_ref[0] == GOLDEN_FRAME || left_ref[1] == GOLDEN_FRAME,
                            )
                        }
                    } else if above_single && left_single {
                        if above_ref[0] == LAST_FRAME && left_ref[0] == LAST_FRAME {
                            3
                        } else if above_ref[0] == LAST_FRAME {
                            4 * usize::from(left_ref[0] == GOLDEN_FRAME)
                        } else if left_ref[0] == LAST_FRAME {
                            4 * usize::from(above_ref[0] == GOLDEN_FRAME)
                        } else {
                            2 * usize::from(above_ref[0] == GOLDEN_FRAME)
                                + 2 * usize::from(left_ref[0] == GOLDEN_FRAME)
                        }
                    } else if !above_single && !left_single {
                        if above_ref[0] == left_ref[0] && above_ref[1] == left_ref[1] {
                            3 * usize::from(
                                above_ref[0] == GOLDEN_FRAME || above_ref[1] == GOLDEN_FRAME,
                            )
                        } else {
                            2
                        }
                    } else {
                        let rfs = if above_single {
                            above_ref[0]
                        } else {
                            left_ref[0]
                        };
                        let crf1 = if above_single {
                            left_ref[0]
                        } else {
                            above_ref[0]
                        };
                        let crf2 = if above_single {
                            left_ref[1]
                        } else {
                            above_ref[1]
                        };
                        if rfs == GOLDEN_FRAME {
                            3 + usize::from(crf1 == GOLDEN_FRAME || crf2 == GOLDEN_FRAME)
                        } else if rfs == ALTREF_FRAME {
                            usize::from(crf1 == GOLDEN_FRAME || crf2 == GOLDEN_FRAME)
                        } else {
                            1 + 2 * usize::from(crf1 == GOLDEN_FRAME || crf2 == GOLDEN_FRAME)
                        }
                    }
                } else if self.avail_u {
                    if above_intra || (above_ref[0] == LAST_FRAME && above_single) {
                        2
                    } else if above_single {
                        4 * usize::from(above_ref[0] == GOLDEN_FRAME)
                    } else {
                        3 * usize::from(
                            above_ref[0] == GOLDEN_FRAME || above_ref[1] == GOLDEN_FRAME,
                        )
                    }
                } else if self.avail_l {
                    if left_intra || (left_ref[0] == LAST_FRAME && left_single) {
                        2
                    } else if left_single {
                        4 * usize::from(left_ref[0] == GOLDEN_FRAME)
                    } else {
                        3 * usize::from(left_ref[0] == GOLDEN_FRAME || left_ref[1] == GOLDEN_FRAME)
                    }
                } else {
                    2
                };
                let p2 = bc.read_bool(self.probs.single_ref[ctx2][1]) as usize;
                self.counts.single_ref[ctx2][1][p2] += 1;
                self.ref_frame[0] = if p2 != 0 { ALTREF_FRAME } else { GOLDEN_FRAME };
            } else {
                self.ref_frame[0] = LAST_FRAME;
            }
            self.ref_frame[1] = NONE_FRAME;
        }
    }

    #[inline]
    fn is_inside(&self, r: i32, c: i32) -> bool {
        r >= 0
            && (r as usize) < self.mi_rows
            && c >= (self.mi_col_start as i32)
            && c < (self.mi_col_end as i32)
    }

    #[inline]
    fn clamp_mv_row(&self, mvec: i32, border: i32) -> i32 {
        let bh = NUM_8X8_H[self.mi_size] as i32;
        let top = -((self.mi_row as i32 * 8) * 8);
        let bottom = ((self.mi_rows as i32 - bh - self.mi_row as i32) * 8) * 8;
        clip3(top - border, bottom + border, mvec)
    }

    #[inline]
    fn clamp_mv_col(&self, mvec: i32, border: i32) -> i32 {
        let bw = NUM_8X8_W[self.mi_size] as i32;
        let left = -((self.mi_col as i32 * 8) * 8);
        let right = ((self.mi_cols as i32 - bw - self.mi_col as i32) * 8) * 8;
        clip3(left - border, right + border, mvec)
    }

    #[inline]
    fn use_mv_hp(delta: [i32; 2]) -> bool {
        (delta[0].abs() >> 3) < COMPANDED_MVREF_THRESH
            && (delta[1].abs() >> 3) < COMPANDED_MVREF_THRESH
    }

    fn find_mv_refs(&mut self, ref_frame: usize, block: i32) {
        let mut ref_mv_count = 0usize;
        let mut diff_ref_found = false;
        let mut context_counter = 0usize;
        let mut list = [[0i32; 2]; 2];
        let search = MV_REF_BLOCKS[self.mi_size];

        let mut add_mv = |mv: [i32; 2]| {
            if ref_mv_count >= 2 {
                return;
            }
            if ref_mv_count > 0 && mv == list[0] {
                return;
            }
            list[ref_mv_count] = mv;
            ref_mv_count += 1;
        };

        for &(dr, dc) in &search[..2] {
            let cr = self.mi_row as i32 + dr;
            let cc = self.mi_col as i32 + dc;
            if self.is_inside(cr, cc) {
                diff_ref_found = true;
                let idx = self.mi_idx(cr as usize, cc as usize);
                context_counter += MODE_2_COUNTER[self.y_modes[idx] as usize];
                for j in 0..2 {
                    if self.ref_frames_map[idx][j] as usize == ref_frame {
                        let sub_idx = if block >= 0 {
                            IDX_N_COL_TO_SUBBLOCK[block as usize][usize::from(dc == 0)]
                        } else {
                            3
                        };
                        let m = self.sub_mvs_map[idx][j][sub_idx];
                        add_mv([m[0] as i32, m[1] as i32]);
                        break;
                    }
                }
            }
        }
        for &(dr, dc) in &search[2..] {
            let cr = self.mi_row as i32 + dr;
            let cc = self.mi_col as i32 + dc;
            if self.is_inside(cr, cc) {
                diff_ref_found = true;
                let idx = self.mi_idx(cr as usize, cc as usize);
                for j in 0..2 {
                    if self.ref_frames_map[idx][j] as usize == ref_frame {
                        let m = self.mvs_map[idx][j];
                        add_mv([m[0] as i32, m[1] as i32]);
                        break;
                    }
                }
            }
        }
        if self.use_prev_frame_mvs {
            let idx = self.mi_idx(self.mi_row, self.mi_col);
            for j in 0..2 {
                if self.prev_ref_frames[idx][j] as usize == ref_frame {
                    let m = self.prev_mvs[idx][j];
                    add_mv([m[0] as i32, m[1] as i32]);
                    break;
                }
            }
        }
        if diff_ref_found {
            for &(dr, dc) in &search {
                let cr = self.mi_row as i32 + dr;
                let cc = self.mi_col as i32 + dc;
                if self.is_inside(cr, cc) {
                    let idx = self.mi_idx(cr as usize, cc as usize);
                    let rf = self.ref_frames_map[idx];
                    let mv0 = [
                        self.mvs_map[idx][0][0] as i32,
                        self.mvs_map[idx][0][1] as i32,
                    ];
                    let mv1 = [
                        self.mvs_map[idx][1][0] as i32,
                        self.mvs_map[idx][1][1] as i32,
                    ];
                    let mvs_same = mv0 == mv1;
                    let c0 = rf[0] as usize;
                    let c1 = rf[1] as usize;
                    if c0 != INTRA_FRAME && c0 != NONE_FRAME && c0 != ref_frame {
                        let m = if self.ref_frame_sign_bias[c0]
                            != self.ref_frame_sign_bias[ref_frame]
                        {
                            [-mv0[0], -mv0[1]]
                        } else {
                            mv0
                        };
                        add_mv(m);
                    }
                    if c1 != INTRA_FRAME && c1 != NONE_FRAME && c1 != ref_frame && !mvs_same {
                        let m = if self.ref_frame_sign_bias[c1]
                            != self.ref_frame_sign_bias[ref_frame]
                        {
                            [-mv1[0], -mv1[1]]
                        } else {
                            mv1
                        };
                        add_mv(m);
                    }
                }
            }
        }
        if self.use_prev_frame_mvs {
            let idx = self.mi_idx(self.mi_row, self.mi_col);
            let rf = self.prev_ref_frames[idx];
            let mv0 = [
                self.prev_mvs[idx][0][0] as i32,
                self.prev_mvs[idx][0][1] as i32,
            ];
            let mv1 = [
                self.prev_mvs[idx][1][0] as i32,
                self.prev_mvs[idx][1][1] as i32,
            ];
            let mvs_same = mv0 == mv1;
            let c0 = rf[0] as usize;
            let c1 = rf[1] as usize;
            if c0 != INTRA_FRAME && c0 != NONE_FRAME && c0 != ref_frame {
                let m = if self.ref_frame_sign_bias[c0] != self.ref_frame_sign_bias[ref_frame] {
                    [-mv0[0], -mv0[1]]
                } else {
                    mv0
                };
                add_mv(m);
            }
            if c1 != INTRA_FRAME && c1 != NONE_FRAME && c1 != ref_frame && !mvs_same {
                let m = if self.ref_frame_sign_bias[c1] != self.ref_frame_sign_bias[ref_frame] {
                    [-mv1[0], -mv1[1]]
                } else {
                    mv1
                };
                add_mv(m);
            }
        }

        self.ref_list_mv = list;
        self.mode_context[ref_frame] = COUNTER_TO_CONTEXT[context_counter.min(18)];
        for i in 0..2 {
            self.ref_list_mv[i][0] = self.clamp_mv_row(self.ref_list_mv[i][0], MV_BORDER);
            self.ref_list_mv[i][1] = self.clamp_mv_col(self.ref_list_mv[i][1], MV_BORDER);
        }
    }

    fn find_best_ref_mvs(&mut self, ref_list: usize) {
        let border = (BORDER_IN_PIXELS - INTERP_EXTEND) << 3;
        for i in 0..2 {
            let mut dr = self.ref_list_mv[i][0];
            let mut dc = self.ref_list_mv[i][1];
            if !self.allow_high_precision_mv || !Self::use_mv_hp([dr, dc]) {
                if (dr & 1) != 0 {
                    dr += if dr > 0 { -1 } else { 1 };
                }
                if (dc & 1) != 0 {
                    dc += if dc > 0 { -1 } else { 1 };
                }
            }
            self.ref_list_mv[i][0] = self.clamp_mv_row(dr, border);
            self.ref_list_mv[i][1] = self.clamp_mv_col(dc, border);
        }
        self.nearest_mv[ref_list] = self.ref_list_mv[0];
        self.near_mv[ref_list] = self.ref_list_mv[1];
        self.best_mv[ref_list] = self.ref_list_mv[0];
    }

    fn append_sub8x8_mvs(&mut self, block: usize, ref_list: usize) {
        self.find_mv_refs(self.ref_frame[ref_list], block as i32);
        let mut out = [[0i32; 2]; 2];
        let mut dst;
        if block == 0 {
            out[0] = self.ref_list_mv[0];
            out[1] = self.ref_list_mv[1];
            dst = 2;
        } else if block <= 2 {
            out[0] = self.block_mvs[ref_list][0];
            dst = 1;
        } else {
            out[0] = self.block_mvs[ref_list][2];
            dst = 1;
            for idx in (0..=1).rev() {
                if dst >= 2 {
                    break;
                }
                if self.block_mvs[ref_list][idx] != out[0] {
                    out[dst] = self.block_mvs[ref_list][idx];
                    dst += 1;
                }
            }
        }
        for &cand in &self.ref_list_mv {
            if dst >= 2 {
                break;
            }
            if cand != out[0] {
                out[dst] = cand;
                dst += 1;
            }
        }
        if dst < 2 {
            out[dst] = [0, 0];
        }
        self.nearest_mv[ref_list] = out[0];
        self.near_mv[ref_list] = out[1];
    }

    fn assign_mv(&mut self, bc: &mut BoolDecoder<'_>, is_compound: bool) {
        self.mv[1] = [0, 0];
        let n = usize::from(is_compound) + 1;
        for i in 0..n {
            if self.y_mode == NEWMV {
                self.read_mv(bc, i);
            } else if self.y_mode == NEARESTMV {
                self.mv[i] = self.nearest_mv[i];
            } else if self.y_mode == NEARMV {
                self.mv[i] = self.near_mv[i];
            } else {
                self.mv[i] = [0, 0];
            }
        }
    }

    fn read_mv(&mut self, bc: &mut BoolDecoder<'_>, ref_list: usize) {
        self.use_hp = self.allow_high_precision_mv && Self::use_mv_hp(self.best_mv[ref_list]);
        let mut diff = [0i32; 2];
        let jp = self.probs.mv_joint;
        let mv_joint = bc.read_tree(&MV_JOINT_TREE, |node| jp[node]);
        self.counts.mv_joint[mv_joint] += 1;
        if mv_joint == MV_JOINT_HZVNZ || mv_joint == MV_JOINT_HNZVNZ {
            diff[0] = self.read_mv_component(bc, 0);
        }
        if mv_joint == MV_JOINT_HNZVZ || mv_joint == MV_JOINT_HNZVNZ {
            diff[1] = self.read_mv_component(bc, 1);
        }
        self.mv[ref_list][0] = self.best_mv[ref_list][0] + diff[0];
        self.mv[ref_list][1] = self.best_mv[ref_list][1] + diff[1];
    }

    fn read_mv_component(&mut self, bc: &mut BoolDecoder<'_>, comp: usize) -> i32 {
        let sign = bc.read_bool(self.probs.mv_sign[comp]) as usize;
        self.counts.mv_sign[comp][sign] += 1;
        let cp = self.probs.mv_class[comp];
        let mv_class = bc.read_tree(&MV_CLASS_TREE, |node| cp[node]);
        self.counts.mv_class[comp][mv_class] += 1;

        let mag = if mv_class == 0 {
            let class0_bit = bc.read_bool(self.probs.mv_class0_bit[comp]) as usize;
            self.counts.mv_class0_bit[comp][class0_bit] += 1;
            let fp = self.probs.mv_class0_fr[comp][class0_bit];
            let fr = bc.read_tree(&MV_FR_TREE, |node| fp[node]);
            self.counts.mv_class0_fr[comp][class0_bit][fr] += 1;
            let hp = if self.use_hp {
                let h = bc.read_bool(self.probs.mv_class0_hp[comp]) as usize;
                self.counts.mv_class0_hp[comp][h] += 1;
                h
            } else {
                1
            };
            ((class0_bit << 3) | (fr << 1) | hp) as i32 + 1
        } else {
            let mut d = 0i32;
            for i in 0..mv_class {
                let b = bc.read_bool(self.probs.mv_bits[comp][i]) as usize;
                self.counts.mv_bits[comp][i][b] += 1;
                d |= (b as i32) << i;
            }
            let base = 2i32 << (mv_class + 2);
            let fp = self.probs.mv_fr[comp];
            let fr = bc.read_tree(&MV_FR_TREE, |node| fp[node]);
            self.counts.mv_fr[comp][fr] += 1;
            let hp = if self.use_hp {
                let h = bc.read_bool(self.probs.mv_hp[comp]) as usize;
                self.counts.mv_hp[comp][h] += 1;
                h
            } else {
                1
            };
            base + ((d << 3) | ((fr as i32) << 1) | (hp as i32)) + 1
        };
        if sign != 0 {
            -mag
        } else {
            mag
        }
    }

    fn decode_residual(&mut self, bc: &mut BoolDecoder<'_>) -> Result<(), i32> {
        let bsize = if self.mi_size < BLOCK_8X8 {
            BLOCK_8X8
        } else {
            self.mi_size
        };
        for plane in 0..3 {
            let tx_sz = if plane > 0 {
                if self.mi_size < BLOCK_8X8 {
                    TX_4X4
                } else {
                    self.tx_size.min(MAX_TXSIZE[SS_SIZE_420[self.mi_size]])
                }
            } else {
                self.tx_size
            };
            let step = 1usize << tx_sz;
            let plane_sz = if plane > 0 { SS_SIZE_420[bsize] } else { bsize };
            let num4x4_w = NUM_4X4_W[plane_sz];
            let num4x4_h = NUM_4X4_H[plane_sz];
            let sub = usize::from(plane > 0);
            let base_x = (self.mi_col * 8) >> sub;
            let base_y = (self.mi_row * 8) >> sub;

            if self.is_inter {
                if self.mi_size < BLOCK_8X8 {
                    for y in 0..num4x4_h {
                        for x in 0..num4x4_w {
                            self.predict_inter(
                                plane,
                                base_x + 4 * x,
                                base_y + 4 * y,
                                4,
                                4,
                                y * num4x4_w + x,
                            )?;
                        }
                    }
                } else {
                    self.predict_inter(plane, base_x, base_y, num4x4_w * 4, num4x4_h * 4, 0)?;
                }
            }

            let max_x = (self.mi_cols * 8) >> sub;
            let max_y = (self.mi_rows * 8) >> sub;
            let mut block_idx = 0usize;
            let mut y = 0usize;
            while y < num4x4_h {
                let mut x = 0usize;
                while x < num4x4_w {
                    let start_x = base_x + 4 * x;
                    let start_y = base_y + 4 * y;
                    let mut nonzero = 0u8;
                    if start_x < max_x && start_y < max_y {
                        if !self.is_inter {
                            self.predict_intra(
                                plane,
                                start_x,
                                start_y,
                                self.avail_l || x > 0,
                                self.avail_u || y > 0,
                                x + step < num4x4_w,
                                tx_sz,
                                block_idx,
                            );
                        }
                        if !self.skip {
                            nonzero =
                                self.decode_tokens(bc, plane, start_x, start_y, tx_sz, block_idx);
                            self.reconstruct(plane, start_x, start_y, tx_sz);
                        }
                    }
                    let ax = start_x >> 2;
                    let ly = start_y >> 2;
                    for i in 0..step {
                        self.above_nz_ctx[plane][ax + i] = nonzero;
                        self.left_nz_ctx[plane][ly + i] = nonzero;
                    }
                    block_idx += 1;
                    x += step;
                }
                y += step;
            }
        }
        Ok(())
    }

    fn get_scan(&mut self, plane: usize, tx_sz: usize, block_idx: usize) -> &'static [u16] {
        if plane > 0 || tx_sz == TX_32X32 {
            self.tx_type = DCT_DCT;
        } else if tx_sz == TX_4X4 {
            if self.lossless || self.is_inter {
                self.tx_type = DCT_DCT;
            } else {
                let mode = if self.mi_size < BLOCK_8X8 {
                    self.sub_modes[block_idx]
                } else {
                    self.y_mode
                };
                self.tx_type = MODE2TXFM_MAP[mode];
            }
        } else {
            self.tx_type = MODE2TXFM_MAP[self.y_mode];
        }
        match tx_sz {
            TX_4X4 => match self.tx_type {
                ADST_DCT => &ROW_SCAN_4X4,
                DCT_ADST => &COL_SCAN_4X4,
                _ => &DEFAULT_SCAN_4X4,
            },
            TX_8X8 => match self.tx_type {
                ADST_DCT => &ROW_SCAN_8X8,
                DCT_ADST => &COL_SCAN_8X8,
                _ => &DEFAULT_SCAN_8X8,
            },
            TX_16X16 => match self.tx_type {
                ADST_DCT => &ROW_SCAN_16X16,
                DCT_ADST => &COL_SCAN_16X16,
                _ => &DEFAULT_SCAN_16X16,
            },
            _ => &DEFAULT_SCAN_32X32,
        }
    }

    fn read_coef(bc: &mut BoolDecoder<'_>, token: usize) -> i32 {
        let (cat, num_extra, mut coef) = EXTRA_BITS[token];
        for (e, &p) in CAT_PROBS[cat].iter().enumerate().take(num_extra) {
            let bit = bc.read_bool(p) as i32;
            coef += bit << (num_extra - 1 - e);
        }
        coef
    }

    fn decode_tokens(
        &mut self,
        bc: &mut BoolDecoder<'_>,
        plane: usize,
        start_x: usize,
        start_y: usize,
        tx_sz: usize,
        block_idx: usize,
    ) -> u8 {
        let seg_eob = 16usize << (tx_sz << 1);
        let scan = self.get_scan(plane, tx_sz, block_idx);
        let n = 4usize << tx_sz;
        let is_uv = usize::from(plane > 0);
        let is_inter = usize::from(self.is_inter);
        let sub = is_uv;
        let max_x = (2 * self.mi_cols) >> sub;
        let max_y = (2 * self.mi_rows) >> sub;
        let x4 = start_x >> 2;
        let y4 = start_y >> 2;
        let numpts = 1usize << tx_sz;
        let mut dc_above = 0u8;
        let mut dc_left = 0u8;
        for i in 0..numpts {
            if x4 + i < max_x {
                dc_above |= self.above_nz_ctx[plane][x4 + i];
            }
            if y4 + i < max_y {
                dc_left |= self.left_nz_ctx[plane][y4 + i];
            }
        }
        let dc_ctx = (dc_above + dc_left) as usize;

        let mut check_eob = true;
        let mut c = 0usize;
        while c < seg_eob {
            let pos = scan[c] as usize;
            let band = coefband(tx_sz, c);
            let ctx = if c == 0 {
                dc_ctx
            } else {
                let r = pos / n;
                let col = pos % n;
                let (nb0, nb1) = if r > 0 && col > 0 {
                    let a = (r - 1) * n + col;
                    let a2 = r * n + col - 1;
                    if self.tx_type == DCT_ADST {
                        (a, a)
                    } else if self.tx_type == ADST_DCT {
                        (a2, a2)
                    } else {
                        (a, a2)
                    }
                } else if r > 0 {
                    let a = (r - 1) * n + col;
                    (a, a)
                } else {
                    let a2 = r * n + col - 1;
                    (a2, a2)
                };
                ((1 + self.token_cache[nb0] as usize + self.token_cache[nb1] as usize) >> 1).min(5)
            };
            let probs3 = self.probs.coef[tx_sz][is_uv][is_inter][band][ctx];
            if check_eob {
                let more = bc.read_bool(probs3[0]) as usize;
                self.counts.more_coefs[tx_sz][is_uv][is_inter][band][ctx][more] += 1;
                if more == 0 {
                    break;
                }
            }
            let token = bc.read_tree(&TOKEN_TREE, |node| {
                let pi = (1 + node).min(2);
                pareto(node, probs3[pi])
            });
            self.counts.token[tx_sz][is_uv][is_inter][band][ctx][token.min(2)] += 1;
            self.token_cache[pos] = ENERGY_CLASS[token];
            if token == ZERO_TOKEN {
                self.tokens[pos] = 0;
                check_eob = false;
            } else {
                let coef = Self::read_coef(bc, token);
                let sign = bc.read_literal(1);
                self.tokens[pos] = if sign != 0 { -coef } else { coef };
                check_eob = true;
            }
            c += 1;
        }
        for &pos in &scan[c..seg_eob] {
            self.tokens[pos as usize] = 0;
        }
        let nonzero = usize::from(c > 0);
        self.eob_total += nonzero;
        nonzero as u8
    }

    #[inline]
    fn plane_buf(&self, plane: usize) -> (&[u8], usize) {
        match plane {
            0 => (&self.curr_y, self.y_stride),
            1 => (&self.curr_u, self.uv_stride),
            _ => (&self.curr_v, self.uv_stride),
        }
    }

    #[inline]
    fn plane_buf_mut(&mut self, plane: usize) -> (&mut [u8], usize) {
        match plane {
            0 => (&mut self.curr_y, self.y_stride),
            1 => (&mut self.curr_u, self.uv_stride),
            _ => (&mut self.curr_v, self.uv_stride),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_intra(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        have_left: bool,
        have_above: bool,
        not_on_right: bool,
        tx_sz: usize,
        block_idx: usize,
    ) {
        let mode = if plane > 0 {
            self.uv_mode
        } else if self.mi_size >= BLOCK_8X8 {
            self.y_mode
        } else {
            self.sub_modes[block_idx]
        };
        let log2_size = tx_sz + 2;
        let size = 1usize << log2_size;
        let sub = usize::from(plane > 0);
        let max_x = ((self.mi_cols * 8) >> sub) - 1;
        let max_y = ((self.mi_rows * 8) >> sub) - 1;

        let mut above = [0i32; 65]; // index 0 = above[-1], index 1+i = above[i]
        let mut left = [0i32; 32];
        {
            let (buf, stride) = self.plane_buf(plane);
            for i in 0..size {
                above[1 + i] = if have_above {
                    buf[(y - 1) * stride + (x + i).min(max_x)] as i32
                } else {
                    127
                };
            }
            for i in size..2 * size {
                above[1 + i] = if have_above && not_on_right && tx_sz == 0 {
                    buf[(y - 1) * stride + (x + i).min(max_x)] as i32
                } else {
                    above[size]
                };
            }
            above[0] = if have_above && have_left {
                buf[(y - 1) * stride + (x - 1).min(max_x)] as i32
            } else if have_above {
                129
            } else {
                127
            };
            for i in 0..size {
                left[i] = if have_left {
                    buf[(y + i).min(max_y) * stride + (x - 1)] as i32
                } else {
                    129
                };
            }
        }

        let mut pred = [[0u8; 32]; 32];
        match mode {
            V_PRED => {
                for row in pred.iter_mut().take(size) {
                    for (j, cell) in row.iter_mut().enumerate().take(size) {
                        *cell = above[1 + j] as u8;
                    }
                }
            }
            H_PRED => {
                for (i, row) in pred.iter_mut().enumerate().take(size) {
                    let v = left[i] as u8;
                    row[..size].fill(v);
                }
            }
            D207_PRED => {
                for cell in pred[size - 1].iter_mut().take(size) {
                    *cell = left[size - 1] as u8;
                }
                for i in 0..size - 1 {
                    pred[i][0] = round2_i32(left[i] + left[i + 1], 1) as u8;
                }
                for i in 0..size - 2 {
                    pred[i][1] = round2_i32(left[i] + 2 * left[i + 1] + left[i + 2], 2) as u8;
                }
                pred[size - 2][1] = round2_i32(left[size - 2] + 3 * left[size - 1], 2) as u8;
                for i in (0..=size - 2).rev() {
                    for j in 2..size {
                        pred[i][j] = pred[i + 1][j - 2];
                    }
                }
            }
            D45_PRED => {
                for i in 0..size {
                    for j in 0..size {
                        pred[i][j] = if i + j + 2 < size * 2 {
                            round2_i32(
                                above[1 + i + j] + 2 * above[1 + i + j + 1] + above[1 + i + j + 2],
                                2,
                            ) as u8
                        } else {
                            above[2 * size] as u8
                        };
                    }
                }
            }
            D63_PRED => {
                for (i, row) in pred.iter_mut().enumerate().take(size) {
                    for (j, cell) in row.iter_mut().enumerate().take(size) {
                        let base = i / 2 + j;
                        *cell = if (i & 1) != 0 {
                            round2_i32(
                                above[1 + base] + 2 * above[1 + base + 1] + above[1 + base + 2],
                                2,
                            ) as u8
                        } else {
                            round2_i32(above[1 + base] + above[1 + base + 1], 1) as u8
                        };
                    }
                }
            }
            D117_PRED => {
                for j in 0..size {
                    pred[0][j] = round2_i32(above[j] + above[1 + j], 1) as u8;
                }
                pred[1][0] = round2_i32(left[0] + 2 * above[0] + above[1], 2) as u8;
                for j in 1..size {
                    pred[1][j] = round2_i32(above[j - 1] + 2 * above[j] + above[1 + j], 2) as u8;
                }
                pred[2][0] = round2_i32(above[0] + 2 * left[0] + left[1], 2) as u8;
                for i in 3..size {
                    pred[i][0] = round2_i32(left[i - 3] + 2 * left[i - 2] + left[i - 1], 2) as u8;
                }
                for i in 2..size {
                    for j in 1..size {
                        pred[i][j] = pred[i - 2][j - 1];
                    }
                }
            }
            D135_PRED => {
                pred[0][0] = round2_i32(left[0] + 2 * above[0] + above[1], 2) as u8;
                for j in 1..size {
                    pred[0][j] = round2_i32(above[j - 1] + 2 * above[j] + above[1 + j], 2) as u8;
                }
                pred[1][0] = round2_i32(above[0] + 2 * left[0] + left[1], 2) as u8;
                for i in 2..size {
                    pred[i][0] = round2_i32(left[i - 2] + 2 * left[i - 1] + left[i], 2) as u8;
                }
                for i in 1..size {
                    for j in 1..size {
                        pred[i][j] = pred[i - 1][j - 1];
                    }
                }
            }
            D153_PRED => {
                pred[0][0] = round2_i32(left[0] + above[0], 1) as u8;
                for i in 1..size {
                    pred[i][0] = round2_i32(left[i - 1] + left[i], 1) as u8;
                }
                pred[0][1] = round2_i32(left[0] + 2 * above[0] + above[1], 2) as u8;
                pred[1][1] = round2_i32(above[0] + 2 * left[0] + left[1], 2) as u8;
                for i in 2..size {
                    pred[i][1] = round2_i32(left[i - 2] + 2 * left[i - 1] + left[i], 2) as u8;
                }
                for j in 2..size {
                    pred[0][j] = round2_i32(above[j - 2] + 2 * above[j - 1] + above[j], 2) as u8;
                }
                for i in 1..size {
                    for j in 2..size {
                        pred[i][j] = pred[i - 1][j - 2];
                    }
                }
            }
            TM_PRED => {
                let top_left = above[0];
                for i in 0..size {
                    for j in 0..size {
                        pred[i][j] = clip1(above[1 + j] + left[i] - top_left);
                    }
                }
            }
            _ => {
                // DC_PRED
                let dc = if have_left && have_above {
                    let mut sum = 0i32;
                    for k in 0..size {
                        sum += left[k] + above[1 + k];
                    }
                    ((sum + size as i32) >> (log2_size + 1)) as u8
                } else if have_left {
                    let sum: i32 = left.iter().take(size).sum();
                    ((sum + (1i32 << (log2_size - 1))) >> log2_size) as u8
                } else if have_above {
                    let sum: i32 = above[1..1 + size].iter().sum();
                    ((sum + (1i32 << (log2_size - 1))) >> log2_size) as u8
                } else {
                    128u8
                };
                for row in pred.iter_mut().take(size) {
                    row[..size].fill(dc);
                }
            }
        }

        let (buf, stride) = self.plane_buf_mut(plane);
        for (i, row) in pred.iter().enumerate().take(size) {
            let row_off = (y + i) * stride + x;
            buf[row_off..row_off + size].copy_from_slice(&row[..size]);
        }
    }

    fn predict_inter(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        block_idx: usize,
    ) -> Result<(), i32> {
        let is_compound = self.ref_frame[1] != NONE_FRAME && self.ref_frame[1] != INTRA_FRAME;
        let n_refs = usize::from(is_compound) + 1;
        let mut preds: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
        let sub = usize::from(plane > 0);
        let bh = NUM_8X8_H[self.mi_size] as i32;
        let bw = NUM_8X8_W[self.mi_size] as i32;
        let mb_top = -((self.mi_row as i32 * 8) * 16) >> sub;
        let mb_bot = (((self.mi_rows as i32 - bh - self.mi_row as i32) * 8) * 16) >> sub;
        let mb_left = -((self.mi_col as i32 * 8) * 16) >> sub;
        let mb_right = (((self.mi_cols as i32 - bw - self.mi_col as i32) * 8) * 16) >> sub;
        let spel_left = (INTERP_EXTEND + ((bw * 8) >> sub)) << SUBPEL_BITS;
        let spel_right = spel_left - SUBPEL_SHIFTS;
        let spel_top = (INTERP_EXTEND + ((bh * 8) >> sub)) << SUBPEL_BITS;
        let spel_bot = spel_top - SUBPEL_SHIFTS;
        let fw = self.frame_width as i32;
        let fh = self.frame_height as i32;
        let filt = &SUBPEL_FILTERS[self.block_interp_filter];

        for (rl, dst_pred) in preds.iter_mut().enumerate().take(n_refs) {
            let mv = if plane == 0 || self.mi_size >= BLOCK_8X8 {
                self.block_mvs[rl][block_idx]
            } else {
                [
                    round_mv_comp_q4(
                        self.block_mvs[rl][0][0]
                            + self.block_mvs[rl][1][0]
                            + self.block_mvs[rl][2][0]
                            + self.block_mvs[rl][3][0],
                    ),
                    round_mv_comp_q4(
                        self.block_mvs[rl][0][1]
                            + self.block_mvs[rl][1][1]
                            + self.block_mvs[rl][2][1]
                            + self.block_mvs[rl][3][1],
                    ),
                ]
            };
            let clamped = [
                clip3(mb_top - spel_top, mb_bot + spel_bot, (2 * mv[0]) >> sub),
                clip3(
                    mb_left - spel_left,
                    mb_right + spel_right,
                    (2 * mv[1]) >> sub,
                ),
            ];
            let ref_idx = self.ref_frame_idx[self.ref_frame[rl] - LAST_FRAME];
            let slot = self.refs[ref_idx]
                .as_ref()
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let rw = slot.width as i32;
            let rh = slot.height as i32;
            let x_scale = (rw << REF_SCALE_SHIFT) / fw;
            let y_scale = (rh << REF_SCALE_SHIFT) / fh;
            let base_x = ((x as i32) * x_scale) >> REF_SCALE_SHIFT;
            let base_y = ((y as i32) * y_scale) >> REF_SCALE_SHIFT;
            let luma_x = (x as i32) << sub;
            let luma_y = (y as i32) << sub;
            let frac_x = ((16 * luma_x * x_scale) >> REF_SCALE_SHIFT) & SUBPEL_MASK;
            let frac_y = ((16 * luma_y * y_scale) >> REF_SCALE_SHIFT) & SUBPEL_MASK;
            let dx = ((clamped[1] * x_scale) >> REF_SCALE_SHIFT) + frac_x;
            let dy = ((clamped[0] * y_scale) >> REF_SCALE_SHIFT) + frac_y;
            let step_x = (16 * x_scale) >> REF_SCALE_SHIFT;
            let step_y = (16 * y_scale) >> REF_SCALE_SHIFT;
            let start_x = (base_x << SUBPEL_BITS) + dx;
            let start_y = (base_y << SUBPEL_BITS) + dy;

            let ref_plane = match plane {
                0 => &slot.y,
                1 => &slot.u,
                _ => &slot.v,
            };
            let ref_w = (rw + sub as i32) >> sub;
            let ref_h = (rh + sub as i32) >> sub;
            let last_x = ref_w - 1;
            let last_y = ref_h - 1;
            let inter_h = (((h as i32 - 1) * step_y + 15) >> 4) + 8;

            let mut intermediate = vec![0u8; (inter_h as usize) * w];
            let base_iy = start_y >> 4;
            for r in 0..inter_h {
                let ry = clip3(0, last_y, base_iy + r - 3) as usize * ref_w as usize;
                let row_dst = (r as usize) * w;
                for c in 0..w {
                    let p = start_x + step_x * c as i32;
                    let phase = (p & 15) as usize;
                    if phase == 0 {
                        let rx = clip3(0, last_x, p >> 4) as usize;
                        intermediate[row_dst + c] = ref_plane[ry + rx];
                    } else {
                        let taps = &filt[phase];
                        let px = (p >> 4) - 3;
                        let mut s = 0i32;
                        for (t, &tap) in taps.iter().enumerate() {
                            let rx = clip3(0, last_x, px + t as i32) as usize;
                            s += tap * ref_plane[ry + rx] as i32;
                        }
                        intermediate[row_dst + c] = clip1(round2_i32(s, 7));
                    }
                }
            }

            let mut pred = vec![0u8; h * w];
            let fy = start_y & 15;
            for r in 0..h {
                let p = fy + step_y * r as i32;
                let phase = (p & 15) as usize;
                let row_base = (p >> 4) as usize;
                let dst = r * w;
                if phase == 0 {
                    let src = (row_base + 3) * w;
                    pred[dst..dst + w].copy_from_slice(&intermediate[src..src + w]);
                } else {
                    let taps = &filt[phase];
                    for c in 0..w {
                        let mut s = 0i32;
                        for t in 0..8 {
                            s += taps[t] * intermediate[(row_base + t) * w + c] as i32;
                        }
                        pred[dst + c] = clip1(round2_i32(s, 7));
                    }
                }
            }
            *dst_pred = pred;
        }

        let (buf, stride) = self.plane_buf_mut(plane);
        for r in 0..h {
            let dst_off = (y + r) * stride + x;
            let src_off = r * w;
            if is_compound {
                for c in 0..w {
                    buf[dst_off + c] =
                        ((preds[0][src_off + c] as u16 + preds[1][src_off + c] as u16 + 1) >> 1)
                            as u8;
                }
            } else {
                buf[dst_off..dst_off + w].copy_from_slice(&preds[0][src_off..src_off + w]);
            }
        }
        Ok(())
    }

    #[inline]
    fn get_qindex(&self) -> i32 {
        if self.seg_feature_active(self.segment_id, SEG_LVL_ALT_Q) {
            let d = self.feature_data[self.segment_id][SEG_LVL_ALT_Q];
            let q = if self.segmentation_abs_or_delta {
                d
            } else {
                self.base_q_idx + d
            };
            q.clamp(0, 255)
        } else {
            self.base_q_idx
        }
    }

    fn reconstruct(&mut self, plane: usize, x: usize, y: usize, tx_sz: usize) {
        let dq_denom = if tx_sz == TX_32X32 { 2 } else { 1 };
        let n = 2 + tx_sz;
        let n0 = 1usize << n;
        let qi = self.get_qindex();
        let dc_q = DC_QLOOKUP_8BIT[(qi
            + if plane == 0 {
                self.delta_q_y_dc
            } else {
                self.delta_q_uv_dc
            })
        .clamp(0, 255) as usize];
        let ac_q = AC_QLOOKUP_8BIT
            [(qi + if plane == 0 { 0 } else { self.delta_q_uv_ac }).clamp(0, 255) as usize];

        let mut dq = [0i64; 1024];
        for (i, d) in dq.iter_mut().enumerate().take(n0 * n0) {
            let q = if i == 0 { dc_q } else { ac_q };
            *d = ((self.tokens[i] * q) / dq_denom) as i64;
        }

        // Row transforms
        let mut t_buf = [0i64; 32];
        for i in 0..n0 {
            let row = i * n0;
            t_buf[..n0].copy_from_slice(&dq[row..row + n0]);
            if self.lossless {
                iwht4(&mut t_buf[..4], 2);
            } else if self.tx_type == DCT_DCT || self.tx_type == ADST_DCT {
                idct_1d(&mut t_buf[..n0], n);
            } else {
                iadst_1d(&mut t_buf[..n0], n);
            }
            dq[row..row + n0].copy_from_slice(&t_buf[..n0]);
        }

        // Column transforms
        let shift = (n as u32 + 2).min(6);
        for j in 0..n0 {
            for i in 0..n0 {
                t_buf[i] = dq[i * n0 + j];
            }
            if self.lossless {
                iwht4(&mut t_buf[..4], 0);
                for i in 0..n0 {
                    dq[i * n0 + j] = t_buf[i];
                }
            } else {
                if self.tx_type == DCT_DCT || self.tx_type == DCT_ADST {
                    idct_1d(&mut t_buf[..n0], n);
                } else {
                    iadst_1d(&mut t_buf[..n0], n);
                }
                for i in 0..n0 {
                    dq[i * n0 + j] = round2(t_buf[i], shift);
                }
            }
        }

        let (buf, stride) = self.plane_buf_mut(plane);
        for i in 0..n0 {
            let row_off = (y + i) * stride + x;
            for j in 0..n0 {
                let s = buf[row_off + j] as i32 + dq[i * n0 + j] as i32;
                buf[row_off + j] = clip1(s);
            }
        }
    }

    fn adapt_coef_probs(&mut self) {
        let update_factor = if self.frame_is_intra {
            112
        } else if self.last_frame_type == 0 {
            128
        } else {
            112
        };
        for t in 0..4 {
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..6 {
                        let max_l = if k == 0 { 3 } else { 6 };
                        for l in 0..max_l {
                            let _ = merge_probs(
                                &SMALL_TOKEN_TREE,
                                2,
                                &mut self.probs.coef[t][i][j][k][l],
                                &self.counts.token[t][i][j][k][l],
                                24,
                                update_factor,
                            );
                            let _ = merge_probs(
                                &BINARY_TREE,
                                0,
                                &mut self.probs.coef[t][i][j][k][l],
                                &self.counts.more_coefs[t][i][j][k][l],
                                24,
                                update_factor,
                            );
                        }
                    }
                }
            }
        }
    }

    fn adapt_noncoef_probs(&mut self) {
        for i in 0..4 {
            self.probs.is_inter[i] = adapt_prob(self.probs.is_inter[i], self.counts.is_inter[i]);
        }
        for i in 0..5 {
            self.probs.comp_mode[i] = adapt_prob(self.probs.comp_mode[i], self.counts.comp_mode[i]);
            self.probs.comp_ref[i] = adapt_prob(self.probs.comp_ref[i], self.counts.comp_ref[i]);
            for j in 0..2 {
                self.probs.single_ref[i][j] =
                    adapt_prob(self.probs.single_ref[i][j], self.counts.single_ref[i][j]);
            }
        }
        for i in 0..7 {
            adapt_probs(
                &INTER_MODE_TREE,
                &mut self.probs.inter_mode[i],
                &self.counts.inter_mode[i],
            );
        }
        for i in 0..4 {
            adapt_probs(
                &INTRA_MODE_TREE,
                &mut self.probs.y_mode[i],
                &self.counts.intra_mode[i],
            );
        }
        for i in 0..10 {
            adapt_probs(
                &INTRA_MODE_TREE,
                &mut self.probs.uv_mode[i],
                &self.counts.uv_mode[i],
            );
        }
        for i in 0..16 {
            adapt_probs(
                &PARTITION_TREE,
                &mut self.probs.partition[i],
                &self.counts.partition[i],
            );
        }
        for i in 0..3 {
            self.probs.skip[i] = adapt_prob(self.probs.skip[i], self.counts.skip[i]);
        }
        if self.interpolation_filter == SWITCHABLE {
            for i in 0..4 {
                adapt_probs(
                    &INTERP_FILTER_TREE,
                    &mut self.probs.interp_filter[i],
                    &self.counts.interp_filter[i],
                );
            }
        }
        if self.tx_mode == TX_MODE_SELECT {
            for i in 0..2 {
                adapt_probs(
                    &TX_SIZE_8_TREE,
                    &mut self.probs.tx_probs[TX_8X8][i],
                    &self.counts.tx_size[TX_8X8][i],
                );
                adapt_probs(
                    &TX_SIZE_16_TREE,
                    &mut self.probs.tx_probs[TX_16X16][i],
                    &self.counts.tx_size[TX_16X16][i],
                );
                adapt_probs(
                    &TX_SIZE_32_TREE,
                    &mut self.probs.tx_probs[TX_32X32][i],
                    &self.counts.tx_size[TX_32X32][i],
                );
            }
        }
        adapt_probs(
            &MV_JOINT_TREE,
            &mut self.probs.mv_joint,
            &self.counts.mv_joint,
        );
        for i in 0..2 {
            self.probs.mv_sign[i] = adapt_prob(self.probs.mv_sign[i], self.counts.mv_sign[i]);
            adapt_probs(
                &MV_CLASS_TREE,
                &mut self.probs.mv_class[i],
                &self.counts.mv_class[i],
            );
            self.probs.mv_class0_bit[i] =
                adapt_prob(self.probs.mv_class0_bit[i], self.counts.mv_class0_bit[i]);
            for j in 0..10 {
                self.probs.mv_bits[i][j] =
                    adapt_prob(self.probs.mv_bits[i][j], self.counts.mv_bits[i][j]);
            }
            for j in 0..2 {
                adapt_probs(
                    &MV_FR_TREE,
                    &mut self.probs.mv_class0_fr[i][j],
                    &self.counts.mv_class0_fr[i][j],
                );
            }
            adapt_probs(&MV_FR_TREE, &mut self.probs.mv_fr[i], &self.counts.mv_fr[i]);
            if self.allow_high_precision_mv {
                self.probs.mv_class0_hp[i] =
                    adapt_prob(self.probs.mv_class0_hp[i], self.counts.mv_class0_hp[i]);
                self.probs.mv_hp[i] = adapt_prob(self.probs.mv_hp[i], self.counts.mv_hp[i]);
            }
        }
    }

    fn init_loop_filter_lookup(&mut self) {
        let n_shift = (self.loop_filter_level >> 5) as u32;
        for seg in 0..8 {
            let mut lvl_seg = self.loop_filter_level;
            if self.seg_feature_active(seg, SEG_LVL_ALT_L) {
                let d = self.feature_data[seg][SEG_LVL_ALT_L];
                lvl_seg = if self.segmentation_abs_or_delta {
                    d
                } else {
                    d + self.loop_filter_level
                };
                lvl_seg = clip3(0, MAX_LOOP_FILTER, lvl_seg);
            }
            for row in &mut self.lvl_lookup[seg] {
                row.fill(lvl_seg);
            }
            if self.loop_filter_delta_enabled {
                let intra_lvl = lvl_seg + (self.loop_filter_ref_deltas[INTRA_FRAME] << n_shift);
                self.lvl_lookup[seg][INTRA_FRAME][0] = clip3(0, MAX_LOOP_FILTER, intra_lvl);
                for r in LAST_FRAME..4 {
                    for m in 0..2 {
                        let inter_lvl = lvl_seg
                            + (self.loop_filter_ref_deltas[r] << n_shift)
                            + (self.loop_filter_mode_deltas[m] << n_shift);
                        self.lvl_lookup[seg][r][m] = clip3(0, MAX_LOOP_FILTER, inter_lvl);
                    }
                }
            }
        }
    }

    fn apply_loop_filter(&mut self) {
        self.init_loop_filter_lookup();
        let sharp = self.loop_filter_sharpness;
        let shift = if sharp > 4 {
            2
        } else if sharp > 0 {
            1
        } else {
            0
        };

        let mut row = 0usize;
        while row < self.mi_rows {
            let mut col = 0usize;
            while col < self.mi_cols {
                for plane in 0..3 {
                    let sub = usize::from(plane > 0);
                    for pass in 0..2 {
                        let (dx, dy, edge_len) = if pass == 0 {
                            (1isize, 0isize, 64usize >> sub)
                        } else {
                            (0isize, 1isize, 64usize >> sub)
                        };
                        let num_edges = 16usize >> sub;
                        for edge in 0..num_edges {
                            for i in 0..edge_len {
                                let (lx, ly) = if pass == 0 {
                                    (col * 8 + edge * (4 << sub), row * 8 + (i << sub))
                                } else {
                                    (col * 8 + (i << sub), row * 8 + edge * (4 << sub))
                                };
                                if lx >= 8 * self.mi_cols || ly >= 8 * self.mi_rows {
                                    continue;
                                }
                                if (pass == 0 && lx == 0) || (pass == 1 && ly == 0) {
                                    continue;
                                }
                                let loop_col = ((lx >> 3) >> sub) << sub;
                                let loop_row = ((ly >> 3) >> sub) << sub;
                                let idx = self.mi_idx(loop_row, loop_col);
                                let mi_sz = self.mi_sizes[idx] as usize;
                                let tx_raw = self.tx_sizes[idx] as usize;
                                let tx_sz = if plane > 0 {
                                    if mi_sz < BLOCK_8X8 {
                                        TX_4X4
                                    } else {
                                        tx_raw.min(MAX_TXSIZE[SS_SIZE_420[mi_sz]])
                                    }
                                } else {
                                    tx_raw
                                };
                                let sb_size = if sub == 0 {
                                    mi_sz
                                } else {
                                    mi_sz.max(BLOCK_16X16)
                                };
                                let skip = self.skips[idx];
                                let is_intra = self.ref_frames_map[idx][0] == INTRA_FRAME as u8;
                                let is_block_edge = if pass == 0 {
                                    lx % (8 * NUM_8X8_W[sb_size]) == 0
                                } else {
                                    ly % (8 * NUM_8X8_H[sb_size]) == 0
                                };
                                let is_tx_edge = if pass == 1
                                    && sub == 1
                                    && (self.mi_cols & 1) != 0
                                    && (edge & 1) != 0
                                    && lx + 8 >= self.mi_cols * 8
                                {
                                    false
                                } else {
                                    edge % (1 << tx_sz) == 0
                                };
                                let apply = is_block_edge || (is_tx_edge && (is_intra || !skip));
                                if !apply {
                                    continue;
                                }
                                let is32_edge = (edge & 7) == 0;
                                let base_sz = if tx_sz == TX_4X4 && is32_edge {
                                    TX_8X8
                                } else {
                                    tx_sz.min(TX_16X16)
                                };
                                let is_edge_16_clamp = sub == 1
                                    && base_sz == TX_16X16
                                    && ((pass == 0 && (lx >> 3) == self.mi_cols - 1)
                                        || (pass == 1 && (ly >> 3) == self.mi_rows - 1));
                                let filter_size = if is_edge_16_clamp { TX_8X8 } else { base_sz };
                                let seg = self.segment_ids[idx] as usize;
                                let rf = self.ref_frames_map[idx][0] as usize;
                                let ym = self.y_modes[idx] as usize;
                                let mode_type =
                                    usize::from(ym == NEARESTMV || ym == NEARMV || ym == NEWMV);
                                let lvl = self.lvl_lookup[seg][rf][mode_type];
                                if lvl <= 0 {
                                    continue;
                                }
                                let limit = if sharp > 0 {
                                    clip3(1, 9 - sharp, lvl >> shift)
                                } else {
                                    (lvl >> shift).max(1)
                                };
                                let blimit = 2 * (lvl + 2) + limit;
                                let thresh = lvl >> 4;
                                let px = (lx >> sub) as isize;
                                let py = (ly >> sub) as isize;
                                let (buf, stride) = self.plane_buf_mut(plane);
                                filter_sample(
                                    buf,
                                    stride as isize,
                                    px,
                                    py,
                                    dx,
                                    dy,
                                    limit,
                                    blimit,
                                    thresh,
                                    filter_size,
                                );
                            }
                        }
                    }
                }
                col += 8;
            }
            row += 8;
        }
    }

    fn update_reference_frames(&mut self) {
        let w = self.frame_width as usize;
        let h = self.frame_height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut copy_slot = None;
        for i in 0..8 {
            if (self.refresh_frame_flags & (1u8 << i)) != 0 {
                if copy_slot.is_none() {
                    let mut y = Vec::with_capacity(w * h);
                    for r in 0..h {
                        y.extend_from_slice(&self.curr_y[r * self.y_stride..r * self.y_stride + w]);
                    }
                    let mut u = Vec::with_capacity(cw * ch);
                    let mut v = Vec::with_capacity(cw * ch);
                    for r in 0..ch {
                        u.extend_from_slice(
                            &self.curr_u[r * self.uv_stride..r * self.uv_stride + cw],
                        );
                        v.extend_from_slice(
                            &self.curr_v[r * self.uv_stride..r * self.uv_stride + cw],
                        );
                    }
                    copy_slot = Some(RefSlot {
                        width: self.frame_width,
                        height: self.frame_height,
                        y,
                        u,
                        v,
                        color_space: self.color_space,
                        full_range: self.full_range,
                    });
                }
                self.refs[i] = copy_slot.clone();
            }
        }
        self.prev_ref_frames = self.ref_frames_map.clone();
        self.prev_mvs = self.mvs_map.clone();
    }

    fn curr_to_output(&self) -> DecodedVideoFrame {
        let w = self.frame_width as usize;
        let h = self.frame_height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut y = Vec::with_capacity(w * h);
        for r in 0..h {
            y.extend_from_slice(&self.curr_y[r * self.y_stride..r * self.y_stride + w]);
        }
        let mut u = Vec::with_capacity(cw * ch);
        let mut v = Vec::with_capacity(cw * ch);
        for r in 0..ch {
            u.extend_from_slice(&self.curr_u[r * self.uv_stride..r * self.uv_stride + cw]);
            v.extend_from_slice(&self.curr_v[r * self.uv_stride..r * self.uv_stride + cw]);
        }
        let (full_range, mc) = self.resolve_color(self.color_space, self.full_range);
        DecodedVideoFrame {
            width: self.frame_width,
            height: self.frame_height,
            y,
            u,
            v,
            full_range,
            matrix_coefficients: mc,
            bit_depth: 8,
            y16: None,
            u16: None,
            v16: None,
        }
    }

    fn slot_to_output(&self, slot: &RefSlot) -> DecodedVideoFrame {
        let (full_range, mc) = self.resolve_color(slot.color_space, slot.full_range);
        DecodedVideoFrame {
            width: slot.width,
            height: slot.height,
            y: slot.y.clone(),
            u: slot.u.clone(),
            v: slot.v.clone(),
            full_range,
            matrix_coefficients: mc,
            bit_depth: 8,
            y16: None,
            u16: None,
            v16: None,
        }
    }

    fn resolve_color(&self, cs: u8, full_range: bool) -> (bool, u8) {
        if cs == 0 {
            if let Some(cfg) = &self.vpcc {
                return (cfg.full_range, cfg.matrix_coefficients);
            }
        }
        (full_range, color_space_to_matrix(cs))
    }
}

// ---- Section 8.7 1D Inverse Transforms ----

#[inline]
fn brev(num_bits: u32, x: usize) -> usize {
    let mut t = 0usize;
    for i in 0..num_bits {
        t += ((x >> i) & 1) << (num_bits - 1 - i);
    }
    t
}

#[inline]
fn cos64(angle: i32) -> i64 {
    let a2 = (angle & 127) as usize;
    if a2 <= 32 {
        COS64_LOOKUP[a2] as i64
    } else if a2 <= 64 {
        -(COS64_LOOKUP[64 - a2] as i64)
    } else if a2 <= 96 {
        -(COS64_LOOKUP[a2 - 64] as i64)
    } else {
        COS64_LOOKUP[128 - a2] as i64
    }
}

#[inline]
fn sin64(angle: i32) -> i64 {
    cos64(angle - 32)
}

#[inline]
fn b_rot(t: &mut [i64], a: usize, b: usize, angle: i32, flip: bool) {
    let c = cos64(angle);
    let s = sin64(angle);
    let x = round2(t[a] * c - t[b] * s, 14);
    let y = round2(t[a] * s + t[b] * c, 14);
    if flip {
        t[a] = y;
        t[b] = x;
    } else {
        t[a] = x;
        t[b] = y;
    }
}

#[inline]
fn h_rot(t: &mut [i64], a: usize, b: usize, flip: bool) {
    let (a, b) = if flip { (b, a) } else { (a, b) };
    let x = t[a];
    let y = t[b];
    t[a] = x + y;
    t[b] = x - y;
}

#[inline]
fn sb_rot(t: &[i64], s_buf: &mut [i64], a: usize, b: usize, angle: i32, flip: bool) {
    let c = cos64(angle);
    let s = sin64(angle);
    let x = t[a] * c - t[b] * s;
    let y = t[a] * s + t[b] * c;
    if flip {
        s_buf[a] = y;
        s_buf[b] = x;
    } else {
        s_buf[a] = x;
        s_buf[b] = y;
    }
}

#[inline]
fn sh_rot(t: &mut [i64], s_buf: &[i64], a: usize, b: usize) {
    t[a] = round2(s_buf[a] + s_buf[b], 14);
    t[b] = round2(s_buf[a] - s_buf[b], 14);
}

fn idct_1d(t: &mut [i64], n: usize) {
    let n0 = 1usize << n;
    let mut copy = [0i64; 32];
    copy[..n0].copy_from_slice(&t[..n0]);
    for i in 0..n0 {
        t[i] = copy[brev(n as u32, i)];
    }
    idct_core(t, n);
}

fn idct_core(t: &mut [i64], n: usize) {
    let n0 = 1usize << n;
    let n1 = 1usize << (n - 1);
    let n2 = 1usize << (n - 2);
    let n3 = if n >= 3 { 1usize << (n - 3) } else { 0 };
    if n == 2 {
        b_rot(t, 0, 1, 16, true);
    } else {
        idct_core(t, n - 1);
    }
    for i in 0..n2 {
        b_rot(t, n1 + i, n0 - 1 - i, 32 - brev(5, n1 + i) as i32, false);
    }
    if n >= 3 {
        for i in 0..n3 {
            for j in 0..2 {
                h_rot(t, n1 + 4 * i + 2 * j, n1 + 1 + 4 * i + 2 * j, j != 0);
            }
        }
    }
    if n == 5 {
        for i in 0..2 {
            for j in 0..2 {
                b_rot(
                    t,
                    n0 - n + 3 - n2 * j - 4 * i,
                    n1 + n - 4 + n2 * j + 4 * i,
                    28 - 16 * i as i32 + 56 * j as i32,
                    true,
                );
            }
        }
        for i in 0..2 {
            for j in 0..4 {
                h_rot(t, n1 + n3 * j + i, n1 + n2 - 5 + n3 * j - i, (j & 1) != 0);
            }
        }
    }
    if n >= 4 {
        let imax = if n == 5 { 2 } else { 1 };
        for i in 0..imax {
            for j in 0..2 {
                b_rot(
                    t,
                    n0 - n + 2 - i - n2 * j,
                    n1 + n - 3 + i + n2 * j,
                    24 + 48 * j as i32,
                    true,
                );
            }
        }
        let hmax = 2 * n - 6;
        for i in 0..hmax {
            for j in 0..2 {
                h_rot(t, n1 + n2 * j + i, n1 + n2 - 1 + n2 * j - i, (j & 1) != 0);
            }
        }
    }
    if n >= 3 {
        for i in 0..n3 {
            b_rot(t, n0 - n3 - 1 - i, n1 + n3 + i, 16, true);
        }
    }
    for i in 0..n1 {
        h_rot(t, i, n0 - 1 - i, false);
    }
}

fn adst_in_perm(t: &mut [i64], n: usize) {
    let n0 = 1usize << n;
    let n1 = 1usize << (n - 1);
    let mut copy = [0i64; 16];
    copy[..n0].copy_from_slice(&t[..n0]);
    for i in 0..n1 {
        t[2 * i] = copy[n0 - 1 - 2 * i];
        t[2 * i + 1] = copy[2 * i];
    }
}

fn adst_out_perm(t: &mut [i64], n: usize) {
    let mut copy = [0i64; 16];
    let n0 = 1usize << n;
    copy[..n0].copy_from_slice(&t[..n0]);
    if n == 4 {
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    for d in 0..2 {
                        t[8 * a + 4 * b + 2 * c + d] =
                            copy[8 * (d ^ c) + 4 * (c ^ b) + 2 * (b ^ a) + a];
                    }
                }
            }
        }
    } else {
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    t[4 * a + 2 * b + c] = copy[4 * (c ^ b) + 2 * (b ^ a) + a];
                }
            }
        }
    }
}

fn iadst_1d(t: &mut [i64], n: usize) {
    if n == 2 {
        const SINPI_1_9: i64 = 5283;
        const SINPI_2_9: i64 = 9929;
        const SINPI_3_9: i64 = 13377;
        const SINPI_4_9: i64 = 15212;
        let s0 = SINPI_1_9 * t[0];
        let s1 = SINPI_2_9 * t[0];
        let s2 = SINPI_3_9 * t[1];
        let s3 = SINPI_4_9 * t[2];
        let s4 = SINPI_1_9 * t[2];
        let s5 = SINPI_2_9 * t[3];
        let s6 = SINPI_4_9 * t[3];
        let v = t[0] - t[2] + t[3];
        let s7 = SINPI_3_9 * v;
        let x0 = s0 + s3 + s5;
        let x1 = s1 - s4 - s6;
        let x2 = s7;
        let x3 = s2;
        t[0] = round2(x0 + x3, 14);
        t[1] = round2(x1 + x3, 14);
        t[2] = round2(x2, 14);
        t[3] = round2(x0 + x1 - x3, 14);
    } else if n == 3 {
        let mut s = [0i64; 8];
        adst_in_perm(t, 3);
        for i in 0..4 {
            sb_rot(t, &mut s, 2 * i, 1 + 2 * i, 30 - 8 * i as i32, true);
        }
        for i in 0..4 {
            sh_rot(t, &s, i, 4 + i);
        }
        for i in 0..2 {
            sb_rot(t, &mut s, 4 + 3 * i, 5 + i, 24 - 16 * i as i32, true);
        }
        for i in 0..2 {
            sh_rot(t, &s, 4 + i, 6 + i);
        }
        for i in 0..2 {
            h_rot(t, i, 2 + i, false);
        }
        for i in 0..2 {
            b_rot(t, 2 + 4 * i, 3 + 4 * i, 16, true);
        }
        adst_out_perm(t, 3);
        for i in 0..4 {
            t[1 + 2 * i] = -t[1 + 2 * i];
        }
    } else {
        let mut s = [0i64; 16];
        adst_in_perm(t, 4);
        for i in 0..8 {
            sb_rot(t, &mut s, 2 * i, 1 + 2 * i, 31 - 4 * i as i32, true);
        }
        for i in 0..8 {
            sh_rot(t, &s, i, 8 + i);
        }
        for i in 0..4 {
            sb_rot(t, &mut s, 8 + 2 * i, 9 + 2 * i, 28 - 16 * i as i32, true);
        }
        for i in 0..4 {
            sh_rot(t, &s, 8 + i, 12 + i);
        }
        for i in 0..4 {
            h_rot(t, i, 4 + i, false);
        }
        for i in 0..2 {
            for j in 0..2 {
                sb_rot(
                    t,
                    &mut s,
                    4 + 8 * i + 3 * j,
                    5 + 8 * i + j,
                    24 - 16 * j as i32,
                    true,
                );
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                sh_rot(t, &s, 4 + 8 * j + i, 6 + 8 * j + i);
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                h_rot(t, 8 * j + i, 2 + 8 * j + i, false);
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                b_rot(
                    t,
                    2 + 4 * j + 8 * i,
                    3 + 4 * j + 8 * i,
                    48 + 64 * ((i ^ j) as i32),
                    false,
                );
            }
        }
        adst_out_perm(t, 4);
        for i in 0..2 {
            for j in 0..2 {
                t[1 + 12 * j + 2 * i] = -t[1 + 12 * j + 2 * i];
            }
        }
    }
}

#[inline]
fn iwht4(t: &mut [i64], shift: u32) {
    let mut a = t[0] >> shift;
    let mut c = t[1] >> shift;
    let mut d = t[2] >> shift;
    let mut b = t[3] >> shift;
    a += c;
    d -= b;
    let e = (a - d) >> 1;
    b = e - b;
    c = e - c;
    a -= b;
    d += c;
    t[0] = a;
    t[1] = b;
    t[2] = c;
    t[3] = d;
}

// ---- Section 8.8.5 Sample Deblocking Filters ----

#[inline]
fn filter4_clamp(v: i32) -> i32 {
    v.clamp(-128, 127)
}

#[allow(clippy::too_many_arguments)]
fn filter_sample(
    buf: &mut [u8],
    stride: isize,
    x: isize,
    y: isize,
    dx: isize,
    dy: isize,
    limit: i32,
    blimit: i32,
    thresh: i32,
    filter_size: usize,
) {
    let idx = |off: isize| -> usize { ((y + off * dy) * stride + (x + off * dx)) as usize };
    let q0 = buf[idx(0)] as i32;
    let q1 = buf[idx(1)] as i32;
    let q2 = buf[idx(2)] as i32;
    let q3 = buf[idx(3)] as i32;
    let p0 = buf[idx(-1)] as i32;
    let p1 = buf[idx(-2)] as i32;
    let p2 = buf[idx(-3)] as i32;
    let p3 = buf[idx(-4)] as i32;

    let filter_mask = (p3 - p2).abs() <= limit
        && (p2 - p1).abs() <= limit
        && (p1 - p0).abs() <= limit
        && (q1 - q0).abs() <= limit
        && (q2 - q1).abs() <= limit
        && (q3 - q2).abs() <= limit
        && ((p0 - q0).abs() * 2 + (p1 - q1).abs() / 2) <= blimit;
    if !filter_mask {
        return;
    }

    let flat_mask = filter_size >= TX_8X8
        && (p1 - p0).abs() <= 1
        && (q1 - q0).abs() <= 1
        && (p2 - p0).abs() <= 1
        && (q2 - q0).abs() <= 1
        && (p3 - p0).abs() <= 1
        && (q3 - q0).abs() <= 1;

    if filter_size == TX_4X4 || !flat_mask {
        let hev = (p1 - p0).abs() > thresh || (q1 - q0).abs() > thresh;
        let ps1 = p1 - 128;
        let ps0 = p0 - 128;
        let qs0 = q0 - 128;
        let qs1 = q1 - 128;
        let mut f = if hev { filter4_clamp(ps1 - qs1) } else { 0 };
        f = filter4_clamp(f + 3 * (qs0 - ps0));
        let f1 = filter4_clamp(f + 4) >> 3;
        let f2 = filter4_clamp(f + 3) >> 3;
        buf[idx(0)] = (filter4_clamp(qs0 - f1) + 128) as u8;
        buf[idx(-1)] = (filter4_clamp(ps0 + f2) + 128) as u8;
        if !hev {
            let f_outer = round2_i32(f1, 1);
            buf[idx(1)] = (filter4_clamp(qs1 - f_outer) + 128) as u8;
            buf[idx(-2)] = (filter4_clamp(ps1 + f_outer) + 128) as u8;
        }
        return;
    }

    let flat_mask2 = if filter_size >= TX_16X16 {
        let q4 = buf[idx(4)] as i32;
        let q5 = buf[idx(5)] as i32;
        let q6 = buf[idx(6)] as i32;
        let q7 = buf[idx(7)] as i32;
        let p4 = buf[idx(-5)] as i32;
        let p5 = buf[idx(-6)] as i32;
        let p6 = buf[idx(-7)] as i32;
        let p7 = buf[idx(-8)] as i32;
        (p7 - p0).abs() <= 1
            && (q7 - q0).abs() <= 1
            && (p6 - p0).abs() <= 1
            && (q6 - q0).abs() <= 1
            && (p5 - p0).abs() <= 1
            && (q5 - q0).abs() <= 1
            && (p4 - p0).abs() <= 1
            && (q4 - q0).abs() <= 1
    } else {
        false
    };

    let log2_sz: u32 = if filter_size == TX_8X8 || !flat_mask2 {
        3
    } else {
        4
    };
    let n: isize = (1 << (log2_sz - 1)) - 1;
    let mut out = [0u8; 16];
    for i in -n..n {
        let mut sum = buf[idx(i)] as i32;
        for j in -n..=n {
            let p = (i + j).clamp(-(n + 1), n);
            sum += buf[idx(p)] as i32;
        }
        out[(i + n) as usize] = round2_i32(sum, log2_sz) as u8;
    }
    for i in -n..n {
        buf[idx(i)] = out[(i + n) as usize];
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3u64);
        }
        h
    }

    pub(crate) fn decode_hex(s: &str) -> Vec<u8> {
        let b = s.as_bytes();
        assert_eq!(b.len() % 2, 0);
        let mut out = Vec::with_capacity(b.len() / 2);
        let hex = |c: u8| match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => panic!("invalid hex byte"),
        };
        let mut i = 0;
        while i < b.len() {
            out.push((hex(b[i]) << 4) | hex(b[i + 1]));
            i += 2;
        }
        out
    }

    pub(crate) fn parse_ivf_packets(data: &[u8]) -> (u32, u32, Vec<Vec<u8>>) {
        assert!(data.len() >= 32 && &data[0..4] == b"DKIF");
        let w = u16::from_le_bytes([data[12], data[13]]) as u32;
        let h = u16::from_le_bytes([data[14], data[15]]) as u32;
        let mut pos = 32usize;
        let mut pkts = Vec::new();
        while pos + 12 <= data.len() {
            let sz = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                as usize;
            pos += 12;
            if pos + sz > data.len() {
                break;
            }
            pkts.push(data[pos..pos + sz].to_vec());
            pos += sz;
        }
        (w, h, pkts)
    }

    #[test]
    fn clamp_mv_ref_uses_spec_mv_border_128() {
        let mut dec = Vp9Decoder::new();
        dec.mi_rows = 45; // 360px height
        dec.mi_cols = 80; // 640px width
        dec.mi_row = 40; // bottom superblock row
        dec.mi_col = 64;
        dec.mi_size = BLOCK_64X64;
        // bottom = (45 - 8 - 40) * 64 = -192; bottom + MV_BORDER (128) = -64
        assert_eq!(MV_BORDER, 128);
        assert_eq!(dec.clamp_mv_row(0, MV_BORDER), -64);
        assert_eq!(dec.clamp_mv_row(3, MV_BORDER), -64);
        assert_eq!(dec.clamp_mv_row(-100, MV_BORDER), -100);
    }

    #[test]
    fn verify_embedded_vp9_streams() {
        let cases: &[(&str, &str, u32, u32, usize, usize, u64)] = &[
            (
                "flat_intra",
                FLAT_INTRA_IVF_HEX,
                64,
                64,
                1,
                6_144,
                0xcbdb_1863_8c26_2725,
            ),
            (
                "stress_17x19",
                STRESS_17X19_IVF_HEX,
                16,
                18,
                6,
                2_592,
                0xc528_4725_25aa_e061,
            ),
            (
                "inter_tiny",
                INTER_TINY_IVF_HEX,
                32,
                24,
                6,
                6_912,
                0x35ab_297c_8fe0_5b7d,
            ),
            (
                "inter_row_tiles",
                INTER_ROW_TILES_IVF_HEX,
                256,
                256,
                6,
                589_824,
                0x86d9_8862_0e84_5ead,
            ),
            (
                "inter_high_q",
                INTER_HIGH_Q_IVF_HEX,
                128,
                96,
                10,
                184_320,
                0x59ce_8ef6_50e4_e1a8,
            ),
            (
                "odd_intra",
                ODD_INTRA_IVF_HEX,
                170,
                114,
                1,
                29_070,
                0x29b8_460c_e647_87a4,
            ),
            (
                "inter_odd_altref",
                INTER_ODD_ALTREF_IVF_HEX,
                170,
                114,
                10,
                290_700,
                0x6ffc_5be2_f349_10e8,
            ),
        ];

        for &(name, hex_data, exp_w, exp_h, exp_nf, exp_bytes, exp_hash) in cases {
            let ivf = decode_hex(hex_data);
            let (w, h, pkts) = parse_ivf_packets(&ivf);
            assert_eq!((w, h), (exp_w, exp_h), "{name} dims");
            let mut dec = Vp9Decoder::new();
            let mut got = Vec::with_capacity(exp_bytes);
            let mut nf = 0usize;
            for pkt in &pkts {
                let frames = dec
                    .decode_packet(pkt)
                    .unwrap_or_else(|hr| panic!("{name} decode failed: 0x{hr:08x}"));
                for fr in frames {
                    assert_eq!((fr.width, fr.height), (exp_w, exp_h), "{name} frame dims");
                    got.extend_from_slice(&fr.y);
                    got.extend_from_slice(&fr.u);
                    got.extend_from_slice(&fr.v);
                    nf += 1;
                }
            }
            assert_eq!(nf, exp_nf, "{name} frame count");
            assert_eq!(got.len(), exp_bytes, "{name} byte count");
            assert_eq!(fnv1a64(&got), exp_hash, "{name} FNV-1a mismatch");
        }
    }

    const FLAT_INTRA_IVF_HEX: &str = concat!(
        "444b4946000020005650393040004000190000000100000001000000000000002900000000000000000000008249",
        "83420003f003f60038241c183e0000307000007c8b1fd26037ffffe3f083ffffb231c73cdb2888",
    );

    const STRESS_17X19_IVF_HEX: &str = concat!(
        "444b4946000020005650393010001200190000000100000006000000000000007301000000000000000000008249",
        "83420000f001160038241c181e00002020007d036a7ffffdfeeab46867f977eed6a8444b4e7be3ff419eb91c857f",
        "f0a4335d09a7a9e785e2ffffffcdd7ddd80008b5627221aff977798fffffd8e3cdad27eba1a49ccf6d9d1fab3fef",
        "904a2f7f7e60d769b0056a62fa8333e9cd5bc6583b77c9591bf380e437b6467ceefcd8f3ed44d7d22e77cd3c74a7",
        "98111d92afef2bea166acf7383430fffceb2563637844edc2d1c3772950b39741a9a528477ff5daf6cbcc496beb1",
        "dbb3c4230fca9b8f834a87eb441a2ba3fabd48fbdfffff37d01e22d3e56ac62bb1586cccfff5aecb19cb71293347",
        "bfc04c28a0d8667aa3309b9efe8d56bfd99fffc5d4089f22a33ff2c7feea39e096eb5fdab07d6ab7b87ff9b472aa",
        "b8534584c1adf5203988f1aed6fd1c085dc7cffed20a6e69f3d58ca14f6c08fe09dbe1f0515b91fef3e92eb0b35b",
        "d8ea4a4dbea01d6ae6fffd86e47babdfffd9b0dcd2cbcb37ff5359fa3ec0c9c618effffcf2d4b7403ea7f6ab7f52",
        "000f0000000100000000000000860040929c004a00000320000016e80f0000000200000000000000860040929c00",
        "4860000320000016e80f0000000300000000000000860040929c004a00000320000016e80f000000040000000000",
        "0000860040929c0046c0000320000016e80f0000000500000000000000860040929c004a00000320000016e8",
    );

    const INTER_TINY_IVF_HEX: &str = concat!(
        "444b4946000020005650393020001800190000000100000006000000000000003a02000000000000000000008249",
        "83420001f001760038241c18360001c03f62f62f498a2ec1bbb84b92380bd87d87a7ee8d1fd23a5eefc5c0007f20",
        "dbc28523e5117c57584b87266f01b7cbffad907cbf9b9dd07351e92e569d159f7e979ff3116386c13daeb251c6eb",
        "efc4755b1dfe6ae90a12472f19ef2796493211e125358b2ccd5b690f20f3b90df4450da1f9da848354105d244a66",
        "5399ecb41ebf4c0607d8277280f5328fa77cda0c75c484ffd6ae259fe8a2a09ada7804ba8afaa89f6f8d807678db",
        "8e21ab0443913fb068ad512bbd29c05d7bbe94f305dd4b9a4e9de820fc27b93fa3dfd41b19c24dff747ff714646d",
        "c9ff1228b87fffdbaeb65cc93accd1c2cb4de69670a9b2fe047d5aa3f5677150abd5894614d877a2bc6e06dca5ae",
        "d5f3db7d12e62b38a7772b761e42339c039c9b723809c00958e7f8f4de7c872752ce1831497d0202a278858d5eb9",
        "c6e7a8306eb5e3e983c7172b683484cb622341229d2b38f85189d55579ce614bdacbd9a6369009c4abcf1d4eff51",
        "2680ecdc4e8a05253b5fb0cd7788535b1cd9e50c44c485895c7509e20e8173a019a82a863e50f9a49e7da06ebfbc",
        "82f85fa6e81cd43dae566ad235bea6907d6a3b6d6dd46a905292096e020e79b390ccdc5afafcf7541045e53757b8",
        "e73c2aef83df5449e35f7f7e5988946053fa8387fe423c5cb097122313ff2346052e375d38bb716dfafda064c84f",
        "6c4c60f474ac859d98ec426b774bd57b34053e2daa5961b5c2cd731327ee30d489b9b03bcd54c940f9579d87db47",
        "5e1efe639c7bb8250046528761dd9c000f0000000100000000000000860040929c004e00000320000043400f0000",
        "000200000000000000860040929c004cc0000320000043400f0000000300000000000000860040929c004e000003",
        "20000043400f0000000400000000000000860040929c004b20000320000043400f00000005000000000000008600",
        "40929c004e0000032000004340",
    );

    const INTER_ROW_TILES_IVF_HEX: &str = concat!(
        "444b4946000020005650393000010001190000000100000006000000000000004602000000000000000000008249",
        "8342200ff00ff60038241c182e0002b07fddfa3c7718bf7ef1e115c28b8bf73fabf8b58f66f91faa08e53e72f31c",
        "56d643f868ed1d7b813008c2006653bc2f6bb83646ac33c6e254e9f650d9d9ec25f9295d304e85d308091001cccf",
        "90243fb0ebc22cc35b442e3bb82e3a8f3dd65b4523da6fe30a558f81483b9626719bafffff0b8a6ca304db3c4692",
        "24d655f70328d585ad4102ff3eca1b3c9bff4785cba8f488fc063b133fff1211295e9a8caff7ab58557aee398bc5",
        "eb132431e502e9f06b67b33919bf697577c44b542189d7159d70fe55eb9a0eee7ee7da018b2c2ef1da60f8a08c00",
        "ccafda00b21d2f4d59b8003d3bab216f151f99b11c3ed7fdd97fd7224e878bfd2d84611e3b0af74de98b51a77d3b",
        "8c38d22f3ed83803082801276eaf7612001cc0ec15109a3ffbb6477b27729b47fc32a34df460527813cedffffb5b",
        "8d66730dc0f69cec49b590fda70f13dc9fbc0cc2fd8ff8fd0f1d517c22d34dfc8eb0ddce22100cee633c49d10b8b",
        "0d4637e66eeafab493dd0d8ee089305bb7d06a032077935f3ddb15c2b76f37f924ad5b3d999cc5bc56d47b5740f6",
        "f4b076b742c97c3d54b71a09000a68d1658820e4c847e0020f2026495f3536515046d8a156dd454ee191197ab255",
        "b92351cdaa56fd704ea2db417f27a74efc0790ccd1b22dd5be32c8b55510449b4ae7b101e3be2380df34a0ed3742",
        "0aa467fda23a4a4db577b92e7ec50bd3f9205a4078279b759783df6bcd98437532972d5706fcffc271dd92b5120f",
        "e190a74bb6de3a4620f6f04388c2c00281d41dd2d0bd467ef3e1dc00120000000100000000000000860040929c00",
        "4d0000032000003a1c9ab340120000000200000000000000860040929c004be000032000003a1c9ab34012000000",
        "0300000000000000860040929c004d0000032000003a1c9ab340120000000400000000000000860040929c0049a0",
        "00032000003a1c9ab340120000000500000000000000860040929c004d0000032000003a1c9ab340",
    );

    const INTER_HIGH_Q_IVF_HEX: &str = concat!(
        "444b494600002000565039308000600019000000010000000a00000000000000e904000000000000000000008249",
        "83420007f005f61238241c19220001c07f23daffcfe93b4fe8b4b77fb20599bb67c3ec4c9c890707a30200007f90",
        "df2ca6503e86fbd63da495315ff30c17b052e2aa3081396256f641a1ccd1b37ca5bf7dadbda4bbf2946e1186ce7d",
        "755ca4732528de83929e52eefd1b63f4ead1702e80e15d64266dc24ed32389dcdcd4eea48964a9cc63ae137cb349",
        "a5c9f8d7f7081533a5e494d6d12bcaef1cc6c656004fb73a534909d099a310f0d728e5e4f34fe196e2ac69f05b53",
        "bede85fcf4adb82571458be7754c3b4e1ef5150670d82e27435b55e14f3f6f52ce98476f221340e9b0a2c9f59308",
        "eefae2ea2e7f2913798646c285bdb5461bf8d007664567458fe31ec613af349820edcd105d1969f880c3ff620c2e",
        "b02a5411506d96c52549a33026298f8fa1887e030f71339bdae981db88a90b8acff01f154d6e08a3370591f2e6ee",
        "688d539de1326be922a1c1c9a803670b1947a158d26cac054aa7dfc6c5a33137dd66d65910bd190e59dfa197023f",
        "3dbf6cbd4897d9e283d51bd55f66924004297c288ccceeeb89f3e637c4c30f91e416ee747198b73113ca39ab2db1",
        "4830a93387a7b712bd4fb1634b2ce53af0b8f2caa0df323e06d586b9807b932bbbce6f1d541373163480667d5bcf",
        "a3587eae8576733733a8dc21aaef5f287c6c6bb7fbe8921c8a8d412a64217c6b05453b69b5a3715d4c9ddf960e82",
        "7fc07c61e350cca284879c578e90d5c7c5a4ad19fd0309f4e4aa1b2eb1c3c513d27c0b83bd6c7ba1784e826000a8",
        "5fe84853e4abb680e2e7d2f5514ea3f644e976c5585555c32b19f2c381da20afbd62a5195a8c7a973b12b02ae46a",
        "1722e33c258e4e02d148809659e3615fb359a879d9eb83c9865b8f324fdcc9cc55eb8bf71359dcc8aebd55f9f2ee",
        "6fded7efedde376d6afee5bb8c2e2c40dc5fcdeb47102db07bc42a0e4f305644bbd9fce73bb02fa2fc4fb83a92d2",
        "b417c6bec0f0983cab15829a75f519ed18be18dd9e4e522dfaa9c8a266135445392d662a34970635b6b877525be9",
        "b62771c48df63b50c8381101623f0e8184dc741ff9dfdba9f7e1cce344b4b14dbe4664adc9ef422a00c113141557",
        "43d9240e6f99a2d9d886d6d3ac93c9c5af1293dac8041ec326991e6f0fcb7b6e888f77cb9c7820c8cd8811bf1ca6",
        "6bdd7627a13e6dfd4deff7af011095d425263be96894f4439e818a83e7cc4a4d0d49009cbec9570b2b32cb153ac7",
        "f66cd24bd6ee6e3ba0d68e8fff5d6ed2b26b6b6ad57e00dacd468491ed0f9c11d1fda30e706432710a9b9755fc49",
        "70c84d65cd6ce192e73cc7c62d8fb6d18ad59d55ed8175c7659518552c347bbc85e46910a617f0255a28aef9e859",
        "141bbfb60bfa34fbbd74bf887871cfbeb92d68cc875de44f6992b3c697954edfbf7db6f35dbf643f895fa504ee74",
        "9289cede8f4cd10ec0392da2f644d2b24a02e61b2879a40434d2ad41a4dd1f484a5bce68b7fc658b0bf9a19eaac1",
        "1a44d137e0b9554b19cc05dbadf452068710bf6a5f81239d85cc05693a1e1e09af348036855105131f04f4e33fc0",
        "a9152e55478906d366420bf7ec8b4afcac5384150e4c6caa31d62e827761aed19e997e316b79c53b0eae9ed9093c",
        "0a58bb59288993d2dd15e9e18d957a8b5903c4cc71918e6031329948bc86046eb5b93a06ab3dd799c59ae11a576d",
        "e1cbc6666c6e81afc8a5f26a9345d7b87b0b9c8992e5845fcb582efb4c62f4f9ab85933e67b618d20c4c46a04767",
        "2e96c281f0cbc7ca6785930c006600000001000000000000008600409270c16e00000c7000007a154d460fe8562e",
        "1be403f4c04ffce42b2c053236b0dd6e47e8aa15a316c6755ff40504cc1ba828ea8e2ac719338726093e666b1812",
        "708917de6dfc58767aab596d607b778ef8a51b04a1b70fec3a368bb9279f616871d0006e00000002000000000000",
        "00860040921c305a8000037000007f846ffb2eaf9dd61beb8ffe6453da44113172373f921d545180a14daf3e72a8",
        "077414ce5ce4ed731e5825d150187bccd6faddf854c47755b4c721628da11aabd0a096c19a419feb250450b7a31c",
        "480f26f053129b9a37d167d8c3887e35482860650000000300000000000000860040921c305b80000470c9c0007a",
        "84988e0a3a8a9b4e388215129de747a56d3d6ba382d8cd59cf35c6a6ae9bfd345a1cab0e552cee81c62375086c8f",
        "af7943e0df5daf231768393707a2a8b8d4b30f7b3a4bb1cac2d15bc959a9501d5cea9acb95192400960000000400",
        "000000000000860040921c3c594000037000007ee83c207f3a9e5e469f4ab464a4739d0c2433d1eb2fecadb17d5d",
        "7b0d32bb423785db40ec0dadb5545ca7384798e3ed2719d161034efd835b9bd6677918cad9261dc3d31d9cc054f2",
        "bec717a0150a62ed1095f13eddb76ff063a2be87dabf0f0fb5b8e2a57931cb8e34c28b3e09967b3789044eb5ad04",
        "667f6f4f619f6b0831397a4cd3be3829d000690000000500000000000000860040921c305b8000037000007edeb8",
        "eb6a73e99e29e3c9488c5d1341f693f0ff1ab1d985597098fc75e2e2af3c1430147fff538d6f08677995cfcb6948",
        "4292ae4f3777e4dbb28ddc3ec6dc2db129ad182cb54f9727644690909b5591ce60ddf752d806f13cf8a620770000",
        "0006000000000000008600409270816a00000c7000007edb11b33fcab0b3c3393d9109ca2a8b6d383e8651b647fd",
        "8d082d8db18b743bba7883f515cff7ce5bb9edf1b3cb24172671fef72f2a5e6d2e7f5a189a706b5aa09de0c9ccbc",
        "273967800e31e7bf906cf18b67e23d2e308261ca809084151f829159529b14067056244057000000070000000000",
        "00008600409270716e00000c700000753cde670868e0caacabae4f054cd54bbe2f511d769f5251d8f655f7f86e88",
        "c4d1bf79ac06e7f029b28bee0845879dc3808b5e3ee3722de9efb858a0e47f8e45e9ccec3c50c0ae042b000f0100",
        "00080000000000000086004092f0f15c00001876865b0000007f4bed5f43a89336898d66b2ad3f3fbf32f7627f44",
        "ed66d7a600e931258e82da4fd2f9763a76df46c630b8ca7e79920683c76bad394f4b752a4fff34cc0969606d49b0",
        "8ccf534415b2f15183b045aa7b935ca4a740c23d77bfa98cabbce00ad66f3296bea544f86293b1de01ed10e9ce90",
        "a75c227c2226f37ec903023fc8df9f0b9b7e5a555047e5c69d1321b2c9aeb20f8c164a9ba6da640856d852c85119",
        "8b1f71c7ec1c6e121279f2efa8995f8d8bedb08a8a3cfc0c1c5e59ba05ec5f861b8635d56859b7e0339ad2cbe346",
        "39fe499edbc76b11b817bb3bc31f3d1c44c73bbc643b41c07fdfc4c575de283875ccc6b593867a714d9646f94252",
        "b56c70004f00000009000000000000008600409271316e00000c70000079fe637a4717aee253caacf5af86f51c53",
        "d4640d005584007e18061f37409cee11def196accdd104a8d0fcac045af69686edd03e58c5eaead63fb2e3b89fb7",
        "babc20",
    );

    const ODD_INTRA_IVF_HEX: &str = concat!(
        "444b49460000200056503930aa00720019000000010000000100000000000000250e000000000000000000008249",
        "8342000a9007160438241c18360007507fdddbb8c1f97e6fe2f89ebff4f6ddf23a6faff55ea3ddbf5beabd4fa8f8",
        "9f9b45fa8f89f93637c9f504957dcbf4bed3ff4bebbda7fc26f1f66f99c277a72a9bd378efddefbbb95ade3d5fe0",
        "6fde9def7a77b4dd175f81f54f5c9c77bf4ef64db0f71c29a3651ad4d76acafda589dfc02b38a000007fce0d83f9",
        "ed73f83a54705f0cc7fc3ab9692dd793fbbcea571b94c9a81d4caa97475fa4f147f56461f11b1190f1b0accd52d3",
        "f973428430bd6756024555f28b6babcad61e44b159773ff29119ba11aff8520ab1d6a026544b870a9432a3d10fc2",
        "0a6eb83ca20a755b2a8a98e63f00cef5ca4c0dd37fd1b126aec28f668556888eb6a194bd0fcaac2bfb4870919c09",
        "895e06282ee64e417225a96c7d4f56bbefb897aae69f45834015ae3c2d5054239e4782a67600c92b2882567daa10",
        "b41ddcf20e93f906e167c1fc8e2a9a9fec3964399aafeb7c2807174fb82aa863238fbcb51d708363d96a73144cf2",
        "8a3efef4375fce39d10dfed14440e1bd732cedc8af493a7fa91f408e4d5aefe3c9a5d6ab1ceb43cebd777f95a07e",
        "e07008a16f6aeab332ca96fcbfe3d55e46f30e843779f919f8f1e5be5cd6b5f8bac56a8880f154d4addf4e854fa0",
        "c008b8a4709c97c6aa718c7ece8b1aeaeded4b6474f851aef75725de71df5566d72010af393534d706715696f12a",
        "88bb08dac08182ea5e005c63e7c2150ac421b16ef1291206aaa6c58891a6917b583d175d8be48cb1838367e1a550",
        "07290dcc042562aadaccefb3e706589576555f607cabec2d8e58121b7abb86065144a90ea7314f4540e04e723d9b",
        "4ea481e54643e7ce0e0186de2add3fc949ecd88bb76452cf4704bea197f66ab4c2c8b9985d2409943ce02a3dff95",
        "e967ea36f11abed6f9350b9b7598affcc00a20aa46931d6a8b3bd516e1bfc06ec97a8fa11c0a0a8a8b75943e09da",
        "53de3794d6dd0099044dfa579bd47dd9eb22668aef03d896db738aaf561b6a2ff46a9fd9ceba264af03ce48e60f3",
        "477a6e811ec16a632634c002fe63735b09bda3be0def9675c62779de085797b393d88e09f83f2fd29e8e57c61a19",
        "3379f2ff2bb71bd963e8b621341e43387cc9a8ab752ada09cf75761b003588fa91b0f2dfc525aa3690a7450bc6c5",
        "1f6c40670ae6007082107660be73506addf74207ddd4604636049ce607feed5596a8b2233d965ebbbb49f7ab7edb",
        "f0ac212251485544cdfff066031e51e551af66a1aaee6629af7b8a80f725541e91ce0177a5bf2a109c4645aaae4e",
        "22e157fb4eefe613d241319ee8c2ecfad2810bd1aad2ee58243f7cad38c091a9384377bb10f11a3819998fe0e7d4",
        "3315da40c56c6e63946febafe61cea3599ec4704fc1f97d25d1d5516075b99a2a34da1664a2f1c1e7beb53c0b390",
        "d8d9c17f907c1df89fd2051b607aae60245bcb9c182b9f1ab17d54990ad43219a1ffb6fd1d70b294f4de77555452",
        "0cdf4f68d8f3796bbe0d0b5a06ab55094a9bcaffa1140a7eb04351bca2f084f9cc200ded66ddc76e36c7037940f6",
        "cef261e19a90875a35b70b8b29985fd87b6252b3c12e184b52de39807523d8366d68d3fa8d09b18c4a180917171c",
        "343d09e470fbfde9f238936e02bee84bf84b52d785634b85d3c8878d35557cf185f4685f2d131141b22f13873f27",
        "5bb06805478a25aeadba8dd9bbf16fe072ffe1344c4398eb6c6070f34f73324afa82cac047dad46463a361b379eb",
        "ba925194583d6cb1880a228f1ab20a70489ec127e562cd496ceb871d08eba30db1c89ad738e3cbb374d63a6a5976",
        "b251d54acbb84c8f79c2e488c382971ea8047078e8c13e25c9abe386ec30948f4f36a5c9b7b26bed670e3f64771b",
        "58f0df43950247d953c4ec9c32772ee6f1852cc827f24910cb59c5c6619fcfbcdc6fa0a797a0c78fd128e612840e",
        "dada0c4827807234fd0da3a657b665d4378e76401f0df937b0e78ac55db7fb0b5a62f4f2535af7a2dbe3721f2ad8",
        "85034a076e84d1f14f6f31ed268399c7ce0e113e2774a539a0e414d63b8e4091488a190bf51e9ac3c41d2d2d0c8a",
        "4565f5943839fe5f094f6337cc4014c0e21816e19a1f9b5055b6ccf75dc2e1a4c00d7ffdf0d39cdf3b3720df1068",
        "459c687b7827fac6aa3eccc3d24a37dee658c2ab50f983ceed7bbc701be90b17fd4ec1398c9fd009e57753e40e03",
        "7d30e3e7929eeaa87ea8e00395fdaf25fffa01a4cc2dde3f78a13ff84ffffb9283d719dc78f3fffff117a6c4d435",
        "5bacb728fcb0cdef6cc9709a7901f05d66d4a152ba95e86b2f4af9a9017bf47e3951b475e625b16d01281a583a27",
        "aca92029a3fbdb0daa471ae7d5cc006b7869ff2055ffce73bb2516841547f6f81806a770fcb46d1855872850906c",
        "d9d8cc60f72e12187b3ef57dc4d5ae9c12fc4cd69797da350c2cba0d98259914bd3d1bf4647916de5e9666c69a7e",
        "8714621a34d9a416e3faa1214692bd2f5f011ec83af4cab54fa23093a018f5c3e426d7b51ea735de30fd2c1ef820",
        "05d6adb79ff96b240f7ec7a43df58b37eb0b592c58acd36f23a14e282f5a187f3da974706ec4b289f73e0aad1f16",
        "1b23f2c4c94f2c473607397d7733253d09987969f610a1045b3cf662db566e42edae64abedfa8cec9f8fdc3cc62a",
        "8f4b360b8a6fd4124e8bb7652692f11871d0eba2bed2492bf3327d05000e800d0c7883fb5519e5bf1bf9c94fc11f",
        "8822c58c0450f76f06a36efb7c3089ffb43a51142bc3f6eeb9339a799dcfdb332e611df773dad8400bda2c7980cc",
        "e7f643cac85424b358dec7c95bae959e71af403fe2e697cfd30a5a8e36b41ac10d8927003ef639bbcc67bb8e6ecd",
        "eb484749a158dfebaa3205109cc815a0be9e8ed6325348eb31fe82505acadae7139d041042f4300990e3479f10a7",
        "155045c7fa2a7c3ca6f8705e3994c61333fd0958d0c2a41ea447dba4f8a8f4ccd695d629e3f16e40c45bb7b03b84",
        "8f5a6025835adfad0faef9abcc37b7b1657e1b1329a6bf3886aa8a370ec21b1990b4ee669bdfa457a5f214848474",
        "0db4f7ef887d640e5e04927976d8dd97a5c31395deb69864aac5f6a93816fba6c034c9b55f8ece2085742f7692f0",
        "c3f42a5e161f5f845c7f6e0b5085f0024110fd4b08204a50de5073d783af05be7e706ad1669c94db4999efa58f3d",
        "58b89a79591aae3135a8397fb682dd7084a6cc9a8906f0d2c320e1047daacd22842c4d7186025f58e0c68ba7f30c",
        "c91b6a8bfa0bd0e9dcf2e06a4b5f7f054776612dc3fc723b131d92c3cd193381c143c35ee2833ee7223acba324c7",
        "efadf96f3704c215899f868967778ae8a03f04108e0c01b94410693cecb5b4ae29e5d721c5fa2614fc0c303150c0",
        "e006a91f317d1500871d20d75099617607fe3a12112ea2245e3fb460bc4c38c6661ad77823169363a9523c92f906",
        "1634b1a0880dfc9de0311f20f5aa1c13db2e2c788e1cc5df7e3277d845be93500ef1b3a9131d15ba414c4f1fa6f6",
        "40d2b996d873a3dc5a5ddba17e192c1b17f791bc14df972fb021d8e410b567291362d68a41fb5656472740a9f197",
        "728a2930cc1f59c4b8f673d162a261d5e26ee8cdb3191a6812c96862fd4521480f6fdc48e96697fcffcc8c853569",
        "bb5148b08bec1595ba77654e935e809a4ebf64b124484da7ddbda9087e7554a99252964bc7ccf9f6177f5c1384d1",
        "e1eb4a2f420721baa9917c3710c381cbc5e362e0ce1dd84aa6ccc0b3a24fadd32a9f7624b2bdaa2bd586dc466502",
        "b8d0a13200e5b295ed6b080ad324f6621b8491bfde73c9f41b5afdd1304513e06cbf7ae5fb1cce410402e07698e3",
        "8892bc3d28e5c0eeacc9a53b2d793442699cc57f0f14d768b751bf367cb45ff6d39c330601527e13a32a0b846065",
        "dc1e62434503586ed9f4737f572996109ce89b7b198d5f0a2f45735b875275660cd3174a992a696c48ad585bdf0e",
        "907c2d38d6f0d94703e13f9871cc3b62ca3e7946ced27291ab319bd2fd280b399e1339858e30ed8d287765c15a30",
        "86f5960341326d1d30c56c1ec4095f26e4509a6e0387b47e470ac99b0f465f7be1b477cf3beae0f010c1bc4d45aa",
        "27daf1f32357bf5be6856d5d7b27277704ffa398f2074fdbafa7f9ed487b1969c154be90aba25d62ed424df5540f",
        "76d9948eb549141000395b68c1755b8465b7c3e72e0f9bae6659dafa18e113158835cd4781fd290da1798c00e9aa",
        "ffd2699b9511c6f0fb9893eb5a6dcb0205a305199071c95ef450d5dd9731d32492c169625777c95fbd088e45fa4f",
        "7fc8f6299e699081960adb5dd923127a4f3d57fb21b5297369d6f691bb3024c80140c54a19861dd105efcfb313c9",
        "26efbfe6c9584e4ad442c268acb0584a8be3817f879c85750440fdbca2432b77a4d894fb122c293b62f3a802d5ec",
        "b186f85a2bd88680434448d3cf6361fcb247763b9dcc14eec4610322c2ca3a4a3be5678d294c5bf880d07ec6ce1c",
        "2c099ed02015c9fa8edacd90925f0fc9f935a5b164c5250d5ce98b28cfbfd7454985ae80d0a37a8c6ecc45636239",
        "2c4c97ed9989aa1c6cb0ca84f2e68a2cfe2ecf5c35ac0de476007db54e2e86dc17a09a37a2b69fe9a96ab4f1245f",
        "40cc8bd8ac4aad12a3d50f76509d241f1cfa7979272792ad01f5dbbc3e1a9420dee4fff6d3d4a24a9c0048bdb1ba",
        "8490bdef0fb8a94163bad1e667fb464c9934a8ec97eee1e3c8b3365b365f12e39e4462e88d28470d5f0361577140",
        "fdf4c94380b921898278aebde10814a13fd8adee7393fbbb6e204b98486e0813050b548dd6e15b5e7a48587f774f",
        "ee855ade1581473d9e8bd466b5cd84a1705ac96cdd6dc6deaab8689bf2e08fb65f4b1de98eb1e43e2c1e8611e240",
        "3598dcd10615e9ff2983b87265ff3df84109502f8d82b8e7882eb8903eb3bf20f272375c88581690a9a21bae09c5",
        "3c2069aebb7e0fcce31b0a745c10ba0acc44bce40712f90ea97bc39f099a3fc062286879ddb0b2c0d1d2adf80b44",
        "6e8272b547e15013580c2b99ac9b79056eae58d6c1ead77987ac498ed07253209ef8360091a061c9bc7933c2f33c",
        "bf3f93574555a641c6791f9319330a6cebd4f7865eac41fa2477ac4f87c000",
    );

    pub(crate) const INTER_ODD_ALTREF_IVF_HEX: &str = concat!(
        "444b49460000200056503930aa00720019000000010000000a00000000000000840f000000000000000000008249",
        "8342000a9007160e38241c183e0005f07fd98b47b4d35da3b8f89f93747c6fcbe9bd2747fcdf1fd3fa6f89f8b957",
        "c7f53ea3d21186f51eebe7cc0eb5f0f7a64ff75bc77eef78a9d5faa7b7e9dec5c8f54f7a9c7d7755505c29ce1ea0",
        "04d3f0fdfcdbc3337e1e553b1a8ffe68b3c0007033fffee00150ac33b4febb954647ce67b209fdc4c0a17758e3f9",
        "6bffc2d1944f225945d7c4b7305d236ceff9892d9d3b1ee8fbc3f033a22ab15b3e9b509d6b06d5d9062575034f15",
        "8505f90020d012727147c95182ae7c7f6b553069b0341d7fe20cf8bcb9355764f5b5591028ac9acd6caa0c45ad64",
        "b1dbdbf81a5b6761374fd8f9967a843726ef5f6629b6fcce109a633dfc050d570b2c8f3f571250d93fd2c80c7e6f",
        "189883bd7996c9961b42e6bdb522f22745b192860e0f0b4e053efc1a6c5bf86861f7f2f44d4f21b8fe4f80a0e63b",
        "5a3d48de510a3858517a110d0e16e1880209841a4414c6682519e82ea79fc1c325d5c3f9357d6e7cc6cb863b5f79",
        "28b923dbc911316cbcdabd6fbf30c7077b22dfaac8762d8f0a2db5268862aa11380a1192148b4c5fcca0d7a6c051",
        "204ec0a36ca7a3046e6c4909a33a15726bffb7c79e40e4ba4f6d6576f1fbad225f7dc3ae17f3deee0130a1a77409",
        "9e9d0ef26c0fdacc86c01a2e0ea27dc713bf9dbc62b6a2423974a4c8ecf3d64c2145dbcbca82327dfb655fe40b81",
        "c8de0572bbbfffeeba4147d6d4cf427e760ca425dd924c2c7fb71d202a6e94fc0d862faab348a86057590c69fc6d",
        "e1bbbb851bfcf4aa3baeadc16cfa9446ddf7f7f2a27b5d6d6eebd3e03fc6af9921f0a54b91be1d4d754ec010c4bc",
        "83ea8275d8728a0b22758e80a07b05f12a45a82e66527373b05e21f8686cc4c0056856df895d2413bec865f1b539",
        "8731d7dbc97ce1e69aca842d1d4e4e5d1996a063504db89c0c31a411844f5ef843018cc7ed53f228230d43b216e5",
        "3ff3a730a63e507153cd3261bd1f195445de70975c6c901d8218d8d720a346d648854bcbedeecf98cb6155e85c56",
        "fd5eb808ef5692c42a757924b16e0cd4cde6a7e78928b651b71b71e1e4f2c424ab889e5c199039f0553a4bf5d9f5",
        "09c8eed3c47fac2f81f46356ae3dab490f35545334046e19cc47b987caa0178f29b3b56d694091f51161245156ce",
        "b3998bc10c84c29dbb553511e922abf4312d44d8968faa7052bae37c32d2aaaa54f2ca7fa8fe961cbf22008cefeb",
        "98511351f8afa52f87525987bbc46b10dec17343d37d429ef3821aa0f7c0ce99dcdaf54f9d16f2298732f25091f8",
        "c852e195d39aa7ca267c1587309aee93e6a4f39b75f0a864b5c340a3fd801d325a3c03aad978aa1c989e2a9db6a7",
        "4c4f368b4318fa1ff5a23677ed0cb3edc93a2fc327e4afe13934d32d14e48e5f9b0b4dccaee2ae718a510673395c",
        "08124cc68df3ff6ac8157e9327c74a0b4fa856a166699b21b93098a19e076bae666ae416c542cf96ac1883f75ea2",
        "5072ceefa4cdf9b02beb74e84ce87805b59e1e7cf6c2d077f11f99f3d9ffd1e470266bd6cc3e989d141c30967c70",
        "58c9f8736531dcdb89b505a07159e94ffff93c66e782b94af68eba8683bbbbaf298cdd80358af3dcd7a2ffb33992",
        "71417f7f0941447051c4efbf4eaef994f94bb0d1a62f7b73140b7ee0af9ba7e10d990e0666ad28434411abb5d078",
        "ec694efd3186f225a9d83a1f59f44131b77cebc6860c908ee3e54bb4a31c8763eada66943a6b3891b86291135160",
        "7a1f12b952e62bbad2ebbb33f6dc919ede5eb7ec8174cccde64c5b2ca0ef85b54a03d4b1864106a541bd06fe6aad",
        "8da37ef5329f9c637a7bb87a727d8326024982ee377a10a14d7cad338ca7683cf5636bff6235d19ed5584cd9050a",
        "279d9d4e87b7ec51bf73972e936b97a2f1fa69d5e11641cbf523dfd83817296f5eb8bac794fa8ebfe4c7f9ac9142",
        "6537216f9cf6f99795aa63a5dec400a26030c8f2cafadf40226bae713eb819a6cb05427aa03900079e7df1b437ef",
        "0ff011298cfbfa20d5f6f6258b01cbe49bb019f34d0f46a6c2a600b4127cf56d4ebc0739693a3f8ea189df518445",
        "b3bc2be8ffaabd2f2e0168335d78b70e99bd738475effb74c7e5f1174812a1f5cf004a9b8621f88bc7f4cd51384c",
        "8a98fa0449f29194453831271c01e6646e3773389b25e4cb98e080f947169fc5c6010848de2ea2045882761a5d15",
        "7112a2f91ace206a467bb3a646d4c16a40974f3c1419892311d99fe792abf2ba84aa81daa4372ab327b7801aa9ca",
        "7cc253d87c69025e482e500b1b3aa215beca4e6ae8f51457805754f9897429d5d1a8bfecd7cf15b81cad239e146b",
        "27bac17be2e6e3d618cfc9b0de333593e6386d568dee8fab2bf553a32ccf26a34461a2b990aad9367d8e0e8440b7",
        "ceac5c8227512fc5715be4f424d0ae4d233be104bef83f33bbf04af766b0a97496261b8fe4b714d215cb246d71a1",
        "d3eb639f33e34003636d5db61ff590ce7f9f0de5fc90028e87ffde4222fca074b14ddca0df5ea164a8a3ae763beb",
        "244aa9597aaecb88ea6dbfa85b2598c5109153d709e9fbb74d34c1161c79d161299a1394a67c048d29f16290c84a",
        "f9d467bdc229b7ee10024ffb937c51ac05a1a591a00721759c6f266a66171ae34a9373e2e7e38b9bd0f1235be5f6",
        "1d6417552357fca1d4651554fec31064f69eaed4645d1df4f9c2b2b89ee862600c29da631cb1fe66352dee927785",
        "0f8b084558b679a3ea1b230176ce1b36f77f96f87b2bd57d019a51099082031784a3d669bb32a27f6c90141ce87d",
        "a59fa1d2c9c0590f70b53d8944359acf781a2eec78a8226d61af327727c49d0292212dd97df15ab607dc97fd8793",
        "6bf963823b6eae68ef37e2b0c24dd515d894082d5a4a8f380681f344f1fffc7b34e34c4e2b690f8004b869962d2d",
        "c0274dfb0720535b8253c8cff0f06aa5080629ada634f0dc4d918e311f2c081f4e09e90a9f7ab6af95ac6fc5ea98",
        "de84c029253ad86f222717f150ffc017f0ba564e573e9762fd6c0065152a0dfa26e881da88892a1b0c05a03fae49",
        "1c26d289544c3a1d93ca4f34b9be59b9192967dc0510a720ef9c4132e7dfb11bc75a97738c5b114cd7a1bd99622a",
        "e745a33bf5590ed120ab710035c06e9664fba3e22adeedb0f9ebe21b001c9caa0caa7946fb04e99c3d9a920c272c",
        "753750abceefcbb1429ac1f8bda9743f38fb0649643ae31923c8068c29f85c577b00865393bfc55386f4f5343cdf",
        "11c779a80058f510bc1dfe4f04ec037f42e91f6ecd30d41b26e69160fbfbc92beba2b7aca4000000000cfd75c614",
        "800122cc7731e3b6d8a81c97e78753fe39865d5704028ac50000000000000000167337d73b16033820107ad45597",
        "49543a751810ea5e2610f84598407446bc3ffebf2da78e36b42374e0f6e9fb7fd2e021240cd75f4e3b12f57ea55d",
        "6e0c97a2643d9b36fba03cb4eeb46d55c48e033c4963c689ff6dbbfedd5342f4c1afdf1055a499e9dab3978c71a2",
        "9657f6f3e0210d89f87b31579aa8c6cacd80f2b4d6e182bbfaea1bd7289b91e96d65e222cd43a87869bb9f8438a5",
        "2b2239708aa0e6c1862caf404dcb68bb5832e8fb8c688bf6c5c53f0220f118d417ab0a681d8033ec1e9451bd935d",
        "b642490a45369b51a000c64109d7dd132bcaa3f2aba9b0c883f3318814da656778b9ff0067938236c02417f47bf2",
        "b8bf8dddd0df2a57ffe91103a05e287cb93f525888dcd219bb9f9455c5e4219ca63aecd9d3ae6e087e8e37c44114",
        "c78d4b8b976d6b9c3f53502c19ff55bde6d0dbe81318464976747d549c5d3a818b7ac0f232db899ebc3bb7d27fad",
        "381388ed1a0f92388887e9f6d76204b1638579cd1d856bc7ad93c67791a8134338c9e3b2e38c16c4b968bd2eef03",
        "2919085a3de3efeaa4c67c9338576f87e148417da55861d5448940793365c744863e1bb854a65a31059c91853680",
        "07d959e57e4cea0c86ff1e84381fb60069c057f3412aae4eee8e9d86793427d6aad04e6f34590e496e9bba80e0bf",
        "f8836187887f248ba5c7e9835af507f7f405b092ecc1da61eebd300416246b2e8530e036dca4cf624c41e9d37334",
        "57f58b3ed59094c8a49304bdd133a528996d70909ddce8b2decb9ff024bc8c0749e0e0f685a09676139eba0f9358",
        "b42e3abd94e2c1cb7409168947d62c80ed4641cf5073beeb99d48b69d67bed0660e1949c11f0de941e0cb6fa1ec3",
        "cfb86089d5c7f3996de0e162221dc8120823158bbc9958a6839eb09e136671eafdbb70854c8a41472103436d54c2",
        "22d32abf49ab6d8753a73bdfc30b029750149751c9761ce3b5724a5a330f69d7c6b9ea11cfe0ce0fedfcb4c7523b",
        "0d412a8f1f104c189520485cc6b66cb1d06f9f9349fe1c3648146ff9759db9293189fe8f9e694edd302c76378e14",
        "49d4026407ceb0c1f7ed6ca97dc31cda27ecb468582eacc193c94bfb05b8d23c747a36f44de5b91268d6a0643c9e",
        "12d611b5afdf05683056c4ad2471270557f58ceddb1dc1886e2d5a9561b83038b3dc7a68e9e6ab13a519de5afdbc",
        "848fc910f221ddbf4f0e7e49c9b4edb1a9387357401c1695165f08de6fb2868d173eeb03c19fc479e885293056f1",
        "1d626c273db643fecd327c8be344a23670e4833151f87bf5825bf506d10e321eb47b4bdfbd46732581a196e65478",
        "1809a17a1c6659729ca79af10c2e4aeaa47eee571cee41b73f33ed426ff3c9922b808f03da4dc31780f90088b0b9",
        "59edafbb8b2afca5d068c3798ab2c0753f10da1a8b5353bd0721c6253cecc96841ce51f73f0995d48c6bbf155f25",
        "9aa4a61cd3009f8badfa7c4a8add6dc0414ca62e539b82986dea914848dc7586374e4d7d9710e074863e13707072",
        "5ec292759bd3ac52b56053b3c72fa9e5ead95d7de6baa1b7b9cb0a4bda103001a5894861aed2c85f2c536ba59880",
        "1466f56193e990724b3652ef8698f49a87377c5ab1813862fda09edcc1b9e9384b65e88f52c825bd1f10de94deb1",
        "8d3c1a13b4db7e8d7a7ba683dbf4f7f30e079f33f52989d86bc8d631b0586ba16d1334e6b309a0fa56b696380c56",
        "ebe51fb30757cf1c2bacaa6c940dedd7efcd2f3b8086681c65ecb89af5612d1db0963f7a32344144336c96308e11",
        "16002489196be8af32cf61717042e19ab72b1f1c31c31218567bbf90ebe38c0d272684bc12194e9d079cae8a16de",
        "7b2f2f0f830175d36f8f03f9102b8684ba4d8f9ea1f752146004ec4a294b02bfb11787452fd159020de930f4c836",
        "10efbdca9333657a6443ae0c9c918221a953caf04645c8621d842241f638266e7ff256b3de71d111552c6c40dfbf",
        "9ae3906973dd5b6be93281705db2876f7ca743ad6bd2430f724d0da81e9b176ca0a2e7eaefb6225e7630584001bc",
        "6daba866b1e014cf62a97d1f83d451c1dd9f575a49344b067d1f99d810b9457c39f29b444f73873a1145d2eff46c",
        "40d7fc64f901a349b5f27c83416ea848cc4d23568befa193b87dcc9a1b9cfa6ace8f1fbcde95baf67b8bbeb79ac3",
        "52c2f9a7c1631a8ea92ddf581fdfc7c3e31650da50f09c431cc81fed8bc80888d5f42edf24ed63ffe90057edaf6e",
        "198480ca44647e31ed434fc09c00110000000100000000000000860040929c284f0000032000006c659b00ce0000",
        "000200000000000000860040929c344da000037000007bd4a6a7fe83e80ce91e21368c881d9e8c4ad339337a9528",
        "b0b66ab052acb099cb56eb76bf0dabe588b6a7b8621b7cf4c5ea6098dea00aaeef266c51db5a8a65d95280af1fda",
        "8729da3586512591c48f01f8baba6933e733013fabaacc5789c02960d13f57e8942a1ef47e06b43bf5161645840e",
        "136c02951982687432ca7015bc8d53c9eb47eaa210ffaf3f0caad1de29ab4515cb38cdb0e5a44bdc16ec30fcd689",
        "be0175601299cfe0f0bdbd2a1e912a99255bfe18832b339afe623802968080700100000300000000000000860040",
        "928c404f00000976865df5eeac0000007bc1a2c7134ffbf8139d4d3a4e0182cc9ad7ee9e8283926ebf2d209e5eb1",
        "89d96fd07e2ee13f1711204701e7922fe959a41a9d51e141a15c8d6f6fc88f7e6af22563f3826a33c5be04e07874",
        "029a0d5473a33fcaedcb5a87bad3deff6a1686188a8e569a168c7f82dcd7a0bc9410d50ef4e25a9483f74ac7a791",
        "41a7e7019b1cdc3ee1dbf850610dc6b1cde6e1e34eaa650fe65df5df71bf1d9a7416e48d9d61efed5b2e9ff8a484",
        "f43f0239c0379d612cfb8284fca33ef5c43d81a6decf75c7af815c4202903ad8aca724bc0ecd84d1b5bc1d49234a",
        "e67e6e715d87e87ff85fc21b9b255b846a76e2d9ff67f6f66426261bd9494618e2a342311c60fffaa9149b7f3591",
        "e394ee7c34fd93d3eb0fc272087dc2b80135091cecbecb59e4ce540627b576621fa76491dbd4aeea04b9c44e0923",
        "3425a44fca8ed9ae023dbb2d5761e716c982fc374bb67cdcc6ef5c7aff7c110ba18f5ac272298937739240330200",
        "000400000000000000860040929c3c4c4000067fd41a14000079fad1f5653298d40f4ce7c7af8a1f58e0997a4a68",
        "b00d91892e8a0048cc9f40414adc114203cf68b77a2065e724ab1e3ac12ca57430c5a8fc384ae5e7759e0ca8d9ac",
        "d50e9b0cc700a2ebeecf120da63472239be1dc9b7fef78917553d366e229194e6277d962bae01d063425ee7434a3",
        "02647e02ede33d304a7f0636806516d25fda335207d2bffaf4771f9d1bbbe8cc24fe2e56f638cb7f3ddc7ae9c0e3",
        "bb4660bd0353e96ce116ee403bb1e91bc999b0a8c7ef1ec0909bcd1d3a62a3459e9fd069ee60ca981afaafbe35d2",
        "e58db1028641222ff76307cb41d77dbed90656cd237f18909e05624e38081fc6f26ed0be2e524aee18fb659af428",
        "c4a33d34d2da3309908b4e1c810c40f40a7eebe1adc1efbfaf1ce11d948a17792669a13ee8ec57ba742a2d3b36b0",
        "c8f0a2d4a063fc1645da7d343c15d8a3c9fbd56977b62dea4988a9bc1a321a0dfbd11821ec5ca433f1ecdffc1590",
        "9e18fb179e85d77a02abea1ba4b8abef8ecf6aad029f77d57f839eec9df789cc3374ea3606205f68ffa8327dff2a",
        "6ac7d980d21c7281d2a2a87368328512c1faa18003faae75577efced6371b7e563f1bdc03d4ed731609a25c6c58d",
        "03b5cff5047d38d170a541fb878bd37a2f29678adc6728e9025d5f2a3f1023d43e33ccb80687f70a29f9256b4026",
        "898e7081336dfb43dc37361bc6c223bbe3ed2e1c16df9cd2b2ae8867e38201b112883beeae634b91d996c3adf95b",
        "8266608611ee792d564e35a28d14cbba1b0a150070010000050000000000000086004092f0a13c00000c7000007a",
        "d1850889f7d4cbde178286c71175c72f1e5ba647f803427e0b77fdc729b598ce4712ec0ab7b6a2820bb30f831f71",
        "bd75a7d0ebcd7c4a08bebd7671e1be9a2b72fb4cd8fbd5de027eb10bef3f0130099aea679e698939fc71ac8847f3",
        "60f32358a9ce99e8ea4dd80c08560a37087a38ed45aa83e896b195a40e81be955c923bd75715acd3854a10b8fe3f",
        "28202c14876be6b263fd36262e504e81918bf28aacf98474af06f4bea218fd4fc3eeb1d5ca03ecde70301dc17cf2",
        "07e3e3502e6031982edfa284dfd43acd45d0ceb130d4770f6d2162284bbe74e03e7bf82f21934f1526c8aca40383",
        "c8a2692b6c5fde8f17a3b016a8cf3a0872c5936690a233147686b1586807244ae282ad18bafe924d2f90a63624fa",
        "20589614ed386296082a38b8fc6d655519eae9f297677657347e3c33be8ce73117653860b51142b0cf59d1778f6a",
        "50edec1ea12108645f8acc96bcc2b7bd195afa92386e4d5b35c51bfd91b68b002502000006000000000000008600",
        "40929c484da0000a7685200ad2841c2400007b64da769a8a34f3ce85139f1b2b5a18c5ed09d3efbb6e5d156dbf54",
        "cc4858b1c498d96695bd1b2b973138e876e781a96930f8ac98e7df4d909460874c8aad43b30224ad8539a2c09dff",
        "7aeb64e0759c2213f4965bd5891c35294a29c850a0676addb2016da4b7d2607897c0075576ca31e697739f06c282",
        "31ea747ca9e67bb569199d1d9d42f4b5eeaa99e39492e0c33a11a77106e27a14b52f166aea7d799e399bb0b7abcd",
        "1089ca70a849bf00946d277f0589c354dc6859d4427a31312dbc728d578862dacb2a9bfad92ca4c8d32e0431ce2e",
        "addf1a28f327222d775cb6b1219bcf1b68688ca720c72421db2e4e489b602f494d78fea6409dcf735ace7865eebe",
        "2cf4524bf8d6eab001b6ebd5e14bd6a4f2ee765fc57f4260231f59ce665ddbd1b95794f4d16120ab518a497cec6e",
        "d184a61b4513bda9191c622a874d19b71bcb52ea9993f7cc4b007982038c37fac073217cb13485f934c7ab02caaa",
        "df6ed0971c0be7f6e8c4fde9de40b0a073b79eaabe874622df86a79039efb4afef385a0e006d2abdca791c7eec14",
        "e962ef7de9fa6f1229aa6e6ff7a2c41e03af9a926270cb84195eec1d37bd19a5a3fd93e58be765276eab363f2fd6",
        "e25c643bc65f5668ea694783329f0034013c1779a4894db75dee3eabc84399715866c836b57e1bab1edfd2e9c92a",
        "5816d7380fa9fe3212eaa5dd1ad58f4f77aac40d712b53965f5543bdfdba3c4dc82948b31656072410b001000007",
        "00000000000000860040929c384f0000037000007ae1dde21fda8b593a4c9c53f70f9c24cefeaf9f360285b9ce28",
        "733ec8fe644c254d99b6a5bd5bd79320be343525cb37f36c4fd8bd1da00cfb56bb515dde68823496ed5d57b28b5b",
        "6ac5664f0e33c3921cb28e09148d2ec777da0d87cb8109563f5723ce5d04b9b6f972fb340f2ce61cd48a622a562a",
        "3499b7549fe93203bcd07c4ec9abafb9bcddb613087a9343cc421aaad32088f86c42ab6d1b2d354a17848975576d",
        "c54bd88f30a8e4a62b2e650c59b180dfefe47f827d3b13d3f6234375a29eed945fd76a9db711f376a55ff65b2dad",
        "b403b4cd067a01c8ac608f80dff13a8be0350215d6501109a75735342c84d34c23c0872f02fd1397f6999f38e4dd",
        "671f5a6255eb491f7a57b9642fea6f33dce6c49cb8a032b9a1693acd0a770407f04a91b738019ce7d616fe4866ea",
        "04af0fed5e55116f4857f6b55702afa039aeee4f8aec710431de47ca31b72e0706006eb1b0deb088b498dfdccc35",
        "cb495c06ac80ed281d24fe2c9207e04baf5d1e486fa81398e3f143584b969261cc21d646c07c2bcff7e3d2a3fb56",
        "f20343314be11710e747ee71b589bb7055558b2c0b700842a0af040000080000000000000086004092f091228000",
        "38776f1fa4111f8f3d362f04f520007a350b2387d68525af157614bb897909aa07e352576cb60c1d8ca37496ae2d",
        "870f4111b419dd087825c304b8be191bf1e968212e6245b0df0d963b49dd45013302a545f56ed7fc75486fc8a572",
        "200a76bf7a0b2d0e11786a79fe22900cf6062fda9fa832b6ebdddfb1b2b2c2a8a9107b2b6ef7ee93d750aa134934",
        "7b0d3ef33e44be800294a0af47f077a0f48003eb9e6758cb678bada9c4510796e68aa60e5a53d5596416553242ef",
        "ab1add97eb03f87eb4d529a78d05665a3721f4977fe3286baf05341d61a13055fb9bb3d3e74c271bdd55f1421817",
        "5ea4dd265cc29aaacc4c472c2f04117ed5a82d1655c0fe610f218d79815e50554cccaad08d63d093552b71baddbd",
        "75ab3898bd2612e74b9b4708d4e35f27a9d6307758bc53a4553ab4fe031d68259b8e8c79a2e8e9e8272267781614",
        "0a537e0230d191de81181696aa99c8b1b69989b925eb3f19b0938ac244383cb9a732ac365324d137a4e8fc47756f",
        "b31a6db64dc0d9da23fab7c5b6d28df2767a7296dd6a1579714a46952339052c475a0bf11ac3875c88d4734647e8",
        "35e6d92acfe51196adeec1e9f306936d244978f838602d84f809c37e8510568e67b7ec2ede6fec650dcf854be1db",
        "0ae998fb00d03cfead30fc706e1f5ac8a2e3550997204a859e63a7b31a4dfcc148353513d9d03569e1bc340b6ad3",
        "52a392da0d3922e15ed414b5a1bfcbf2011c93779f5a3829bf2403d9a5a07ffed963f76fae3fa15a191f235d4335",
        "268d883135d182d0f9ba555bee4d79cbef8646a25850ec66ec5217af6edb1b72eeb2b359fdbd8f5718105a834484",
        "f8a913faa15fb7ecbb7a0ec1c02b8bdd9ed997bd699dc5ce07c15a6a653b4c866b5e8d6e4aae53a450979b030e9e",
        "6c5af78dba6e07552c48a4a40296c5d86a80a4f9f8d5ce392844a13738fe215930bd5fb2603c11d1c50e9dfb332c",
        "8f53517ae41e9cb48de3d6f11db1f03ae7a487efb982220c2ad9b26385befce124082925a8d0a88d47dd9b45edb8",
        "ef6f6c14b45fd85ea94d60f46962388c7c414997960ef641aef62c9a2fe77abbad7940b966c5e152633f0578c04d",
        "6e583d09bf0d5d89b3e0bd5213e43eedd2b6f4cb1f04b0b7597095b1bb09d536b07fbfec411698442690f19cb876",
        "c91c65725b2b16795aaeaa2ac85c7205c5e291194cd6908fbecc0ed17dd59ca3a8002dd703cc15641596fcd425b9",
        "66939de91bd9709fef350d455f07690212cd95e61cbd140b64b50d381c5cc9dffb89dae2396a988ce4d0fdbfff0f",
        "31850be33dada6fa10c12ff3f7475ba4d266d024472a6c4a41f554182b2dc17d245cc875ab908f739d1431d7ec95",
        "ccfd9e8ed9a63a19dcdfb796b02cafd6254cb157b9730568fe68fde380261967986a11550164b3bb7a019fc2fb91",
        "47374653c66b09f7c7c6d862cacc2d6d77ae7f56d64a37e6648642ac1338658bf3f7357ce6d5ce4923d3e8a0978b",
        "04d9eb7b1b191675ff2448c1b1b928e1fbf3154f099345f579aaf92bcd60e95b8eb5468d992cf7149545409a52fb",
        "d796fad97ff9c440e36d0566361e6fb71d32f18d039350853babf1a81487ef724902c175b9ffb0cc82800fe7a8b4",
        "a2764f80da05154f57e4b0ed21fde5997286f8c4410ec66ec769dd9d7536d0338c4527b101f33210b70100000900",
        "00000000000086004092f1213c00000c7000007acd9c2f7795de9ea080505a467b8533ef354fbf1d86cf9d3c399e",
        "9f2f6d48d913475b59e0bd82786628eddd8f469d40e1dce8258771ec7737c7c119cd28bd84336bf415d2ba9b1e0c",
        "5e52c6762d3ff762539b2b9e47899cf9302c9d69576fafb2edfc0b2eaab5b96841391ac5458e1965a3dcce3b6036",
        "06967b96e37306fd7dbf83c5c90159b1b99949fc64c6b4d18a0f0eebcaf0294503c656440a43e29242f0cd94d972",
        "c1566ffd8cd3acda4b059e40f95dfcd3435684a0b5bd5a7d411aa94bc1a1d24cf5736954ea6a24a6d1a4ed5b56ce",
        "98f14b0094953967119d8f4b753eb6b0213ea9021ccac940f2364c03f1d2cf9ba37a0d472a97d04611d489d70459",
        "f505dc02e90f8b95b87df994038b81dc243197841083627effcf67bd071fc2be49e5cf440b1f0c5ca59db543d0f8",
        "0a55b02545cce2da9b1a04f2fa2018d3d4602c5d3ad7e8e176ebe7eb3ec3842c5351d1476ee1f0363b94dd553df7",
        "df4c68fc012335f0b63c0bbc227362824f0b112b11ddf6ee669eb6ed18f6603a6b4f1b015bee13291a24c6d5dcc6",
        "dffea94e505c9f860b6d505a0088cbc397602c0009de055e0362f8ab8b8d40",
    );
}
