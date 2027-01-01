//! Pure-Rust VP9 Profile 0 (8-bit 4:2:0) and Profile 2 (10-bit 4:2:0) Intra +
//! Inter video decoder for Media Foundation `IMFTransform` and `IMFSourceReader`.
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
const MAX_FRAME_PIXELS: u64 = 4096 * 4096;
const MAX_VP9_PACKET_BYTES: usize = 32 * 1024 * 1024;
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

// VP9 Spec v0.6 Section 8.6.1 10-bit dequantization tables (dc_qlookup[1], ac_qlookup[1]).
const DC_QLOOKUP_10BIT: [i32; 256] = [
    4, 9, 10, 13, 15, 17, 20, 22, 25, 28, 31, 34, 37, 40, 43, 47, 50, 53, 57, 60, 64, 68, 71, 75,
    78, 82, 86, 90, 93, 97, 101, 105, 109, 113, 116, 120, 124, 128, 132, 136, 140, 143, 147, 151,
    155, 159, 163, 166, 170, 174, 178, 182, 185, 189, 193, 197, 200, 204, 208, 212, 215, 219, 223,
    226, 230, 233, 237, 241, 244, 248, 251, 255, 259, 262, 266, 269, 273, 276, 280, 283, 287, 290,
    293, 297, 300, 304, 307, 310, 314, 317, 321, 324, 327, 331, 334, 337, 343, 350, 356, 362, 369,
    375, 381, 387, 394, 400, 406, 412, 418, 424, 430, 436, 442, 448, 454, 460, 466, 472, 478, 484,
    490, 499, 507, 516, 525, 533, 542, 550, 559, 567, 576, 584, 592, 601, 609, 617, 625, 634, 644,
    655, 666, 676, 687, 698, 708, 718, 729, 739, 749, 759, 770, 782, 795, 807, 819, 831, 844, 856,
    868, 880, 891, 906, 920, 933, 947, 961, 975, 988, 1001, 1015, 1030, 1045, 1061, 1076, 1090,
    1105, 1120, 1137, 1153, 1170, 1186, 1202, 1218, 1236, 1253, 1271, 1288, 1306, 1323, 1342, 1361,
    1379, 1398, 1416, 1436, 1456, 1476, 1496, 1516, 1537, 1559, 1580, 1601, 1624, 1647, 1670, 1692,
    1717, 1741, 1766, 1791, 1817, 1844, 1871, 1900, 1929, 1958, 1990, 2021, 2054, 2088, 2123, 2159,
    2197, 2236, 2276, 2319, 2363, 2410, 2458, 2508, 2561, 2616, 2675, 2737, 2802, 2871, 2944, 3020,
    3102, 3188, 3280, 3375, 3478, 3586, 3702, 3823, 3953, 4089, 4236, 4394, 4559, 4737, 4929, 5130,
    5347,
];

const AC_QLOOKUP_10BIT: [i32; 256] = [
    4, 9, 11, 13, 16, 18, 21, 24, 27, 30, 33, 37, 40, 44, 48, 51, 55, 59, 63, 67, 71, 75, 79, 83,
    88, 92, 96, 100, 105, 109, 114, 118, 122, 127, 131, 136, 140, 145, 149, 154, 158, 163, 168,
    172, 177, 181, 186, 190, 195, 199, 204, 208, 213, 217, 222, 226, 231, 235, 240, 244, 249, 253,
    258, 262, 267, 271, 275, 280, 284, 289, 293, 297, 302, 306, 311, 315, 319, 324, 328, 332, 337,
    341, 345, 349, 354, 358, 362, 367, 371, 375, 379, 384, 388, 392, 396, 401, 409, 417, 425, 433,
    441, 449, 458, 466, 474, 482, 490, 498, 506, 514, 523, 531, 539, 547, 555, 563, 571, 579, 588,
    596, 604, 616, 628, 640, 652, 664, 676, 688, 700, 713, 725, 737, 749, 761, 773, 785, 797, 809,
    825, 841, 857, 873, 889, 905, 922, 938, 954, 970, 986, 1002, 1018, 1038, 1058, 1078, 1098,
    1118, 1138, 1158, 1178, 1198, 1218, 1242, 1266, 1290, 1314, 1338, 1362, 1386, 1411, 1435, 1463,
    1491, 1519, 1547, 1575, 1603, 1631, 1663, 1695, 1727, 1759, 1791, 1823, 1859, 1895, 1931, 1967,
    2003, 2039, 2079, 2119, 2159, 2199, 2239, 2283, 2327, 2371, 2415, 2459, 2507, 2555, 2603, 2651,
    2703, 2755, 2807, 2859, 2915, 2971, 3027, 3083, 3143, 3203, 3263, 3327, 3391, 3455, 3523, 3591,
    3659, 3731, 3803, 3876, 3952, 4028, 4104, 4184, 4264, 4348, 4432, 4516, 4604, 4692, 4784, 4876,
    4972, 5068, 5168, 5268, 5372, 5476, 5584, 5692, 5804, 5916, 6032, 6148, 6268, 6388, 6512, 6640,
    6768, 6900, 7036, 7172, 7312,
];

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
    if profile != 0 && profile != 2 {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let level = data[5];
    let packed = data[6];
    let bit_depth = packed >> 4;
    let chroma_subsampling = (packed >> 1) & 0x07;
    let full_range = (packed & 1) != 0;
    if (profile == 0 && bit_depth != 8) || (profile == 2 && bit_depth != 10) {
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
    } else if n >= 63 {
        0
    } else {
        x.saturating_add(1i64 << (n - 1)) >> n
    }
}

#[inline]
fn round2_i32(x: i32, n: u32) -> i32 {
    if n == 0 {
        x
    } else if n >= 31 {
        0
    } else {
        x.saturating_add(1i32 << (n - 1)) >> n
    }
}

#[inline]
fn clip1_bd(x: i32, bit_depth: u8) -> u16 {
    let max_val = (1i32 << bit_depth) - 1;
    x.clamp(0, max_val) as u16
}

#[inline]
fn clip1_bd_i64(x: i64, bit_depth: u8) -> u16 {
    let max_val = (1i64 << bit_depth) - 1;
    x.clamp(0, max_val) as u16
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
            max_bits: (data.len() as i64).saturating_mul(8).saturating_sub(8),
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
    bit_depth: u8,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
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

/// Pure-Rust VP9 Profile 0 (8-bit 4:2:0) and Profile 2 (10-bit 4:2:0) decoder state machine.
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
    bit_depth: u8,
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
    curr_y: Vec<u16>,
    curr_u: Vec<u16>,
    curr_v: Vec<u16>,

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
    /// Creates a new VP9 Profile 0/2 decoder with empty reference slots.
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
            bit_depth: 8,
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
        self.bit_depth = 8;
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
        if data.len() > MAX_VP9_PACKET_BYTES {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut out = Vec::new();
        for frame_bytes in parse_superframe(data).into_iter().take(8) {
            if let Some(frame) = self.decode_frame(frame_bytes)? {
                out.push(frame);
            }
        }
        Ok(out)
    }

    /// Decodes a single raw VP9 coded frame.
    pub fn decode_frame(&mut self, data: &[u8]) -> Result<Option<DecodedVideoFrame>, i32> {
        if data.is_empty() || data.len() > MAX_VP9_PACKET_BYTES {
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
        if profile != 0 && profile != 2 {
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

        // Snapshot mutable header/config state so a truncated or malformed frame
        // header never corrupts subsequent frames or allocates buffers prematurely.
        let saved_frame_type = self.frame_type;
        let saved_last_frame_type = self.last_frame_type;
        let saved_bit_depth = self.bit_depth;
        let saved_color_space = self.color_space;
        let saved_full_range = self.full_range;
        let saved_show_frame = self.show_frame;
        let saved_error_resilient = self.error_resilient_mode;
        let saved_frame_is_intra = self.frame_is_intra;
        let saved_refresh_flags = self.refresh_frame_flags;
        let saved_ref_frame_idx = self.ref_frame_idx;
        let saved_ref_sign_bias = self.ref_frame_sign_bias;
        let saved_allow_hp_mv = self.allow_high_precision_mv;
        let saved_interp_filter = self.interpolation_filter;
        let saved_refresh_ctx = self.refresh_frame_context;
        let saved_parallel_mode = self.frame_parallel_decoding_mode;
        let saved_frame_ctx_idx = self.frame_context_idx;
        let saved_sb64_cols = self.sb64_cols;

        let parse_hdr = (|| -> Result<(u32, u32, u32, usize, usize), i32> {
            self.last_frame_type = saved_frame_type;
            let frame_type = br.f(1)? as u8;
            self.frame_type = frame_type;
            self.show_frame = br.f(1)? != 0;
            self.error_resilient_mode = br.f(1)? != 0;

            let mut reset_frame_context = 0u32;
            let (target_w, target_h) = if frame_type == 0 {
                self.read_frame_sync(&mut br)?;
                self.read_color_config(profile, &mut br)?;
                let (w, h) = self.read_frame_size(&mut br)?;
                self.skip_render_size(&mut br)?;
                self.refresh_frame_flags = 0xFF;
                self.frame_is_intra = true;
                (w, h)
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
                    if profile > 0 {
                        self.read_color_config(profile, &mut br)?;
                    } else {
                        self.bit_depth = 8;
                        self.color_space = 1; // CS_BT_601
                        self.full_range = false;
                    }
                    self.refresh_frame_flags = br.f(8)? as u8;
                    let (w, h) = self.read_frame_size(&mut br)?;
                    self.skip_render_size(&mut br)?;
                    (w, h)
                } else {
                    let expected_bd = if profile == 2 { 10 } else { 8 };
                    if !self.has_decoded_frame || saved_bit_depth != expected_bd {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    self.refresh_frame_flags = br.f(8)? as u8;
                    for i in 0..3 {
                        self.ref_frame_idx[i] = br.f(3)? as usize;
                        self.ref_frame_sign_bias[LAST_FRAME + i] = br.f(1)? as u8;
                    }
                    let (w, h) = self.read_frame_size_with_refs(&mut br)?;
                    self.allow_high_precision_mv = br.f(1)? != 0;
                    self.interpolation_filter = if br.f(1)? != 0 {
                        SWITCHABLE
                    } else {
                        LITERAL_TO_TYPE[br.f(2)? as usize]
                    };
                    (w, h)
                }
            };

            if !self.error_resilient_mode {
                self.refresh_frame_context = br.f(1)? != 0;
                self.frame_parallel_decoding_mode = br.f(1)? != 0;
            } else {
                self.refresh_frame_context = false;
                self.frame_parallel_decoding_mode = true;
            }
            self.frame_context_idx = br.f(2)? as usize;

            let mi_cols_tmp = (target_w as usize + 7) >> 3;
            self.sb64_cols = (mi_cols_tmp + 7) >> 3;

            self.read_loop_filter_params(&mut br)?;
            self.read_quantization_params(&mut br)?;
            self.read_segmentation_params(&mut br)?;
            self.read_tile_info(&mut br)?;
            let header_size_in_bytes = br.f(16)? as usize;
            br.trailing_bits()?;

            let comp_start = br.byte_pos();
            let tile_start = comp_start
                .checked_add(header_size_in_bytes)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            if tile_start > data.len() || data[tile_start..].is_empty() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            Ok((
                target_w,
                target_h,
                reset_frame_context,
                comp_start,
                tile_start,
            ))
        })();

        let (target_w, target_h, reset_frame_context, comp_start, tile_start) = match parse_hdr {
            Ok(v) => v,
            Err(hr) => {
                self.frame_type = saved_frame_type;
                self.last_frame_type = saved_last_frame_type;
                self.bit_depth = saved_bit_depth;
                self.color_space = saved_color_space;
                self.full_range = saved_full_range;
                self.show_frame = saved_show_frame;
                self.error_resilient_mode = saved_error_resilient;
                self.frame_is_intra = saved_frame_is_intra;
                self.refresh_frame_flags = saved_refresh_flags;
                self.ref_frame_idx = saved_ref_frame_idx;
                self.ref_frame_sign_bias = saved_ref_sign_bias;
                self.allow_high_precision_mv = saved_allow_hp_mv;
                self.interpolation_filter = saved_interp_filter;
                self.refresh_frame_context = saved_refresh_ctx;
                self.frame_parallel_decoding_mode = saved_parallel_mode;
                self.frame_context_idx = saved_frame_ctx_idx;
                self.sb64_cols = saved_sb64_cols;
                return Err(hr);
            }
        };

        let mut hdr_bc = BoolDecoder::new(&data[comp_start..tile_start])?;
        let tile_data = &data[tile_start..];

        self.compute_image_size(target_w, target_h);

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

        // Load frame context probabilities and clear counters.
        self.probs
            .load_non_tx_skip_from(&self.contexts[self.frame_context_idx]);
        self.probs
            .load_tx_skip_from(&self.contexts[self.frame_context_idx]);
        self.counts.clear();

        // Parse compressed header.
        self.read_compressed_header(&mut hdr_bc);

        // Allocate/zero per-frame buffers.
        self.alloc_frame_buffers();

        // Decode tiles.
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
        if self.segmentation_enabled
            && self.segmentation_update_map
            && self.prev_segment_ids.len() == self.segment_ids.len()
        {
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

    fn read_color_config(&mut self, profile: u32, br: &mut BitReader<'_>) -> Result<(), i32> {
        if profile >= 2 {
            let ten_or_twelve_bit = br.f(1)?;
            if ten_or_twelve_bit != 0 {
                // 12-bit VP9 is unsupported.
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            self.bit_depth = 10;
        } else {
            self.bit_depth = 8;
        }
        let cs = br.f(3)? as u8;
        if cs == 7 {
            // CS_RGB is invalid for Profile 0 and Profile 2.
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
        if w == 0
            || h == 0
            || w > MAX_FRAME_WIDTH
            || h > MAX_FRAME_HEIGHT
            || u64::from(w).saturating_mul(u64::from(h)) > MAX_FRAME_PIXELS
        {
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

    fn read_frame_size_with_refs(&mut self, br: &mut BitReader<'_>) -> Result<(u32, u32), i32> {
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
        self.skip_render_size(br)?;
        Ok((w, h))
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
        if size_changed
            || self.prev_segment_ids.len() != mi_total
            || self.segment_ids.len() != mi_total
        {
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
        while min_log2 < 16 && (MAX_TILE_WIDTH_B64 << min_log2) < self.sb64_cols {
            min_log2 += 1;
        }
        let mut max_log2 = 1usize;
        while max_log2 < 16 && (self.sb64_cols >> max_log2) >= MIN_TILE_WIDTH_B64 {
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
                    if sz > data.len() - 4 {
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
        (delta[0].unsigned_abs() >> 3) < COMPANDED_MVREF_THRESH as u32
            && (delta[1].unsigned_abs() >> 3) < COMPANDED_MVREF_THRESH as u32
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
        self.mv[ref_list][0] = self.best_mv[ref_list][0].saturating_add(diff[0]);
        self.mv[ref_list][1] = self.best_mv[ref_list][1].saturating_add(diff[1]);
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

    fn read_coef(bc: &mut BoolDecoder<'_>, token: usize, bit_depth: u8) -> i32 {
        let (cat, num_extra, mut coef) = EXTRA_BITS[token];
        if token == DCT_VAL_CATEGORY6 && bit_depth > 8 {
            let extra_bd = (bit_depth - 8) as usize;
            for e in 0..extra_bd {
                let high_bit = bc.read_bool(255) as i32;
                coef += high_bit << (5 + bit_depth as usize - e);
            }
        }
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
                let coef = Self::read_coef(bc, token, self.bit_depth);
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
    fn plane_buf(&self, plane: usize) -> (&[u16], usize) {
        match plane {
            0 => (&self.curr_y, self.y_stride),
            1 => (&self.curr_u, self.uv_stride),
            _ => (&self.curr_v, self.uv_stride),
        }
    }

    #[inline]
    fn plane_buf_mut(&mut self, plane: usize) -> (&mut [u16], usize) {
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

        let bd = self.bit_depth;
        let half = 1i32 << (bd - 1);
        let mut above = [0i32; 65]; // index 0 = above[-1], index 1+i = above[i]
        let mut left = [0i32; 32];
        {
            let (buf, stride) = self.plane_buf(plane);
            for i in 0..size {
                above[1 + i] = if have_above {
                    buf[(y - 1) * stride + (x + i).min(max_x)] as i32
                } else {
                    half - 1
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
                half + 1
            } else {
                half - 1
            };
            for i in 0..size {
                left[i] = if have_left {
                    buf[(y + i).min(max_y) * stride + (x - 1)] as i32
                } else {
                    half + 1
                };
            }
        }

        let mut pred = [[0u16; 32]; 32];
        match mode {
            V_PRED => {
                for row in pred.iter_mut().take(size) {
                    for (j, cell) in row.iter_mut().enumerate().take(size) {
                        *cell = above[1 + j] as u16;
                    }
                }
            }
            H_PRED => {
                for (i, row) in pred.iter_mut().enumerate().take(size) {
                    let v = left[i] as u16;
                    row[..size].fill(v);
                }
            }
            D207_PRED => {
                for cell in pred[size - 1].iter_mut().take(size) {
                    *cell = left[size - 1] as u16;
                }
                for i in 0..size - 1 {
                    pred[i][0] = round2_i32(left[i] + left[i + 1], 1) as u16;
                }
                for i in 0..size - 2 {
                    pred[i][1] = round2_i32(left[i] + 2 * left[i + 1] + left[i + 2], 2) as u16;
                }
                pred[size - 2][1] = round2_i32(left[size - 2] + 3 * left[size - 1], 2) as u16;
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
                            ) as u16
                        } else {
                            above[2 * size] as u16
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
                            ) as u16
                        } else {
                            round2_i32(above[1 + base] + above[1 + base + 1], 1) as u16
                        };
                    }
                }
            }
            D117_PRED => {
                for j in 0..size {
                    pred[0][j] = round2_i32(above[j] + above[1 + j], 1) as u16;
                }
                pred[1][0] = round2_i32(left[0] + 2 * above[0] + above[1], 2) as u16;
                for j in 1..size {
                    pred[1][j] = round2_i32(above[j - 1] + 2 * above[j] + above[1 + j], 2) as u16;
                }
                pred[2][0] = round2_i32(above[0] + 2 * left[0] + left[1], 2) as u16;
                for i in 3..size {
                    pred[i][0] = round2_i32(left[i - 3] + 2 * left[i - 2] + left[i - 1], 2) as u16;
                }
                for i in 2..size {
                    for j in 1..size {
                        pred[i][j] = pred[i - 2][j - 1];
                    }
                }
            }
            D135_PRED => {
                pred[0][0] = round2_i32(left[0] + 2 * above[0] + above[1], 2) as u16;
                for j in 1..size {
                    pred[0][j] = round2_i32(above[j - 1] + 2 * above[j] + above[1 + j], 2) as u16;
                }
                pred[1][0] = round2_i32(above[0] + 2 * left[0] + left[1], 2) as u16;
                for i in 2..size {
                    pred[i][0] = round2_i32(left[i - 2] + 2 * left[i - 1] + left[i], 2) as u16;
                }
                for i in 1..size {
                    for j in 1..size {
                        pred[i][j] = pred[i - 1][j - 1];
                    }
                }
            }
            D153_PRED => {
                pred[0][0] = round2_i32(left[0] + above[0], 1) as u16;
                for i in 1..size {
                    pred[i][0] = round2_i32(left[i - 1] + left[i], 1) as u16;
                }
                pred[0][1] = round2_i32(left[0] + 2 * above[0] + above[1], 2) as u16;
                pred[1][1] = round2_i32(above[0] + 2 * left[0] + left[1], 2) as u16;
                for i in 2..size {
                    pred[i][1] = round2_i32(left[i - 2] + 2 * left[i - 1] + left[i], 2) as u16;
                }
                for j in 2..size {
                    pred[0][j] = round2_i32(above[j - 2] + 2 * above[j - 1] + above[j], 2) as u16;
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
                        pred[i][j] = clip1_bd(above[1 + j] + left[i] - top_left, bd);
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
                    ((sum + size as i32) >> (log2_size + 1)) as u16
                } else if have_left {
                    let sum: i32 = left.iter().take(size).sum();
                    ((sum + (1i32 << (log2_size - 1))) >> log2_size) as u16
                } else if have_above {
                    let sum: i32 = above[1..1 + size].iter().sum();
                    ((sum + (1i32 << (log2_size - 1))) >> log2_size) as u16
                } else {
                    half as u16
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
        if w == 0 || h == 0 {
            return Ok(());
        }
        let bd = self.bit_depth;
        let is_compound = self.ref_frame[1] != NONE_FRAME && self.ref_frame[1] != INTRA_FRAME;
        let n_refs = usize::from(is_compound) + 1;
        let mut preds: [Vec<u16>; 2] = [Vec::new(), Vec::new()];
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
        let fw = i64::from(self.frame_width);
        let fh = i64::from(self.frame_height);
        if fw <= 0 || fh <= 0 || self.block_interp_filter >= SUBPEL_FILTERS.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let filt = &SUBPEL_FILTERS[self.block_interp_filter];

        for (rl, dst_pred) in preds.iter_mut().enumerate().take(n_refs) {
            let mv = if plane == 0 || self.mi_size >= BLOCK_8X8 {
                self.block_mvs[rl][block_idx]
            } else {
                [
                    round_mv_comp_q4(
                        self.block_mvs[rl][0][0]
                            .saturating_add(self.block_mvs[rl][1][0])
                            .saturating_add(self.block_mvs[rl][2][0])
                            .saturating_add(self.block_mvs[rl][3][0]),
                    ),
                    round_mv_comp_q4(
                        self.block_mvs[rl][0][1]
                            .saturating_add(self.block_mvs[rl][1][1])
                            .saturating_add(self.block_mvs[rl][2][1])
                            .saturating_add(self.block_mvs[rl][3][1]),
                    ),
                ]
            };
            let clamped = [
                clip3(
                    mb_top - spel_top,
                    mb_bot + spel_bot,
                    (mv[0].saturating_mul(2)) >> sub,
                ),
                clip3(
                    mb_left - spel_left,
                    mb_right + spel_right,
                    (mv[1].saturating_mul(2)) >> sub,
                ),
            ];
            let Some(ref_slot_offset) = self.ref_frame[rl].checked_sub(LAST_FRAME) else {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            };
            if ref_slot_offset >= self.ref_frame_idx.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let ref_idx = self.ref_frame_idx[ref_slot_offset];
            let slot = self.refs[ref_idx]
                .as_ref()
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            if slot.bit_depth != bd || slot.width == 0 || slot.height == 0 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let rw = i64::from(slot.width);
            let rh = i64::from(slot.height);
            // VP9 Spec Section 6.2.4 valid reference scaling range: [1/16, 2]
            if rw > fw.saturating_mul(16)
                || rh > fh.saturating_mul(16)
                || fw > rw.saturating_mul(2)
                || fh > rh.saturating_mul(2)
            {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let x_scale = (rw << REF_SCALE_SHIFT) / fw;
            let y_scale = (rh << REF_SCALE_SHIFT) / fh;
            let base_x = ((x as i64) * x_scale) >> REF_SCALE_SHIFT;
            let base_y = ((y as i64) * y_scale) >> REF_SCALE_SHIFT;
            let luma_x = (x as i64) << sub;
            let luma_y = (y as i64) << sub;
            let frac_x = ((16 * luma_x * x_scale) >> REF_SCALE_SHIFT) & i64::from(SUBPEL_MASK);
            let frac_y = ((16 * luma_y * y_scale) >> REF_SCALE_SHIFT) & i64::from(SUBPEL_MASK);
            let dx = ((i64::from(clamped[1]) * x_scale) >> REF_SCALE_SHIFT) + frac_x;
            let dy = ((i64::from(clamped[0]) * y_scale) >> REF_SCALE_SHIFT) + frac_y;
            let step_x = (16 * x_scale) >> REF_SCALE_SHIFT;
            let step_y = (16 * y_scale) >> REF_SCALE_SHIFT;
            let start_x = (base_x << SUBPEL_BITS) + dx;
            let start_y = (base_y << SUBPEL_BITS) + dy;

            let ref_plane = match plane {
                0 => &slot.y,
                1 => &slot.u,
                _ => &slot.v,
            };
            let ref_w = ((rw + sub as i64) >> sub) as i32;
            let ref_h = ((rh + sub as i64) >> sub) as i32;
            if ref_w <= 0
                || ref_h <= 0
                || ref_plane.len() < (ref_h as usize).saturating_mul(ref_w as usize)
            {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let last_x = ref_w - 1;
            let last_y = ref_h - 1;
            let inter_h = (((h as i64 - 1) * step_y + 15) >> 4) + 8;
            if !(8..=2048).contains(&inter_h) {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let inter_h = inter_h as i32;

            let mut intermediate = vec![0u16; (inter_h as usize) * w];
            let base_iy =
                (start_y >> 4).clamp(i64::from(i32::MIN + 1024), i64::from(i32::MAX - 1024)) as i32;
            for r in 0..inter_h {
                let ry = clip3(0, last_y, base_iy + r - 3) as usize * ref_w as usize;
                let row_dst = (r as usize) * w;
                for c in 0..w {
                    let p = start_x + step_x * c as i64;
                    let phase = (p & 15) as usize;
                    let px_q0 =
                        (p >> 4).clamp(i64::from(i32::MIN + 16), i64::from(i32::MAX - 16)) as i32;
                    if phase == 0 {
                        let rx = clip3(0, last_x, px_q0) as usize;
                        intermediate[row_dst + c] = ref_plane[ry + rx];
                    } else {
                        let taps = &filt[phase];
                        let px = px_q0 - 3;
                        let mut s = 0i32;
                        for (t, &tap) in taps.iter().enumerate() {
                            let rx = clip3(0, last_x, px + t as i32) as usize;
                            s += tap * ref_plane[ry + rx] as i32;
                        }
                        intermediate[row_dst + c] = clip1_bd(round2_i32(s, 7), bd);
                    }
                }
            }

            let mut pred = vec![0u16; h * w];
            let fy = start_y & 15;
            for r in 0..h {
                let p = fy + step_y * r as i64;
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
                        pred[dst + c] = clip1_bd(round2_i32(s, 7), bd);
                    }
                }
            }
            *dst_pred = pred;
        }

        let (buf, stride) = self.plane_buf_mut(plane);
        for r in 0..h {
            let dst_off = (y + r).saturating_mul(stride).saturating_add(x);
            if dst_off.saturating_add(w) > buf.len() {
                break;
            }
            let src_off = r * w;
            if is_compound {
                for c in 0..w {
                    buf[dst_off + c] =
                        ((preds[0][src_off + c] as u32 + preds[1][src_off + c] as u32 + 1) >> 1)
                            as u16;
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
        let bd = self.bit_depth;
        let dc_idx = (qi
            + if plane == 0 {
                self.delta_q_y_dc
            } else {
                self.delta_q_uv_dc
            })
        .clamp(0, 255) as usize;
        let ac_idx = (qi + if plane == 0 { 0 } else { self.delta_q_uv_ac }).clamp(0, 255) as usize;
        let (dc_q, ac_q) = if bd == 10 {
            (DC_QLOOKUP_10BIT[dc_idx], AC_QLOOKUP_10BIT[ac_idx])
        } else {
            (DC_QLOOKUP_8BIT[dc_idx], AC_QLOOKUP_8BIT[ac_idx])
        };

        let mut dq = [0i64; 1024];
        for (i, d) in dq.iter_mut().enumerate().take(n0 * n0) {
            let q = if i == 0 { dc_q } else { ac_q };
            *d = (self.tokens[i] as i64 * q as i64) / dq_denom as i64;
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
                let s = buf[row_off + j] as i64 + dq[i * n0 + j];
                buf[row_off + j] = clip1_bd_i64(s, bd);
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
                                let bd = self.bit_depth;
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
                                    bd,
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
                        bit_depth: self.bit_depth,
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
        let (full_range, mc) = self.resolve_color(self.color_space, self.full_range);
        if self.bit_depth > 8 {
            let mut y16 = Vec::with_capacity(w * h);
            for r in 0..h {
                y16.extend_from_slice(&self.curr_y[r * self.y_stride..r * self.y_stride + w]);
            }
            let mut u16 = Vec::with_capacity(cw * ch);
            let mut v16 = Vec::with_capacity(cw * ch);
            for r in 0..ch {
                u16.extend_from_slice(&self.curr_u[r * self.uv_stride..r * self.uv_stride + cw]);
                v16.extend_from_slice(&self.curr_v[r * self.uv_stride..r * self.uv_stride + cw]);
            }
            return DecodedVideoFrame::from_10bit(
                self.frame_width,
                self.frame_height,
                y16,
                u16,
                v16,
                full_range,
                mc,
            );
        }
        let mut y = Vec::with_capacity(w * h);
        for r in 0..h {
            y.extend(
                self.curr_y[r * self.y_stride..r * self.y_stride + w]
                    .iter()
                    .map(|&s| s as u8),
            );
        }
        let mut u = Vec::with_capacity(cw * ch);
        let mut v = Vec::with_capacity(cw * ch);
        for r in 0..ch {
            u.extend(
                self.curr_u[r * self.uv_stride..r * self.uv_stride + cw]
                    .iter()
                    .map(|&s| s as u8),
            );
            v.extend(
                self.curr_v[r * self.uv_stride..r * self.uv_stride + cw]
                    .iter()
                    .map(|&s| s as u8),
            );
        }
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
        if slot.bit_depth > 8 {
            return DecodedVideoFrame::from_10bit(
                slot.width,
                slot.height,
                slot.y.clone(),
                slot.u.clone(),
                slot.v.clone(),
                full_range,
                mc,
            );
        }
        DecodedVideoFrame {
            width: slot.width,
            height: slot.height,
            y: slot.y.iter().map(|&s| s as u8).collect(),
            u: slot.u.iter().map(|&s| s as u8).collect(),
            v: slot.v.iter().map(|&s| s as u8).collect(),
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
fn filter4_clamp_bd(v: i32, bit_depth: u8) -> i32 {
    let hi = (1i32 << (bit_depth - 1)) - 1;
    let lo = -(1i32 << (bit_depth - 1));
    v.clamp(lo, hi)
}

#[allow(clippy::too_many_arguments)]
fn filter_sample(
    buf: &mut [u16],
    stride: isize,
    x: isize,
    y: isize,
    dx: isize,
    dy: isize,
    limit: i32,
    blimit: i32,
    thresh: i32,
    filter_size: usize,
    bit_depth: u8,
) {
    let bd_shift = (bit_depth - 8) as u32;
    let limit_bd = limit << bd_shift;
    let blimit_bd = blimit << bd_shift;
    let thresh_bd = thresh << bd_shift;
    let flat_thresh = 1i32 << bd_shift;
    let mid = 0x80i32 << bd_shift;

    let idx = |off: isize| -> usize { ((y + off * dy) * stride + (x + off * dx)) as usize };
    let q0 = buf[idx(0)] as i32;
    let q1 = buf[idx(1)] as i32;
    let q2 = buf[idx(2)] as i32;
    let q3 = buf[idx(3)] as i32;
    let p0 = buf[idx(-1)] as i32;
    let p1 = buf[idx(-2)] as i32;
    let p2 = buf[idx(-3)] as i32;
    let p3 = buf[idx(-4)] as i32;

    let filter_mask = (p3 - p2).abs() <= limit_bd
        && (p2 - p1).abs() <= limit_bd
        && (p1 - p0).abs() <= limit_bd
        && (q1 - q0).abs() <= limit_bd
        && (q2 - q1).abs() <= limit_bd
        && (q3 - q2).abs() <= limit_bd
        && ((p0 - q0).abs() * 2 + (p1 - q1).abs() / 2) <= blimit_bd;
    if !filter_mask {
        return;
    }

    let flat_mask = filter_size >= TX_8X8
        && (p1 - p0).abs() <= flat_thresh
        && (q1 - q0).abs() <= flat_thresh
        && (p2 - p0).abs() <= flat_thresh
        && (q2 - q0).abs() <= flat_thresh
        && (p3 - p0).abs() <= flat_thresh
        && (q3 - q0).abs() <= flat_thresh;

    if filter_size == TX_4X4 || !flat_mask {
        let hev = (p1 - p0).abs() > thresh_bd || (q1 - q0).abs() > thresh_bd;
        let ps1 = p1 - mid;
        let ps0 = p0 - mid;
        let qs0 = q0 - mid;
        let qs1 = q1 - mid;
        let mut f = if hev {
            filter4_clamp_bd(ps1 - qs1, bit_depth)
        } else {
            0
        };
        f = filter4_clamp_bd(f + 3 * (qs0 - ps0), bit_depth);
        let f1 = filter4_clamp_bd(f + 4, bit_depth) >> 3;
        let f2 = filter4_clamp_bd(f + 3, bit_depth) >> 3;
        buf[idx(0)] = (filter4_clamp_bd(qs0 - f1, bit_depth) + mid) as u16;
        buf[idx(-1)] = (filter4_clamp_bd(ps0 + f2, bit_depth) + mid) as u16;
        if !hev {
            let f_outer = round2_i32(f1, 1);
            buf[idx(1)] = (filter4_clamp_bd(qs1 - f_outer, bit_depth) + mid) as u16;
            buf[idx(-2)] = (filter4_clamp_bd(ps1 + f_outer, bit_depth) + mid) as u16;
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
        (p7 - p0).abs() <= flat_thresh
            && (q7 - q0).abs() <= flat_thresh
            && (p6 - p0).abs() <= flat_thresh
            && (q6 - q0).abs() <= flat_thresh
            && (p5 - p0).abs() <= flat_thresh
            && (q5 - q0).abs() <= flat_thresh
            && (p4 - p0).abs() <= flat_thresh
            && (q4 - q0).abs() <= flat_thresh
    } else {
        false
    };

    let log2_sz: u32 = if filter_size == TX_8X8 || !flat_mask2 {
        3
    } else {
        4
    };
    let n: isize = (1 << (log2_sz - 1)) - 1;
    let mut out = [0u16; 16];
    for i in -n..n {
        let mut sum = buf[idx(i)] as i32;
        for j in -n..=n {
            let p = (i + j).clamp(-(n + 1), n);
            sum += buf[idx(p)] as i32;
        }
        out[(i + n) as usize] = round2_i32(sum, log2_sz) as u16;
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

    pub(crate) const VP9_10_IP_HASHES: [u64; 6] = [
        0xde6d_efdd_0a76_32d0,
        0x7791_9e16_0781_5f4a,
        0x4bfd_c62e_7436_e678,
        0x554e_88f9_67fc_7511,
        0x8032_033d_c25d_c493,
        0x02be_63b6_68b4_e0c6,
    ];
    const VP9_10_ALTREF_HASHES: [u64; 8] = [
        0x3f54_a67d_dae0_afc4,
        0xb4b8_f5c9_a054_5500,
        0xb4b8_f5c9_a054_5500,
        0xea97_75d3_cdab_ab0a,
        0x2591_bf60_2a67_1613,
        0x42cb_3250_ce11_0009,
        0x3317_94ac_9bcf_4836,
        0xb629_4d06_ade0_8b11,
    ];
    const VP9_10_GRAD_LOSSLESS_HASHES: [u64; 2] = [0xb0c5_134b_c836_0108, 0x8f8b_748d_9283_1fca];

    pub(crate) const VP9_10_IP_IVF_HEX: &str = concat!(
        "444b49460000200056503930400040001e0000000100000006000000000000002608000000000000000000009249",
        "83420001f801fb021c120e0c180002c87cbfb3df85f8fe36efe8de8b76fa6f55e93d67aae91e93767abc59e9fa31",
        "375f6ff9feebe97ad7fe41d977d72a9c1b87de3de9ba37d6fde13bf77a6e8bbbc1b7d283e07be169a38a1c73acdf",
        "57d133261defe19bb002ce40007fc27cceab709ace26c92b6c8c40f917a18ca893eee1e164597ad91003d3ff639d",
        "ef1244968a57039787b7875b4c0e179358ed98bade99b5942b9ce85767debf907afde0e5a9b1854233cd742a196c",
        "9dbf5b9a4c4c3e48037207a82993fba8556fa41c72fdc83f24805b4e5278cd4b55143961af5f54cc08e5ff3cdc97",
        "bfcdd3f352cbbfe71b0863cb0cf50857dfae6db6355199cb5c8d00353da397284a28668bf80a2aeaf256e3c17a1d",
        "ef8bc71a6f0bcf1ea693596770d0773554b8b33a44de586bfd2a27997fe92e1525fb52eaf118bc537abccb367066",
        "6d3f1ba63c4d77196a324d4d6c8a0cbc18bedee40a6ed5504c6dbd4e36e898f91e43d5103c10e4205f114246a28c",
        "836f4230edafd1edf6654dcd6abbd791451f11ed85af0b8e2e85fe90b71afc17ffa33c09d7f1daee797ae74ba05c",
        "d999adf63da1db5f4d0366cc1adbee6c7f5229fd79d7fce9a9d55c14a8f75e6b7510b68954d307f4dd13538bff99",
        "395dc28cd60cea15b2ece3dedc4851180b46fab0c9511d96c583702dcf355c07f891fb2f5918796be6ec81dfcf05",
        "43e83badd4b2552d9e18ad6eb3e75e022a75265fd1d7698cb39355b1ce812e36d8a1dac35bf79bf7d4ec19ada02c",
        "f54f61ace8c7491a500977235ba670797807ff3184c78c4ee5b79eeba6dbb2b6c4e51455c6f910df152bbcdc746b",
        "52a6c0211a0cab4605a3cdda91767687134ccc014e3ef173fb2093e1d05f14f4245b9f8b59c8551871998ff8f321",
        "ddc824074161f09cad5d9ebbadd6c7d000794338cf6fd985ea98d32fe6004800b21b61cd61650bd4eff3ddd2f78c",
        "59cc22b31d0ca66a60dbe92e6a2ce667991e45b7e74efaa88d7e41cd761934ca5332cdb4fa2bc638337b1f977ad0",
        "1fe18ca8a259e0ec611be05df499e1034b5dc9cbfe3c976d75837417597eb732f1bc7ad5c55eb4e96f101bbcd322",
        "7ffef26ffe22611930dc02934a1794dda6a006941d5e20a60b653003d9a2c9dde6df914449fd970b06c76856bbdf",
        "90bc17bf7859f6459c1d7f73f8123b618495501b7b980195c9c0338847e07b35b3056458c313203eb7a31771921e",
        "e631446a4b51905132c6c4b10db16e5da351ec9d63806173c2c1eed18026e38e48344efdb9b7f791d948e3477c69",
        "e28290f1f9cbabaddf80b72fd6b9c2a5eae1c5c3783f63703d1336d0b18ca09f919f4ce7e43df1b84ce5ab700ce5",
        "795747a9652f88d1e988b6840e62f558edb26baa6b114c61df957cf95dde5cbe443b723de019cf03b2ddf43f798f",
        "0fbfc045e40621d7e0ece2477135ab8bf68b5ea5aa812e099665b29b965c2464c20c177df53ef446a67076d0372e",
        "022db1fe5261813fbbe8ae2c6a75ed3f148f9a0e3a4cc1376cca3cf9eff4bef97521a3709448002b383a3d2e0ee7",
        "16402cf02bd1938fa1d5dff2a722df8768044bcec86b297dd7be9a435fbb0dcadbbb1ff02d2953a93dc83d85517c",
        "599f0db55c89ad13d3e64f15c50ce278b3cf869328377e407bbf2be0ddb14fd7f237804d8d88fd34d48ffeac43ad",
        "95fbc9d7cb8abb1eaa83710c683a5ab5223d1701571d70fc4a1c8bcd144a36449f82bf35325d34258d4f3fea4ac4",
        "9913a5313354239ea8900bb75e8e4d3c551ae20880c622e1e11ef011f270ad144d5b67b621e92bb78b8a22757ddd",
        "79372432de5fe63cece3653e1bd5b57d848239eddfb1a4ba3739ea54a383cfe1b30a76f3c224d0bcc475dffef550",
        "688b0b14f3b14e859236af19ea969099b260ed83c2f7b714e219129d5136f2221347c137cd3c1b0fb5cc0867d33d",
        "87618a96b40991c82d87941276c65ebf4a161d6ab68cbcbc364b3be3126debca76fec297be6b04900953976de996",
        "d5fc320fd86946f1ddbbfa79962619252afed0c3f7137dad27d404f6f70f4195530eaa5703d7fd67eaaa47441cac",
        "5cae4daebffac2060363a75c2b1aeb5fa608f3ff16d535fec2d5a3edd3075ba9d9adb2c332489c2276b851c9c013",
        "378d9ea9a6f138c08a7b17171c6761ab4ea6b23ad98d342209832e174b0daa6e905096c203fe435ad9e761ff91e0",
        "e8d9f2fffd8a234f3883539721c0c9faef76fd7ed60b08e720818a928c254a9f94d71aee629696ffc57756e7be83",
        "dd97c475bdf98df3c3b24620bc868e8a730878575a392413b10369c20751737a9d61577cb410c8128adfb000d61a",
        "dc5814f170f2dae97fedf3957a6d76cbdd7924fbc8f2812180a7616f3701b5fd4e2d59eca3196cb3dcf7e728deb4",
        "785712bfed8b98d330e999857d976af463e741daeb29794cab0bd0767ad6e6f334e3d84a48d3d4d340d1595352f0",
        "d04b85413e22c0e93da1b8d57db72bf45e513761894980faa7683e6081698adca906c9b13dbbb83e1069d22b50ab",
        "52d2a199134e3e21634c7b9266b4b29c292229c5e1b57c01751fb37702777b5e9e4bd736d12467de2a2a0a8646da",
        "b002eb386a0a74b581b4f4821109b739ff26566c19a4791135aa9da533b99b65c2ab7252918ff3367736a773b7df",
        "1babe627fa97b747d561c7c816968d17356638bdc620e22c17967db360ff4eb27163d75f9a69fd140bb7dfd07486",
        "fca5166346092e61bac517ae0adfca28ab28045f6a2c1d6ef850d273b93995eb020ab50845a9844bcfe4709c6410",
        "e04320749ce1fe321e1e98bfe2cbeb12774bca996712a7dd6178e9b44be9d487f5dd49a4e58837b895644450e3b5",
        "47fb632fe8bd76f4a8476f585b8fe0985198b96ff10f995fd18df3d1f6146069df2d0c1f2007ea4ac2ce34767b1f",
        "135dee7f820a1e1cd8f730428b8037010000010000000000000096004092f0512800001470cd8000007f3cfff345",
        "746c1a89a06d18ba13114a156e9aa667980c673206e5d652877eb7abdcdd2b08abef0d5b4600d106b1968e8fe6c7",
        "1e195b6310aa709ceef00de1972a947523a29f432dbe94fa1383610666e5d64a577e22f7e84710e245af15eabf6b",
        "30845227f695ce1495b4bbe511dbc7050bc5defad20e4b644d3f3516378fd1d79daf8f75226ce2b1a6f058f625f2",
        "c0148f6e14fc03efd990d47cb9233572739d50b3b3444c144e697d8e172351a4ab41a9f37035902ed17927eb98f3",
        "f59c94e62fc1eaa38d7b43dc546c752ff8afd42b3273b6bc05a1122ce9b9686ce10131874958e6402332e5952e05",
        "2715f6811878d32e79b5100fadb8a0b723fe72f7caa4a9d656f385b746cec2724f3f7876ec6c8af23dddaaaaeb3b",
        "5fc81e1c5168f3731c69b188674d005c010000020000000000000096004092f0412280000c7000007f80c2e78c3d",
        "51574cd088ce51bf3001c5a17534f4b7fbf8269cc54c9e3af6e081c4ab3a3830b7e273aa237936a7d5e987d18704",
        "e9a9aede7460fdd3ca04130277a0278c6443118ccd7df5faa31e864492e1f832d81e952498144bb5a5459d35930d",
        "8938e43939db4a8fd17b42ba291bdb8dfd061b079303615cd5996ac7a02c43ea90b7b4edef71c3822d4d9dfe0604",
        "fd78321c3755176e5548ddcd65475c5f0031b350217afdfa50a77114b24b5157bdc1be1289dcaffe88eb09a54b7f",
        "450867f01519376d9d9792de26fbf141fe32957c4f5ab0d488f2020040dda2b34c96f0cd66c482822b7c8840bfc0",
        "3162d80cd919c54359088fc1ac0f0985829d438cb79e93e80e961dc02427f5b0b8842b8e2eeee1c1fc06ee795cd9",
        "c8c610939bc43a3679aa054d0b59d994d4304c5586a8eeede01a2da5e26bb07b7c50f8af398bc163d5f16ce94e19",
        "27f1437c9f8200f8000000030000000000000096004092f0612800002476861ff5c0982000007fb10d88be1a5b62",
        "ff9f938926f8c0c4c3b632f4eec742988f74d0ed5c4ee5ea39fdf6c53fc4288115f58cd169df37331af47aa59856",
        "1d10d630ef9f5dcd0a10fafcacbf79780c6e54ef1ca900d1e127f946323b9701c73fedbeea51da7a6f6524625a95",
        "5bf99dcf37e847a0ebcc37e7b13ce7c52cacdf288d37d68fca25239d579191de02bfcad5c82623da9852241dc235",
        "25efc9e070711673e4a0cc1017a8bbfc385474e36b9ac084027ca04022d6d6eb8d9f235dd11c826ca5b05a64d6df",
        "214915420e8216a4a70350ff0ddbf9cebe5afd290e9eb206b50f3edb600393ecd1d0df1500eb0100000400000000",
        "00000096004092f0311d000040776b6f7ef34400f876b00ee6377e00007fa68eee31bb80624c2d5f1f3a95ef1631",
        "d27ee3a7f73a9760e7ae2a91a09c8b4eae5e337e4fe2976ff8d4a6df01e6544fd01b641742747f8967cfb66eae63",
        "07211b206539d142e16c4f39fb625d8d9e874e4b29884a4a5c20bf5bbda51cc701410d6cf9de1ea43026a0fe3a8f",
        "cc22741d6d047296d8a6d681ab30054fb4c257d81b16b748910be0ac6097a458a003a1f1307d552d929c0b7396a7",
        "17df2bd3743174e03636e2d884d01b69cef44052ba16a90844255a1781b3c02c8197bbb1341a43db3ffbfadfa8ad",
        "426ae99b6d46f645c4e599e2e797f09db31ba0edb6fdec8d68ad1f3e1c3e8075ecd1d6649232aa0532fa09dd2d4c",
        "d4edbfff14d5337bf3d6ac0f16546b0a9a12033455c99eaa6ef0c73f66d700d2c2b8ddbce34fa4fe02349f1b591c",
        "82d3a71fa95ed09049a9ecef68feb4cba8d6d21de851b743ed4dc822da653373c8ec236e56e9a1cb571f211b8d27",
        "1dc183ef1cb9f7ac54a54d8fb84e3931f000a0aa0e25a2cb9b8ec6bb372595fb02235a451fb532be91dbd229affe",
        "02c69fd63fc7e52bb1e0fc65efa42a90967955229c2a40540473b29bba0e4668b4ef62439d9c384911f6f4f4ba78",
        "471250faa05c87c27324a2d0636583baa27dae0888e93d1600c06ca3af1934674d005b0100000500000000000000",
        "960040929c184a0000097a6d00bfc0123f80007da682dad7678a9b8f61ffb656da063c33e182f7c22fea95f2dab0",
        "4cfd87fbd6cfabb0d861a1dbc5b2eca08e073f92036fbe806c19911e828c48fd3c34772cc4ba744dd2057f1c3984",
        "83bc34c2b8fdb842adb099658ab8528e140c2740cffe3a9c4d035110c0885498ca704948305334e11873f4075dae",
        "a223fab15e50182c3a61f93e2564c95fbe272c87accaf2cecba35d2989b7fcbb3fe65ecda40b99bed2c2dc706d16",
        "c8626647dccd03897680bb79b2d73190656187003ce6cfab6cbed08a7cf7e888f5980553b6aee1f5ecf66a252147",
        "e3038a89d38c39da2dc2abdab23b60960dacef60ee279a90054262b3520863057e28500679b3d43867999194a619",
        "06c2ebd51384371cb329275d16d77159fe75e8b4d74a96f09f9a496bfe5dafa376bd54021bab519b25f668db70e6",
        "d8ba68fb70ba236550ba3887fdd7fd05d0e8861a651fe27000",
    );
    const VP9_10_ALTREF_IVF_HEX: &str = concat!(
        "444b49460000200056503930420032001e0000000100000008000000000000007905000000000000000000009249",
        "8342000208018b021c120e0c1a0002287cbfebdf33e9b477a8f45b9fd8bd57a4f61ddde9aea931af06f271ffa0f6",
        "0f57bbfd7fa8d19eafd37a2f55d2fd5fa6d1fea2ebbbc99c79d3ec0de2f62e9da45eb7d60000007fd22bd4e704d6",
        "dffee11c49c19fb28c7fb61aad70ffad93a537c9666ae1d81f22a73d3b68746b6553a7d9c7073a5c8bb0251ce340",
        "dae42a7b593c18eb6ffdce8eaf281d7cedba188a8204bc70b16d577c1c4dcef75255af29dca6ba81ac836436c217",
        "0e4cfd61424f6bdeec4ad354a5ffb3b7b0da1cf1da2da334c6d1d4c9732d73bf8b2697cb0a9e933ba21c0f2995d7",
        "bf9cc145bfc32b6b623cbf2079b766f1b17a358fd4f3caa8dde8deede1fd356e63f3f5ff6e7f17b480799c7ede98",
        "254c01df9fc87db40fad8878c9f88f1a682f8863411feca00f6c216672f0e393ebd06fc5509bbcb7d6682c688e16",
        "635e9c296d350d0e91f159ab490e7d56f9e3f39288d9477183333ccf911fd52d6a2633e1ab94ae359487e2cea9eb",
        "423eb5b67bb3061ed1b23d9ee126e9a64633ffd6c83e5fcdcb7984955178c25fbf7eaf535108a9e0b81c6e81abdb",
        "dab77f55fabae73cfc03215dab0e570578758b4a3ddfe5b43d2d6e2598eaf8e4b4cb64cf2db326a0d80d7c409e9f",
        "d6dd512cfb3667e9e3d75c83d495bc2181e1efca93952f5cde0d11a808fec8a4da8e48c79561f834f93f3f6045f0",
        "73a5bd2544c54b085b6bbf30ab87a73a249f6e7907c9d972bf685d3d2579ea7d2b7c1c8c5895b6639fc32285d43a",
        "a2e25b9f925b766901ccb78e195bcade4c335595b7ca7fba1d1d5e840d0bd5b07fc47d6b44dd4e16e48e6d053ccf",
        "fe8bbbfbcbbdef9aebc86405caac9297de0558b3ff6412d69ffea88dc7b07e41120cf5716613f7d87dc26461fdf7",
        "6756b8d80b1046d797fe3994b02ac1b168c68f8c899f75fd406d016a53b3977e9eb58291ef07a8863cebfe044468",
        "8369e3e3dc97e5fc2829111df3e33ae3e2ed0582abe7bcf87db37360b0b7455075da385717c093166b9bf31d3c3d",
        "2f13fbe24429dcde6613003f2dab56daddfb601d3b5f32b74ee74a8bf13d31689faf6ae595fccf4afab1fad595bb",
        "d50c8a5444de07504c6fa9f7cd11f78592197aeb1d92a61def3f16f6ef1ff8c4d8e24774cab815816d132762fff7",
        "588bfa89f9b57e47213d32105d5915864d8d9f8e7977a34d902d9efcdf16047f48a7a3d1e1d2ffe52f7dae780f43",
        "0668b7fa5a247eac9e3c64ee55dbcefb291615a2cd3ad155ae04a88aca079a06e68958ead5b349c1fb7fdf39d073",
        "e7c5f8a5723d83264995113ffe8b685cd1e41fbac8d237fff6b37044e51169446e4e68105c9d873efef7de458289",
        "be99d445cb45301341d1490d7b56d71d8db7e9de5383b7782a29b13e8f06a370308d9ffae86aef9c489ea296cbb5",
        "fd4e883a4ec6b2c3e1820c037c7e6fc6ca4dd34570556e2372861e4925a1b570ffffe5eafe4b2ff05cda374dee26",
        "4b9b9325c5e4c081ec4ffed68f427d703c8666f81ad37ebe1940bfbf781dc2bf33ceec9a2f407952a1482ea39d0c",
        "ed5f09dc0017b42a9351400c752c1532a044d0bff092f23efffcfeb42687f3ee50b9d2ad6aecfa21a9e52cd1d5d6",
        "13f9a6569fdc9a584a0ee31db4ca16d266f2f1ec266a34ca209cb1e950cca02a2d062d029ce92fcafeb10d5f695d",
        "5fcde875915d02c7f1e2523bf70f185a2d22b247e51ea861f490c956df590386faee763880ad58003378f18c2f5f",
        "ad1ca25ffdbf2a0222e4e75e09048eeb2497547abf26434f13dde8e71265271952f3fefe8777f4c502f17060e88c",
        "5ad3bf531985886ee7271fef68dcbdfa2da5d00891396a019dbcc4befc6909144a8f50cb16145d508066c9ab6f3d",
        "d0e211ef9f0989570128d9a522d1fb39706d280934501f458503d4151111630f13238d2000b27ee61991748798be",
        "0bf66da58873e7bd178dcbfb0cd952dfd7b200100000000100000000000000960040929c184b00000320000056a2",
        "20100000000200000000000000960040929c004980000320000056a220320000000300000000000000960040929c",
        "104b0000032000007fb754bfffffe20abb5723ffffac085571d87f9ea96965742a3c1fcf0a7fffe4291b24704049",
        "0000000400000000000000960040929c1047e000032000007fb8a77a3fffff4881cac90d0cc54365f9fffc6703d8",
        "e0ebc778eb103e66753eb9a6963bdd48091ef3900c6293614bd49cf9a05c5cdd9cb0ae7bb8001000000005000000",
        "00000000960040929c104b00000320000056a220100000000600000000000000960040929c104980000320000056",
        "a220290000000700000000000000960040929c004b0000036000007db855803c3367c4be8a869f97277342892445",
        "95d82bda3bc24d6680",
    );
    const VP9_10_GRAD_LOSSLESS_IVF_HEX: &str = concat!(
        "444b49460000200056503930400040001e000000010000000200000000000000db03000000000000000000009249",
        "83420001f801fb001c120e0c000001307dffbec7ef8bbca6bba26aeba7d2f743a0e694328e298e83f63b4d7f27d9",
        "a6aefafb97b980007f9a0f0ffdc81c1e6b48b60461bb29388cf77ff83d352885b9293ffce6a9d9e7c2acbf963787",
        "d8cc162f87d8662cc3d9ff35656f22b33b5cc003ba3186fdeceeca4e242f16b4eed466f61283400f0527118fa112",
        "b064fa82700cb6fe3ecd33535e21c4e314c0114841f6a01a773ff80ff7effbaf316cdaa7ff20a636ce7cdbc3ec66",
        "0b17c3f150373ad7b25a68503d82c4ac1934c5e490594783a2400bea62f87e2a06e75af9f1cdbc3ec660b17c3ebc",
        "b8fd19b2cc6cb35bf444e88964c6463231918c539f2e92f2ccbdfe2dd75661ed0f0ea71caf30048cb28f07377ca9",
        "08a612e9e4d7c77f5456a286b02cf00594d5270e6887d5cdc2c346081fbccc1d60101d42a8ea4c608a612e9e4d7c",
        "77f5456a286b02cf00594d5270e833fb0f676e5c3576e450e7a5a7ce9037a10c2a95ef42f4606e1d93ee721be06a",
        "a255f95dca7ad29d54a7566fd113a225931918c8c646314e7cba4bcb32f7f8b56f6cf3de2ee1b2cfe8a71c55fbaf",
        "c4947262d72b31a9f520a7afd942a0cab9ae655868a3890e4d4e42291c188b0b01b166408e43b5d3c82e40e4629e",
        "97974c0341dfa290e90dd0412f7bc1c3111cd7cbd59fbb42abc98d7b44971b05ea9a907d277d75f974f4ec26c46d",
        "7b450dd7d5130b3190d39a83d6eceab1fdc3ea381ea0079391fe5088ad1cac241b90f8de6b0238b197bde25c4379",
        "8925b4c4218393d0babc0b17691d39c4514c5d142a380010b4001dd18bc9c15f291d423f026cb35bf444e88964c6",
        "463231918c539f2e92f2ccbdfe2d5bdb3cf78bb86cb3fa29c7157eebf1251c98b5cacc6a7d4829ebf650a832ae6b",
        "99561a28e2439353908a470622c2c06c59902390ed74f20b903918a7a5e5d300d077e8a43a4374104bdef070c447",
        "35f2f567eed0aaf2635ed125c6c17aa6a41ef62ffe03fdfbfeebc9bd7a47508fc09b2cd6fd113a225931918c8c64",
        "6314e7cba4bcb32f7f8b584c6af0c7420e961e2cdd0948b023e191d8972f4ff0e1001ed9a08f10f962a56928402d",
        "3980448176bcc1ef3a2a4d60c3596fce70250dca4df09f2c3fedf38cdf4e08711ea0079391fe5088ad1cac241b90",
        "f8de6b0238b197bde25c43798925b4c421839526b19b8fa8ca7bcd46230ef05202e2adcffb11182454e1f210b707",
        "3c3cb1b9e66054c4d5bf1dca0ec752cd87954f8ae8e4f4637d364a98eeadcdc9d840cfd24486bfb989101bf2e9e9",
        "d84d88daf68a1bafaa26166321a73507add9d563fb87d4703d400f2723fca1115a3958483721f1bcd60471632f7b",
        "c4b886f3124b6988430727a17577d78f90cc00630a00000100000000000000960040929c00400000020000759bff",
        "ffff5ce4fffffffd7393fffffff5ce4fffffffd7393fffffff5ce4fffffffd7393fffffff5ce4fffffffd7393fff",
        "ffff5ce4ffffff5ce4ffffff5ce4ffffff5ce4ffffff5ce4ffffff5ce4ffffff5ce4ffffff5ce4fffffffd7393ff",
        "fffd7393fffffd7393fffffd7393fffffd7393fffffd7393fffffd7393fffffd7393fffffff5ce4ffffff5ce4fff",
        "fff5ce4ffffff5ce4ffffff5ce4ffffff5ce4ffffff5ce4ffffff5ce4fffffffd7393fffffd7393fffffd7393fff",
        "ffd7393fffffd7393fffffd7393fffffd7393fffffd7393fffffff5ce4ffffff5ce4ffffff5ce4ffffff5ce4ffff",
        "ff5ce4ffffff5ce4ffffff5ce4ffffff5ce4fffffffd7393fffffd7393fffffd7393fffffd7393fffffd7393ffff",
        "fd7393fffffd7393fffffd7393fffffff5ce4ffffff5ce4ffffff5ce4ffffff5ce4ffffff5ce4ffffff5ce4fffff",
        "f5ce4ffffff5ce4fffffffff9348ffffffff9348ffffffff9348ffffffff9348ffffffff9348ffffffe4d23fffff",
        "f9348ffffffe4d23fffffffe4d23ffffff9348ffffffe4d23ffffff9348ffffffff9348ffffffe4d23ffffff9348",
        "ffffffe4d23ffffffffeb523fffffffeb523fffffffeb523fffffffeb523fffffffeb523ffffffad48ffffffeb52",
        "3ffffffad48ffffffffad48ffffffeb523ffffffad48ffffffeb523fffffffeb523ffffffad48ffffffeb523ffff",
        "ffad480215d91955d0a624f06fe78f580d22d811846183cd6916c08c230c1e6b48b604611860f35a45b02308c307",
        "9ad22d811846183cd6916c089b8ef55ddc47fd3721fcb87c1c323b1231544798a2dd302670916fb399aa28102394",
        "c8b51ce8a0408e5322d473a28102394c8b51ce8a0408e5322d473a28102394c8b51ce8a0408d2f81992ca45811fd",
        "30e5c3e0e191d8918aa23cc516e9813385640bd0f150f166e75a40e1070c8ec4b97a7f86ea01f6c4647887cb4b06",
        "53d0a52d6cb22305d53884ae830d519f9e43b2ba0c35467e790ecae830d519f9e43b2ba0c34eae8874efe9b91011",
        "1e97bbba632184e23dc16b83c099ba60ab502f43c543c59b9d6903841c323b12e5e9fe1ba807db1191e21f2d2c19",
        "4f4294b5b2c88c1754e212ba0c35467e790ecae830d519f9e43b2ba0c35467e790ecae830d3aba21d3bfa6e44044",
        "7a5eeee98c861388f705ae0f0266e982ad40bd0f150f166e75a40e1070c8ec4b97a7f86ea01f6c4647887cb4b065",
        "3d0a52d6cb22305d53884ae830d519f9e43b2ba0c35467e790ecae830d519f9e43b2ba0c34eae8874efe9b910111",
        "e97bbba632184e23dc16b83c099ba60ab502f43c543c59b9d6903841c323b12e5e9fe1ba807db1191e21f2d2c194",
        "f4294b5b2c88c1754e212ba0c35467e790ecae830d519f9e43b2ba0c35467e790ecae830d3aba21d3bfa6e440447",
        "a5eeee98c861388f705ae0f0266e982ad40bd0f150f166e75a40e1070c8ec4b97a7f86ea01f6c4647887cb4b0653",
        "d0a52d6cb22305d53884ae830d519f9e43b2ba0c35467e790ecae830d519f9e43b2ba0c34eae8874efe9b910111e",
        "97bbba632184e23dc16b83c099ba60ab502f43c543c59b9d6903841c323b12e5e9fe1ba807db1191e21f2d2c194f",
        "4294b5b2c88c1754e212ba0c35467e790ecae830d519f9e43b2ba0c35467e790ecae830d3aba21d3bfa6e440447a",
        "5eeee98c861388f705ae0f0266e982ad40bd0f150f166e75a40e1070c8ec4b97a7f86ea01f6c4647887cb4b0653d",
        "0a52d6cb22305d53884ae830d519f9e43b2ba0c35467e790ecae830d519f9e43b2ba0c35467e790ecae830d3173b",
        "dfcd45987b43c3a9c730618a961b1fa03377533535e38c5e49059478390001ddd91955d0a624f078d53351ce8a04",
        "08e5322d473a28102394c8b51ce8a0408e5322d473a28102394c8b51ce8a0408e5322d473a2810234be0664b2916",
        "047f4c3970f83864762462a88f3145ba604ce0dd53351ce8a0408e5322d473a28102394c8b51ce8a0408e5322d47",
        "3a28102394c8b51ce8a0408e5322d473a2810234be0664b2916047f4c3970f83864762462a88f3145ba604ce1590",
        "2f43c543c59b9d6903841c323b12e5e9fe1ba807db1191e21f2d1ee895a6d996e495fe800674a5ad964460baa710",
        "95d061aa33f3c876574186a8cfcf21d95d061a757443a77f4dc88088f4bdddd3190c2711ee0b5c1e04cdd3055a81",
        "7a1e2a1e2cdceb481c20e191d8972f4ff0dd403ed88c8f10f96960ca7a14a5ad9642e40033a52d6cb22305d53884",
        "ae830d519f9e43b2ba0c35467e790ecae830d3aba21d3bfa6e440447a5eeee98c861388f705ae0f0266e982ad40b",
        "d0f150f166e75a40e1070c8ec4b97a7f86ea01f6c4647887cb4b0653d0a52d6cb22305d53884ae830d27b31d3725",
        "ad964460baa71095d061aa33f3c8765741869d5d10e9dfd37220223d2f7774c64309c47b82d707813374c156a05e",
        "878a878b373ad2070838647625cbd3fc37500fb62323c43e5a58329e85296b6591182ea9c42574186a8cfcf21d95",
        "d061a4f663a6e4b5b2c88c1754e212ba0c34eae8874efe9b910111e97bbba632184e23dc16b83c099ba60ab502f4",
        "3c543c59b9d6903841c323b12e5e9fe1ba807db1191e21f2d2c194f4294b5b2c88c1754e212ba0c35467e790ecae",
        "830d519f9e43b2ba0c349ecc74dc96b6590e83bc3a77f4dc88088f4bdddd3190c2711ee0b5c1e04cdd3055a817a1",
        "e2a1e2cdceb481c20e191d8972f4ff0dd403ed88c8f10f96960ca7a14a5ad964460baa71095d061aa33f3c876574",
        "186a8cfcf21d95d061aa33f3c8765741867b45a46c06e45b362d29251c3f2e1f06e0b5c2007cb1c2a322ad40bd0f",
        "150f166e75a40e1070c8ec4b97a7f86ea01f6c4647887cb4b0653d0a52d6cb22305d53884ae830d519f9e43b2ba0",
        "c35467e790ecae830d519f9e43b2ba0c35467e790ecae830cd701feab38216792ae0ec1b7d39bec4565d0a7a2bc8",
        "254b9189960b54c462df205e878a878b373ad2070838647625cbd3fc37500fb62323c43e5a58329e85296b659118",
        "2ea9c42574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d061aa",
        "33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d061a",
        "a33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d061",
        "aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d06",
        "1aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d0",
        "61aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d",
        "061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95",
        "d061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d9",
        "5d061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d",
        "95d061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21d95d061aa33f3c876574186a8cfcf21",
        "d95d061aa33f3c876574186a8cfcf21d95d061630000",
    );

    fn frame_to_yuv420p10le(f: &DecodedVideoFrame) -> Vec<u8> {
        let y16 = f.y16.as_ref().expect("10-bit y16 plane");
        let u16 = f.u16.as_ref().expect("10-bit u16 plane");
        let v16 = f.v16.as_ref().expect("10-bit v16 plane");
        let mut raw = Vec::with_capacity((y16.len() + u16.len() + v16.len()) * 2);
        for &s in y16 {
            assert!(s <= 1023);
            raw.extend_from_slice(&s.to_le_bytes());
        }
        for &s in u16 {
            assert!(s <= 1023);
            raw.extend_from_slice(&s.to_le_bytes());
        }
        for &s in v16 {
            assert!(s <= 1023);
            raw.extend_from_slice(&s.to_le_bytes());
        }
        raw
    }

    #[test]
    fn vp9_profile2_10bit_bit_exact_and_round8() {
        let cases: &[(&str, u32, u32, &[u64])] = &[
            (VP9_10_IP_IVF_HEX, 64, 64, &VP9_10_IP_HASHES),
            (VP9_10_ALTREF_IVF_HEX, 66, 50, &VP9_10_ALTREF_HASHES),
            (
                VP9_10_GRAD_LOSSLESS_IVF_HEX,
                64,
                64,
                &VP9_10_GRAD_LOSSLESS_HASHES,
            ),
        ];
        for &(hex, exp_w, exp_h, exp_hashes) in cases {
            let ivf = decode_hex(hex);
            let (w, h, pkts) = parse_ivf_packets(&ivf);
            assert_eq!((w, h), (exp_w, exp_h));
            let mut dec = Vp9Decoder::new();
            let mut frames = Vec::new();
            for pkt in &pkts {
                frames.extend(dec.decode_packet(pkt).expect("valid 10-bit VP9 packet"));
            }
            assert_eq!(frames.len(), exp_hashes.len());
            for (i, (f, &exp_h64)) in frames.iter().zip(exp_hashes.iter()).enumerate() {
                assert_eq!(f.bit_depth, 10, "frame {i} bit_depth");
                assert_eq!((f.width, f.height), (exp_w, exp_h));
                assert_eq!(fnv1a64(&frame_to_yuv420p10le(f)), exp_h64, "frame {i}");
                // Verify rounded 8-bit fallback planes match ((s + 2) >> 2).min(255).
                for (&s10, &s8) in f.y16.as_ref().unwrap().iter().zip(f.y.iter()) {
                    assert_eq!(s8, ((u32::from(s10) + 2) >> 2).min(255) as u8);
                }
            }
        }
    }

    #[test]
    fn vp9_profile2_vpcc_and_malformed_10bit_12bit_fuzz_safety() {
        // vpcC accepts (profile=0, bit_depth=8) and (profile=2, bit_depth=10) only.
        let make_vpcc = |profile: u8, bit_depth: u8| -> [u8; 12] {
            [
                1,
                0,
                0,
                0,
                profile,
                31,
                (bit_depth << 4) | 0x02,
                1,
                1,
                1,
                0,
                0,
            ]
        };
        assert!(parse_vpcc_config(&make_vpcc(0, 8)).is_ok());
        let p2 = parse_vpcc_config(&make_vpcc(2, 10)).expect("profile 2 10-bit vpcC");
        assert_eq!((p2.profile, p2.bit_depth), (2, 10));
        assert_eq!(
            parse_vpcc_config(&make_vpcc(2, 12)),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        assert_eq!(
            parse_vpcc_config(&make_vpcc(2, 8)),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        assert_eq!(
            parse_vpcc_config(&make_vpcc(0, 10)),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        assert_eq!(
            parse_vpcc_config(&make_vpcc(1, 8)),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );
        assert_eq!(
            parse_vpcc_config(&make_vpcc(3, 10)),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );

        // 12-bit Profile 2 keyframe header: marker=2(10), profile=2(01), show_existing=0,
        // frame_type=0, show=1, er=0, sync=49 83 42, ten_or_twelve_bit=1 (12-bit).
        let bad_12bit = [0x92u8, 0x49, 0x83, 0x42, 0x80, 0x00, 0x00, 0x00];
        let mut dec = Vp9Decoder::new();
        assert_eq!(
            dec.decode_packet(&bad_12bit),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );

        // CS_RGB (cs == 7) in Profile 2 10-bit keyframe must be rejected.
        let bad_rgb_p2 = [0x92u8, 0x49, 0x83, 0x42, 0x70, 0x00, 0x00, 0x00];
        assert_eq!(
            dec.decode_packet(&bad_rgb_p2),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );

        // Deterministic inter-without-keyframe rejection for Profile 2.
        let bad_inter_p2 = [0x96u8, 0x00, 0x00, 0x00, 0x00, 0x00];
        assert_eq!(
            dec.decode_packet(&bad_inter_p2),
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        );

        // Truncation and deterministic bit-flip fuzzing over Profile 2 packets: zero panics.
        let ivf = decode_hex(VP9_10_IP_IVF_HEX);
        let (_, _, pkts) = parse_ivf_packets(&ivf);
        let alt_ivf = decode_hex(VP9_10_ALTREF_IVF_HEX);
        let (_, _, alt_pkts) = parse_ivf_packets(&alt_ivf);
        let mut rng = 0x51a7_2026_u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for pkt in pkts.iter().chain(alt_pkts.iter()) {
            for cut in (0..pkt.len()).step_by((pkt.len() / 8).max(1)) {
                let mut d = Vp9Decoder::new();
                if let Ok(frames) = d.decode_packet(&pkt[..cut]) {
                    for f in frames {
                        assert!(f.width <= MAX_FRAME_WIDTH && f.height <= MAX_FRAME_HEIGHT);
                    }
                }
            }
        }
        for _ in 0..48 {
            let mut d = Vp9Decoder::new();
            for pkt in &pkts {
                let mut mut_pkt = pkt.clone();
                if !mut_pkt.is_empty() {
                    let flips = (next_u64() % 3) + 1;
                    for _ in 0..flips {
                        let pos = (next_u64() as usize) % mut_pkt.len();
                        mut_pkt[pos] ^= 1u8 << ((next_u64() & 7) as u32);
                    }
                }
                if let Ok(frames) = d.decode_packet(&mut_pkt) {
                    for f in frames {
                        assert!(f.width <= MAX_FRAME_WIDTH && f.height <= MAX_FRAME_HEIGHT);
                    }
                }
            }
        }
    }

    #[test]
    fn entry807_vp9_truncated_header_preserves_decoder_state() {
        let mut d = Vp9Decoder::new();
        d.bit_depth = 8;
        d.frame_width = 16;
        d.frame_height = 16;
        // Truncated Profile 2 (10-bit) 4096x4096 keyframe header.
        let trunc = [0x92u8, 0x49, 0x83, 0x42, 0x08, 0x0F, 0xFF, 0x0F, 0xFF, 0x00];
        assert!(d.decode_frame(&trunc).is_err());
        assert_eq!(d.bit_depth, 8);
        assert_eq!(d.frame_width, 16);
        assert_eq!(d.frame_height, 16);
    }
}
