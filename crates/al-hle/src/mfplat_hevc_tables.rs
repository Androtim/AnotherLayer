//! Constant tables from the public ITU-T Rec. H.265 / ISO/IEC 23008-2
//! specification (Main Profile, 4:2:0 8-bit Intra and Inter P/B decoding).
//!
//! Written strictly from the published standard specification with zero
//! external dependencies.

/// ITU-T H.265 Table 9-46: `rangeTabLps[pStateIdx][qRangeIdx]`.
#[rustfmt::skip]
pub const RANGE_TAB_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [ 95, 116, 137, 158], [ 90, 110, 130, 150], [ 85, 104, 123, 142], [ 81,  99, 117, 135],
    [ 77,  94, 111, 128], [ 73,  89, 105, 122], [ 69,  85, 100, 116], [ 66,  80,  95, 110],
    [ 62,  76,  90, 104], [ 59,  72,  86,  99], [ 56,  69,  81,  94], [ 53,  65,  77,  89],
    [ 51,  62,  73,  85], [ 48,  59,  69,  80], [ 46,  56,  66,  76], [ 43,  53,  63,  72],
    [ 41,  50,  59,  69], [ 39,  48,  56,  65], [ 37,  45,  54,  62], [ 35,  43,  51,  59],
    [ 33,  41,  48,  56], [ 32,  39,  46,  53], [ 30,  37,  43,  50], [ 29,  35,  41,  48],
    [ 27,  33,  39,  45], [ 26,  31,  37,  43], [ 24,  30,  35,  41], [ 23,  28,  33,  39],
    [ 22,  27,  32,  37], [ 21,  26,  30,  35], [ 20,  24,  29,  33], [ 19,  23,  27,  31],
    [ 18,  22,  26,  30], [ 17,  21,  25,  28], [ 16,  20,  23,  27], [ 15,  19,  22,  25],
    [ 14,  18,  21,  24], [ 14,  17,  20,  23], [ 13,  16,  19,  22], [ 12,  15,  18,  21],
    [ 12,  14,  17,  20], [ 11,  14,  16,  19], [ 11,  13,  15,  18], [ 10,  12,  15,  17],
    [ 10,  12,  14,  16], [  9,  11,  13,  15], [  9,  11,  12,  14], [  8,  10,  12,  14],
    [  8,   9,  11,  13], [  7,   9,  11,  12], [  7,   9,  10,  12], [  7,   8,  10,  11],
    [  6,   8,   9,  11], [  6,   7,   9,  10], [  6,   7,   8,   9], [  2,   2,   2,   2],
];

/// ITU-T H.265 Table 9-47: `transIdxLps[pStateIdx]`.
#[rustfmt::skip]
pub const TRANS_IDX_LPS: [u8; 64] = [
     0,  0,  1,  2,  2,  4,  4,  5,  6,  7,  8,  9,  9, 11, 11, 12,
    13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24,
    24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33,
    33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// ITU-T H.265 Table 9-47: `transIdxMps[pStateIdx]`.
#[rustfmt::skip]
pub const TRANS_IDX_MPS: [u8; 64] = [
     1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

/// ITU-T H.265 Section 9.3.4.2.5: `ctxIdxMap` for 4x4 `sig_coeff_flag`.
#[rustfmt::skip]
pub const CTX_IDX_MAP_4X4: [u8; 16] = [
    0, 1, 4, 5,
    2, 3, 4, 5,
    6, 6, 8, 8,
    7, 7, 8, 8,
];

/// ITU-T H.265 Table 8-4: `intraPredAngle` for modes `0..=34`.
#[rustfmt::skip]
pub const INTRA_PRED_ANGLE: [i32; 35] = [
    0, 0,
    32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32,
    -26, -21, -17, -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
];

/// ITU-T H.265 Table 8-5: `invAngle` for modes `11..=25` (0 elsewhere).
#[rustfmt::skip]
pub const INV_ANGLE: [i32; 35] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    -4096, -1638, -910, -630, -482, -390, -315, -256,
    -315, -390, -482, -630, -910, -1638, -4096,
    0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// ITU-T H.265 Section 8.6.3: `levelScale[qp % 6]`.
pub const LEVEL_SCALE: [i32; 6] = [40, 45, 51, 57, 64, 72];

/// ITU-T H.265 Table 8-10: mapping `qPi` (`0..=57`) to chroma QP `QpC` for 4:2:0.
#[rustfmt::skip]
pub const CHROMA_QP_TABLE: [i32; 58] = [
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 29, 30,
    31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37, 38, 39, 40, 41,
    42, 43, 44, 45, 46, 47, 48, 49, 50, 51,
];

/// ITU-T H.265 Table 8-10: Deblocking `beta'` table indexed by `Q = Clip3(0, 51, qp + (beta_offset_div2 << 1))`.
#[rustfmt::skip]
pub const DEBLOCK_BETA_TABLE: [i32; 52] = [
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 22, 24,
    26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56,
    58, 60, 62, 64,
];

/// ITU-T H.265 Table 8-10: Deblocking `tc'` table indexed by `Q = Clip3(0, 53, qp + 2*(bS-1) + (tc_offset_div2 << 1))`.
#[rustfmt::skip]
pub const DEBLOCK_TC_TABLE: [i32; 54] = [
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  0,  1,  1,  1,  1,  1,  1,  1,  1,  1,  2,  2,  2,  2,  3,
     3,  3,  3,  4,  4,  4,  5,  5,  6,  6,  7,  8,  9, 10, 11, 13,
    14, 16, 18, 20, 22, 24,
];

/// ITU-T H.265 Table 7-5: Default 4x4 scaling list (in 4x4 diagonal scan order).
#[rustfmt::skip]
pub const DEFAULT_SCALING_LIST_4X4: [u8; 16] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
];

/// ITU-T H.265 Table 7-6: Default 8x8/16x16/32x32 Intra scaling list (in 8x8 up-right diagonal scan order).
#[rustfmt::skip]
pub const DEFAULT_SCALING_LIST_8X8_INTRA: [u8; 64] = [
    16, 16, 16, 16, 17, 18, 21, 24,
    16, 16, 16, 16, 17, 19, 22, 25,
    16, 16, 17, 18, 20, 22, 25, 29,
    16, 16, 18, 21, 24, 27, 31, 36,
    17, 17, 20, 24, 30, 35, 41, 47,
    18, 19, 22, 27, 35, 44, 54, 65,
    21, 22, 25, 31, 41, 54, 70, 88,
    24, 25, 29, 36, 47, 65, 88, 115,
];

/// ITU-T H.265 Table 7-6: Default 8x8/16x16/32x32 Inter scaling list (in 8x8 up-right diagonal scan order).
#[rustfmt::skip]
pub const DEFAULT_SCALING_LIST_8X8_INTER: [u8; 64] = [
    16, 16, 16, 16, 17, 18, 20, 24,
    16, 16, 16, 17, 18, 20, 24, 25,
    16, 16, 17, 18, 20, 24, 25, 28,
    16, 17, 18, 20, 24, 25, 28, 33,
    17, 18, 20, 24, 25, 28, 33, 41,
    18, 20, 24, 25, 28, 33, 41, 54,
    20, 24, 25, 28, 33, 41, 54, 71,
    24, 25, 28, 33, 41, 54, 71, 91,
];

/// ITU-T H.265 Eq. (8-307): 4x4 DST-VII forward transform matrix (row-major).
/// Inverse transform applies the transpose.
#[rustfmt::skip]
pub const DST_4X4: [[i32; 4]; 4] = [
    [29,  55,  74,  84],
    [74,  74,   0, -74],
    [84, -29, -74,  55],
    [55, -84,  74, -29],
];

/// ITU-T H.265 Section 8.6.4.2: 4x4 DCT-II forward transform matrix (row-major).
#[rustfmt::skip]
pub const DCT_4X4: [[i32; 4]; 4] = [
    [64,  64,  64,  64],
    [83,  36, -36, -83],
    [64, -64, -64,  64],
    [36, -83,  83, -36],
];

/// ITU-T H.265 Section 8.6.4.2: 8x8 DCT-II forward transform matrix (row-major).
#[rustfmt::skip]
pub const DCT_8X8: [[i32; 8]; 8] = [
    [64,  64,  64,  64,  64,  64,  64,  64],
    [89,  75,  50,  18, -18, -50, -75, -89],
    [83,  36, -36, -83, -83, -36,  36,  83],
    [75, -18, -89, -50,  50,  89,  18, -75],
    [64, -64, -64,  64,  64, -64, -64,  64],
    [50, -89,  18,  75, -75, -18,  89, -50],
    [36, -83,  83, -36, -36,  83, -83,  36],
    [18, -50,  75, -89,  89, -75,  50, -18],
];

/// Basis magnitudes for the 16x16 DCT-II odd rows (`k = 1,3,5,7,9,11,13,15` in units of `pi/32`).
const DCT_16_ODD_BASIS: [i32; 8] = [90, 87, 80, 70, 57, 43, 25, 9];

/// Basis magnitudes for the 32x32 DCT-II odd rows (`k = 1,3,...,31` in units of `pi/64`).
const DCT_32_ODD_BASIS: [i32; 16] = [
    90, 90, 88, 85, 82, 78, 73, 67, 61, 54, 46, 38, 31, 22, 13, 4,
];

/// Evaluates an entry of the `N x N` DCT-II forward matrix (`N = 4, 8, 16, 32`).
#[inline]
pub fn dct_coeff(n: usize, r: usize, c: usize) -> i32 {
    if n == 4 {
        return DCT_4X4[r][c];
    }
    if n == 8 {
        return DCT_8X8[r][c];
    }
    if r & 1 == 0 {
        // Even rows of T_N equal T_{N/2} mirrored symmetrically.
        let half = n / 2;
        let cc = if c < half { c } else { n - 1 - c };
        dct_coeff(half, r / 2, cc)
    } else if n == 16 {
        // Angle index k = (2*c + 1) * r mod 64 (units of pi/32).
        let k = ((2 * c + 1) * r) & 63;
        cos_from_odd_basis(&DCT_16_ODD_BASIS, k, 16)
    } else {
        // n == 32: angle index k = (2*c + 1) * r mod 128 (units of pi/64).
        let k = ((2 * c + 1) * r) & 127;
        cos_from_odd_basis(&DCT_32_ODD_BASIS, k, 32)
    }
}

#[inline]
fn cos_from_odd_basis(basis: &[i32], k: usize, half_period: usize) -> i32 {
    // k is always odd and in 0..4*half_period.
    // Period = 4*half_period (i.e. 2*pi).
    let two_hp = 2 * half_period;
    if k < half_period {
        basis[k >> 1]
    } else if k < two_hp {
        let mk = two_hp - k;
        -basis[mk >> 1]
    } else if k < two_hp + half_period {
        let mk = k - two_hp;
        -basis[mk >> 1]
    } else {
        let mk = 4 * half_period - k;
        basis[mk >> 1]
    }
}

/// Generates an up-right diagonal, horizontal, or vertical scan order for an `n x n` grid
/// (ITU-T H.265 Section 6.5.3).
/// `scan_idx`: `0 = up-right diagonal`, `1 = horizontal`, `2 = vertical`.
/// Returns `(x, y)` coordinates in scan order.
pub fn build_scan_order(n: usize, scan_idx: u8) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(n * n);
    match scan_idx {
        1 => {
            for y in 0..n {
                for x in 0..n {
                    out.push((x, y));
                }
            }
        }
        2 => {
            for x in 0..n {
                for y in 0..n {
                    out.push((x, y));
                }
            }
        }
        _ => {
            // Up-right diagonal: starts at (0,0), then (0,1),(1,0), (0,2),(1,1),(2,0), ...
            for sum in 0..(2 * n - 1) {
                let y_start = sum.min(n - 1);
                let x_start = sum - y_start;
                let mut x = x_start;
                let mut y = y_start;
                loop {
                    out.push((x, y));
                    if y == 0 || x == n - 1 {
                        break;
                    }
                    x += 1;
                    y -= 1;
                }
            }
        }
    }
    out
}

/// Returns the fixed 16-entry up-right diagonal scan for 4x4 blocks (ITU-T H.265 Section 6.5.3).
#[rustfmt::skip]
pub const SCAN_DIAG_4X4: [(usize, usize); 16] = [
    (0, 0),
    (0, 1), (1, 0),
    (0, 2), (1, 1), (2, 0),
    (0, 3), (1, 2), (2, 1), (3, 0),
    (1, 3), (2, 2), (3, 1),
    (2, 3), (3, 2),
    (3, 3),
];

/// Returns the fixed 16-entry horizontal scan for 4x4 blocks.
#[rustfmt::skip]
pub const SCAN_HORIZ_4X4: [(usize, usize); 16] = [
    (0, 0), (1, 0), (2, 0), (3, 0),
    (0, 1), (1, 1), (2, 1), (3, 1),
    (0, 2), (1, 2), (2, 2), (3, 2),
    (0, 3), (1, 3), (2, 3), (3, 3),
];

/// Returns the fixed 16-entry vertical scan for 4x4 blocks.
#[rustfmt::skip]
pub const SCAN_VERT_4X4: [(usize, usize); 16] = [
    (0, 0), (0, 1), (0, 2), (0, 3),
    (1, 0), (1, 1), (1, 2), (1, 3),
    (2, 0), (2, 1), (2, 2), (2, 3),
    (3, 0), (3, 1), (3, 2), (3, 3),
];

/// Returns the 4x4 scan table for `scan_idx` (`0 = diag`, `1 = horiz`, `2 = vert`).
#[inline]
pub fn scan_4x4(scan_idx: u8) -> &'static [(usize, usize); 16] {
    match scan_idx {
        1 => &SCAN_HORIZ_4X4,
        2 => &SCAN_VERT_4X4,
        _ => &SCAN_DIAG_4X4,
    }
}

/// Returns the 2x2 scan table for `scan_idx` (`0 = diag`, `1 = horiz`, `2 = vert`).
#[inline]
pub fn scan_2x2(scan_idx: u8) -> &'static [(usize, usize); 4] {
    const DIAG: [(usize, usize); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];
    const HORIZ: [(usize, usize); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];
    const VERT: [(usize, usize); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];
    match scan_idx {
        1 => &HORIZ,
        2 => &VERT,
        _ => &DIAG,
    }
}

/// Returns the 8x8 up-right diagonal scan table (`(x, y)` pairs) for scaling lists.
pub fn scan_diag_8x8() -> [(usize, usize); 64] {
    let mut out = [(0usize, 0usize); 64];
    let mut idx = 0;
    for sum in 0..15 {
        let y_start = sum.min(7);
        let x_start = sum - y_start;
        let mut x = x_start;
        let mut y = y_start;
        loop {
            out[idx] = (x, y);
            idx += 1;
            if y == 0 || x == 7 {
                break;
            }
            x += 1;
            y -= 1;
        }
    }
    out
}

/// SAO Edge Offset neighbor deltas `((h0, v0), (h1, v1))` for classes 0..=3 (ITU-T H.265 Table 8-12).
pub const SAO_EO_OFFSETS: [((i32, i32), (i32, i32)); 4] = [
    ((-1, 0), (1, 0)),  // EO_0: horizontal
    ((0, -1), (0, 1)),  // EO_90: vertical
    ((-1, -1), (1, 1)), // EO_135: 135-degree diagonal
    ((1, -1), (-1, 1)), // EO_45: 45-degree diagonal
];

/// ITU-T H.265 Table 8-13: maps `edgeIdx` sum `sign(c - n0) + sign(c - n1) + 2` (`0..=4`) to `band/offsetIdx`.
/// `0 -> category 1 (offset 0)`, `1 -> category 2 (offset 1)`, `2 -> 0`, `3 -> category 3 (offset 2)`, `4 -> category 4 (offset 3)`.
pub const SAO_EDGE_IDX_TO_CAT: [u8; 5] = [1, 2, 0, 3, 4];

// ITU-T H.265 CABAC `initValue` arrays indexed by `initType` (0 = I, 1 = P, 2 = B).
// Tables 9-6 through 9-35.
pub const INIT_SAO_MERGE_FLAG: [[u8; 1]; 3] = [[153], [153], [153]];
pub const INIT_SAO_TYPE_IDX: [[u8; 1]; 3] = [[200], [185], [160]];
pub const INIT_SPLIT_CU_FLAG: [[u8; 3]; 3] = [[139, 141, 157], [107, 139, 126], [107, 139, 126]];
pub const INIT_CU_TRANSQUANT_BYPASS_FLAG: [[u8; 1]; 3] = [[154], [154], [154]];
pub const INIT_CU_SKIP_FLAG: [[u8; 3]; 2] = [[197, 185, 201], [197, 185, 201]];
pub const INIT_PRED_MODE_FLAG: [[u8; 1]; 2] = [[149], [134]];
pub const INIT_PART_MODE: [[u8; 4]; 3] =
    [[184, 0, 0, 0], [154, 139, 154, 154], [154, 139, 154, 154]];
pub const INIT_PREV_INTRA_LUMA_PRED_FLAG: [[u8; 1]; 3] = [[184], [154], [183]];
pub const INIT_INTRA_CHROMA_PRED_MODE: [[u8; 1]; 3] = [[63], [152], [152]];
pub const INIT_RQT_ROOT_CBF: [[u8; 1]; 2] = [[79], [79]];
pub const INIT_MERGE_FLAG: [[u8; 1]; 2] = [[110], [154]];
pub const INIT_MERGE_IDX: [[u8; 1]; 2] = [[122], [137]];
pub const INIT_INTER_PRED_IDC: [[u8; 5]; 2] = [[95, 79, 63, 31, 31], [95, 79, 63, 31, 31]];
pub const INIT_REF_IDX: [[u8; 2]; 2] = [[153, 153], [153, 153]];
pub const INIT_MVP_FLAG: [[u8; 1]; 2] = [[168], [168]];
pub const INIT_SPLIT_TRANSFORM_FLAG: [[u8; 3]; 3] =
    [[153, 138, 138], [224, 167, 122], [224, 167, 122]];
pub const INIT_CBF_LUMA: [[u8; 2]; 3] = [[111, 141], [153, 111], [153, 111]];
pub const INIT_CBF_CB_CR: [[u8; 4]; 3] = [
    [94, 138, 182, 154],
    [149, 107, 167, 154],
    [149, 92, 167, 154],
];
pub const INIT_ABS_MVD_GREATER0: [[u8; 1]; 2] = [[140], [169]];
pub const INIT_ABS_MVD_GREATER1: [[u8; 1]; 2] = [[198], [198]];
pub const INIT_CU_QP_DELTA_ABS: [[u8; 2]; 3] = [[154, 154], [154, 154], [154, 154]];
pub const INIT_TRANSFORM_SKIP_FLAG: [[u8; 2]; 3] = [[139, 139], [139, 139], [139, 139]];

#[rustfmt::skip]
pub const INIT_LAST_SIG_COEFF_PREFIX: [[u8; 18]; 3] = [
    // initType == 0 (I)
    [
        110, 110, 124, 125, 140, 153, 125, 127, 140,
        109, 111, 143, 127, 111,  79, 108, 123,  63,
    ],
    // initType == 1 (P)
    [
        125, 110,  94, 110,  95,  79, 125, 111, 110,
         78, 110, 111, 111,  95,  94, 108, 123, 108,
    ],
    // initType == 2 (B)
    [
        125, 110, 124, 110,  95,  94, 125, 111, 111,
         79, 125, 126, 111, 111,  79, 108, 123,  93,
    ],
];

pub const INIT_CODED_SUB_BLOCK_FLAG: [[u8; 4]; 3] = [
    [91, 171, 134, 141],
    [121, 140, 61, 154],
    [121, 140, 61, 154],
];

#[rustfmt::skip]
pub const INIT_SIG_COEFF_FLAG: [[u8; 42]; 3] = [
    // initType == 0 (I)
    [
        111, 111, 125, 110, 110,  94, 124, 108, 124,
        107, 125, 141, 179, 153, 125,
        107, 125, 141, 179, 153, 125,
        107, 125, 141, 179, 153, 125,
        140, 139, 182, 182, 152, 136, 152, 136, 153,
        136, 139, 111, 136, 139, 111,
    ],
    // initType == 1 (P)
    [
        155, 154, 139, 153, 139, 123, 123,  63, 153,
        166, 183, 140, 136, 153, 154,
        166, 183, 140, 136, 153, 154,
        166, 183, 140, 136, 153, 154,
        170, 153, 123, 123, 107, 121, 107, 121, 167,
        151, 183, 140, 151, 183, 140,
    ],
    // initType == 2 (B)
    [
        170, 154, 139, 153, 139, 123, 123,  63, 124,
        166, 183, 140, 136, 153, 154,
        166, 183, 140, 136, 153, 154,
        166, 183, 140, 136, 153, 154,
        170, 153, 138, 138, 122, 121, 122, 121, 167,
        151, 183, 140, 151, 183, 140,
    ],
];

#[rustfmt::skip]
pub const INIT_COEFF_ABS_GREATER1: [[u8; 24]; 3] = [
    // initType == 0 (I)
    [
        140,  92, 137, 138, 140, 152, 138, 139,
        153,  74, 149,  92, 139, 107, 122, 152,
        140, 179, 166, 182, 140, 227, 122, 197,
    ],
    // initType == 1 (P)
    [
        154, 196, 196, 167, 154, 152, 167, 182,
        182, 134, 149, 136, 153, 121, 136, 137,
        169, 194, 166, 167, 154, 167, 137, 182,
    ],
    // initType == 2 (B)
    [
        154, 196, 167, 167, 154, 152, 167, 182,
        182, 134, 149, 136, 153, 121, 136, 122,
        169, 208, 166, 167, 154, 152, 167, 182,
    ],
];

pub const INIT_COEFF_ABS_GREATER2: [[u8; 6]; 3] = [
    [138, 153, 136, 167, 152, 152],
    [107, 167, 91, 122, 107, 167],
    [107, 167, 91, 107, 107, 167],
];

/// ITU-T H.265 Table 8-6: luma quarter-pel 8-tap separable FIR filter coefficients.
#[rustfmt::skip]
pub const LUMA_INTERP_FILTER: [[i32; 8]; 4] = [
    [ 0, 0,   0, 64,  0,   0, 0,  0],
    [-1, 4, -10, 58, 17,  -5, 1,  0],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [ 0, 1,  -5, 17, 58, -10, 4, -1],
];

/// ITU-T H.265 Table 8-7: chroma eighth-pel 4-tap separable FIR filter coefficients.
#[rustfmt::skip]
pub const CHROMA_INTERP_FILTER: [[i32; 4]; 8] = [
    [ 0, 64,  0,  0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

/// ITU-T H.265 Table 8-6 (merge): combined bi-predictive candidate `(l0CandIdx, l1CandIdx)` order.
#[rustfmt::skip]
pub const COMB_MERGE_IDX: [(usize, usize); 12] = [
    (0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1),
    (0, 3), (3, 0), (1, 3), (3, 1), (2, 3), (3, 2),
];
