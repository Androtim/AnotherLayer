//! Built-from-scratch AOMedia AV1 Main Profile (`seq_profile == 0`, 8-bit 4:2:0)
//! keyframe / intra-only video decoder.
//!
//! Part 1 scope:
//! - LEB128 OBU framing (`OBU_SEQUENCE_HEADER`, `OBU_TEMPORAL_DELIMITER`,
//!   `OBU_FRAME_HEADER`, `OBU_REDUNDANT_FRAME_HEADER`, `OBU_TILE_GROUP`,
//!   `OBU_FRAME`, `OBU_METADATA`, `OBU_PADDING`), IVF container parser,
//!   MP4 `av01` / `av1C` config + sample parser, and WebM `V_AV1` parser.
//! - Sequence Header and Uncompressed Frame Header parsing (tile info,
//!   quantization, segmentation, delta-Q/delta-LF, loop filter, CDEF,
//!   loop restoration, `tx_mode`, `coded_lossless` / `all_lossless`, superres).
//! - Multi-symbol 15-bit range coder (`mfplat_av1_ec.rs`) and default intra
//!   CDF tables (`mfplat_av1_tables.rs`).
//! - Superblock partitioning (128x128 / 64x64 down to 4x4, all 10 partition
//!   types), all 13 Intra prediction modes with directional sub-angle deltas,
//!   Intra Edge Filter, Chroma-from-Luma (CfL), Filter Intra, and Palette mode.
//! - Transform block recursion, `tx_type`, Section 7.13 exact integer 1D/2D
//!   inverse transforms (4x4 through 64x64 + rectangular + 1:4/4:1 + WHT),
//!   and dequantization.
//! - In-loop Deblocking Filter (Section 7.14), CDEF (Section 7.15), Loop
//!   Restoration (Wiener 7-tap & SGR self-guided, Section 7.17), superres
//!   upscaling, and NV12/I420/BGRA32 output via `DecodedVideoFrame`.
//!
//! Written strictly from the public AOMedia AV1 Bitstream & Decoding Process
//! Specification v1.0.0 with Errata 1, AV1-ISOBMFF, and WebM specs using Rust
//! `std` only (zero external crates).
#![allow(dead_code, clippy::too_many_arguments, clippy::needless_range_loop)]

#[path = "mfplat_av1_ec.rs"]
mod ec;
#[path = "mfplat_av1_tables.rs"]
mod tables;

use crate::mfplat_com::{MF_E_INVALIDMEDIATYPE, MF_E_UNSUPPORTED_BYTESTREAM_TYPE};
pub use crate::mfplat_h264::DecodedVideoFrame;
use ec::{floor_log2, read_leb128_slice, Av1BitReader, Av1SymbolDecoder};
use tables::*;

const MAX_AV1_WIDTH: u32 = 4096;
const MAX_AV1_HEIGHT: u32 = 4096;
const MAX_TILE_COLS: usize = 64;
const MAX_TILE_ROWS: usize = 64;
const MAX_MP4_BOX_DEPTH: usize = 16;

// ---- OBU types (AV1 Spec Section 6.2.2) ----
pub const OBU_SEQUENCE_HEADER: u8 = 1;
pub const OBU_TEMPORAL_DELIMITER: u8 = 2;
pub const OBU_FRAME_HEADER: u8 = 3;
pub const OBU_TILE_GROUP: u8 = 4;
pub const OBU_METADATA: u8 = 5;
pub const OBU_FRAME: u8 = 6;
pub const OBU_REDUNDANT_FRAME_HEADER: u8 = 7;
pub const OBU_TILE_LIST: u8 = 8;
pub const OBU_PADDING: u8 = 15;

// ---- Frame types (Section 6.8.2) ----
pub const KEY_FRAME: u8 = 0;
pub const INTER_FRAME: u8 = 1;
pub const INTRA_ONLY_FRAME: u8 = 2;
pub const SWITCH_FRAME: u8 = 3;

// ---- Block sizes (Section 9.1) ----
const BLOCK_4X4: usize = 0;
const BLOCK_4X8: usize = 1;
const BLOCK_8X4: usize = 2;
const BLOCK_8X8: usize = 3;
const BLOCK_8X16: usize = 4;
const BLOCK_16X8: usize = 5;
const BLOCK_16X16: usize = 6;
const BLOCK_16X32: usize = 7;
const BLOCK_32X16: usize = 8;
const BLOCK_32X32: usize = 9;
const BLOCK_32X64: usize = 10;
const BLOCK_64X32: usize = 11;
const BLOCK_64X64: usize = 12;
const BLOCK_64X128: usize = 13;
const BLOCK_128X64: usize = 14;
const BLOCK_128X128: usize = 15;
const BLOCK_4X16: usize = 16;
const BLOCK_16X4: usize = 17;
const BLOCK_8X32: usize = 18;
const BLOCK_32X8: usize = 19;
const BLOCK_16X64: usize = 20;
const BLOCK_64X16: usize = 21;
const BLOCK_SIZES: usize = 22;
const BLOCK_INVALID: usize = 22;

const MI_WIDTH_LOG2: [u8; BLOCK_SIZES] = [
    0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 0, 2, 1, 3, 2, 4,
];
const MI_HEIGHT_LOG2: [u8; BLOCK_SIZES] = [
    0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 5, 4, 5, 2, 0, 3, 1, 4, 2,
];
const NUM_4X4_W: [usize; BLOCK_SIZES] = [
    1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 1, 4, 2, 8, 4, 16,
];
const NUM_4X4_H: [usize; BLOCK_SIZES] = [
    1, 2, 1, 2, 4, 2, 4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 4, 1, 8, 2, 16, 4,
];
const SIZE_GROUP: [usize; BLOCK_SIZES] = [
    0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 0, 0, 1, 1, 2, 2,
];

// ---- Partition types ----
const PARTITION_NONE: usize = 0;
const PARTITION_HORZ: usize = 1;
const PARTITION_VERT: usize = 2;
const PARTITION_SPLIT: usize = 3;
const PARTITION_HORZ_A: usize = 4;
const PARTITION_HORZ_B: usize = 5;
const PARTITION_VERT_A: usize = 6;
const PARTITION_VERT_B: usize = 7;
const PARTITION_HORZ_4: usize = 8;
const PARTITION_VERT_4: usize = 9;

const PARTITION_SUBSIZE: [[usize; BLOCK_SIZES]; 10] = [
    [
        BLOCK_4X4,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_8X8,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_16X16,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_32X32,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_64X64,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_128X128,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
    ],
    [
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_8X4,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_16X8,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_32X16,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_64X32,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_128X64,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
    ],
    [
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_4X8,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_8X16,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_16X32,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_32X64,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_64X128,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
    ],
    [
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_4X4,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_8X8,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_16X16,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_32X32,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_64X64,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
    ],
    [
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_8X4,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_16X8,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_32X16,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_64X32,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_128X64,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
    ],
    [
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_8X4,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_16X8,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_32X16,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_64X32,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_128X64,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
    ],
    [
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_4X8,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_8X16,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_16X32,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_32X64,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_64X128,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
    ],
    [
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_4X8,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_8X16,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_16X32,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_32X64,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_64X128,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
    ],
    [
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_16X4,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_32X8,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_64X16,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
    ],
    [
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_4X16,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_8X32,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_16X64,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
        BLOCK_INVALID,
    ],
];

// ---- Transform sizes ----
const TX_4X4: usize = 0;
const TX_8X8: usize = 1;
const TX_16X16: usize = 2;
const TX_32X32: usize = 3;
const TX_64X64: usize = 4;
const TX_4X8: usize = 5;
const TX_8X4: usize = 6;
const TX_8X16: usize = 7;
const TX_16X8: usize = 8;
const TX_16X32: usize = 9;
const TX_32X16: usize = 10;
const TX_32X64: usize = 11;
const TX_64X32: usize = 12;
const TX_4X16: usize = 13;
const TX_16X4: usize = 14;
const TX_8X32: usize = 15;
const TX_32X8: usize = 16;
const TX_16X64: usize = 17;
const TX_64X16: usize = 18;
const TX_SIZES: usize = 5;
const TX_SIZES_ALL: usize = 19;

const TX_WIDTH: [usize; TX_SIZES_ALL] = [
    4, 8, 16, 32, 64, 4, 8, 8, 16, 16, 32, 32, 64, 4, 16, 8, 32, 16, 64,
];
const TX_HEIGHT: [usize; TX_SIZES_ALL] = [
    4, 8, 16, 32, 64, 8, 4, 16, 8, 32, 16, 64, 32, 16, 4, 32, 8, 64, 16,
];
const TX_WIDTH_LOG2: [usize; TX_SIZES_ALL] =
    [2, 3, 4, 5, 6, 2, 3, 3, 4, 4, 5, 5, 6, 2, 4, 3, 5, 4, 6];
const TX_HEIGHT_LOG2: [usize; TX_SIZES_ALL] =
    [2, 3, 4, 5, 6, 3, 2, 4, 3, 5, 4, 6, 5, 4, 2, 5, 3, 6, 4];
const TX_SIZE_SQR: [usize; TX_SIZES_ALL] =
    [0, 1, 2, 3, 4, 0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2];
const TX_SIZE_SQR_UP: [usize; TX_SIZES_ALL] =
    [0, 1, 2, 3, 4, 1, 1, 2, 2, 3, 3, 4, 4, 2, 2, 3, 3, 4, 4];
const ADJUSTED_TX_SIZE: [usize; TX_SIZES_ALL] = [
    TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_32X32, TX_4X8, TX_8X4, TX_8X16, TX_16X8, TX_16X32,
    TX_32X16, TX_32X32, TX_32X32, TX_4X16, TX_16X4, TX_8X32, TX_32X8, TX_16X32, TX_32X16,
];
const MAX_TX_SIZE_RECT: [usize; BLOCK_SIZES] = [
    TX_4X4, TX_4X8, TX_8X4, TX_8X8, TX_8X16, TX_16X8, TX_16X16, TX_16X32, TX_32X16, TX_32X32,
    TX_32X64, TX_64X32, TX_64X64, TX_64X64, TX_64X64, TX_64X64, TX_4X16, TX_16X4, TX_8X32, TX_32X8,
    TX_16X64, TX_64X16,
];
const MAX_TX_DEPTH_TABLE: [usize; BLOCK_SIZES] = [
    0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 2, 2, 3, 3, 4, 4,
];

const SPLIT_TX_SIZE: [usize; TX_SIZES_ALL] = [
    TX_4X4, TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_4X4, TX_4X4, TX_8X8, TX_8X8, TX_16X16, TX_16X16,
    TX_32X32, TX_32X32, TX_4X8, TX_8X4, TX_8X16, TX_16X8, TX_16X32, TX_32X16,
];
const TRANSFORM_ROW_SHIFT: [u32; TX_SIZES_ALL] =
    [0, 1, 2, 2, 2, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2];

// ---- Transform types (Section 9.1) ----
const DCT_DCT: u8 = 0;
const ADST_DCT: u8 = 1;
const DCT_ADST: u8 = 2;
const ADST_ADST: u8 = 3;
const FLIPADST_DCT: u8 = 4;
const DCT_FLIPADST: u8 = 5;
const FLIPADST_FLIPADST: u8 = 6;
const ADST_FLIPADST: u8 = 7;
const FLIPADST_ADST: u8 = 8;
const IDTX: u8 = 9;
const V_DCT: u8 = 10;
const H_DCT: u8 = 11;
const V_ADST: u8 = 12;
const H_ADST: u8 = 13;
const V_FLIPADST: u8 = 14;
const H_FLIPADST: u8 = 15;

const TX_SET_DCTONLY: u8 = 0;
const TX_SET_INTRA_1: u8 = 1;
const TX_SET_INTRA_2: u8 = 2;

const TX_TYPE_INTRA_INV_SET1: [u8; 7] =
    [IDTX, DCT_DCT, V_DCT, H_DCT, ADST_ADST, ADST_DCT, DCT_ADST];
const TX_TYPE_INTRA_INV_SET2: [u8; 5] = [IDTX, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST];

const TX_CLASS_2D: usize = 0;
const TX_CLASS_HORIZ: usize = 1;
const TX_CLASS_VERT: usize = 2;

// ---- Intra modes (Section 9.1) ----
const DC_PRED: u8 = 0;
const V_PRED: u8 = 1;
const H_PRED: u8 = 2;
const D45_PRED: u8 = 3;
const D135_PRED: u8 = 4;
const D113_PRED: u8 = 5;
const D157_PRED: u8 = 6;
const D203_PRED: u8 = 7;
const D67_PRED: u8 = 8;
const SMOOTH_PRED: u8 = 9;
const SMOOTH_V_PRED: u8 = 10;
const SMOOTH_H_PRED: u8 = 11;
const PAETH_PRED: u8 = 12;
const UV_CFL_PRED: u8 = 13;

const INTRA_MODE_CONTEXT: [usize; 13] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];
const MODE_TO_ANGLE: [i32; 13] = [0, 90, 180, 45, 135, 113, 157, 203, 67, 0, 0, 0, 0];
const MODE_TO_TXFM: [u8; 14] = [
    DCT_DCT, ADST_DCT, DCT_ADST, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST, DCT_ADST, ADST_DCT,
    ADST_ADST, ADST_DCT, DCT_ADST, ADST_ADST, DCT_DCT,
];
const FILTER_INTRA_MODE_TO_INTRA_DIR: [u8; 5] = [DC_PRED, V_PRED, H_PRED, D157_PRED, DC_PRED];
const CFL_ALPHA_SIGNS_CTX_U: [usize; 8] = [0, 0, 0, 1, 2, 3, 4, 5]; // mapped below via spec table
const DR_INTRA_DERIVATIVE: [i32; 90] = [
    0, 0, 0, 1023, 0, 0, 547, 0, 0, 372, 0, 0, 0, 0, 273, 0, 0, 215, 0, 0, 178, 0, 0, 151, 0, 0,
    132, 0, 0, 116, 0, 0, 102, 0, 0, 0, 90, 0, 0, 80, 0, 0, 71, 0, 0, 64, 0, 0, 57, 0, 0, 51, 0, 0,
    45, 0, 0, 0, 40, 0, 0, 35, 0, 0, 31, 0, 0, 27, 0, 0, 23, 0, 0, 19, 0, 0, 15, 0, 0, 0, 0, 11, 0,
    0, 7, 0, 0, 3, 0, 0,
];
const SM_WEIGHTS_4: [i32; 4] = [255, 149, 85, 64];
const SM_WEIGHTS_8: [i32; 8] = [255, 197, 146, 105, 73, 50, 37, 32];
const SM_WEIGHTS_16: [i32; 16] = [
    255, 225, 196, 170, 145, 123, 102, 84, 68, 54, 43, 33, 26, 20, 17, 16,
];
const SM_WEIGHTS_32: [i32; 32] = [
    255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111, 101, 92, 83, 74, 66, 59, 52, 45,
    39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8,
];
const SM_WEIGHTS_64: [i32; 64] = [
    255, 248, 240, 233, 225, 218, 210, 203, 196, 189, 182, 176, 169, 163, 156, 150, 144, 138, 133,
    127, 121, 116, 111, 106, 101, 96, 91, 86, 82, 77, 73, 69, 65, 61, 57, 54, 50, 47, 44, 41, 38,
    35, 32, 29, 27, 25, 22, 20, 18, 16, 15, 13, 12, 10, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4,
];

const COS128_LOOKUP: [i32; 65] = [
    4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036, 4017, 3996, 3973, 3948, 3920, 3889, 3857, 3822,
    3784, 3745, 3703, 3659, 3612, 3564, 3513, 3461, 3406, 3349, 3290, 3229, 3166, 3102, 3035, 2967,
    2896, 2824, 2751, 2675, 2598, 2520, 2440, 2359, 2276, 2191, 2106, 2019, 1931, 1842, 1751, 1660,
    1567, 1474, 1380, 1285, 1189, 1092, 995, 897, 799, 700, 601, 501, 401, 301, 201, 101, 0,
];

const SIG_REF_DIFF_OFFSET: [[[i32; 2]; 5]; 3] = [
    [[0, 1], [1, 0], [1, 1], [0, 2], [2, 0]],
    [[0, 1], [1, 0], [0, 2], [0, 3], [0, 4]],
    [[0, 1], [1, 0], [2, 0], [3, 0], [4, 0]],
];
const MAG_REF_OFFSET_WITH_TX_CLASS: [[[i32; 2]; 3]; 3] = [
    [[0, 1], [1, 0], [1, 1]],
    [[0, 1], [1, 0], [0, 2]],
    [[0, 1], [1, 0], [2, 0]],
];

const SEG_LVL_ALT_Q: usize = 0;
const SEG_LVL_ALT_LF_Y_V: usize = 1;
const SEG_LVL_ALT_LF_Y_H: usize = 2;
const SEG_LVL_ALT_LF_U: usize = 3;
const SEG_LVL_ALT_LF_V: usize = 4;
const SEG_LVL_REF_FRAME: usize = 5;
const SEG_LVL_SKIP: usize = 6;
const SEG_LVL_GLOBALMV: usize = 7;
const SEG_LVL_MAX: usize = 8;
const SEGMENTATION_FEATURE_BITS: [u32; SEG_LVL_MAX] = [8, 6, 6, 6, 6, 3, 0, 0];
const SEGMENTATION_FEATURE_SIGNED: [bool; SEG_LVL_MAX] =
    [true, true, true, true, true, false, false, false];
const SEGMENTATION_FEATURE_MAX: [i32; SEG_LVL_MAX] = [255, 63, 63, 63, 63, 7, 0, 0];

const RESTORE_NONE: u8 = 0;
const RESTORE_WIENER: u8 = 1;
const RESTORE_SGRPROJ: u8 = 2;
const RESTORE_SWITCHABLE: u8 = 3;
const REMAP_LR_TYPE: [u8; 4] = [
    RESTORE_NONE,
    RESTORE_SWITCHABLE,
    RESTORE_WIENER,
    RESTORE_SGRPROJ,
];
const WIENER_TAPS_MIN: [i32; 3] = [-5, -23, -17];
const WIENER_TAPS_MAX: [i32; 3] = [10, 8, 46];
const WIENER_TAPS_K: [i32; 3] = [1, 2, 3];
const WIENER_TAPS_MID: [i32; 3] = [3, -7, 15];
const SGRPROJ_XQD_MIN: [i32; 2] = [-96, -32];
const SGRPROJ_XQD_MAX: [i32; 2] = [31, 95];
const SGRPROJ_XQD_MID: [i32; 2] = [-32, 31];
const SGRPROJ_PRJ_BITS: u32 = 7;
const SGRPROJ_RST_BITS: u32 = 4;
const SGRPROJ_SGR_BITS: u32 = 8;
const SGRPROJ_RECIP_INV: u32 = 12;

const PALETTE_COLOR_CONTEXT: [i8; 9] = [-1, -1, 0, -1, -1, 4, 3, 2, 1];
const PALETTE_NUM_NEIGHBORS: usize = 3;
const PALETTE_HASH_MULT: [u8; 3] = [1, 2, 2];

const TX_MODE_ONLY_4X4: u8 = 0;
const TX_MODE_LARGEST: u8 = 1;
const TX_MODE_SELECT: u8 = 2;

const MAX_LOOP_FILTER: i32 = 63;
const TOTAL_REFS_PER_FRAME: usize = 8;

// ---- Math helpers (Section 4.10 / 7.13) ----
#[inline]
fn clip3(lo: i32, hi: i32, v: i32) -> i32 {
    v.max(lo).min(hi)
}

#[inline]
fn clip1(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn round2(x: i32, n: u32) -> i32 {
    if n == 0 {
        x
    } else {
        (x + (1 << (n - 1))) >> n
    }
}

#[inline]
fn round2_i64(x: i64, n: u32) -> i32 {
    if n == 0 {
        x as i32
    } else {
        ((x + (1i64 << (n - 1))) >> n) as i32
    }
}

#[inline]
fn round2_signed(x: i32, n: u32) -> i32 {
    if x >= 0 {
        round2(x, n)
    } else {
        -round2(-x, n)
    }
}

#[inline]
fn tile_log2(blk_size: usize, target: usize) -> usize {
    let mut k = 0usize;
    while (blk_size << k) < target {
        k += 1;
    }
    k
}

#[inline]
fn find_tx_size(w: usize, h: usize) -> usize {
    for (tx, (&tw, &th)) in TX_WIDTH.iter().zip(TX_HEIGHT.iter()).enumerate() {
        if tw == w && th == h {
            return tx;
        }
    }
    TX_4X4
}

#[inline]
fn get_plane_residual_size(subsize: usize, plane: usize) -> usize {
    if plane == 0 {
        return subsize;
    }
    // 4:2:0 subsampling_x = 1, subsampling_y = 1
    let w = (NUM_4X4_W[subsize] >> 1).max(1);
    let h = (NUM_4X4_H[subsize] >> 1).max(1);
    for sz in 0..BLOCK_SIZES {
        if NUM_4X4_W[sz] == w && NUM_4X4_H[sz] == h {
            return sz;
        }
    }
    BLOCK_4X4
}

#[inline]
fn get_tx_class(tx_type: u8) -> usize {
    match tx_type {
        V_DCT | V_ADST | V_FLIPADST => TX_CLASS_VERT,
        H_DCT | H_ADST | H_FLIPADST => TX_CLASS_HORIZ,
        _ => TX_CLASS_2D,
    }
}

#[inline]
fn brev(n: u32, x: usize) -> usize {
    let mut t = 0usize;
    for i in 0..n {
        let bit = (x >> i) & 1;
        t = (t << 1) | bit;
    }
    t
}

#[inline]
fn cos128(angle: i32) -> i32 {
    let a = angle & 255;
    if a <= 64 {
        COS128_LOOKUP[a as usize]
    } else if a <= 128 {
        -COS128_LOOKUP[(128 - a) as usize]
    } else if a <= 192 {
        -COS128_LOOKUP[(a - 128) as usize]
    } else {
        COS128_LOOKUP[(256 - a) as usize]
    }
}

#[inline]
fn sin128(angle: i32) -> i32 {
    cos128(angle - 64)
}

// ---- Public container & header types ----

/// Parsed OBU unit (AV1 Spec Section 5.3.1).
#[derive(Debug, Clone)]
pub struct Av1Obu<'a> {
    pub obu_type: u8,
    pub temporal_id: u8,
    pub spatial_id: u8,
    pub payload: &'a [u8],
}

/// Parses a sequence of length-delimited OBUs (`obu_has_size_field == 1`).
pub fn parse_obus(mut data: &[u8]) -> Result<Vec<Av1Obu<'_>>, i32> {
    let mut out = Vec::new();
    while !data.is_empty() {
        let header = data[0];
        if (header & 0x80) != 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let obu_type = (header >> 3) & 0x0F;
        let has_ext = (header & 0x04) != 0;
        let has_size = (header & 0x02) != 0;
        let mut pos = 1usize;
        let (temporal_id, spatial_id) = if has_ext {
            if pos >= data.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let ext = data[pos];
            pos += 1;
            ((ext >> 5) & 0x07, (ext >> 3) & 0x03)
        } else {
            (0, 0)
        };
        let payload = if has_size {
            let (sz, consumed) = read_leb128_slice(&data[pos..])?;
            pos += consumed;
            let sz = sz as usize;
            if pos.saturating_add(sz) > data.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let slice = &data[pos..pos + sz];
            data = &data[pos + sz..];
            slice
        } else {
            let slice = &data[pos..];
            data = &[];
            slice
        };
        out.push(Av1Obu {
            obu_type,
            temporal_id,
            spatial_id,
            payload,
        });
    }
    Ok(out)
}

/// Parsed AV1 `av1C` codec configuration record (AV1-ISOBMFF Section 2.3.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Av1Av1CConfig {
    pub version: u8,
    pub seq_profile: u8,
    pub seq_level_idx_0: u8,
    pub seq_tier_0: u8,
    pub high_bitdepth: bool,
    pub twelve_bit: bool,
    pub monochrome: bool,
    pub chroma_subsampling_x: u8,
    pub chroma_subsampling_y: u8,
    pub chroma_sample_position: u8,
    pub config_obus: Vec<u8>,
}

/// Parses an ISO BMFF `av1C` box payload.
pub fn parse_av1c_config(data: &[u8]) -> Result<Av1Av1CConfig, i32> {
    if data.len() < 4 || (data[0] & 0x80) == 0 || (data[0] & 0x7F) != 1 {
        return Err(MF_E_INVALIDMEDIATYPE);
    }
    Ok(Av1Av1CConfig {
        version: data[0] & 0x7F,
        seq_profile: (data[1] >> 5) & 0x07,
        seq_level_idx_0: data[1] & 0x1F,
        seq_tier_0: (data[2] >> 7) & 1,
        high_bitdepth: ((data[2] >> 6) & 1) != 0,
        twelve_bit: ((data[2] >> 5) & 1) != 0,
        monochrome: ((data[2] >> 4) & 1) != 0,
        chroma_subsampling_x: (data[2] >> 3) & 1,
        chroma_subsampling_y: (data[2] >> 2) & 1,
        chroma_sample_position: data[2] & 0x03,
        config_obus: data[4..].to_vec(),
    })
}

/// Parsed IVF container header and raw frame chunks.
#[derive(Debug, Clone)]
pub struct IvfFile {
    pub width: u16,
    pub height: u16,
    pub rate: u32,
    pub scale: u32,
    pub frames: Vec<Vec<u8>>,
}

/// Parses an IVF (`DKIF`) stream containing AV1 (`AV01`) frames.
pub fn parse_ivf_frames(data: &[u8]) -> Result<IvfFile, i32> {
    if data.len() < 32 || &data[0..4] != b"DKIF" || &data[8..12] != b"AV01" {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let header_len = u16::from_le_bytes([data[6], data[7]]) as usize;
    if header_len < 32 || header_len > data.len() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let width = u16::from_le_bytes([data[12], data[13]]);
    let height = u16::from_le_bytes([data[14], data[15]]);
    let rate = u32::from_le_bytes([data[16], data[17], data[18], data[19]]);
    let scale = u32::from_le_bytes([data[20], data[21], data[22], data[23]]);
    let mut pos = header_len;
    let mut frames = Vec::new();
    while pos + 12 <= data.len() {
        let sz =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 12;
        if pos.saturating_add(sz) > data.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        frames.push(data[pos..pos + sz].to_vec());
        pos += sz;
    }
    Ok(IvfFile {
        width,
        height,
        rate,
        scale,
        frames,
    })
}

/// Minimal ISO BMFF (`mp4`) extractor for `av01` video track samples and `av1C` config.
pub fn parse_mp4_av1_frames(data: &[u8]) -> Result<(Av1Av1CConfig, Vec<Vec<u8>>), i32> {
    let mut av1c: Option<Av1Av1CConfig> = None;
    let mut stsz: Vec<usize> = Vec::new();
    let mut stco: Vec<u64> = Vec::new();
    let mut stsc: Vec<(u32, u32)> = Vec::new();
    let mut found_av01_track = false;

    fn walk_boxes(
        buf: &[u8],
        depth: usize,
        in_av01_trak: &mut bool,
        av1c: &mut Option<Av1Av1CConfig>,
        stsz: &mut Vec<usize>,
        stco: &mut Vec<u64>,
        stsc: &mut Vec<(u32, u32)>,
        found: &mut bool,
    ) -> Result<(), i32> {
        if depth > MAX_MP4_BOX_DEPTH {
            return Ok(());
        }
        let mut pos = 0usize;
        while pos + 8 <= buf.len() {
            let sz32 = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
            let typ = &buf[pos + 4..pos + 8];
            let (hdr, total) = if sz32 == 1 {
                if pos + 16 > buf.len() {
                    break;
                }
                let sz64 = u64::from_be_bytes([
                    buf[pos + 8],
                    buf[pos + 9],
                    buf[pos + 10],
                    buf[pos + 11],
                    buf[pos + 12],
                    buf[pos + 13],
                    buf[pos + 14],
                    buf[pos + 15],
                ]);
                (16usize, sz64 as usize)
            } else if sz32 == 0 {
                (8usize, buf.len() - pos)
            } else {
                (8usize, sz32 as usize)
            };
            if total < hdr || pos.saturating_add(total) > buf.len() {
                break;
            }
            let body = &buf[pos + hdr..pos + total];
            match typ {
                b"moov" | b"mdia" | b"minf" | b"stbl" => {
                    walk_boxes(body, depth + 1, in_av01_trak, av1c, stsz, stco, stsc, found)?;
                }
                b"trak" => {
                    let mut trak_av01 = false;
                    let mut t_av1c = None;
                    let mut t_stsz = Vec::new();
                    let mut t_stco = Vec::new();
                    let mut t_stsc = Vec::new();
                    walk_boxes(
                        body,
                        depth + 1,
                        &mut trak_av01,
                        &mut t_av1c,
                        &mut t_stsz,
                        &mut t_stco,
                        &mut t_stsc,
                        found,
                    )?;
                    if trak_av01 && !*found {
                        *found = true;
                        *av1c = t_av1c;
                        *stsz = t_stsz;
                        *stco = t_stco;
                        *stsc = t_stsc;
                    }
                }
                b"stsd" => {
                    if body.len() >= 8 {
                        let count = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                        let mut p = 8usize;
                        for _ in 0..count {
                            if p + 8 > body.len() {
                                break;
                            }
                            let esz = u32::from_be_bytes([
                                body[p],
                                body[p + 1],
                                body[p + 2],
                                body[p + 3],
                            ]) as usize;
                            let etyp = &body[p + 4..p + 8];
                            if esz < 8 || p + esz > body.len() {
                                break;
                            }
                            if etyp == b"av01" && esz >= 86 {
                                *in_av01_trak = true;
                                walk_boxes(
                                    &body[p + 86..p + esz],
                                    depth + 1,
                                    in_av01_trak,
                                    av1c,
                                    stsz,
                                    stco,
                                    stsc,
                                    found,
                                )?;
                            }
                            p += esz;
                        }
                    }
                }
                b"av1C" => {
                    if *in_av01_trak {
                        *av1c = Some(parse_av1c_config(body)?);
                    }
                }
                b"stsz" => {
                    if body.len() >= 12 {
                        let def_sz = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                        let count =
                            u32::from_be_bytes([body[8], body[9], body[10], body[11]]) as usize;
                        stsz.clear();
                        if def_sz != 0 {
                            stsz.resize(count, def_sz as usize);
                        } else if body.len() >= 12 + count * 4 {
                            for i in 0..count {
                                let o = 12 + i * 4;
                                stsz.push(u32::from_be_bytes([
                                    body[o],
                                    body[o + 1],
                                    body[o + 2],
                                    body[o + 3],
                                ]) as usize);
                            }
                        }
                    }
                }
                b"stco" => {
                    if body.len() >= 8 {
                        let count =
                            u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                        stco.clear();
                        if body.len() >= 8 + count * 4 {
                            for i in 0..count {
                                let o = 8 + i * 4;
                                stco.push(u64::from(u32::from_be_bytes([
                                    body[o],
                                    body[o + 1],
                                    body[o + 2],
                                    body[o + 3],
                                ])));
                            }
                        }
                    }
                }
                b"co64" => {
                    if body.len() >= 8 {
                        let count =
                            u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                        stco.clear();
                        if body.len() >= 8 + count * 8 {
                            for i in 0..count {
                                let o = 8 + i * 8;
                                stco.push(u64::from_be_bytes([
                                    body[o],
                                    body[o + 1],
                                    body[o + 2],
                                    body[o + 3],
                                    body[o + 4],
                                    body[o + 5],
                                    body[o + 6],
                                    body[o + 7],
                                ]));
                            }
                        }
                    }
                }
                b"stsc" if body.len() >= 8 => {
                    let count = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                    stsc.clear();
                    if body.len() >= 8 + count * 12 {
                        for i in 0..count {
                            let o = 8 + i * 12;
                            let first_chunk = u32::from_be_bytes([
                                body[o],
                                body[o + 1],
                                body[o + 2],
                                body[o + 3],
                            ]);
                            let spc = u32::from_be_bytes([
                                body[o + 4],
                                body[o + 5],
                                body[o + 6],
                                body[o + 7],
                            ]);
                            stsc.push((first_chunk, spc));
                        }
                    }
                }
                _ => {}
            }
            pos += total;
        }
        Ok(())
    }

    let mut dummy = false;
    walk_boxes(
        data,
        0,
        &mut dummy,
        &mut av1c,
        &mut stsz,
        &mut stco,
        &mut stsc,
        &mut found_av01_track,
    )?;
    let cfg = av1c.ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
    if stco.is_empty() || stsz.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }

    let mut frames = Vec::with_capacity(stsz.len());
    let mut sample_idx = 0usize;
    for (ci, &chunk_off) in stco.iter().enumerate() {
        let chunk_num = (ci + 1) as u32;
        let mut spc = 1u32;
        for &(fc, s) in &stsc {
            if chunk_num >= fc {
                spc = s;
            }
        }
        let mut off = chunk_off as usize;
        for _ in 0..spc {
            if sample_idx >= stsz.len() {
                break;
            }
            let sz = stsz[sample_idx];
            if off.saturating_add(sz) > data.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            frames.push(data[off..off + sz].to_vec());
            off += sz;
            sample_idx += 1;
        }
    }
    Ok((cfg, frames))
}

/// Extracts `V_AV1` samples and optional `CodecPrivate` (`av1C`) using `mfplat_ebml::parse_ebml`.
pub fn parse_webm_av1_frames(data: &[u8]) -> Result<(Option<Av1Av1CConfig>, Vec<Vec<u8>>), i32> {
    let parsed = super::parse_ebml(data)?;
    for stream in parsed.streams {
        if let super::EbmlStreamInfo::Video {
            subtype,
            codec_private,
            samples,
            ..
        } = stream
        {
            if subtype == crate::mfplat_com::MF_VIDEO_FORMAT_AV01 {
                let cfg = if codec_private.len() >= 4 {
                    parse_av1c_config(&codec_private).ok()
                } else {
                    None
                };
                let mut frames = Vec::with_capacity(samples.len());
                for s in samples {
                    let start = s.offset;
                    let end = start.saturating_add(s.size);
                    if end > data.len() {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    frames.push(data[start..end].to_vec());
                }
                return Ok((cfg, frames));
            }
        }
    }
    Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
}

// ---- Sequence Header (Section 5.5) ----

#[derive(Debug, Clone)]
pub struct Av1SequenceHeader {
    pub seq_profile: u8,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    pub timing_info_present_flag: bool,
    pub decoder_model_info_present_flag: bool,
    pub buffer_delay_length_minus_1: u8,
    pub frame_width_bits_minus_1: u8,
    pub frame_height_bits_minus_1: u8,
    pub max_frame_width: u32,
    pub max_frame_height: u32,
    pub frame_id_numbers_present_flag: bool,
    pub delta_frame_id_length_minus_2: u8,
    pub additional_frame_id_length_minus_1: u8,
    pub use_128x128_superblock: bool,
    pub enable_filter_intra: bool,
    pub enable_intra_edge_filter: bool,
    pub enable_interintra_compound: bool,
    pub enable_masked_compound: bool,
    pub enable_warped_motion: bool,
    pub enable_dual_filter: bool,
    pub enable_order_hint: bool,
    pub enable_jnt_comp: bool,
    pub enable_ref_frame_mvs: bool,
    pub seq_force_screen_content_tools: u8,
    pub seq_force_integer_mv: u8,
    pub order_hint_bits: u8,
    pub enable_superres: bool,
    pub enable_cdef: bool,
    pub enable_restoration: bool,
    pub bit_depth: u8,
    pub mono_chrome: bool,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub color_range: bool,
    pub subsampling_x: u8,
    pub subsampling_y: u8,
    pub chroma_sample_position: u8,
    pub film_grain_params_present: bool,
}

impl Av1SequenceHeader {
    /// Parses an `OBU_SEQUENCE_HEADER` payload (AV1 Spec Section 5.5).
    pub fn parse(payload: &[u8]) -> Result<Self, i32> {
        let mut br = Av1BitReader::new(payload);
        let seq_profile = br.read_bits(3)? as u8;
        if seq_profile != 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let still_picture = br.read_bit()? != 0;
        let reduced_still_picture_header = br.read_bit()? != 0;

        let mut timing_info_present_flag = false;
        let mut decoder_model_info_present_flag = false;
        let mut buffer_delay_length_minus_1 = 0u8;

        if reduced_still_picture_header {
            let _seq_level_idx_0 = br.read_bits(5)?;
        } else {
            timing_info_present_flag = br.read_bit()? != 0;
            if timing_info_present_flag {
                let _num_units = br.read_bits(32)?;
                let _time_scale = br.read_bits(32)?;
                let equal_pic_interval = br.read_bit()? != 0;
                if equal_pic_interval {
                    let _ = br.read_uvlc()?;
                }
                decoder_model_info_present_flag = br.read_bit()? != 0;
                if decoder_model_info_present_flag {
                    buffer_delay_length_minus_1 = br.read_bits(5)? as u8;
                    let _num_units_tick = br.read_bits(32)?;
                    let _buf_rem_len = br.read_bits(5)?;
                    let _frame_pres_len = br.read_bits(5)?;
                }
            }
            let initial_display_delay_present_flag = br.read_bit()? != 0;
            let operating_points_cnt_minus_1 = br.read_bits(5)? as usize;
            for _ in 0..=operating_points_cnt_minus_1 {
                let _op_idc = br.read_bits(12)?;
                let level = br.read_bits(5)?;
                if level > 7 {
                    let _tier = br.read_bit()?;
                }
                if decoder_model_info_present_flag {
                    let present = br.read_bit()? != 0;
                    if present {
                        let n = u32::from(buffer_delay_length_minus_1) + 1;
                        br.skip_bits(n as usize)?;
                        br.skip_bits(n as usize)?;
                        let _low_delay = br.read_bit()?;
                    }
                }
                if initial_display_delay_present_flag {
                    let present = br.read_bit()? != 0;
                    if present {
                        let _ = br.read_bits(4)?;
                    }
                }
            }
        }

        let frame_width_bits_minus_1 = br.read_bits(4)? as u8;
        let frame_height_bits_minus_1 = br.read_bits(4)? as u8;
        let max_frame_width = br.read_bits(u32::from(frame_width_bits_minus_1) + 1)? + 1;
        let max_frame_height = br.read_bits(u32::from(frame_height_bits_minus_1) + 1)? + 1;
        if max_frame_width > MAX_AV1_WIDTH || max_frame_height > MAX_AV1_HEIGHT {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        let mut frame_id_numbers_present_flag = false;
        let mut delta_frame_id_length_minus_2 = 0u8;
        let mut additional_frame_id_length_minus_1 = 0u8;
        if !reduced_still_picture_header {
            frame_id_numbers_present_flag = br.read_bit()? != 0;
            if frame_id_numbers_present_flag {
                delta_frame_id_length_minus_2 = br.read_bits(4)? as u8;
                additional_frame_id_length_minus_1 = br.read_bits(3)? as u8;
            }
        }

        let use_128x128_superblock = br.read_bit()? != 0;
        let enable_filter_intra = br.read_bit()? != 0;
        let enable_intra_edge_filter = br.read_bit()? != 0;

        let mut enable_interintra_compound = false;
        let mut enable_masked_compound = false;
        let mut enable_warped_motion = false;
        let mut enable_dual_filter = false;
        let mut enable_order_hint = false;
        let mut enable_jnt_comp = false;
        let mut enable_ref_frame_mvs = false;
        let mut seq_force_screen_content_tools = 2u8;
        let mut seq_force_integer_mv = 2u8;
        let mut order_hint_bits = 0u8;

        if !reduced_still_picture_header {
            enable_interintra_compound = br.read_bit()? != 0;
            enable_masked_compound = br.read_bit()? != 0;
            enable_warped_motion = br.read_bit()? != 0;
            enable_dual_filter = br.read_bit()? != 0;
            enable_order_hint = br.read_bit()? != 0;
            if enable_order_hint {
                enable_jnt_comp = br.read_bit()? != 0;
                enable_ref_frame_mvs = br.read_bit()? != 0;
            }
            let seq_choose_sct = br.read_bit()? != 0;
            seq_force_screen_content_tools = if seq_choose_sct {
                2
            } else {
                br.read_bit()? as u8
            };
            if seq_force_screen_content_tools > 0 {
                let seq_choose_int_mv = br.read_bit()? != 0;
                seq_force_integer_mv = if seq_choose_int_mv {
                    2
                } else {
                    br.read_bit()? as u8
                };
            }
            if enable_order_hint {
                order_hint_bits = br.read_bits(3)? as u8 + 1;
            }
        }

        let enable_superres = br.read_bit()? != 0;
        let enable_cdef = br.read_bit()? != 0;
        let enable_restoration = br.read_bit()? != 0;

        // color_config() (Section 5.5.2)
        let high_bitdepth = br.read_bit()? != 0;
        if high_bitdepth {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let bit_depth = 8u8;
        let mono_chrome = br.read_bit()? != 0;
        if mono_chrome {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let color_desc_present = br.read_bit()? != 0;
        let (color_primaries, transfer_characteristics, matrix_coefficients) = if color_desc_present
        {
            (
                br.read_bits(8)? as u8,
                br.read_bits(8)? as u8,
                br.read_bits(8)? as u8,
            )
        } else {
            (2, 2, 2) // unspecified
        };
        let (color_range, subsampling_x, subsampling_y, chroma_sample_position) =
            if color_primaries == 1 && transfer_characteristics == 13 && matrix_coefficients == 0 {
                (true, 0, 0, 0)
            } else {
                let cr = br.read_bit()? != 0;
                // Profile 0 forces 4:2:0
                let csp = br.read_bits(2)? as u8;
                (cr, 1, 1, csp)
            };
        let _separate_uv_delta_q = br.read_bit()? != 0;
        if subsampling_x != 1 || subsampling_y != 1 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let film_grain_params_present = br.read_bit()? != 0;

        Ok(Self {
            seq_profile,
            still_picture,
            reduced_still_picture_header,
            timing_info_present_flag,
            decoder_model_info_present_flag,
            buffer_delay_length_minus_1,
            frame_width_bits_minus_1,
            frame_height_bits_minus_1,
            max_frame_width,
            max_frame_height,
            frame_id_numbers_present_flag,
            delta_frame_id_length_minus_2,
            additional_frame_id_length_minus_1,
            use_128x128_superblock,
            enable_filter_intra,
            enable_intra_edge_filter,
            enable_interintra_compound,
            enable_masked_compound,
            enable_warped_motion,
            enable_dual_filter,
            enable_order_hint,
            enable_jnt_comp,
            enable_ref_frame_mvs,
            seq_force_screen_content_tools,
            seq_force_integer_mv,
            order_hint_bits,
            enable_superres,
            enable_cdef,
            enable_restoration,
            bit_depth,
            mono_chrome,
            color_primaries,
            transfer_characteristics,
            matrix_coefficients,
            color_range,
            subsampling_x,
            subsampling_y,
            chroma_sample_position,
            film_grain_params_present,
        })
    }
}

// ---- Tile info & Uncompressed Frame Header (Section 5.9) ----

#[derive(Debug, Clone)]
pub struct Av1FrameHeader {
    pub show_existing_frame: bool,
    pub frame_type: u8,
    pub show_frame: bool,
    pub disable_cdf_update: bool,
    pub allow_screen_content_tools: bool,
    pub frame_width: u32,
    pub frame_height: u32,
    pub upscaled_width: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub superres_denom: u32,
    pub mi_cols: usize,
    pub mi_rows: usize,
    pub tile_cols: usize,
    pub tile_rows: usize,
    pub tile_cols_log2: usize,
    pub tile_rows_log2: usize,
    pub mi_col_starts: Vec<usize>,
    pub mi_row_starts: Vec<usize>,
    pub context_update_tile_id: usize,
    pub tile_size_bytes: usize,
    pub base_q_idx: i32,
    pub delta_q_y_dc: i32,
    pub delta_q_u_dc: i32,
    pub delta_q_u_ac: i32,
    pub delta_q_v_dc: i32,
    pub delta_q_v_ac: i32,
    pub using_qmatrix: bool,
    pub seg_enabled: bool,
    pub seg_update_map: bool,
    pub seg_temporal_update: bool,
    pub seg_update_data: bool,
    pub seg_feature_enabled: [[bool; SEG_LVL_MAX]; 8],
    pub seg_feature_data: [[i32; SEG_LVL_MAX]; 8],
    pub seg_id_pre_skip: bool,
    pub last_active_seg_id: usize,
    pub delta_q_present: bool,
    pub delta_q_res: u32,
    pub delta_lf_present: bool,
    pub delta_lf_res: u32,
    pub delta_lf_multi: bool,
    pub coded_lossless: bool,
    pub all_lossless: bool,
    pub lossless_array: [bool; 8],
    pub seg_qm_level: [[u8; 8]; 3],
    pub loop_filter_level: [i32; 4],
    pub loop_filter_sharpness: i32,
    pub loop_filter_delta_enabled: bool,
    pub loop_filter_ref_deltas: [i32; TOTAL_REFS_PER_FRAME],
    pub loop_filter_mode_deltas: [i32; 2],
    pub cdef_damping: u32,
    pub cdef_bits: u32,
    pub cdef_y_pri_strength: [i32; 8],
    pub cdef_y_sec_strength: [i32; 8],
    pub cdef_uv_pri_strength: [i32; 8],
    pub cdef_uv_sec_strength: [i32; 8],
    pub frame_restoration_type: [u8; 3],
    pub loop_restoration_size: [usize; 3],
    pub uses_lr: bool,
    pub uses_chroma_lr: bool,
    pub tx_mode: u8,
    pub reduced_tx_set: bool,
    pub allow_intrabc: bool,
    pub header_bytes: usize,
}

impl Av1FrameHeader {
    /// Parses an uncompressed frame header from `data`, returning the header
    /// (with `header_bytes` pointing to the start of tile data if `OBU_FRAME`).
    pub fn parse(seq: &Av1SequenceHeader, data: &[u8]) -> Result<Self, i32> {
        Self::parse_full(seq, data)
    }

    fn parse_full(seq: &Av1SequenceHeader, data: &[u8]) -> Result<Self, i32> {
        let mut br = Av1BitReader::new(data);
        let id_len = if seq.frame_id_numbers_present_flag {
            u32::from(seq.additional_frame_id_length_minus_1)
                + u32::from(seq.delta_frame_id_length_minus_2)
                + 3
        } else {
            0
        };
        let all_frames = 255u8;
        let frame_type: u8;
        let show_frame: bool;
        let mut frame_size_override_flag = false;
        let mut allow_intrabc = false;

        if seq.reduced_still_picture_header {
            frame_type = KEY_FRAME;
            show_frame = true;
        } else {
            let show_existing_frame = br.read_bit()? != 0;
            if show_existing_frame {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            frame_type = br.read_bits(2)? as u8;
            show_frame = br.read_bit()? != 0;
            if frame_type != KEY_FRAME && frame_type != INTRA_ONLY_FRAME {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            if !show_frame {
                let _showable_frame = br.read_bit()?;
            }
            if !(frame_type == KEY_FRAME && show_frame) {
                let _error_resilient_mode = br.read_bit()? != 0;
            }
        }
        let disable_cdf_update = br.read_bit()? != 0;
        let allow_screen_content_tools = if seq.seq_force_screen_content_tools == 2 {
            br.read_bit()? != 0
        } else {
            seq.seq_force_screen_content_tools != 0
        };
        if allow_screen_content_tools && seq.seq_force_integer_mv == 2 {
            let _force_integer_mv = br.read_bit()?;
        }
        if !seq.reduced_still_picture_header {
            if seq.frame_id_numbers_present_flag {
                br.skip_bits(id_len as usize)?;
            }
            frame_size_override_flag = br.read_bit()? != 0;
            if seq.enable_order_hint {
                br.skip_bits(seq.order_hint_bits as usize)?;
            }
            if !(frame_type == KEY_FRAME && show_frame) {
                let _refresh_frame_flags = br.read_bits(8)? as u8;
                let _ = all_frames;
            }
        }

        // frame_size() & render_size() (for KEY_FRAME / INTRA_ONLY_FRAME)
        let mut upscaled_width = seq.max_frame_width;
        let mut frame_height = seq.max_frame_height;
        if frame_size_override_flag {
            upscaled_width = br.read_bits(u32::from(seq.frame_width_bits_minus_1) + 1)? + 1;
            frame_height = br.read_bits(u32::from(seq.frame_height_bits_minus_1) + 1)? + 1;
        }
        let superres_denom = parse_superres(&mut br, seq, upscaled_width)?;
        let frame_width = (upscaled_width * 8 + (superres_denom / 2)) / superres_denom;
        let (render_width, render_height) =
            parse_render_size(&mut br, upscaled_width, frame_height)?;

        if frame_width > MAX_AV1_WIDTH || frame_height > MAX_AV1_HEIGHT {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        if allow_screen_content_tools && upscaled_width == frame_width {
            allow_intrabc = br.read_bit()? != 0;
        }
        if allow_intrabc {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        let mi_cols = 2 * ((frame_width as usize + 7) >> 3);
        let mi_rows = 2 * ((frame_height as usize + 7) >> 3);

        let disable_frame_end_update_cdf = if seq.reduced_still_picture_header || disable_cdf_update
        {
            true
        } else {
            br.read_bit()? != 0
        };
        let _ = disable_frame_end_update_cdf;

        // tile_info() (Section 5.9.15)
        let sb_cols = if seq.use_128x128_superblock {
            (mi_cols + 31) >> 5
        } else {
            (mi_cols + 15) >> 4
        };
        let sb_rows = if seq.use_128x128_superblock {
            (mi_rows + 31) >> 5
        } else {
            (mi_rows + 15) >> 4
        };
        let sb_shift = if seq.use_128x128_superblock { 5 } else { 4 };
        let sb_size = sb_shift + 2;
        let max_tile_width_sb = 4096usize >> sb_size;
        let max_tile_area_sb = (4096usize * 2304usize) >> (2 * sb_size);
        let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
        let max_log2_tile_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
        let max_log2_tile_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
        let min_log2_tiles = tile_log2(max_tile_area_sb, sb_rows * sb_cols).max(min_log2_tile_cols);

        let uniform_tile_spacing_flag = br.read_bit()? != 0;
        let mut mi_col_starts = Vec::new();
        let mut mi_row_starts = Vec::new();
        let mut tile_cols_log2 = min_log2_tile_cols;
        let tile_rows_log2;
        let mut widest_tile_sb = 0usize;

        if uniform_tile_spacing_flag {
            while tile_cols_log2 < max_log2_tile_cols {
                if br.read_bit()? != 0 {
                    tile_cols_log2 += 1;
                } else {
                    break;
                }
            }
            let tile_width_sb = (sb_cols + (1 << tile_cols_log2) - 1) >> tile_cols_log2;
            let mut start_sb = 0usize;
            while start_sb < sb_cols {
                mi_col_starts.push(start_sb << sb_shift);
                start_sb += tile_width_sb;
            }
            mi_col_starts.push(mi_cols);

            let min_log2_tile_rows = min_log2_tiles.saturating_sub(tile_cols_log2);
            let mut tr_log2 = min_log2_tile_rows;
            while tr_log2 < max_log2_tile_rows {
                if br.read_bit()? != 0 {
                    tr_log2 += 1;
                } else {
                    break;
                }
            }
            tile_rows_log2 = tr_log2;
            let tile_height_sb = (sb_rows + (1 << tile_rows_log2) - 1) >> tile_rows_log2;
            let mut start_sb = 0usize;
            while start_sb < sb_rows {
                mi_row_starts.push(start_sb << sb_shift);
                start_sb += tile_height_sb;
            }
            mi_row_starts.push(mi_rows);
        } else {
            let mut start_sb = 0usize;
            let mut max_w = max_tile_width_sb;
            while start_sb < sb_cols {
                mi_col_starts.push(start_sb << sb_shift);
                max_w = (sb_cols - start_sb).min(max_tile_width_sb);
                let size_sb = br.read_ns(max_w as u32)? as usize + 1;
                widest_tile_sb = widest_tile_sb.max(size_sb);
                start_sb += size_sb;
            }
            mi_col_starts.push(mi_cols);
            tile_cols_log2 = tile_log2(1, mi_col_starts.len() - 1);

            let max_tile_height_sb = if min_log2_tiles > 0 {
                max_tile_area_sb >> (tile_cols_log2.min(min_log2_tiles))
            } else {
                max_tile_area_sb
            };
            let max_tile_height_sb = (max_tile_area_sb / widest_tile_sb.max(1))
                .max(1)
                .min(max_tile_height_sb.max(sb_rows));
            let _ = max_w;
            let mut start_sb = 0usize;
            while start_sb < sb_rows {
                mi_row_starts.push(start_sb << sb_shift);
                let max_h = (sb_rows - start_sb).min(max_tile_height_sb);
                let size_sb = br.read_ns(max_h as u32)? as usize + 1;
                start_sb += size_sb;
            }
            mi_row_starts.push(mi_rows);
            tile_rows_log2 = tile_log2(1, mi_row_starts.len() - 1);
        }
        let tile_cols = mi_col_starts.len() - 1;
        let tile_rows = mi_row_starts.len() - 1;
        let (context_update_tile_id, tile_size_bytes) = if tile_cols_log2 > 0 || tile_rows_log2 > 0
        {
            let tid = br.read_bits((tile_rows_log2 + tile_cols_log2) as u32)? as usize;
            let tsb = br.read_bits(2)? as usize + 1;
            (tid, tsb)
        } else {
            (0, 0)
        };

        // quantization_params() (Section 5.9.12)
        let base_q_idx = br.read_bits(8)? as i32;
        let delta_q_y_dc = read_delta_q(&mut br)?;
        let delta_q_u_dc = read_delta_q(&mut br)?;
        let delta_q_u_ac = read_delta_q(&mut br)?;
        let delta_q_v_dc = delta_q_u_dc;
        let delta_q_v_ac = delta_q_u_ac;
        let using_qmatrix = br.read_bit()? != 0;
        let mut qm_y = 15u8;
        let mut qm_u = 15u8;
        let mut qm_v = 15u8;
        if using_qmatrix {
            qm_y = br.read_bits(4)? as u8;
            qm_u = br.read_bits(4)? as u8;
            qm_v = qm_u;
            let _ = (qm_y, qm_u, qm_v);
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        // segmentation_params() (Section 5.9.14)
        let seg_enabled = br.read_bit()? != 0;
        let mut seg_update_map = false;
        let seg_temporal_update = false;
        let mut seg_update_data = false;
        let mut seg_feature_enabled = [[false; SEG_LVL_MAX]; 8];
        let mut seg_feature_data = [[0i32; SEG_LVL_MAX]; 8];
        let mut seg_id_pre_skip = false;
        let mut last_active_seg_id = 0usize;
        if seg_enabled {
            seg_update_map = true;
            seg_update_data = true;
            if seg_update_data {
                for i in 0..8 {
                    for j in 0..SEG_LVL_MAX {
                        let en = br.read_bit()? != 0;
                        seg_feature_enabled[i][j] = en;
                        if en {
                            let bits = SEGMENTATION_FEATURE_BITS[j];
                            let val = if SEGMENTATION_FEATURE_SIGNED[j] {
                                let mag = br.read_bits(bits)? as i32;
                                let s = if bits > 0 { br.read_bit()? } else { 0 };
                                let v = if s != 0 { -mag } else { mag };
                                clip3(-SEGMENTATION_FEATURE_MAX[j], SEGMENTATION_FEATURE_MAX[j], v)
                            } else {
                                clip3(0, SEGMENTATION_FEATURE_MAX[j], br.read_bits(bits)? as i32)
                            };
                            seg_feature_data[i][j] = val;
                        }
                    }
                }
            }
            for i in 0..8 {
                for j in 0..SEG_LVL_MAX {
                    if seg_feature_enabled[i][j] {
                        last_active_seg_id = i;
                        if j >= SEG_LVL_REF_FRAME {
                            seg_id_pre_skip = true;
                        }
                    }
                }
            }
        }
        let _ = seg_temporal_update;

        // delta_q_params() & delta_lf_params() (Section 5.9.17 / 5.9.18)
        let mut delta_q_present = false;
        let mut delta_q_res = 0u32;
        if base_q_idx > 0 {
            delta_q_present = br.read_bit()? != 0;
        }
        if delta_q_present {
            delta_q_res = br.read_bits(2)?;
        }
        let mut delta_lf_present = false;
        let mut delta_lf_res = 0u32;
        let mut delta_lf_multi = false;
        if delta_q_present && !allow_intrabc {
            delta_lf_present = br.read_bit()? != 0;
            if delta_lf_present {
                delta_lf_res = br.read_bits(2)?;
                delta_lf_multi = br.read_bit()? != 0;
            }
        }

        // coded_lossless / all_lossless
        let mut coded_lossless = true;
        let mut lossless_array = [false; 8];
        let mut seg_qm_level = [[15u8; 8]; 3];
        for seg_id in 0..8 {
            let mut qidx = base_q_idx;
            if seg_enabled && seg_feature_enabled[seg_id][SEG_LVL_ALT_Q] {
                qidx = clip3(0, 255, base_q_idx + seg_feature_data[seg_id][SEG_LVL_ALT_Q]);
            }
            lossless_array[seg_id] = qidx == 0
                && delta_q_y_dc == 0
                && delta_q_u_dc == 0
                && delta_q_u_ac == 0
                && delta_q_v_dc == 0
                && delta_q_v_ac == 0;
            if !lossless_array[seg_id] {
                coded_lossless = false;
            }
            if using_qmatrix && !lossless_array[seg_id] {
                seg_qm_level[0][seg_id] = qm_y;
                seg_qm_level[1][seg_id] = qm_u;
                seg_qm_level[2][seg_id] = qm_v;
            }
        }
        let all_lossless = coded_lossless && (frame_width == upscaled_width);

        // loop_filter_params() (Section 5.9.11)
        let mut loop_filter_level = [0i32; 4];
        let mut loop_filter_sharpness = 0i32;
        let mut loop_filter_delta_enabled = false;
        let mut loop_filter_ref_deltas = [1i32, 0, 0, 0, -1, 0, -1, -1];
        let mut loop_filter_mode_deltas = [0i32; 2];
        if !(coded_lossless || allow_intrabc) {
            loop_filter_level[0] = br.read_bits(6)? as i32;
            loop_filter_level[1] = br.read_bits(6)? as i32;
            if loop_filter_level[0] != 0 || loop_filter_level[1] != 0 {
                loop_filter_level[2] = br.read_bits(6)? as i32;
                loop_filter_level[3] = br.read_bits(6)? as i32;
            }
            loop_filter_sharpness = br.read_bits(3)? as i32;
            loop_filter_delta_enabled = br.read_bit()? != 0;
            if loop_filter_delta_enabled {
                let update = br.read_bit()? != 0;
                if update {
                    for d in &mut loop_filter_ref_deltas {
                        if br.read_bit()? != 0 {
                            *d = br.read_su(7)?;
                        }
                    }
                    for d in &mut loop_filter_mode_deltas {
                        if br.read_bit()? != 0 {
                            *d = br.read_su(7)?;
                        }
                    }
                }
            }
        }

        // cdef_params() (Section 5.9.19)
        let mut cdef_damping = 3u32;
        let mut cdef_bits = 0u32;
        let mut cdef_y_pri_strength = [0i32; 8];
        let mut cdef_y_sec_strength = [0i32; 8];
        let mut cdef_uv_pri_strength = [0i32; 8];
        let mut cdef_uv_sec_strength = [0i32; 8];
        if !(coded_lossless || allow_intrabc || !seq.enable_cdef) {
            cdef_damping = br.read_bits(2)? + 3;
            cdef_bits = br.read_bits(2)?;
            let count = 1usize << cdef_bits;
            for i in 0..count {
                cdef_y_pri_strength[i] = br.read_bits(4)? as i32;
                let mut sec = br.read_bits(2)? as i32;
                if sec == 3 {
                    sec += 1;
                }
                cdef_y_sec_strength[i] = sec;
                cdef_uv_pri_strength[i] = br.read_bits(4)? as i32;
                let mut uv_sec = br.read_bits(2)? as i32;
                if uv_sec == 3 {
                    uv_sec += 1;
                }
                cdef_uv_sec_strength[i] = uv_sec;
            }
        }

        // lr_params() (Section 5.9.20)
        let mut frame_restoration_type = [RESTORE_NONE; 3];
        let mut loop_restoration_size = [256usize; 3];
        let mut uses_lr = false;
        let mut uses_chroma_lr = false;
        if !(all_lossless || allow_intrabc || !seq.enable_restoration) {
            for plane in 0..3 {
                let lr_type = br.read_bits(2)? as usize;
                frame_restoration_type[plane] = REMAP_LR_TYPE[lr_type];
                if frame_restoration_type[plane] != RESTORE_NONE {
                    uses_lr = true;
                    if plane > 0 {
                        uses_chroma_lr = true;
                    }
                }
            }
            if uses_lr {
                let mut lr_unit_shift = if seq.use_128x128_superblock {
                    br.read_bit()? + 1
                } else {
                    let s = br.read_bit()?;
                    if s != 0 {
                        s + br.read_bit()?
                    } else {
                        0
                    }
                };
                lr_unit_shift = lr_unit_shift.min(2);
                loop_restoration_size[0] = 1usize << (6 + lr_unit_shift);
                let lr_uv_shift = if uses_chroma_lr { br.read_bit()? } else { 0 };
                let uv_size = loop_restoration_size[0] >> lr_uv_shift;
                loop_restoration_size[1] = uv_size;
                loop_restoration_size[2] = uv_size;
            }
        }

        // read_tx_mode() (Section 5.9.21)
        let tx_mode = if coded_lossless {
            TX_MODE_ONLY_4X4
        } else if br.read_bit()? != 0 {
            TX_MODE_SELECT
        } else {
            TX_MODE_LARGEST
        };

        // frame_reference_mode() -> always SINGLE_REFERENCE for intra
        // skip_mode_params() -> disabled for intra
        // allow_warped_motion -> disabled for intra
        let reduced_tx_set = br.read_bit()? != 0;

        // global_motion_params() -> none for intra
        // film_grain_params() -> parse and skip if present
        if seq.film_grain_params_present && show_frame {
            parse_skip_film_grain(&mut br)?;
        }

        // Trailing byte alignment for uncompressed header
        br.byte_align()?;
        let header_bytes = br.byte_pos();

        Ok(Self {
            show_existing_frame: false,
            frame_type,
            show_frame,
            disable_cdf_update,
            allow_screen_content_tools,
            frame_width,
            frame_height,
            upscaled_width,
            render_width,
            render_height,
            superres_denom,
            mi_cols,
            mi_rows,
            tile_cols,
            tile_rows,
            tile_cols_log2,
            tile_rows_log2,
            mi_col_starts,
            mi_row_starts,
            context_update_tile_id,
            tile_size_bytes,
            base_q_idx,
            delta_q_y_dc,
            delta_q_u_dc,
            delta_q_u_ac,
            delta_q_v_dc,
            delta_q_v_ac,
            using_qmatrix,
            seg_enabled,
            seg_update_map,
            seg_temporal_update,
            seg_update_data,
            seg_feature_enabled,
            seg_feature_data,
            seg_id_pre_skip,
            last_active_seg_id,
            delta_q_present,
            delta_q_res,
            delta_lf_present,
            delta_lf_res,
            delta_lf_multi,
            coded_lossless,
            all_lossless,
            lossless_array,
            seg_qm_level,
            loop_filter_level,
            loop_filter_sharpness,
            loop_filter_delta_enabled,
            loop_filter_ref_deltas,
            loop_filter_mode_deltas,
            cdef_damping,
            cdef_bits,
            cdef_y_pri_strength,
            cdef_y_sec_strength,
            cdef_uv_pri_strength,
            cdef_uv_sec_strength,
            frame_restoration_type,
            loop_restoration_size,
            uses_lr,
            uses_chroma_lr,
            tx_mode,
            reduced_tx_set,
            allow_intrabc,
            header_bytes,
        })
    }

    #[inline]
    fn get_qindex(&self, ignore_delta_q: bool, segment_id: usize, current_qindex: i32) -> i32 {
        if self.seg_enabled && self.seg_feature_enabled[segment_id][SEG_LVL_ALT_Q] {
            let base = if ignore_delta_q {
                self.base_q_idx
            } else {
                current_qindex
            };
            clip3(
                0,
                255,
                base + self.seg_feature_data[segment_id][SEG_LVL_ALT_Q],
            )
        } else if !ignore_delta_q {
            current_qindex
        } else {
            self.base_q_idx
        }
    }

    #[inline]
    fn get_dc_quant(&self, plane: usize, qindex: i32) -> i32 {
        let delta = match plane {
            0 => self.delta_q_y_dc,
            1 => self.delta_q_u_dc,
            _ => self.delta_q_v_dc,
        };
        let q = clip3(0, 255, qindex + delta) as usize;
        i32::from(DC_QLOOKUP_8[q])
    }

    #[inline]
    fn get_ac_quant(&self, plane: usize, qindex: i32) -> i32 {
        let delta = match plane {
            0 => 0,
            1 => self.delta_q_u_ac,
            _ => self.delta_q_v_ac,
        };
        let q = clip3(0, 255, qindex + delta) as usize;
        i32::from(AC_QLOOKUP_8[q])
    }
}

fn read_delta_q(br: &mut Av1BitReader<'_>) -> Result<i32, i32> {
    if br.read_bit()? != 0 {
        br.read_su(7)
    } else {
        Ok(0)
    }
}

fn parse_superres(
    br: &mut Av1BitReader<'_>,
    seq: &Av1SequenceHeader,
    _upscaled_width: u32,
) -> Result<u32, i32> {
    if seq.enable_superres && br.read_bit()? != 0 {
        let coded = br.read_bits(3)?;
        Ok(coded + 9)
    } else {
        Ok(8)
    }
}

fn parse_render_size(
    br: &mut Av1BitReader<'_>,
    upscaled_width: u32,
    frame_height: u32,
) -> Result<(u32, u32), i32> {
    if br.read_bit()? != 0 {
        let rw = br.read_bits(16)? + 1;
        let rh = br.read_bits(16)? + 1;
        Ok((rw, rh))
    } else {
        Ok((upscaled_width, frame_height))
    }
}

fn parse_skip_film_grain(br: &mut Av1BitReader<'_>) -> Result<(), i32> {
    let apply_grain = br.read_bit()? != 0;
    if !apply_grain {
        return Ok(());
    }
    let _grain_seed = br.read_bits(16)?;
    let _update_grain = br.read_bit()?;
    let num_y_points = br.read_bits(4)? as usize;
    for _ in 0..num_y_points {
        br.skip_bits(16)?;
    }
    let chroma_scaling_from_luma = br.read_bit()? != 0;
    let (num_cb, num_cr) = if chroma_scaling_from_luma {
        (0, 0)
    } else {
        (br.read_bits(4)? as usize, br.read_bits(4)? as usize)
    };
    for _ in 0..(num_cb + num_cr) {
        br.skip_bits(16)?;
    }
    let _grain_scaling = br.read_bits(2)?;
    let ar_coeff_lag = br.read_bits(2)? as usize;
    let num_pos_luma = 2 * ar_coeff_lag * (ar_coeff_lag + 1);
    let num_pos_chroma = if num_y_points > 0 {
        num_pos_luma + 1
    } else {
        0
    };
    if num_y_points > 0 {
        br.skip_bits(num_pos_luma * 8)?;
    }
    if chroma_scaling_from_luma || num_cb > 0 {
        br.skip_bits(num_pos_chroma * 8)?;
    }
    if chroma_scaling_from_luma || num_cr > 0 {
        br.skip_bits(num_pos_chroma * 8)?;
    }
    let _ar_coeff_shift = br.read_bits(2)?;
    let _grain_scale_shift = br.read_bits(2)?;
    if num_cb > 0 {
        br.skip_bits(25)?;
    }
    if num_cr > 0 {
        br.skip_bits(25)?;
    }
    let _overlap = br.read_bit()?;
    let _clip_to_restricted = br.read_bit()?;
    Ok(())
}

// ---- Per-tile CDF state (Section 9.3) ----

#[derive(Clone)]
struct Av1Cdfs {
    intra_frame_y_mode: Box<[[[u16; 14]; 5]; 5]>,
    y_mode: [[u16; 14]; 4],
    uv_mode_cfl_not_allowed: [[u16; 14]; 13],
    uv_mode_cfl_allowed: [[u16; 15]; 13],
    angle_delta: [[u16; 8]; 8],
    partition_w8: [[u16; 5]; 4],
    partition_w16: [[u16; 11]; 4],
    partition_w32: [[u16; 11]; 4],
    partition_w64: [[u16; 11]; 4],
    partition_w128: [[u16; 9]; 4],
    tx_8x8: [[u16; 3]; 3],
    tx_16x16: [[u16; 4]; 3],
    tx_32x32: [[u16; 4]; 3],
    tx_64x64: [[u16; 4]; 3],
    txfm_split: [[u16; 3]; 21],
    filter_intra_mode: [u16; 6],
    filter_intra: [[u16; 3]; 22],
    segment_id: [[u16; 9]; 3],
    skip: [[u16; 3]; 3],
    palette_y_size: [[u16; 8]; 7],
    palette_uv_size: [[u16; 8]; 7],
    palette_y_color_2: [[u16; 3]; 5],
    palette_y_color_3: [[u16; 4]; 5],
    palette_y_color_4: [[u16; 5]; 5],
    palette_y_color_5: [[u16; 6]; 5],
    palette_y_color_6: [[u16; 7]; 5],
    palette_y_color_7: [[u16; 8]; 5],
    palette_y_color_8: [[u16; 9]; 5],
    palette_uv_color_2: [[u16; 3]; 5],
    palette_uv_color_3: [[u16; 4]; 5],
    palette_uv_color_4: [[u16; 5]; 5],
    palette_uv_color_5: [[u16; 6]; 5],
    palette_uv_color_6: [[u16; 7]; 5],
    palette_uv_color_7: [[u16; 8]; 5],
    palette_uv_color_8: [[u16; 9]; 5],
    palette_y_mode: [[[u16; 3]; 3]; 7],
    palette_uv_mode: [[u16; 3]; 2],
    delta_q: [u16; 5],
    delta_lf: [u16; 5],
    delta_lf_multi: [[u16; 5]; 4],
    intra_tx_type_set1: Box<[[[u16; 8]; 13]; 2]>,
    intra_tx_type_set2: Box<[[[u16; 6]; 13]; 3]>,
    cfl_sign: [u16; 9],
    cfl_alpha: [[u16; 17]; 6],
    use_wiener: [u16; 3],
    use_sgrproj: [u16; 3],
    restoration_type: [u16; 4],
    txb_skip: Box<[[[u16; 3]; 13]; 5]>,
    eob_pt_16: [[[u16; 6]; 2]; 2],
    eob_pt_32: [[[u16; 7]; 2]; 2],
    eob_pt_64: [[[u16; 8]; 2]; 2],
    eob_pt_128: [[[u16; 9]; 2]; 2],
    eob_pt_256: [[[u16; 10]; 2]; 2],
    eob_pt_512: [[u16; 11]; 2],
    eob_pt_1024: [[u16; 12]; 2],
    eob_extra: Box<[[[[u16; 3]; 9]; 2]; 5]>,
    dc_sign: [[[u16; 3]; 3]; 2],
    coeff_base_eob: Box<[[[[u16; 4]; 4]; 2]; 5]>,
    coeff_base: Box<[[[[u16; 5]; 42]; 2]; 5]>,
    coeff_br: Box<[[[[u16; 5]; 21]; 2]; 5]>,
}

impl Av1Cdfs {
    fn from_defaults(base_q_idx: i32) -> Self {
        let qctx = if base_q_idx <= 20 {
            0
        } else if base_q_idx <= 60 {
            1
        } else if base_q_idx <= 120 {
            2
        } else {
            3
        };
        Self {
            intra_frame_y_mode: Box::new(DEFAULT_INTRA_FRAME_Y_MODE_CDF),
            y_mode: DEFAULT_Y_MODE_CDF,
            uv_mode_cfl_not_allowed: DEFAULT_UV_MODE_CFL_NOT_ALLOWED_CDF,
            uv_mode_cfl_allowed: DEFAULT_UV_MODE_CFL_ALLOWED_CDF,
            angle_delta: DEFAULT_ANGLE_DELTA_CDF,
            partition_w8: DEFAULT_PARTITION_W8_CDF,
            partition_w16: DEFAULT_PARTITION_W16_CDF,
            partition_w32: DEFAULT_PARTITION_W32_CDF,
            partition_w64: DEFAULT_PARTITION_W64_CDF,
            partition_w128: DEFAULT_PARTITION_W128_CDF,
            tx_8x8: DEFAULT_TX_8X8_CDF,
            tx_16x16: DEFAULT_TX_16X16_CDF,
            tx_32x32: DEFAULT_TX_32X32_CDF,
            tx_64x64: DEFAULT_TX_64X64_CDF,
            txfm_split: DEFAULT_TXFM_SPLIT_CDF,
            filter_intra_mode: DEFAULT_FILTER_INTRA_MODE_CDF,
            filter_intra: DEFAULT_FILTER_INTRA_CDF,
            segment_id: DEFAULT_SEGMENT_ID_CDF,
            skip: DEFAULT_SKIP_CDF,
            palette_y_size: DEFAULT_PALETTE_Y_SIZE_CDF,
            palette_uv_size: DEFAULT_PALETTE_UV_SIZE_CDF,
            palette_y_color_2: DEFAULT_PALETTE_SIZE_2_Y_COLOR_CDF,
            palette_y_color_3: DEFAULT_PALETTE_SIZE_3_Y_COLOR_CDF,
            palette_y_color_4: DEFAULT_PALETTE_SIZE_4_Y_COLOR_CDF,
            palette_y_color_5: DEFAULT_PALETTE_SIZE_5_Y_COLOR_CDF,
            palette_y_color_6: DEFAULT_PALETTE_SIZE_6_Y_COLOR_CDF,
            palette_y_color_7: DEFAULT_PALETTE_SIZE_7_Y_COLOR_CDF,
            palette_y_color_8: DEFAULT_PALETTE_SIZE_8_Y_COLOR_CDF,
            palette_uv_color_2: DEFAULT_PALETTE_SIZE_2_UV_COLOR_CDF,
            palette_uv_color_3: DEFAULT_PALETTE_SIZE_3_UV_COLOR_CDF,
            palette_uv_color_4: DEFAULT_PALETTE_SIZE_4_UV_COLOR_CDF,
            palette_uv_color_5: DEFAULT_PALETTE_SIZE_5_UV_COLOR_CDF,
            palette_uv_color_6: DEFAULT_PALETTE_SIZE_6_UV_COLOR_CDF,
            palette_uv_color_7: DEFAULT_PALETTE_SIZE_7_UV_COLOR_CDF,
            palette_uv_color_8: DEFAULT_PALETTE_SIZE_8_UV_COLOR_CDF,
            palette_y_mode: DEFAULT_PALETTE_Y_MODE_CDF,
            palette_uv_mode: DEFAULT_PALETTE_UV_MODE_CDF,
            delta_q: DEFAULT_DELTA_Q_CDF,
            delta_lf: DEFAULT_DELTA_LF_CDF,
            delta_lf_multi: [DEFAULT_DELTA_LF_CDF; 4],
            intra_tx_type_set1: Box::new(DEFAULT_INTRA_TX_TYPE_SET1_CDF),
            intra_tx_type_set2: Box::new(DEFAULT_INTRA_TX_TYPE_SET2_CDF),
            cfl_sign: DEFAULT_CFL_SIGN_CDF,
            cfl_alpha: DEFAULT_CFL_ALPHA_CDF,
            use_wiener: DEFAULT_USE_WIENER_CDF,
            use_sgrproj: DEFAULT_USE_SGRPROJ_CDF,
            restoration_type: DEFAULT_RESTORATION_TYPE_CDF,
            txb_skip: Box::new(DEFAULT_TXB_SKIP_CDF[qctx]),
            eob_pt_16: DEFAULT_EOB_PT_16_CDF[qctx],
            eob_pt_32: DEFAULT_EOB_PT_32_CDF[qctx],
            eob_pt_64: DEFAULT_EOB_PT_64_CDF[qctx],
            eob_pt_128: DEFAULT_EOB_PT_128_CDF[qctx],
            eob_pt_256: DEFAULT_EOB_PT_256_CDF[qctx],
            eob_pt_512: DEFAULT_EOB_PT_512_CDF[qctx],
            eob_pt_1024: DEFAULT_EOB_PT_1024_CDF[qctx],
            eob_extra: Box::new(DEFAULT_EOB_EXTRA_CDF[qctx]),
            dc_sign: DEFAULT_DC_SIGN_CDF[qctx],
            coeff_base_eob: Box::new(DEFAULT_COEFF_BASE_EOB_CDF[qctx]),
            coeff_base: Box::new(DEFAULT_COEFF_BASE_CDF[qctx]),
            coeff_br: Box::new(DEFAULT_COEFF_BR_CDF[qctx]),
        }
    }
}

// ---- Loop restoration unit params ----
#[derive(Debug, Clone, Copy)]
struct LrUnit {
    lr_type: u8,
    wiener_v: [i32; 3],
    wiener_h: [i32; 3],
    sgr_set: usize,
    sgr_xqd: [i32; 2],
}

impl Default for LrUnit {
    fn default() -> Self {
        Self {
            lr_type: RESTORE_NONE,
            wiener_v: [0; 3],
            wiener_h: [0; 3],
            sgr_set: 0,
            sgr_xqd: [0; 2],
        }
    }
}

// ---- Frame state & decoding ----
struct FrameState {
    mi_cols: usize,
    mi_rows: usize,
    w_y: usize,
    h_y: usize,
    w_uv: usize,
    h_uv: usize,
    planes: [Vec<u8>; 3],
    // Per-4x4 MI metadata grids
    mi_sizes: Vec<u8>,
    skips: Vec<bool>,
    segment_ids: Vec<u8>,
    y_modes: Vec<u8>,
    uv_modes: Vec<u8>,
    tx_sizes: Vec<u8>,
    inter_tx_sizes: Vec<u8>,
    lf_tx_sizes: [Vec<u8>; 3],
    tx_types: Vec<u8>,
    loop_filter_levels: Vec<[i32; 4]>,
    cdef_idx: Vec<i8>,
    palette_sizes_y: Vec<u8>,
    // Loop restoration units
    lr_units: [Vec<LrUnit>; 3],
    lr_cols: [usize; 3],
    lr_rows: [usize; 3],
    // Per-4x4-unit BlockDecoded availability (AV1 Spec Section 5.11.4 / 7.11.2)
    block_decoded: [Vec<bool>; 3],
    // Palette cache metadata (Section 5.11.41)
    palette_sizes_uv: Vec<u8>,
    palette_colors_cache: [Vec<[u8; 8]>; 3],
    // Tile-local contexts
    above_level_ctx: [Vec<u8>; 3],
    left_level_ctx: [Vec<u8>; 3],
    above_dc_ctx: [Vec<u8>; 3],
    left_dc_ctx: [Vec<u8>; 3],
}

impl FrameState {
    fn new(hdr: &Av1FrameHeader) -> Self {
        let mi_cols = hdr.mi_cols;
        let mi_rows = hdr.mi_rows;
        let mi_count = mi_cols * mi_rows;
        let w_y = hdr.frame_width as usize;
        let h_y = hdr.frame_height as usize;
        let w_uv = (w_y + 1) >> 1;
        let h_uv = (h_y + 1) >> 1;
        let y_stride = mi_cols * 4;
        let y_h = mi_rows * 4;
        let uv_stride = ((mi_cols + 1) >> 1) * 4;
        let uv_h = ((mi_rows + 1) >> 1) * 4;
        let mut lr_cols = [0usize; 3];
        let mut lr_rows = [0usize; 3];
        let mut lr_units = [Vec::new(), Vec::new(), Vec::new()];
        if hdr.uses_lr {
            for plane in 0..3 {
                if hdr.frame_restoration_type[plane] != RESTORE_NONE {
                    let sub = if plane == 0 { 0 } else { 1 };
                    let pw = (hdr.frame_width as usize + sub) >> sub;
                    let ph = (hdr.frame_height as usize + sub) >> sub;
                    let unit_sz = hdr.loop_restoration_size[plane];
                    let cols = ((pw + unit_sz / 2) / unit_sz).max(1);
                    let rows = ((ph + unit_sz / 2) / unit_sz).max(1);
                    lr_cols[plane] = cols;
                    lr_rows[plane] = rows;
                    lr_units[plane] = vec![LrUnit::default(); cols * rows];
                }
            }
        }
        let _ = (w_y, h_y, w_uv, h_uv);
        Self {
            mi_cols,
            mi_rows,
            w_y: y_stride,
            h_y: y_h,
            w_uv: uv_stride,
            h_uv: uv_h,
            planes: [
                vec![128u8; y_stride * y_h],
                vec![128u8; uv_stride * uv_h],
                vec![128u8; uv_stride * uv_h],
            ],
            mi_sizes: vec![BLOCK_4X4 as u8; mi_count],
            skips: vec![false; mi_count],
            segment_ids: vec![0u8; mi_count],
            y_modes: vec![DC_PRED; mi_count],
            uv_modes: vec![DC_PRED; mi_count],
            tx_sizes: vec![TX_4X4 as u8; mi_count],
            inter_tx_sizes: vec![TX_4X4 as u8; mi_count],
            lf_tx_sizes: [
                vec![TX_4X4 as u8; mi_count],
                vec![TX_4X4 as u8; ((mi_cols + 1) >> 1) * ((mi_rows + 1) >> 1)],
                vec![TX_4X4 as u8; ((mi_cols + 1) >> 1) * ((mi_rows + 1) >> 1)],
            ],
            tx_types: vec![DCT_DCT; mi_count],
            loop_filter_levels: vec![[0i32; 4]; mi_count],
            cdef_idx: vec![-1i8; mi_cols.div_ceil(16) * mi_rows.div_ceil(16)],
            palette_sizes_y: vec![0u8; mi_count],
            lr_units,
            lr_cols,
            lr_rows,
            block_decoded: [
                vec![false; mi_cols * mi_rows],
                vec![false; ((mi_cols + 1) >> 1) * ((mi_rows + 1) >> 1)],
                vec![false; ((mi_cols + 1) >> 1) * ((mi_rows + 1) >> 1)],
            ],
            palette_sizes_uv: vec![0u8; mi_count],
            palette_colors_cache: [
                vec![[0u8; 8]; mi_count],
                vec![[0u8; 8]; mi_count],
                vec![[0u8; 8]; mi_count],
            ],
            above_level_ctx: [vec![0u8; mi_cols], vec![0u8; mi_cols], vec![0u8; mi_cols]],
            left_level_ctx: [vec![0u8; mi_rows], vec![0u8; mi_rows], vec![0u8; mi_rows]],
            above_dc_ctx: [vec![0u8; mi_cols], vec![0u8; mi_cols], vec![0u8; mi_cols]],
            left_dc_ctx: [vec![0u8; mi_rows], vec![0u8; mi_rows], vec![0u8; mi_rows]],
        }
    }

    #[inline]
    fn plane_stride(&self, plane: usize) -> usize {
        if plane == 0 {
            self.w_y
        } else {
            self.w_uv
        }
    }

    #[inline]
    fn plane_height(&self, plane: usize) -> usize {
        if plane == 0 {
            self.h_y
        } else {
            self.h_uv
        }
    }

    #[inline]
    fn mi_idx(&self, r: usize, c: usize) -> usize {
        r * self.mi_cols + c
    }

    #[inline]
    fn cdef_cols(&self) -> usize {
        self.mi_cols.div_ceil(16)
    }

    #[inline]
    fn clear_above_context(&mut self, mi_col_start: usize, mi_col_end: usize) {
        for p in 0..3 {
            let sub = if p == 0 { 0 } else { 1 };
            let s = mi_col_start >> sub;
            let e = ((mi_col_end + sub) >> sub).min(self.mi_cols);
            for c in s..e {
                self.above_level_ctx[p][c] = 0;
                self.above_dc_ctx[p][c] = 0;
            }
        }
    }

    #[inline]
    fn clear_left_context(&mut self, mi_row_start: usize, mi_row_end: usize) {
        for p in 0..3 {
            let sub = if p == 0 { 0 } else { 1 };
            let s = mi_row_start >> sub;
            let e = ((mi_row_end + sub) >> sub).min(self.mi_rows);
            for r in s..e {
                self.left_level_ctx[p][r] = 0;
                self.left_dc_ctx[p][r] = 0;
            }
        }
    }
}

struct TileCtx {
    mi_row_start: usize,
    mi_row_end: usize,
    mi_col_start: usize,
    mi_col_end: usize,
    current_qindex: i32,
    delta_lf: [i32; 4],
    ref_wiener: [[[i32; 3]; 2]; 3],
    ref_sgr_xqd: [[i32; 2]; 3],
    read_deltas: bool,
    cdef_step: usize,
    // Current block state
    mi_row: usize,
    mi_col: usize,
    mi_size: usize,
    avail_u: bool,
    avail_l: bool,
    segment_id: usize,
    skip: bool,
    lossless: bool,
    y_mode: u8,
    uv_mode: u8,
    angle_delta_y: i32,
    angle_delta_uv: i32,
    use_filter_intra: bool,
    filter_intra_mode: usize,
    cfl_alpha_u: i32,
    cfl_alpha_v: i32,
    tx_size: usize,
    palette_size_y: usize,
    palette_size_uv: usize,
    palette_colors_y: [u8; 8],
    palette_colors_u: [u8; 8],
    palette_colors_v: [u8; 8],
    palette_color_map_y: Vec<u8>,
    palette_color_map_uv: Vec<u8>,
    // Scratch buffers
    quant_buf: [i32; 1024],
    dequant_buf: [i32; 1024],
    residual_buf: [i32; 4096],
    cfl_luma_buf: [i32; 1024],
}

impl TileCtx {
    fn new(
        hdr: &Av1FrameHeader,
        mi_row_start: usize,
        mi_row_end: usize,
        mi_col_start: usize,
        mi_col_end: usize,
    ) -> Self {
        Self {
            mi_row_start,
            mi_row_end,
            mi_col_start,
            mi_col_end,
            current_qindex: hdr.base_q_idx,
            delta_lf: [0; 4],
            ref_wiener: [[WIENER_TAPS_MID; 2]; 3],
            ref_sgr_xqd: [SGRPROJ_XQD_MID; 3],
            read_deltas: false,
            cdef_step: 16,
            mi_row: 0,
            mi_col: 0,
            mi_size: BLOCK_4X4,
            avail_u: false,
            avail_l: false,
            segment_id: 0,
            skip: false,
            lossless: hdr.lossless_array[0],
            y_mode: DC_PRED,
            uv_mode: DC_PRED,
            angle_delta_y: 0,
            angle_delta_uv: 0,
            use_filter_intra: false,
            filter_intra_mode: 0,
            cfl_alpha_u: 0,
            cfl_alpha_v: 0,
            tx_size: TX_4X4,
            palette_size_y: 0,
            palette_size_uv: 0,
            palette_colors_y: [0; 8],
            palette_colors_u: [0; 8],
            palette_colors_v: [0; 8],
            palette_color_map_y: Vec::new(),
            palette_color_map_uv: Vec::new(),
            quant_buf: [0; 1024],
            dequant_buf: [0; 1024],
            residual_buf: [0; 4096],
            cfl_luma_buf: [0; 1024],
        }
    }
}

/// Standalone stateful AV1 Main Profile (8-bit 4:2:0) keyframe decoder.
#[derive(Debug, Default)]
pub struct Av1Decoder {
    seq: Option<Av1SequenceHeader>,
}

impl Av1Decoder {
    pub fn new() -> Self {
        Self { seq: None }
    }

    /// Sets or updates the active sequence header from `av1C` `config_obus`.
    pub fn set_config_obus(&mut self, config_obus: &[u8]) -> Result<(), i32> {
        for obu in parse_obus(config_obus)? {
            if obu.obu_type == OBU_SEQUENCE_HEADER {
                self.seq = Some(Av1SequenceHeader::parse(obu.payload)?);
            }
        }
        Ok(())
    }

    /// Decodes a temporal unit (one or more length-delimited OBUs) and returns
    /// any decoded keyframe / intra-only frames.
    pub fn decode_temporal_unit(&mut self, data: &[u8]) -> Result<Vec<DecodedVideoFrame>, i32> {
        let obus = parse_obus(data)?;
        let mut frames = Vec::new();
        let mut pending_hdr: Option<Av1FrameHeader> = None;
        let mut pending_tiles: Vec<u8> = Vec::new();
        let mut expecting_last_tile = false;

        for obu in obus {
            match obu.obu_type {
                OBU_TEMPORAL_DELIMITER | OBU_METADATA | OBU_PADDING => {}
                OBU_SEQUENCE_HEADER => {
                    self.seq = Some(Av1SequenceHeader::parse(obu.payload)?);
                }
                OBU_FRAME_HEADER | OBU_REDUNDANT_FRAME_HEADER => {
                    if obu.obu_type == OBU_REDUNDANT_FRAME_HEADER && pending_hdr.is_some() {
                        continue;
                    }
                    let seq = self.seq.as_ref().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                    let hdr = Av1FrameHeader::parse(seq, obu.payload)?;
                    pending_hdr = Some(hdr);
                    pending_tiles.clear();
                    expecting_last_tile = false;
                }
                OBU_TILE_GROUP => {
                    if pending_hdr.is_none() {
                        continue;
                    }
                    let hdr = pending_hdr.as_ref().unwrap();
                    let num_tiles = hdr.tile_cols * hdr.tile_rows;
                    let (_, _, is_last, body) = parse_tile_group_header(obu.payload, num_tiles)?;
                    pending_tiles.extend_from_slice(body);
                    if is_last {
                        expecting_last_tile = true;
                        let seq = self.seq.as_ref().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                        let frame = decode_frame_tiles(seq, hdr, &pending_tiles)?;
                        frames.push(frame);
                        pending_hdr = None;
                        pending_tiles.clear();
                    }
                }
                OBU_FRAME => {
                    let seq = self.seq.as_ref().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                    let hdr = Av1FrameHeader::parse(seq, obu.payload)?;
                    let tile_data = if hdr.header_bytes <= obu.payload.len() {
                        &obu.payload[hdr.header_bytes..]
                    } else {
                        &[]
                    };
                    let num_tiles = hdr.tile_cols * hdr.tile_rows;
                    let (_, _, _, body) = parse_tile_group_header(tile_data, num_tiles)?;
                    let frame = decode_frame_tiles(seq, &hdr, body)?;
                    frames.push(frame);
                    pending_hdr = None;
                    pending_tiles.clear();
                    expecting_last_tile = false;
                }
                _ => {}
            }
        }
        let _ = expecting_last_tile;
        Ok(frames)
    }

    /// Convenience helper: decodes the first keyframe from an IVF buffer.
    pub fn decode_ivf_first_frame(data: &[u8]) -> Result<DecodedVideoFrame, i32> {
        let ivf = parse_ivf_frames(data)?;
        let mut dec = Self::new();
        for f in ivf.frames {
            let out = dec.decode_temporal_unit(&f)?;
            if let Some(frame) = out.into_iter().next() {
                return Ok(frame);
            }
        }
        Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
    }

    /// Convenience helper: decodes the first keyframe from an MP4 (`av01`/`av1C`) buffer.
    pub fn decode_mp4_first_frame(data: &[u8]) -> Result<DecodedVideoFrame, i32> {
        let (cfg, samples) = parse_mp4_av1_frames(data)?;
        let mut dec = Self::new();
        if !cfg.config_obus.is_empty() {
            dec.set_config_obus(&cfg.config_obus)?;
        }
        for s in samples {
            let out = dec.decode_temporal_unit(&s)?;
            if let Some(frame) = out.into_iter().next() {
                return Ok(frame);
            }
        }
        Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
    }

    /// Convenience helper: decodes the first keyframe from a WebM (`V_AV1`) buffer.
    pub fn decode_webm_first_frame(data: &[u8]) -> Result<DecodedVideoFrame, i32> {
        let (cfg, samples) = parse_webm_av1_frames(data)?;
        let mut dec = Self::new();
        if let Some(c) = cfg {
            if !c.config_obus.is_empty() {
                dec.set_config_obus(&c.config_obus)?;
            }
        }
        for s in samples {
            let out = dec.decode_temporal_unit(&s)?;
            if let Some(frame) = out.into_iter().next() {
                return Ok(frame);
            }
        }
        Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
    }
}

fn parse_tile_group_header(
    data: &[u8],
    num_tiles: usize,
) -> Result<(usize, usize, bool, &[u8]), i32> {
    if num_tiles <= 1 {
        return Ok((0, 0, true, data));
    }
    let mut br = Av1BitReader::new(data);
    let tile_start_and_end_present = br.read_bit()? != 0;
    let (tg_start, tg_end) = if tile_start_and_end_present {
        let tile_bits =
            floor_log2(num_tiles as u32) + if num_tiles.is_power_of_two() { 0 } else { 1 };
        let s = br.read_bits(tile_bits)? as usize;
        let e = br.read_bits(tile_bits)? as usize;
        (s, e)
    } else {
        (0, num_tiles - 1)
    };
    br.byte_align()?;
    let off = br.byte_pos();
    let is_last = tg_end + 1 >= num_tiles;
    Ok((tg_start, tg_end, is_last, &data[off..]))
}

fn decode_frame_tiles(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    tile_data: &[u8],
) -> Result<DecodedVideoFrame, i32> {
    let mut st = FrameState::new(hdr);
    let num_tiles = hdr.tile_cols * hdr.tile_rows;
    let mut pos = 0usize;

    for tile_num in 0..num_tiles {
        let tr = tile_num / hdr.tile_cols;
        let tc = tile_num % hdr.tile_cols;
        let sz = if tile_num + 1 == num_tiles {
            tile_data.len().saturating_sub(pos)
        } else {
            let b = hdr.tile_size_bytes;
            if pos + b > tile_data.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let mut v = 0usize;
            for i in 0..b {
                v |= usize::from(tile_data[pos + i]) << (i * 8);
            }
            pos += b;
            v + 1
        };
        if pos.saturating_add(sz) > tile_data.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let slice = &tile_data[pos..pos + sz];
        pos += sz;

        let mut sym = Av1SymbolDecoder::new(slice, hdr.disable_cdf_update);
        let mut cdfs = Av1Cdfs::from_defaults(hdr.base_q_idx);
        // Reset BlockDecoded availability for tile (Section 5.11.2)
        for p in 0..3 {
            let sub = if p == 0 { 0 } else { 1 };
            let stride_x4 = if p == 0 {
                hdr.mi_cols
            } else {
                (hdr.mi_cols + 1) >> 1
            };
            let rs = hdr.mi_row_starts[tr] >> sub;
            let re = ((hdr.mi_row_starts[tr + 1] + sub) >> sub).min(if p == 0 {
                hdr.mi_rows
            } else {
                (hdr.mi_rows + 1) >> 1
            });
            let cs = hdr.mi_col_starts[tc] >> sub;
            let ce = ((hdr.mi_col_starts[tc + 1] + sub) >> sub).min(stride_x4);
            for rr in rs..re {
                for cc in cs..ce {
                    st.block_decoded[p][rr * stride_x4 + cc] = false;
                }
            }
        }
        let mut tctx = TileCtx::new(
            hdr,
            hdr.mi_row_starts[tr],
            hdr.mi_row_starts[tr + 1],
            hdr.mi_col_starts[tc],
            hdr.mi_col_starts[tc + 1],
        );

        let sb_step = if seq.use_128x128_superblock { 32 } else { 16 };
        let sb_size = if seq.use_128x128_superblock {
            BLOCK_128X128
        } else {
            BLOCK_64X64
        };

        let mut mi_row = tctx.mi_row_start;
        while mi_row < tctx.mi_row_end {
            st.clear_left_context(mi_row, (mi_row + sb_step).min(hdr.mi_rows));
            let mut mi_col = tctx.mi_col_start;
            while mi_col < tctx.mi_col_end {
                if mi_row == tctx.mi_row_start {
                    st.clear_above_context(mi_col, (mi_col + sb_step).min(hdr.mi_cols));
                }
                tctx.read_deltas = hdr.delta_q_present;
                // Section 5.11.2: clear_cdef
                let cdef_col = mi_col / 16;
                let cdef_row = mi_row / 16;
                let cdef_cols = st.cdef_cols();
                let cdef_rows = st.cdef_idx.len() / cdef_cols;
                let max_r = if seq.use_128x128_superblock { 2 } else { 1 };
                let max_c = if seq.use_128x128_superblock { 2 } else { 1 };
                for dr in 0..max_r {
                    for dc in 0..max_c {
                        let rr = cdef_row + dr;
                        let cc = cdef_col + dc;
                        if rr < cdef_rows && cc < cdef_cols {
                            st.cdef_idx[rr * cdef_cols + cc] = -1;
                        }
                    }
                }
                if hdr.uses_lr {
                    read_lr(
                        seq, hdr, &mut st, &mut tctx, &mut sym, &mut cdfs, mi_row, mi_col,
                    );
                }
                decode_partition(
                    seq, hdr, &mut st, &mut tctx, &mut sym, &mut cdfs, mi_row, mi_col, sb_size,
                );
                mi_col += sb_step;
            }
            mi_row += sb_step;
        }
        sym.exit_symbol()?;
    }

    // In-loop Deblocking Filter (Section 7.14)
    if !hdr.coded_lossless && !hdr.allow_intrabc {
        apply_loop_filter(hdr, &mut st);
    }

    // Save pre-CDEF planes for Loop Restoration stripe borders (AV1 Spec Section 7.17.6)
    let pre_cdef = if hdr.uses_lr && !hdr.coded_lossless && !hdr.allow_intrabc && seq.enable_cdef {
        Some(st.planes.clone())
    } else {
        None
    };

    // In-loop CDEF (Section 7.15)
    if !hdr.coded_lossless && !hdr.allow_intrabc && seq.enable_cdef {
        apply_cdef(hdr, &mut st);
    }

    // Superres upscaling (Section 7.16)
    if hdr.upscaled_width != hdr.frame_width {
        apply_superres(hdr, &mut st);
    }

    // In-loop Loop Restoration (Section 7.17)
    if hdr.uses_lr {
        apply_loop_restoration(hdr, &mut st, pre_cdef.as_ref());
    }

    // Crop to frame_width / frame_height (upscaled_width x frame_height)
    let out_w = hdr.upscaled_width as usize;
    let out_h = hdr.frame_height as usize;
    let out_cw = (out_w + 1) >> 1;
    let out_ch = (out_h + 1) >> 1;
    let sy = st.plane_stride(0);
    let suv = st.plane_stride(1);
    let mut y = Vec::with_capacity(out_w * out_h);
    let mut u = Vec::with_capacity(out_cw * out_ch);
    let mut v = Vec::with_capacity(out_cw * out_ch);
    for r in 0..out_h {
        let src = r * sy;
        y.extend_from_slice(&st.planes[0][src..src + out_w]);
    }
    for r in 0..out_ch {
        let src = r * suv;
        u.extend_from_slice(&st.planes[1][src..src + out_cw]);
        v.extend_from_slice(&st.planes[2][src..src + out_cw]);
    }

    Ok(DecodedVideoFrame {
        width: out_w as u32,
        height: out_h as u32,
        y,
        u,
        v,
        full_range: seq.color_range,
        matrix_coefficients: seq.matrix_coefficients,
    })
}

// ---- Loop restoration syntax reading (Section 5.11.57) ----
fn read_lr(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &mut FrameState,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    mi_row: usize,
    mi_col: usize,
) {
    let sb_size = if seq.use_128x128_superblock { 32 } else { 16 };
    for plane in 0..3 {
        if hdr.frame_restoration_type[plane] == RESTORE_NONE {
            continue;
        }
        let sub = if plane == 0 { 0 } else { 1 };
        let unit_sz = hdr.loop_restoration_size[plane];
        let cols = st.lr_cols[plane];
        let rows = st.lr_rows[plane];
        let mi_px = 4usize >> sub;
        let ur_start = (mi_row * mi_px).div_ceil(unit_sz);
        let ur_end = rows.min(((mi_row + sb_size) * mi_px).div_ceil(unit_sz));
        let uc_start = (mi_col * mi_px).div_ceil(unit_sz);
        let uc_end = cols.min(((mi_col + sb_size) * mi_px).div_ceil(unit_sz));
        for row_idx in ur_start..ur_end {
            for col_idx in uc_start..uc_end {
                let u = read_lr_unit(hdr, tctx, sym, cdfs, plane);
                st.lr_units[plane][row_idx * cols + col_idx] = u;
            }
        }
    }
}

fn read_lr_unit(
    hdr: &Av1FrameHeader,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    plane: usize,
) -> LrUnit {
    let lr_type = match hdr.frame_restoration_type[plane] {
        RESTORE_WIENER => {
            if sym.read_symbol(&mut cdfs.use_wiener) != 0 {
                RESTORE_WIENER
            } else {
                RESTORE_NONE
            }
        }
        RESTORE_SGRPROJ => {
            if sym.read_symbol(&mut cdfs.use_sgrproj) != 0 {
                RESTORE_SGRPROJ
            } else {
                RESTORE_NONE
            }
        }
        RESTORE_SWITCHABLE => sym.read_symbol(&mut cdfs.restoration_type) as u8,
        _ => RESTORE_NONE,
    };
    let mut unit = LrUnit {
        lr_type,
        ..LrUnit::default()
    };
    if lr_type == RESTORE_WIENER {
        for pass in 0..2 {
            let start = if plane > 0 { 1 } else { 0 };
            let mut sum = 0i32;
            let taps = if pass == 0 {
                &mut unit.wiener_v
            } else {
                &mut unit.wiener_h
            };
            if plane > 0 {
                taps[0] = 0;
            }
            for i in start..3 {
                let min_v = WIENER_TAPS_MIN[i];
                let max_v = WIENER_TAPS_MAX[i] + 1;
                let k = WIENER_TAPS_K[i];
                let r = tctx.ref_wiener[plane][pass][i];
                let v = sym.decode_signed_subexp_with_ref_bool(min_v, max_v, k, r);
                taps[i] = v;
                tctx.ref_wiener[plane][pass][i] = v;
                sum += v;
            }
            let _ = sum;
        }
    } else if lr_type == RESTORE_SGRPROJ {
        let sgr_set = sym.read_literal(4) as usize;
        unit.sgr_set = sgr_set;
        for i in 0..2 {
            let radius = SGR_PARAMS[sgr_set][i * 2];
            let min_v = SGRPROJ_XQD_MIN[i];
            let max_v = SGRPROJ_XQD_MAX[i];
            let v = if radius != 0 {
                sym.decode_signed_subexp_with_ref_bool(
                    min_v,
                    max_v + 1,
                    4,
                    tctx.ref_sgr_xqd[plane][i],
                )
            } else if i == 1 {
                clip3(
                    min_v,
                    max_v,
                    (1 << SGRPROJ_PRJ_BITS) - tctx.ref_sgr_xqd[plane][0],
                )
            } else {
                0
            };
            unit.sgr_xqd[i] = v;
            tctx.ref_sgr_xqd[plane][i] = v;
        }
    }
    unit
}

// ---- Partition recursion (Section 5.11.4) ----
#[allow(clippy::too_many_arguments)]
fn decode_partition(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &mut FrameState,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    r: usize,
    c: usize,
    b_size: usize,
) {
    if r >= hdr.mi_rows || c >= hdr.mi_cols {
        return;
    }
    let avail_u = r > tctx.mi_row_start;
    let avail_l = c > tctx.mi_col_start;
    let num4x4 = NUM_4X4_W[b_size];
    let half_block = num4x4 >> 1;
    let quarter_block = num4x4 >> 2;
    let has_rows = r + half_block < hdr.mi_rows;
    let has_cols = c + half_block < hdr.mi_cols;

    let partition = if b_size < BLOCK_8X8 {
        PARTITION_NONE
    } else if has_rows && has_cols {
        read_partition(cdfs, sym, st, r, c, b_size, avail_u, avail_l)
    } else if has_cols {
        let p = read_split_or_horz(cdfs, sym, st, r, c, b_size, avail_u, avail_l);
        if p != 0 {
            PARTITION_SPLIT
        } else {
            PARTITION_HORZ
        }
    } else if has_rows {
        let p = read_split_or_vert(cdfs, sym, st, r, c, b_size, avail_u, avail_l);
        if p != 0 {
            PARTITION_SPLIT
        } else {
            PARTITION_VERT
        }
    } else {
        PARTITION_SPLIT
    };

    let sub_size = PARTITION_SUBSIZE[partition][b_size];
    let split_size = PARTITION_SUBSIZE[PARTITION_SPLIT][b_size];

    match partition {
        PARTITION_NONE => {
            decode_block(seq, hdr, st, tctx, sym, cdfs, r, c, sub_size);
        }
        PARTITION_HORZ => {
            decode_block(seq, hdr, st, tctx, sym, cdfs, r, c, sub_size);
            if has_rows {
                decode_block(seq, hdr, st, tctx, sym, cdfs, r + half_block, c, sub_size);
            }
        }
        PARTITION_VERT => {
            decode_block(seq, hdr, st, tctx, sym, cdfs, r, c, sub_size);
            if has_cols {
                decode_block(seq, hdr, st, tctx, sym, cdfs, r, c + half_block, sub_size);
            }
        }
        PARTITION_SPLIT => {
            decode_partition(seq, hdr, st, tctx, sym, cdfs, r, c, sub_size);
            decode_partition(seq, hdr, st, tctx, sym, cdfs, r, c + half_block, sub_size);
            decode_partition(seq, hdr, st, tctx, sym, cdfs, r + half_block, c, sub_size);
            decode_partition(
                seq,
                hdr,
                st,
                tctx,
                sym,
                cdfs,
                r + half_block,
                c + half_block,
                sub_size,
            );
        }
        PARTITION_HORZ_A => {
            decode_block(seq, hdr, st, tctx, sym, cdfs, r, c, split_size);
            decode_block(seq, hdr, st, tctx, sym, cdfs, r, c + half_block, split_size);
            decode_block(seq, hdr, st, tctx, sym, cdfs, r + half_block, c, sub_size);
        }
        PARTITION_HORZ_B => {
            decode_block(seq, hdr, st, tctx, sym, cdfs, r, c, sub_size);
            decode_block(seq, hdr, st, tctx, sym, cdfs, r + half_block, c, split_size);
            decode_block(
                seq,
                hdr,
                st,
                tctx,
                sym,
                cdfs,
                r + half_block,
                c + half_block,
                split_size,
            );
        }
        PARTITION_VERT_A => {
            decode_block(seq, hdr, st, tctx, sym, cdfs, r, c, split_size);
            decode_block(seq, hdr, st, tctx, sym, cdfs, r + half_block, c, split_size);
            decode_block(seq, hdr, st, tctx, sym, cdfs, r, c + half_block, sub_size);
        }
        PARTITION_VERT_B => {
            decode_block(seq, hdr, st, tctx, sym, cdfs, r, c, sub_size);
            decode_block(seq, hdr, st, tctx, sym, cdfs, r, c + half_block, split_size);
            decode_block(
                seq,
                hdr,
                st,
                tctx,
                sym,
                cdfs,
                r + half_block,
                c + half_block,
                split_size,
            );
        }
        PARTITION_HORZ_4 => {
            for i in 0..4 {
                decode_block(
                    seq,
                    hdr,
                    st,
                    tctx,
                    sym,
                    cdfs,
                    r + i * quarter_block,
                    c,
                    sub_size,
                );
            }
        }
        PARTITION_VERT_4 => {
            for i in 0..4 {
                decode_block(
                    seq,
                    hdr,
                    st,
                    tctx,
                    sym,
                    cdfs,
                    r,
                    c + i * quarter_block,
                    sub_size,
                );
            }
        }
        _ => {}
    }
}

fn partition_ctx(
    st: &FrameState,
    r: usize,
    c: usize,
    b_size: usize,
    avail_u: bool,
    avail_l: bool,
) -> (usize, usize) {
    let bsl = MI_WIDTH_LOG2[b_size];
    let above = avail_u && (MI_WIDTH_LOG2[st.mi_sizes[st.mi_idx(r - 1, c)] as usize] < bsl);
    let left = avail_l && (MI_HEIGHT_LOG2[st.mi_sizes[st.mi_idx(r, c - 1)] as usize] < bsl);
    (bsl as usize, (usize::from(left) << 1) | usize::from(above))
}

fn read_partition(
    cdfs: &mut Av1Cdfs,
    sym: &mut Av1SymbolDecoder<'_>,
    st: &FrameState,
    r: usize,
    c: usize,
    b_size: usize,
    avail_u: bool,
    avail_l: bool,
) -> usize {
    let (bsl, ctx) = partition_ctx(st, r, c, b_size, avail_u, avail_l);
    match bsl {
        1 => sym.read_symbol(&mut cdfs.partition_w8[ctx]),
        2 => sym.read_symbol(&mut cdfs.partition_w16[ctx]),
        3 => sym.read_symbol(&mut cdfs.partition_w32[ctx]),
        4 => sym.read_symbol(&mut cdfs.partition_w64[ctx]),
        _ => sym.read_symbol(&mut cdfs.partition_w128[ctx]),
    }
}

fn read_split_or_horz(
    cdfs: &Av1Cdfs,
    sym: &mut Av1SymbolDecoder<'_>,
    st: &FrameState,
    r: usize,
    c: usize,
    b_size: usize,
    avail_u: bool,
    avail_l: bool,
) -> usize {
    let (bsl, ctx) = partition_ctx(st, r, c, b_size, avail_u, avail_l);
    let p: &[u16] = match bsl {
        2 => &cdfs.partition_w16[ctx],
        3 => &cdfs.partition_w32[ctx],
        4 => &cdfs.partition_w64[ctx],
        _ => &cdfs.partition_w128[ctx],
    };
    let mut psum = (p[PARTITION_VERT] - p[PARTITION_VERT - 1])
        + (p[PARTITION_SPLIT] - p[PARTITION_SPLIT - 1])
        + (p[PARTITION_HORZ_A] - p[PARTITION_HORZ_A - 1])
        + (p[PARTITION_VERT_A] - p[PARTITION_VERT_A - 1])
        + (p[PARTITION_VERT_B] - p[PARTITION_VERT_B - 1]);
    if b_size != BLOCK_128X128 {
        psum += p[PARTITION_VERT_4] - p[PARTITION_VERT_4 - 1];
    }
    let cdf = [(1u16 << 15) - psum, 1u16 << 15, 0u16];
    sym.read_symbol_no_update(&cdf)
}

fn read_split_or_vert(
    cdfs: &Av1Cdfs,
    sym: &mut Av1SymbolDecoder<'_>,
    st: &FrameState,
    r: usize,
    c: usize,
    b_size: usize,
    avail_u: bool,
    avail_l: bool,
) -> usize {
    let (bsl, ctx) = partition_ctx(st, r, c, b_size, avail_u, avail_l);
    let p: &[u16] = match bsl {
        2 => &cdfs.partition_w16[ctx],
        3 => &cdfs.partition_w32[ctx],
        4 => &cdfs.partition_w64[ctx],
        _ => &cdfs.partition_w128[ctx],
    };
    let mut psum = (p[PARTITION_HORZ] - p[PARTITION_HORZ - 1])
        + (p[PARTITION_SPLIT] - p[PARTITION_SPLIT - 1])
        + (p[PARTITION_HORZ_A] - p[PARTITION_HORZ_A - 1])
        + (p[PARTITION_HORZ_B] - p[PARTITION_HORZ_B - 1])
        + (p[PARTITION_VERT_A] - p[PARTITION_VERT_A - 1]);
    if b_size != BLOCK_128X128 {
        psum += p[PARTITION_HORZ_4] - p[PARTITION_HORZ_4 - 1];
    }
    let cdf = [(1u16 << 15) - psum, 1u16 << 15, 0u16];
    sym.read_symbol_no_update(&cdf)
}

// ---- Block decoding (Section 5.11.5) ----
#[allow(clippy::too_many_arguments)]
fn decode_block(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &mut FrameState,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    mi_row: usize,
    mi_col: usize,
    mi_size: usize,
) {
    if mi_row >= hdr.mi_rows || mi_col >= hdr.mi_cols {
        return;
    }
    let bw4 = NUM_4X4_W[mi_size];
    let bh4 = NUM_4X4_H[mi_size];
    tctx.mi_row = mi_row;
    tctx.mi_col = mi_col;
    tctx.mi_size = mi_size;
    tctx.avail_u = mi_row > tctx.mi_row_start;
    tctx.avail_l = mi_col > tctx.mi_col_start;

    // 1. read_segment_id()
    tctx.segment_id = if hdr.seg_enabled && hdr.seg_update_map && hdr.seg_id_pre_skip {
        read_segment_id(hdr, st, tctx, sym, cdfs)
    } else {
        0
    };
    // 2. read_skip()
    tctx.skip = if hdr.seg_enabled && hdr.seg_feature_enabled[tctx.segment_id][SEG_LVL_SKIP] {
        true
    } else {
        let mut ctx = 0usize;
        if tctx.avail_u && st.skips[st.mi_idx(mi_row - 1, mi_col)] {
            ctx += 1;
        }
        if tctx.avail_l && st.skips[st.mi_idx(mi_row, mi_col - 1)] {
            ctx += 1;
        }
        sym.read_symbol(&mut cdfs.skip[ctx]) != 0
    };
    if hdr.seg_enabled && hdr.seg_update_map && !hdr.seg_id_pre_skip {
        if !tctx.skip {
            tctx.segment_id = read_segment_id(hdr, st, tctx, sym, cdfs);
        } else {
            tctx.segment_id = 0;
        }
    }
    tctx.lossless = hdr.lossless_array[tctx.segment_id];

    // 3. read_cdef()
    if !tctx.skip && !hdr.coded_lossless && seq.enable_cdef && !hdr.allow_intrabc {
        let cdef_size4 = 16usize; // Num_4x4_Blocks_Wide[BLOCK_64X64]
        let r0 = mi_row & !(cdef_size4 - 1);
        let c0 = mi_col & !(cdef_size4 - 1);
        let r_cdef = r0 / cdef_size4;
        let c_cdef = c0 / cdef_size4;
        let cdef_cols = st.cdef_cols();
        let cdef_rows = st.cdef_idx.len() / cdef_cols;
        if st.cdef_idx[r_cdef * cdef_cols + c_cdef] == -1 {
            let idx = if hdr.cdef_bits > 0 {
                sym.read_literal(hdr.cdef_bits) as i8
            } else {
                0
            };
            let w4 = NUM_4X4_W[mi_size];
            let h4 = NUM_4X4_H[mi_size];
            let mut ii = r0;
            while ii < r0 + h4 {
                let mut jj = c0;
                while jj < c0 + w4 {
                    let rr = ii / cdef_size4;
                    let cc = jj / cdef_size4;
                    if rr < cdef_rows && cc < cdef_cols {
                        st.cdef_idx[rr * cdef_cols + cc] = idx;
                    }
                    jj += cdef_size4;
                }
                ii += cdef_size4;
            }
        }
    }

    // 4. read_delta_qindex() & read_delta_lf()
    let sb_size = if seq.use_128x128_superblock {
        BLOCK_128X128
    } else {
        BLOCK_64X64
    };
    let b_is_sb = mi_size == sb_size;
    if tctx.read_deltas && (!b_is_sb || !tctx.skip) {
        if hdr.delta_q_present {
            let delta = read_delta_q_sym(sym, &mut cdfs.delta_q);
            tctx.current_qindex =
                clip3(1, 255, tctx.current_qindex + delta * (1 << hdr.delta_q_res));
        }
        if hdr.delta_lf_present {
            let count = if hdr.delta_lf_multi { 4 } else { 1 };
            for i in 0..count {
                let d = if hdr.delta_lf_multi {
                    read_delta_q_sym(sym, &mut cdfs.delta_lf_multi[i])
                } else {
                    read_delta_q_sym(sym, &mut cdfs.delta_lf)
                };
                tctx.delta_lf[i] = clip3(
                    -MAX_LOOP_FILTER,
                    MAX_LOOP_FILTER,
                    tctx.delta_lf[i] + d * (1 << hdr.delta_lf_res),
                );
            }
            if !hdr.delta_lf_multi {
                let v = tctx.delta_lf[0];
                tctx.delta_lf = [v; 4];
            }
        }
        tctx.read_deltas = false;
    }

    // 5. has_chroma (AV1 Spec Section 5.11.4, 4:2:0)
    let has_chroma = !((bh4 == 1 && (mi_row & 1) == 0) || (bw4 == 1 && (mi_col & 1) == 0));

    // 6. intra_frame_mode_info() (AV1 Spec Section 5.11.9)
    let above_mode = if tctx.avail_u {
        st.y_modes[st.mi_idx(mi_row - 1, mi_col)] as usize
    } else {
        DC_PRED as usize
    };
    let left_mode = if tctx.avail_l {
        st.y_modes[st.mi_idx(mi_row, mi_col - 1)] as usize
    } else {
        DC_PRED as usize
    };
    let above_ctx = INTRA_MODE_CONTEXT[above_mode.min(12)];
    let left_ctx = INTRA_MODE_CONTEXT[left_mode.min(12)];
    tctx.y_mode = sym.read_symbol(&mut cdfs.intra_frame_y_mode[above_ctx][left_ctx]) as u8;
    tctx.use_filter_intra = false;
    tctx.filter_intra_mode = 0;
    tctx.angle_delta_y = 0;
    tctx.angle_delta_uv = 0;
    tctx.cfl_alpha_u = 0;
    tctx.cfl_alpha_v = 0;
    tctx.palette_size_y = 0;
    tctx.palette_size_uv = 0;

    let bw = bw4 * 4;
    let bh = bh4 * 4;

    // intra_angle_info_y() (AV1 Spec Section 5.11.42: MiSize >= BLOCK_8X8)
    if mi_size >= BLOCK_8X8 && is_directional(tctx.y_mode) {
        let ad = sym.read_symbol(&mut cdfs.angle_delta[(tctx.y_mode - V_PRED) as usize]) as i32;
        tctx.angle_delta_y = ad - 3;
    }

    // uv_mode + cfl + intra_angle_info_uv()
    if has_chroma {
        let cfl_allowed = if tctx.lossless {
            get_plane_residual_size(mi_size, 1) == BLOCK_4X4
        } else {
            bw.max(bh) <= 32
        };
        tctx.uv_mode = if cfl_allowed {
            sym.read_symbol(&mut cdfs.uv_mode_cfl_allowed[tctx.y_mode as usize]) as u8
        } else {
            sym.read_symbol(&mut cdfs.uv_mode_cfl_not_allowed[tctx.y_mode as usize]) as u8
        };
        if tctx.uv_mode == UV_CFL_PRED {
            read_cfl_alphas(tctx, sym, cdfs);
        }
        if mi_size >= BLOCK_8X8 && is_directional(tctx.uv_mode) {
            let ad =
                sym.read_symbol(&mut cdfs.angle_delta[(tctx.uv_mode - V_PRED) as usize]) as i32;
            tctx.angle_delta_uv = ad - 3;
        }
    }

    // palette_mode_info() (AV1 Spec Section 5.11.41)
    let mut is_palette_y = false;
    let mut is_palette_uv = false;
    if hdr.allow_screen_content_tools && mi_size >= BLOCK_8X8 && bw <= 64 && bh <= 64 {
        let bsize_ctx =
            ((MI_WIDTH_LOG2[mi_size] + MI_HEIGHT_LOG2[mi_size]) as usize).saturating_sub(2);
        if tctx.y_mode == DC_PRED {
            let mut ctx = 0usize;
            if tctx.avail_u && st.palette_sizes_y[st.mi_idx(mi_row - 1, mi_col)] > 0 {
                ctx += 1;
            }
            if tctx.avail_l && st.palette_sizes_y[st.mi_idx(mi_row, mi_col - 1)] > 0 {
                ctx += 1;
            }
            if sym.read_symbol(&mut cdfs.palette_y_mode[bsize_ctx][ctx]) != 0 {
                is_palette_y = true;
                tctx.palette_size_y = sym.read_symbol(&mut cdfs.palette_y_size[bsize_ctx]) + 2;
                read_palette_colors_y(st, tctx, sym);
            }
        }
        if has_chroma && tctx.uv_mode == DC_PRED {
            let pctx = usize::from(tctx.palette_size_y > 0);
            if sym.read_symbol(&mut cdfs.palette_uv_mode[pctx]) != 0 {
                is_palette_uv = true;
                let sz_m2 = sym.read_symbol(&mut cdfs.palette_uv_size[bsize_ctx]);
                tctx.palette_size_uv = sz_m2 + 2;
                read_palette_colors_uv(st, tctx, sym);
            }
        }
    }

    // filter_intra_mode_info() (after palette_mode_info)
    if seq.enable_filter_intra && tctx.y_mode == DC_PRED && !is_palette_y && bw <= 32 && bh <= 32 {
        tctx.use_filter_intra = sym.read_symbol(&mut cdfs.filter_intra[mi_size]) != 0;
        if tctx.use_filter_intra {
            tctx.filter_intra_mode = sym.read_symbol(&mut cdfs.filter_intra_mode);
        }
    }

    // palette_tokens()
    if is_palette_y {
        read_palette_color_map(hdr, tctx, sym, cdfs, 0, bw, bh, mi_row, mi_col);
    }
    if is_palette_uv {
        read_palette_color_map(
            hdr,
            tctx,
            sym,
            cdfs,
            1,
            (bw >> 1).max(4),
            (bh >> 1).max(4),
            mi_row,
            mi_col,
        );
    }

    // 7. read_block_tx_size() (AFTER mode_info() and palette_tokens()!)
    // AV1 Spec Section 5.11.4: read_tx_size(!skip || !is_inter); intra blocks always read tx_depth.
    let max_rect_tx = MAX_TX_SIZE_RECT[mi_size];
    tctx.tx_size = if tctx.lossless {
        TX_4X4
    } else if mi_size > BLOCK_4X4 && hdr.tx_mode == TX_MODE_SELECT {
        read_tx_size_intra(st, tctx, sym, cdfs, max_rect_tx, mi_size)
    } else {
        max_rect_tx
    };
    // Store per-MI metadata
    let qidx = hdr.get_qindex(false, tctx.segment_id, tctx.current_qindex);
    let lf = compute_block_lf_levels(hdr, tctx.segment_id, &tctx.delta_lf);
    let end_r = (mi_row + bh4).min(hdr.mi_rows);
    let end_c = (mi_col + bw4).min(hdr.mi_cols);
    for r in mi_row..end_r {
        for c in mi_col..end_c {
            let idx = st.mi_idx(r, c);
            st.mi_sizes[idx] = mi_size as u8;
            st.skips[idx] = tctx.skip;
            st.segment_ids[idx] = tctx.segment_id as u8;
            st.y_modes[idx] = tctx.y_mode;
            st.uv_modes[idx] = if has_chroma {
                tctx.uv_mode
            } else {
                st.uv_modes[idx]
            };
            st.tx_sizes[idx] = tctx.tx_size as u8;
            st.inter_tx_sizes[idx] = tctx.tx_size as u8;
            st.lf_tx_sizes[0][idx] = tctx.tx_size as u8;
            st.loop_filter_levels[idx] = lf;
            st.palette_sizes_y[idx] = tctx.palette_size_y as u8;
            st.palette_colors_cache[0][idx] = tctx.palette_colors_y;
            if has_chroma {
                st.palette_sizes_uv[idx] = tctx.palette_size_uv as u8;
                st.palette_colors_cache[1][idx] = tctx.palette_colors_u;
                st.palette_colors_cache[2][idx] = tctx.palette_colors_v;
            }
        }
    }

    // 8. Reconstruct & decode residuals per plane (Section 5.11.35)
    let _ = qidx;
    let tx_w4 = TX_WIDTH[tctx.tx_size] >> 2;
    let tx_h4 = TX_HEIGHT[tctx.tx_size] >> 2;
    let mut y4 = 0usize;
    while y4 < bh4 && mi_row + y4 < hdr.mi_rows {
        let mut x4 = 0usize;
        while x4 < bw4 && mi_col + x4 < hdr.mi_cols {
            reconstruct_tx_block(
                seq,
                hdr,
                st,
                tctx,
                sym,
                cdfs,
                0,
                mi_row + y4,
                mi_col + x4,
                tctx.tx_size,
                has_chroma,
                y4 == 0 && x4 == 0,
                is_palette_y,
            );
            x4 += tx_w4;
        }
        y4 += tx_h4;
    }

    if has_chroma {
        let uv_bsize = get_plane_residual_size(mi_size, 1);
        let uv_tx = if tctx.lossless {
            TX_4X4
        } else {
            MAX_TX_SIZE_RECT[uv_bsize]
        };
        let base_y = mi_row >> 1;
        let base_x = mi_col >> 1;
        let uv_bw4 = NUM_4X4_W[uv_bsize];
        let uv_bh4 = NUM_4X4_H[uv_bsize];
        let u_tw4 = TX_WIDTH[uv_tx] >> 2;
        let u_th4 = TX_HEIGHT[uv_tx] >> 2;
        let uv_mi_cols = (hdr.mi_cols + 1) >> 1;
        let uv_mi_rows = (hdr.mi_rows + 1) >> 1;
        for r in base_y..(base_y + uv_bh4).min(uv_mi_rows) {
            for c in base_x..(base_x + uv_bw4).min(uv_mi_cols) {
                st.lf_tx_sizes[1][r * uv_mi_cols + c] = uv_tx as u8;
                st.lf_tx_sizes[2][r * uv_mi_cols + c] = uv_tx as u8;
            }
        }
        // Prepare CfL luma AC if needed (align to 4:2:0 parent 8x8 luma origin)
        if tctx.uv_mode == UV_CFL_PRED {
            compute_cfl_luma(st, tctx, mi_row & !1, mi_col & !1, bw.max(8), bh.max(8));
        }
        for plane in 1..3 {
            let mut ry4 = 0usize;
            while ry4 < uv_bh4 && base_y + ry4 < ((hdr.mi_rows + 1) >> 1) {
                let mut rx4 = 0usize;
                while rx4 < uv_bw4 && base_x + rx4 < ((hdr.mi_cols + 1) >> 1) {
                    reconstruct_tx_block(
                        seq,
                        hdr,
                        st,
                        tctx,
                        sym,
                        cdfs,
                        plane,
                        base_y + ry4,
                        base_x + rx4,
                        uv_tx,
                        true,
                        ry4 == 0 && rx4 == 0,
                        is_palette_uv,
                    );
                    rx4 += u_tw4;
                }
                ry4 += u_th4;
            }
        }
    }
}

fn read_segment_id(
    hdr: &Av1FrameHeader,
    _st: &FrameState,
    tctx: &TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
) -> usize {
    let ctx = if tctx.avail_u && tctx.avail_l {
        0 // Simplified intra keyframe segment_id context (Section 8.3.2 refines with above/left)
    } else if tctx.avail_u || tctx.avail_l {
        1
    } else {
        2
    };
    let mut id = sym.read_symbol(&mut cdfs.segment_id[ctx]);
    if id > hdr.last_active_seg_id {
        id = 0;
    }
    id
}

fn read_delta_q_sym(sym: &mut Av1SymbolDecoder<'_>, cdf: &mut [u16]) -> i32 {
    let mut abs = sym.read_symbol(cdf) as i32;
    if abs == 3 {
        let abs_bits = sym.read_literal(3) + 1;
        let abs_rem = sym.read_literal(abs_bits) as i32;
        abs = (1 << abs_bits) + abs_rem + 1;
    }
    if abs == 0 {
        0
    } else if sym.read_bool() != 0 {
        -abs
    } else {
        abs
    }
}

fn read_tx_size_intra(
    st: &FrameState,
    tctx: &TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    max_rect_tx: usize,
    mi_size: usize,
) -> usize {
    let max_tx_depth = MAX_TX_DEPTH_TABLE[mi_size];
    let max_w = TX_WIDTH[max_rect_tx];
    let max_h = TX_HEIGHT[max_rect_tx];
    let above_w = if tctx.avail_u {
        TX_WIDTH[st.inter_tx_sizes[st.mi_idx(tctx.mi_row - 1, tctx.mi_col)] as usize]
    } else {
        0
    };
    let left_h = if tctx.avail_l {
        TX_HEIGHT[st.inter_tx_sizes[st.mi_idx(tctx.mi_row, tctx.mi_col - 1)] as usize]
    } else {
        0
    };
    let ctx = usize::from(above_w >= max_w) + usize::from(left_h >= max_h);
    let depth = match max_tx_depth {
        4 => sym.read_symbol(&mut cdfs.tx_64x64[ctx]),
        3 => sym.read_symbol(&mut cdfs.tx_32x32[ctx]),
        2 => sym.read_symbol(&mut cdfs.tx_16x16[ctx]),
        _ => sym.read_symbol(&mut cdfs.tx_8x8[ctx]),
    };
    let mut tx_sz = max_rect_tx;
    for _ in 0..depth {
        tx_sz = SPLIT_TX_SIZE[tx_sz];
    }
    tx_sz
}

fn compute_block_lf_levels(hdr: &Av1FrameHeader, seg_id: usize, delta_lf: &[i32; 4]) -> [i32; 4] {
    let mut out = [0i32; 4];
    for dir in 0..4 {
        let mut lvl = hdr.loop_filter_level[dir];
        if hdr.delta_lf_present {
            lvl = clip3(0, MAX_LOOP_FILTER, lvl + delta_lf[dir]);
        }
        let feat = match dir {
            0 => SEG_LVL_ALT_LF_Y_V,
            1 => SEG_LVL_ALT_LF_Y_H,
            2 => SEG_LVL_ALT_LF_U,
            _ => SEG_LVL_ALT_LF_V,
        };
        if hdr.seg_enabled && hdr.seg_feature_enabled[seg_id][feat] {
            lvl = clip3(0, MAX_LOOP_FILTER, lvl + hdr.seg_feature_data[seg_id][feat]);
        }
        if hdr.loop_filter_delta_enabled {
            // INTRA_FRAME ref delta (index 0) and mode delta 0
            lvl = clip3(
                0,
                MAX_LOOP_FILTER,
                lvl + hdr.loop_filter_ref_deltas[0] + hdr.loop_filter_mode_deltas[0],
            );
        }
        out[dir] = lvl;
    }
    out
}

#[inline]
fn is_directional(mode: u8) -> bool {
    (V_PRED..=D67_PRED).contains(&mode)
}

fn read_cfl_alphas(tctx: &mut TileCtx, sym: &mut Av1SymbolDecoder<'_>, cdfs: &mut Av1Cdfs) {
    let joint = sym.read_symbol(&mut cdfs.cfl_sign) + 1;
    let sign_u = joint / 3;
    let sign_v = joint % 3;
    let mut au = 0i32;
    let mut av = 0i32;
    if sign_u != 0 {
        let ctx_u = (sign_u - 1) * 3 + sign_v;
        let mag = sym.read_symbol(&mut cdfs.cfl_alpha[ctx_u]) as i32 + 1;
        au = if sign_u == 1 { -mag } else { mag };
    }
    if sign_v != 0 {
        let ctx_v = (sign_v - 1) * 3 + sign_u;
        let mag = sym.read_symbol(&mut cdfs.cfl_alpha[ctx_v]) as i32 + 1;
        av = if sign_v == 1 { -mag } else { mag };
    }
    tctx.cfl_alpha_u = au;
    tctx.cfl_alpha_v = av;
    let _ = CFL_ALPHA_SIGNS_CTX_U;
}

fn palette_bsize_ctx(bw: usize, bh: usize) -> usize {
    let area = bw * bh;
    match area {
        0..=64 => 0,
        65..=128 => 1,
        129..=256 => 2,
        257..=512 => 3,
        513..=1024 => 4,
        1025..=2048 => 5,
        _ => 6,
    }
}

fn get_palette_cache(st: &FrameState, tctx: &TileCtx, plane: usize) -> (Vec<u8>, usize) {
    let mut above_n = 0usize;
    let mut left_n = 0usize;
    let (a_colors, l_colors) = (
        if (tctx.mi_row * 4) % 64 != 0 {
            let idx = st.mi_idx(tctx.mi_row - 1, tctx.mi_col);
            above_n = if plane == 0 {
                st.palette_sizes_y[idx] as usize
            } else {
                st.palette_sizes_uv[idx] as usize
            };
            st.palette_colors_cache[plane][idx]
        } else {
            [0u8; 8]
        },
        if tctx.avail_l {
            let idx = st.mi_idx(tctx.mi_row, tctx.mi_col - 1);
            left_n = if plane == 0 {
                st.palette_sizes_y[idx] as usize
            } else {
                st.palette_sizes_uv[idx] as usize
            };
            st.palette_colors_cache[plane][idx]
        } else {
            [0u8; 8]
        },
    );
    let mut cache = Vec::with_capacity(above_n + left_n);
    let mut push_unique = |v: u8| {
        if cache.last().copied() != Some(v) {
            cache.push(v);
        }
    };
    let (mut i, mut j) = (0usize, 0usize);
    while i < above_n && j < left_n {
        if l_colors[j] < a_colors[i] {
            push_unique(l_colors[j]);
            j += 1;
        } else {
            push_unique(a_colors[i]);
            i += 1;
        }
    }
    while i < above_n {
        push_unique(a_colors[i]);
        i += 1;
    }
    while j < left_n {
        push_unique(l_colors[j]);
        j += 1;
    }
    let n = cache.len();
    (cache, n)
}

#[inline]
fn ceil_log2(x: u32) -> u32 {
    if x <= 1 {
        0
    } else {
        floor_log2(x - 1) + 1
    }
}

fn read_palette_colors_y(st: &FrameState, tctx: &mut TileCtx, sym: &mut Av1SymbolDecoder<'_>) {
    let n = tctx.palette_size_y;
    let (cache, cache_n) = get_palette_cache(st, tctx, 0);
    let mut idx = 0usize;
    for &cv in cache.iter().take(cache_n) {
        if idx >= n {
            break;
        }
        if sym.read_bool() != 0 {
            tctx.palette_colors_y[idx] = cv;
            idx += 1;
        }
    }
    if idx < n {
        tctx.palette_colors_y[idx] = sym.read_literal(8) as u8;
        idx += 1;
    }
    if idx < n {
        let mut palette_bits = 5 + sym.read_literal(2);
        while idx < n {
            let delta = sym.read_literal(palette_bits) + 1;
            let val = clip1(i32::from(tctx.palette_colors_y[idx - 1]) + delta as i32);
            tctx.palette_colors_y[idx] = val;
            let range = 255u32.saturating_sub(u32::from(val));
            palette_bits = palette_bits.min(ceil_log2(range.max(1)));
            idx += 1;
        }
    }
    tctx.palette_colors_y[..n].sort_unstable();
}

fn read_palette_colors_uv(st: &FrameState, tctx: &mut TileCtx, sym: &mut Av1SymbolDecoder<'_>) {
    let n = tctx.palette_size_uv;
    let (cache, cache_n) = get_palette_cache(st, tctx, 1);
    let mut idx = 0usize;
    for &cv in cache.iter().take(cache_n) {
        if idx >= n {
            break;
        }
        if sym.read_bool() != 0 {
            tctx.palette_colors_u[idx] = cv;
            idx += 1;
        }
    }
    if idx < n {
        tctx.palette_colors_u[idx] = sym.read_literal(8) as u8;
        idx += 1;
    }
    if idx < n {
        let mut palette_bits = 5 + sym.read_literal(2);
        while idx < n {
            let delta = sym.read_literal(palette_bits);
            let val = clip1(i32::from(tctx.palette_colors_u[idx - 1]) + delta as i32);
            tctx.palette_colors_u[idx] = val;
            let range = 256u32.saturating_sub(u32::from(val));
            palette_bits = palette_bits.min(ceil_log2(range.max(1)));
            idx += 1;
        }
    }
    tctx.palette_colors_u[..n].sort_unstable();
    // V plane
    let delta_encode = sym.read_bool() != 0;
    if delta_encode {
        let palette_bits = 4 + sym.read_literal(2);
        tctx.palette_colors_v[0] = sym.read_literal(8) as u8;
        for i in 1..n {
            let mut delta = sym.read_literal(palette_bits) as i32;
            if delta != 0 && sym.read_bool() != 0 {
                delta = -delta;
            }
            let mut val = i32::from(tctx.palette_colors_v[i - 1]) + delta;
            if val < 0 {
                val += 256;
            }
            if val >= 256 {
                val -= 256;
            }
            tctx.palette_colors_v[i] = clip1(val);
        }
    } else {
        for i in 0..n {
            tctx.palette_colors_v[i] = sym.read_literal(8) as u8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn read_palette_color_map(
    hdr: &Av1FrameHeader,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    plane: usize,
    w: usize,
    h: usize,
    mi_row: usize,
    mi_col: usize,
) {
    let n = if plane == 0 {
        tctx.palette_size_y
    } else {
        tctx.palette_size_uv
    };
    let (on_w, on_h) = if plane == 0 {
        (
            w.min(hdr.mi_cols.saturating_sub(mi_col) * 4),
            h.min(hdr.mi_rows.saturating_sub(mi_row) * 4),
        )
    } else {
        let mut ow = (NUM_4X4_W[tctx.mi_size] * 2).min(hdr.mi_cols.saturating_sub(mi_col) * 2);
        let mut oh = (NUM_4X4_H[tctx.mi_size] * 2).min(hdr.mi_rows.saturating_sub(mi_row) * 2);
        if NUM_4X4_W[tctx.mi_size] * 2 < 4 {
            ow += 2;
        }
        if NUM_4X4_H[tctx.mi_size] * 2 < 4 {
            oh += 2;
        }
        (ow.min(w).max(1), oh.min(h).max(1))
    };
    let on_w = on_w.max(1);
    let on_h = on_h.max(1);
    let mut map = vec![0u8; w * h];
    let first = sym.read_ns(n as u32) as u8;
    map[0] = first;
    for s in 1..(on_w + on_h - 1) {
        let r_start = if s >= on_w { s - on_w + 1 } else { 0 };
        let r_end = s.min(on_h - 1);
        for r in r_start..=r_end {
            let c = s - r;
            let (hash, order) = palette_color_order(&map, w, r, c, n);
            let ctx = PALETTE_COLOR_CONTEXT[hash].max(0) as usize;
            let sym_idx = match (plane, n) {
                (0, 2) => sym.read_symbol(&mut cdfs.palette_y_color_2[ctx]),
                (0, 3) => sym.read_symbol(&mut cdfs.palette_y_color_3[ctx]),
                (0, 4) => sym.read_symbol(&mut cdfs.palette_y_color_4[ctx]),
                (0, 5) => sym.read_symbol(&mut cdfs.palette_y_color_5[ctx]),
                (0, 6) => sym.read_symbol(&mut cdfs.palette_y_color_6[ctx]),
                (0, 7) => sym.read_symbol(&mut cdfs.palette_y_color_7[ctx]),
                (0, _) => sym.read_symbol(&mut cdfs.palette_y_color_8[ctx]),
                (_, 2) => sym.read_symbol(&mut cdfs.palette_uv_color_2[ctx]),
                (_, 3) => sym.read_symbol(&mut cdfs.palette_uv_color_3[ctx]),
                (_, 4) => sym.read_symbol(&mut cdfs.palette_uv_color_4[ctx]),
                (_, 5) => sym.read_symbol(&mut cdfs.palette_uv_color_5[ctx]),
                (_, 6) => sym.read_symbol(&mut cdfs.palette_uv_color_6[ctx]),
                (_, 7) => sym.read_symbol(&mut cdfs.palette_uv_color_7[ctx]),
                (_, _) => sym.read_symbol(&mut cdfs.palette_uv_color_8[ctx]),
            };
            map[r * w + c] = order[sym_idx.min(n - 1)];
        }
    }
    for r in 0..on_h {
        let edge = map[r * w + (on_w - 1)];
        for c in on_w..w {
            map[r * w + c] = edge;
        }
    }
    for r in on_h..h {
        for c in 0..w {
            map[r * w + c] = map[(on_h - 1) * w + c];
        }
    }
    if plane == 0 {
        tctx.palette_color_map_y = map;
    } else {
        tctx.palette_color_map_uv = map;
    }
}

fn palette_color_order(map: &[u8], w: usize, r: usize, c: usize, n: usize) -> (usize, [u8; 8]) {
    let mut scores = [0u8; 8];
    if c > 0 {
        scores[map[r * w + c - 1] as usize] += 2;
    }
    if r > 0 && c > 0 {
        scores[map[(r - 1) * w + c - 1] as usize] += 1;
    }
    if r > 0 {
        scores[map[(r - 1) * w + c] as usize] += 2;
    }
    let mut order = [0u8; 8];
    for (i, o) in order.iter_mut().enumerate().take(n) {
        *o = i as u8;
    }
    // AV1 Spec Section 5.11.42: selection sort top 3 descending, preserving relative order on ties
    for i in 0..PALETTE_NUM_NEIGHBORS.min(n) {
        let mut max_score = scores[i];
        let mut max_idx = i;
        for j in (i + 1)..n {
            if scores[j] > max_score {
                max_score = scores[j];
                max_idx = j;
            }
        }
        if max_idx != i {
            let max_s = scores[max_idx];
            let max_c = order[max_idx];
            for k in (i + 1..=max_idx).rev() {
                scores[k] = scores[k - 1];
                order[k] = order[k - 1];
            }
            scores[i] = max_s;
            order[i] = max_c;
        }
    }
    let mut hash = 0usize;
    for i in 0..PALETTE_NUM_NEIGHBORS.min(n) {
        hash += usize::from(scores[i]) * usize::from(PALETTE_HASH_MULT[i]);
    }
    (hash.min(8), order)
}

// ---- Residual decoding + Intra pred + 2D inverse transform (Sections 5.11.35, 7.11, 7.12, 7.13) ----
#[allow(clippy::too_many_arguments)]
fn reconstruct_tx_block(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &mut FrameState,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    plane: usize,
    y4: usize,
    x4: usize,
    tx_sz: usize,
    _has_chroma: bool,
    _is_first_tx: bool,
    is_palette: bool,
) {
    let w = TX_WIDTH[tx_sz];
    let h = TX_HEIGHT[tx_sz];
    let w4 = w >> 2;
    let h4 = h >> 2;
    let px = x4 * 4;
    let py = y4 * 4;
    let stride = st.plane_stride(plane);

    // 1. Intra prediction (fills st.planes[plane][py..py+h, px..px+w])
    if is_palette {
        let bw = NUM_4X4_W[tctx.mi_size] * 4;
        let bh = NUM_4X4_H[tctx.mi_size] * 4;
        let sub = if plane == 0 { 0 } else { 1 };
        let pw = (bw >> sub).max(4);
        let base_x = (tctx.mi_col >> sub) * 4;
        let base_y = (tctx.mi_row >> sub) * 4;
        let map = if plane == 0 {
            &tctx.palette_color_map_y
        } else {
            &tctx.palette_color_map_uv
        };
        let colors = match plane {
            0 => &tctx.palette_colors_y,
            1 => &tctx.palette_colors_u,
            _ => &tctx.palette_colors_v,
        };
        let ph = st.plane_height(plane);
        for r in 0..h {
            if py + r >= ph {
                break;
            }
            for c in 0..w {
                if px + c >= stride {
                    break;
                }
                let mr = (py + r).saturating_sub(base_y);
                let mc = (px + c).saturating_sub(base_x);
                let idx = map.get(mr * pw + mc).copied().unwrap_or(0) as usize;
                st.planes[plane][(py + r) * stride + (px + c)] = colors[idx.min(7)];
            }
        }
        let _ = bh;
    } else if plane > 0 && tctx.uv_mode == UV_CFL_PRED {
        // DC prediction first, then add scaled luma AC
        predict_intra_block(
            seq, hdr, st, tctx, plane, py, px, w, h, DC_PRED, 0, false, 0,
        );
        let alpha = if plane == 1 {
            tctx.cfl_alpha_u
        } else {
            tctx.cfl_alpha_v
        };
        let uv_bw = (NUM_4X4_W[tctx.mi_size] * 4 / 2).max(4);
        let base_x = (tctx.mi_col >> 1) * 4;
        let base_y = (tctx.mi_row >> 1) * 4;
        let ph = st.plane_height(plane);
        for r in 0..h {
            if py + r >= ph {
                break;
            }
            for c in 0..w {
                if px + c >= stride {
                    break;
                }
                let lr = (py + r) - base_y;
                let lc = (px + c) - base_x;
                let l_ac = tctx.cfl_luma_buf.get(lr * uv_bw + lc).copied().unwrap_or(0);
                let scaled = round2_signed(alpha * l_ac, 6);
                let dst = &mut st.planes[plane][(py + r) * stride + (px + c)];
                *dst = clip1(i32::from(*dst) + scaled);
            }
        }
    } else {
        let mode = if plane == 0 {
            tctx.y_mode
        } else {
            tctx.uv_mode
        };
        let ad = if plane == 0 {
            tctx.angle_delta_y
        } else {
            tctx.angle_delta_uv
        };
        let use_fi = plane == 0 && tctx.use_filter_intra;
        predict_intra_block(
            seq,
            hdr,
            st,
            tctx,
            plane,
            py,
            px,
            w,
            h,
            mode,
            ad,
            use_fi,
            tctx.filter_intra_mode,
        );
    }

    // 2. If block skip == true, reset contexts and skip residual transform coefficients (AV1 Spec Section 5.11.4)
    if tctx.skip {
        let max_x4 = if plane == 0 {
            hdr.mi_cols
        } else {
            (hdr.mi_cols + 1) >> 1
        };
        let max_y4 = if plane == 0 {
            hdr.mi_rows
        } else {
            (hdr.mi_rows + 1) >> 1
        };
        for k in 0..w4 {
            if x4 + k < max_x4 {
                st.above_level_ctx[plane][x4 + k] = 0;
                st.above_dc_ctx[plane][x4 + k] = 0;
            }
        }
        for k in 0..h4 {
            if y4 + k < max_y4 {
                st.left_level_ctx[plane][y4 + k] = 0;
                st.left_dc_ctx[plane][y4 + k] = 0;
            }
        }
        if plane == 0 {
            for r in y4..(y4 + h4).min(hdr.mi_rows) {
                for c in x4..(x4 + w4).min(hdr.mi_cols) {
                    let idx = st.mi_idx(r, c);
                    st.tx_types[idx] = DCT_DCT;
                }
            }
        }
        mark_block_decoded(hdr, st, plane, y4, x4, h4, w4);
        return;
    }

    // 3. Decode transform coefficients (Section 5.11.39)
    let eob = read_coeffs(hdr, st, tctx, sym, cdfs, plane, y4, x4, tx_sz);
    if eob == 0 {
        mark_block_decoded(hdr, st, plane, y4, x4, h4, w4);
        return;
    }

    // 4. Dequantize & 2D inverse transform (Sections 7.12.3 & 7.13.3)
    let tx_type = compute_tx_type(hdr, st, tctx, plane, tx_sz, x4, y4);
    let qindex = hdr.get_qindex(false, tctx.segment_id, tctx.current_qindex);
    let dc_q = hdr.get_dc_quant(plane, qindex);
    let ac_q = hdr.get_ac_quant(plane, qindex);
    dequant_and_inv_tx_add(
        st,
        tctx,
        plane,
        py,
        px,
        tx_sz,
        tx_type,
        tctx.lossless,
        dc_q,
        ac_q,
    );
    mark_block_decoded(hdr, st, plane, y4, x4, h4, w4);
}

#[inline]
fn mark_block_decoded(
    hdr: &Av1FrameHeader,
    st: &mut FrameState,
    plane: usize,
    y4: usize,
    x4: usize,
    h4: usize,
    w4: usize,
) {
    let max_x4 = if plane == 0 {
        hdr.mi_cols
    } else {
        (hdr.mi_cols + 1) >> 1
    };
    let max_y4 = if plane == 0 {
        hdr.mi_rows
    } else {
        (hdr.mi_rows + 1) >> 1
    };
    for rr in y4..(y4 + h4).min(max_y4) {
        for cc in x4..(x4 + w4).min(max_x4) {
            st.block_decoded[plane][rr * max_x4 + cc] = true;
        }
    }
}

fn compute_cfl_luma(
    st: &FrameState,
    tctx: &mut TileCtx,
    mi_row: usize,
    mi_col: usize,
    bw: usize,
    bh: usize,
) {
    let uv_w = (bw >> 1).max(4);
    let uv_h = (bh >> 1).max(4);
    let sy = st.plane_stride(0);
    let px = mi_col * 4;
    let py = mi_row * 4;
    let mut avg = 0i64;
    let mut idx = 0usize;
    for r in 0..uv_h {
        let yr = (py + r * 2).min(st.h_y - 1);
        let yr1 = (py + r * 2 + 1).min(st.h_y - 1);
        for c in 0..uv_w {
            let xc = (px + c * 2).min(st.w_y - 1);
            let xc1 = (px + c * 2 + 1).min(st.w_y - 1);
            let s = i32::from(st.planes[0][yr * sy + xc])
                + i32::from(st.planes[0][yr * sy + xc1])
                + i32::from(st.planes[0][yr1 * sy + xc])
                + i32::from(st.planes[0][yr1 * sy + xc1]);
            // AV1 Spec Section 7.11.5: sum * 2 for 8-bit 4:2:0 (scaled by 2^(1+sub))
            let val = s << 1;
            tctx.cfl_luma_buf[idx] = val;
            avg += i64::from(val);
            idx += 1;
        }
    }
    let count = (uv_w * uv_h) as i64;
    let shift = floor_log2(count as u32);
    let mean = round2_i64(avg, shift);
    for v in &mut tctx.cfl_luma_buf[..idx] {
        *v -= mean;
    }
}

fn get_tx_set(hdr: &Av1FrameHeader, tx_sz: usize) -> u8 {
    let tx_sqr = TX_SIZE_SQR[tx_sz];
    let tx_sqr_up = TX_SIZE_SQR_UP[tx_sz];
    if tx_sqr_up >= TX_32X32 {
        TX_SET_DCTONLY
    } else if hdr.reduced_tx_set || tx_sqr == TX_16X16 {
        TX_SET_INTRA_2
    } else {
        TX_SET_INTRA_1
    }
}

fn compute_tx_type(
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &TileCtx,
    plane: usize,
    tx_sz: usize,
    x4: usize,
    y4: usize,
) -> u8 {
    if tctx.lossless || TX_SIZE_SQR_UP[tx_sz] > TX_32X32 {
        return DCT_DCT;
    }
    let tx_set = get_tx_set(hdr, tx_sz);
    if plane == 0 {
        return st.tx_types[st.mi_idx(y4, x4)];
    }
    let t = MODE_TO_TXFM[tctx.uv_mode as usize];
    if TX_TYPE_IN_SET_INTRA[tx_set as usize][t as usize] == 0 {
        DCT_DCT
    } else {
        t
    }
}

fn get_scan(tx_sz: usize, tx_class: usize) -> &'static [u16] {
    if tx_class == TX_CLASS_2D {
        match tx_sz {
            TX_4X4 => &DEFAULT_SCAN_4X4,
            TX_8X8 => &DEFAULT_SCAN_8X8,
            TX_16X16 => &DEFAULT_SCAN_16X16,
            TX_32X32 | TX_64X64 | TX_32X64 | TX_64X32 => &DEFAULT_SCAN_32X32,
            TX_4X8 => &DEFAULT_SCAN_4X8,
            TX_8X4 => &DEFAULT_SCAN_8X4,
            TX_8X16 => &DEFAULT_SCAN_8X16,
            TX_16X8 => &DEFAULT_SCAN_16X8,
            TX_16X32 | TX_16X64 => &DEFAULT_SCAN_16X32,
            TX_32X16 | TX_64X16 => &DEFAULT_SCAN_32X16,
            TX_4X16 => &DEFAULT_SCAN_4X16,
            TX_16X4 => &DEFAULT_SCAN_16X4,
            TX_8X32 => &DEFAULT_SCAN_8X32,
            TX_32X8 => &DEFAULT_SCAN_32X8,
            _ => &DEFAULT_SCAN_4X4,
        }
    } else {
        match tx_sz {
            TX_4X4 => &DEFAULT_SCAN_4X4,
            TX_8X8 => &DEFAULT_SCAN_8X8,
            TX_16X16 => &DEFAULT_SCAN_16X16,
            _ => &DEFAULT_SCAN_32X32,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn read_coeffs(
    hdr: &Av1FrameHeader,
    st: &mut FrameState,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    plane: usize,
    y4: usize,
    x4: usize,
    tx_sz: usize,
) -> usize {
    let tx_sz_ctx = (TX_SIZE_SQR[tx_sz] + TX_SIZE_SQR_UP[tx_sz] + 1) >> 1;
    let ptype = usize::from(plane > 0);
    let max_x4 = if plane == 0 {
        hdr.mi_cols
    } else {
        (hdr.mi_cols + 1) >> 1
    };
    let max_y4 = if plane == 0 {
        hdr.mi_rows
    } else {
        (hdr.mi_rows + 1) >> 1
    };
    let w = TX_WIDTH[tx_sz];
    let h = TX_HEIGHT[tx_sz];
    let w4 = w >> 2;
    let h4 = h >> 2;
    let bsize = get_plane_residual_size(tctx.mi_size, plane);
    let bw = NUM_4X4_W[bsize] * 4;
    let bh = NUM_4X4_H[bsize] * 4;

    // 1. all_zero (txb_skip)
    let skip_ctx = if plane == 0 {
        let mut top = 0u8;
        let mut left = 0u8;
        for k in 0..w4 {
            if x4 + k < max_x4 {
                top = top.max(st.above_level_ctx[0][x4 + k]);
            }
        }
        for k in 0..h4 {
            if y4 + k < max_y4 {
                left = left.max(st.left_level_ctx[0][y4 + k]);
            }
        }
        if bw == w && bh == h {
            0
        } else if top == 0 && left == 0 {
            1
        } else if top == 0 || left == 0 {
            2 + usize::from(top.max(left) > 3)
        } else if top.max(left) <= 3 {
            4
        } else if top.min(left) <= 3 {
            5
        } else {
            6
        }
    } else {
        let mut above = 0u8;
        let mut left = 0u8;
        for k in 0..w4 {
            if x4 + k < max_x4 {
                above |= st.above_level_ctx[plane][x4 + k] | st.above_dc_ctx[plane][x4 + k];
            }
        }
        for k in 0..h4 {
            if y4 + k < max_y4 {
                left |= st.left_level_ctx[plane][y4 + k] | st.left_dc_ctx[plane][y4 + k];
            }
        }
        7 + usize::from(above != 0) + usize::from(left != 0) + if bw * bh > w * h { 3 } else { 0 }
    };

    let all_zero = sym.read_symbol(&mut cdfs.txb_skip[tx_sz_ctx][skip_ctx]) != 0;
    if all_zero {
        for k in 0..w4 {
            if x4 + k < max_x4 {
                st.above_level_ctx[plane][x4 + k] = 0;
                st.above_dc_ctx[plane][x4 + k] = 0;
            }
        }
        for k in 0..h4 {
            if y4 + k < max_y4 {
                st.left_level_ctx[plane][y4 + k] = 0;
                st.left_dc_ctx[plane][y4 + k] = 0;
            }
        }
        if plane == 0 {
            for r in y4..(y4 + h4).min(hdr.mi_rows) {
                for c in x4..(x4 + w4).min(hdr.mi_cols) {
                    let idx = st.mi_idx(r, c);
                    st.tx_types[idx] = DCT_DCT;
                }
            }
        }
        return 0;
    }

    // 2. transform_type (luma only)
    if plane == 0 {
        let set = get_tx_set(hdr, tx_sz);
        let qidx = hdr.get_qindex(true, tctx.segment_id, tctx.current_qindex);
        let tx_type = if set > 0 && qidx > 0 {
            let intra_dir = if tctx.use_filter_intra {
                FILTER_INTRA_MODE_TO_INTRA_DIR[tctx.filter_intra_mode] as usize
            } else {
                tctx.y_mode as usize
            };
            let sqr = TX_SIZE_SQR[tx_sz];
            if set == TX_SET_INTRA_1 {
                let s = sym.read_symbol(&mut cdfs.intra_tx_type_set1[sqr.min(1)][intra_dir]);
                TX_TYPE_INTRA_INV_SET1[s]
            } else {
                let s = sym.read_symbol(&mut cdfs.intra_tx_type_set2[sqr.min(2)][intra_dir]);
                TX_TYPE_INTRA_INV_SET2[s]
            }
        } else {
            DCT_DCT
        };
        for r in y4..(y4 + h4).min(hdr.mi_rows) {
            for c in x4..(x4 + w4).min(hdr.mi_cols) {
                let idx = st.mi_idx(r, c);
                st.tx_types[idx] = tx_type;
            }
        }
    }

    let tx_type = compute_tx_type(hdr, st, tctx, plane, tx_sz, x4, y4);
    let tx_class = get_tx_class(tx_type);
    let adj_tx_sz = ADJUSTED_TX_SIZE[tx_sz];
    let bwl = TX_WIDTH_LOG2[adj_tx_sz];
    let tw = TX_WIDTH[adj_tx_sz];
    let th = TX_HEIGHT[adj_tx_sz];
    let eob_multi_size = floor_log2((tw * th) as u32) as usize - 4; // 0..6
    let eob_ctx = usize::from(tx_class != TX_CLASS_2D);

    let eob_pt = match eob_multi_size {
        0 => sym.read_symbol(&mut cdfs.eob_pt_16[ptype][eob_ctx]) + 1,
        1 => sym.read_symbol(&mut cdfs.eob_pt_32[ptype][eob_ctx]) + 1,
        2 => sym.read_symbol(&mut cdfs.eob_pt_64[ptype][eob_ctx]) + 1,
        3 => sym.read_symbol(&mut cdfs.eob_pt_128[ptype][eob_ctx]) + 1,
        4 => sym.read_symbol(&mut cdfs.eob_pt_256[ptype][eob_ctx]) + 1,
        5 => sym.read_symbol(&mut cdfs.eob_pt_512[ptype]) + 1,
        _ => sym.read_symbol(&mut cdfs.eob_pt_1024[ptype]) + 1,
    };

    let mut eob = if eob_pt < 2 {
        eob_pt
    } else {
        (1usize << (eob_pt - 2)) + 1
    };
    let mut eob_shift = eob_pt as i32 - 3;
    if eob_shift >= 0 {
        let eob_extra = sym.read_symbol(&mut cdfs.eob_extra[tx_sz_ctx][ptype][eob_shift as usize]);
        if eob_extra != 0 {
            eob += 1usize << eob_shift;
        }
        let count = eob_pt - 2;
        for i in 1..count {
            eob_shift = (count - 1 - i) as i32;
            if sym.read_bool() != 0 {
                eob += 1usize << eob_shift;
            }
        }
    }
    let eob = eob.max(1).min(tw * th);
    let qlen = tw * th;
    tctx.quant_buf[..qlen].fill(0);

    let scan_buf;
    let scan: &[u16] = if tx_class == TX_CLASS_2D {
        get_scan(tx_sz, tx_class)
    } else if tx_class == TX_CLASS_VERT {
        // Mrow_Scan: row-major order
        scan_buf = (0..(tw * th) as u16).collect::<Vec<_>>();
        &scan_buf
    } else {
        // Mcol_Scan: column-major order
        let mut s = Vec::with_capacity(tw * th);
        for cc in 0..tw {
            for rr in 0..th {
                s.push((rr * tw + cc) as u16);
            }
        }
        scan_buf = s;
        &scan_buf
    };
    let mut cul_level = 0i32;

    // coeff_base_eob & coeff_base in reverse scan order
    for c in (0..eob).rev() {
        let pos = usize::from(scan[c]);
        let row = pos >> bwl;
        let col = pos & (tw - 1);
        let q_idx = (row << bwl) + col;
        let is_eob = c == eob - 1;
        let base_ctx = if is_eob {
            if c == 0 {
                0
            } else if c <= (th << bwl) / 8 {
                1
            } else if c <= (th << bwl) / 4 {
                2
            } else {
                3
            }
        } else {
            let mut mag = 0i32;
            for &[dr, dc] in &SIG_REF_DIFF_OFFSET[tx_class] {
                let rr = row as i32 + dr;
                let cc = col as i32 + dc;
                if rr >= 0 && cc >= 0 && (rr as usize) < th && (cc as usize) < tw {
                    mag += tctx.quant_buf[((rr as usize) << bwl) + cc as usize]
                        .abs()
                        .min(3);
                }
            }
            let mctx = ((mag + 1) >> 1).min(4) as usize;
            if tx_class == TX_CLASS_2D {
                if row == 0 && col == 0 {
                    0
                } else {
                    mctx + usize::from(COEFF_BASE_CTX_OFFSET[tx_sz][row.min(4)][col.min(4)])
                }
            } else {
                let idx = if tx_class == TX_CLASS_VERT { row } else { col };
                mctx + 26 + idx.min(2) * 5
            }
        };

        let level = if is_eob {
            sym.read_symbol(&mut cdfs.coeff_base_eob[tx_sz_ctx][ptype][base_ctx]) as i32 + 1
        } else {
            sym.read_symbol(&mut cdfs.coeff_base[tx_sz_ctx][ptype][base_ctx]) as i32
        };
        if level > 2 {
            // Read coeff_br lazily inside same or next pass; AV1 reads coeff_br immediately for c!
            let mut br_lvl = level;
            let br_ctx = coeff_br_ctx(&tctx.quant_buf, bwl, tw, th, row, col, tx_class);
            for _ in 0..4 {
                let b = sym.read_symbol(&mut cdfs.coeff_br[tx_sz_ctx.min(3)][ptype][br_ctx]) as i32;
                br_lvl += b;
                if b < 3 {
                    break;
                }
            }
            tctx.quant_buf[q_idx] = br_lvl;
        } else {
            tctx.quant_buf[q_idx] = level;
        }
    }

    // Signs & Golomb remainder (Section 5.11.39)
    let mut dc_sign_val = 0u8;
    for c in 0..eob {
        let pos = usize::from(scan[c]);
        let row = pos >> bwl;
        let col = pos & (tw - 1);
        let q_idx = (row << bwl) + col;
        let mut level = tctx.quant_buf[q_idx];
        if level == 0 {
            continue;
        }
        let sign = if c == 0 {
            let mut dc_s = 0i32;
            for k in 0..w4 {
                if x4 + k < max_x4 {
                    match st.above_dc_ctx[plane][x4 + k] {
                        1 => dc_s -= 1,
                        2 => dc_s += 1,
                        _ => {}
                    }
                }
            }
            for k in 0..h4 {
                if y4 + k < max_y4 {
                    match st.left_dc_ctx[plane][y4 + k] {
                        1 => dc_s -= 1,
                        2 => dc_s += 1,
                        _ => {}
                    }
                }
            }
            let sctx = if dc_s < 0 {
                1
            } else if dc_s > 0 {
                2
            } else {
                0
            };
            let s = sym.read_symbol(&mut cdfs.dc_sign[ptype][sctx]) as u32;
            if pos == 0 {
                dc_sign_val = if s != 0 { 1 } else { 2 };
            }
            s
        } else {
            sym.read_bool()
        };
        if level >= 15 {
            // Golomb extension for level > COEFF_BASE_RANGE + NUM_BASE_LEVELS
            let mut length = 0u32;
            loop {
                let bit = sym.read_bool();
                if bit != 0 {
                    break;
                }
                length += 1;
                if length >= 20 {
                    break;
                }
            }
            let mut rem = 0i32;
            for _ in 0..length {
                rem = (rem << 1) | sym.read_bool() as i32;
            }
            level = ((1 << length) - 1) + rem + 15;
        }
        cul_level += level;
        tctx.quant_buf[q_idx] = if sign != 0 { -level } else { level };
    }

    let cl = cul_level.min(63) as u8;
    for k in 0..w4 {
        if x4 + k < max_x4 {
            st.above_level_ctx[plane][x4 + k] = cl;
            st.above_dc_ctx[plane][x4 + k] = dc_sign_val;
        }
    }
    for k in 0..h4 {
        if y4 + k < max_y4 {
            st.left_level_ctx[plane][y4 + k] = cl;
            st.left_dc_ctx[plane][y4 + k] = dc_sign_val;
        }
    }
    eob
}

#[inline]
fn scan_pos_rc(pos: usize, bwl: usize, tx_class: usize, tw: usize, th: usize) -> (usize, usize) {
    let r = pos >> bwl;
    let c = pos & (tw - 1);
    match tx_class {
        TX_CLASS_VERT => (r.min(th - 1), c.min(tw - 1)),
        TX_CLASS_HORIZ => (c.min(th - 1), r.min(tw - 1)),
        _ => (r.min(th - 1), c.min(tw - 1)),
    }
}

fn coeff_br_ctx(
    q: &[i32; 1024],
    bwl: usize,
    tw: usize,
    th: usize,
    row: usize,
    col: usize,
    tx_class: usize,
) -> usize {
    let mut mag = 0i32;
    for &[dr, dc] in &MAG_REF_OFFSET_WITH_TX_CLASS[tx_class] {
        let rr = row as i32 + dr;
        let cc = col as i32 + dc;
        if rr >= 0 && cc >= 0 && (rr as usize) < th && (cc as usize) < tw {
            mag += q[((rr as usize) << bwl) + cc as usize].abs().min(15);
        }
    }
    let mag = ((mag + 1) >> 1).min(6) as usize;
    if row == 0 && col == 0 {
        mag
    } else if tx_class == TX_CLASS_2D {
        if row < 2 && col < 2 {
            mag + 7
        } else {
            mag + 14
        }
    } else if (tx_class == TX_CLASS_HORIZ && col == 0) || (tx_class == TX_CLASS_VERT && row == 0) {
        mag + 7
    } else {
        mag + 14
    }
}

// ---- Intra Prediction (Section 7.11.2) ----
#[allow(clippy::too_many_arguments)]
fn predict_intra_block(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &mut FrameState,
    tctx: &TileCtx,
    plane: usize,
    py: usize,
    px: usize,
    w: usize,
    h: usize,
    mode: u8,
    angle_delta: i32,
    use_filter_intra: bool,
    filter_intra_mode: usize,
) {
    let stride = st.plane_stride(plane);
    let max_x4 = if plane == 0 {
        hdr.mi_cols
    } else {
        (hdr.mi_cols + 1) >> 1
    };
    let max_y4 = if plane == 0 {
        hdr.mi_rows
    } else {
        (hdr.mi_rows + 1) >> 1
    };
    let max_x = max_x4 * 4 - 1;
    let max_y = max_y4 * 4 - 1;
    let y4 = py >> 2;
    let x4 = px >> 2;
    let w4 = w >> 2;
    let h4 = h >> 2;
    let sub = if plane == 0 { 0 } else { 1 };
    let tile_y0 = (tctx.mi_row_start >> sub) * 4;
    let tile_x0 = (tctx.mi_col_start >> sub) * 4;
    let have_top = py > tile_y0;
    let have_left = px > tile_x0;
    let have_top_left = have_top && have_left;
    let have_top_right =
        have_top && x4 + w4 < max_x4 && st.block_decoded[plane][(y4 - 1) * max_x4 + x4 + w4];
    let have_bottom_left =
        have_left && y4 + h4 < max_y4 && st.block_decoded[plane][(y4 + h4) * max_x4 + x4 - 1];

    // Gather above_row[0..=w+h] and left_col[0..=w+h] (AV1 Spec Section 7.11.2)
    let mut above = [127u8; 130]; // index 0 = top-left (-1), 1..=w+h = above
    let mut left = [129u8; 130]; // index 0 = top-left (-1), 1..=w+h = left
    let top_len = (w + h).min(129);
    let left_len = (w + h).min(129);
    if !have_top && have_left {
        let fill = st.planes[plane][py.min(max_y) * stride + (px - 1)];
        above[1..=top_len].fill(fill);
    } else if have_top {
        let row_off = (py - 1) * stride;
        let above_limit = max_x.min(px + if have_top_right { 2 * w } else { w } - 1);
        for i in 0..top_len {
            let x = (px + i).min(above_limit);
            above[1 + i] = st.planes[plane][row_off + x];
        }
    }
    if !have_left && have_top {
        let fill = st.planes[plane][(py - 1) * stride + px.min(max_x)];
        left[1..=left_len].fill(fill);
    } else if have_left {
        let left_limit = max_y.min(py + if have_bottom_left { 2 * h } else { h } - 1);
        for i in 0..left_len {
            let y = (py + i).min(left_limit);
            left[1 + i] = st.planes[plane][y * stride + (px - 1)];
        }
    }
    let tl = if have_top_left {
        st.planes[plane][(py - 1) * stride + (px - 1)]
    } else if have_top {
        above[1]
    } else if have_left {
        left[1]
    } else {
        128
    };
    above[0] = tl;
    left[0] = tl;

    let ph = st.plane_height(plane);
    let ww = w.min(stride.saturating_sub(px));
    let hh = h.min(ph.saturating_sub(py));
    if use_filter_intra {
        // Recursive Filter Intra (Section 7.11.2.3)
        let taps = &INTRA_FILTER_TAPS[filter_intra_mode];
        for r0 in (0..hh).step_by(2) {
            for c0 in (0..ww).step_by(4) {
                let mut p = [0i32; 7];
                for i in 0..5 {
                    p[i] = i32::from(if r0 == 0 {
                        above[c0 + i]
                    } else if c0 + i == 0 {
                        left[r0]
                    } else {
                        let rr = (py + r0 - 1).min(ph - 1);
                        let cc = (px + c0 + i - 1).min(stride - 1);
                        st.planes[plane][rr * stride + cc]
                    });
                }
                for i in 0..2 {
                    p[5 + i] = i32::from(if c0 == 0 {
                        left[r0 + 1 + i]
                    } else {
                        let rr = (py + r0 + i).min(ph - 1);
                        let cc = (px + c0 - 1).min(stride - 1);
                        st.planes[plane][rr * stride + cc]
                    });
                }
                for dr in 0..2 {
                    if r0 + dr >= hh {
                        continue;
                    }
                    for dc in 0..4 {
                        if c0 + dc >= ww {
                            continue;
                        }
                        let mut pr = 0i32;
                        for k in 0..7 {
                            pr += taps[dr * 4 + dc][k] * p[k];
                        }
                        st.planes[plane][(py + r0 + dr) * stride + px + c0 + dc] =
                            clip1(round2_signed(pr, 4));
                    }
                }
            }
        }
        return;
    }

    match mode {
        DC_PRED => {
            let val = if have_top && have_left {
                let mut sum = 0u32;
                for i in 0..w {
                    sum += u32::from(above[1 + i]);
                }
                for i in 0..h {
                    sum += u32::from(left[1 + i]);
                }
                let n = (w + h) as u32;
                ((sum + (n >> 1)) / n) as u8
            } else if have_top {
                let sum: u32 = above[1..=w].iter().map(|&v| u32::from(v)).sum();
                ((sum + (w as u32 >> 1)) / w as u32) as u8
            } else if have_left {
                let sum: u32 = left[1..=h].iter().map(|&v| u32::from(v)).sum();
                ((sum + (h as u32 >> 1)) / h as u32) as u8
            } else {
                128u8
            };
            for r in 0..hh {
                let dst = (py + r) * stride + px;
                st.planes[plane][dst..dst + ww].fill(val);
            }
        }
        SMOOTH_PRED => {
            let wy = smooth_weights(h);
            let wx = smooth_weights(w);
            let last_left = i32::from(left[h]);
            let last_above = i32::from(above[w]);
            for r in 0..hh {
                let l = i32::from(left[1 + r]);
                for c in 0..ww {
                    let a = i32::from(above[1 + c]);
                    let sm = wy[r] * a
                        + (256 - wy[r]) * last_left
                        + wx[c] * l
                        + (256 - wx[c]) * last_above;
                    st.planes[plane][(py + r) * stride + px + c] = clip1((sm + 256) >> 9);
                }
            }
        }
        SMOOTH_V_PRED => {
            let wy = smooth_weights(h);
            let last_left = i32::from(left[h]);
            for r in 0..hh {
                for c in 0..ww {
                    let a = i32::from(above[1 + c]);
                    let sm = wy[r] * a + (256 - wy[r]) * last_left;
                    st.planes[plane][(py + r) * stride + px + c] = clip1((sm + 128) >> 8);
                }
            }
        }
        SMOOTH_H_PRED => {
            let wx = smooth_weights(w);
            let last_above = i32::from(above[w]);
            for r in 0..hh {
                let l = i32::from(left[1 + r]);
                for c in 0..ww {
                    let sm = wx[c] * l + (256 - wx[c]) * last_above;
                    st.planes[plane][(py + r) * stride + px + c] = clip1((sm + 128) >> 8);
                }
            }
        }
        PAETH_PRED => {
            let tlv = i32::from(tl);
            for r in 0..hh {
                let l = i32::from(left[1 + r]);
                for c in 0..ww {
                    let a = i32::from(above[1 + c]);
                    let base = l + a - tlv;
                    let dl = (base - l).abs();
                    let da = (base - a).abs();
                    let dt = (base - tlv).abs();
                    let p = if dl <= da && dl <= dt {
                        left[1 + r]
                    } else if da <= dt {
                        above[1 + c]
                    } else {
                        tl
                    };
                    st.planes[plane][(py + r) * stride + px + c] = p;
                }
            }
        }
        _ => {
            // Directional prediction (Section 7.11.2.4)
            let p_angle = MODE_TO_ANGLE[mode as usize] + angle_delta * 3;
            let mut above_f = above;
            let mut left_f = left;
            let mut up_above = [0u8; 260];
            let mut up_left = [0u8; 260];
            // AV1 Spec Section 7.11.2.8: get_filter_type(plane) uses block (MiRow, MiCol), NOT tx block (y4, x4)!
            let filter_type = if seq.enable_intra_edge_filter && p_angle != 90 && p_angle != 180 {
                let is_smooth = |m: u8| matches!(m, SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED);
                let mr = tctx.mi_row;
                let mc = tctx.mi_col;
                let avail_u_c = if plane == 0 {
                    tctx.avail_u
                } else {
                    let r_chk = if (mr & 1) != 0 {
                        mr.saturating_sub(1)
                    } else {
                        mr
                    };
                    r_chk > tctx.mi_row_start
                };
                let avail_l_c = if plane == 0 {
                    tctx.avail_l
                } else {
                    let c_chk = if (mc & 1) != 0 {
                        mc.saturating_sub(1)
                    } else {
                        mc
                    };
                    c_chk > tctx.mi_col_start
                };
                let above_sm = avail_u_c && {
                    let mut r = mr - 1;
                    let mut c = mc;
                    if plane > 0 {
                        if (mc & 1) == 0 && c + 1 < hdr.mi_cols {
                            c += 1;
                        }
                        if (mr & 1) != 0 && r > 0 {
                            r -= 1;
                        }
                    }
                    let m = if plane == 0 {
                        st.y_modes[st.mi_idx(r, c)]
                    } else {
                        st.uv_modes[st.mi_idx(r, c)]
                    };
                    is_smooth(m)
                };
                let left_sm = avail_l_c && {
                    let mut r = mr;
                    let mut c = mc - 1;
                    if plane > 0 {
                        if (mc & 1) != 0 && c > 0 {
                            c -= 1;
                        }
                        if (mr & 1) == 0 && r + 1 < hdr.mi_rows {
                            r += 1;
                        }
                    }
                    let m = if plane == 0 {
                        st.y_modes[st.mi_idx(r, c)]
                    } else {
                        st.uv_modes[st.mi_idx(r, c)]
                    };
                    is_smooth(m)
                };
                u8::from(above_sm || left_sm)
            } else {
                0
            };
            let upsample_above =
                seq.enable_intra_edge_filter && should_upsample(w + h, p_angle, true, filter_type);
            let upsample_left =
                seq.enable_intra_edge_filter && should_upsample(w + h, p_angle, false, filter_type);
            if seq.enable_intra_edge_filter && p_angle != 90 && p_angle != 180 {
                if p_angle > 90 && p_angle < 180 && (w + h) >= 24 {
                    let corner = clip1(round2(
                        i32::from(left_f[1]) * 5
                            + i32::from(above_f[0]) * 6
                            + i32::from(above_f[1]) * 5,
                        4,
                    ));
                    above_f[0] = corner;
                    left_f[0] = corner;
                }
                if have_top {
                    let s = filter_edge_strength(w + h, p_angle, true, filter_type);
                    let num_px =
                        (w.min(max_x + 1 - px) + if p_angle < 90 { h } else { 0 } + 1).min(129);
                    if s > 0 {
                        filter_edge(&mut above_f, num_px, s);
                    }
                }
                if have_left {
                    let sl = filter_edge_strength(w + h, p_angle, false, filter_type);
                    let num_px =
                        (h.min(max_y + 1 - py) + if p_angle > 180 { w } else { 0 } + 1).min(129);
                    if sl > 0 {
                        filter_edge(&mut left_f, num_px, sl);
                    }
                }
            }
            if upsample_above {
                let num_px = (w + if p_angle < 90 { h } else { 0 }).min(128);
                upsample_edge(&above_f, &mut up_above, num_px);
            }
            if upsample_left {
                let num_px = (h + if p_angle > 180 { w } else { 0 }).min(128);
                upsample_edge(&left_f, &mut up_left, num_px);
            }
            if p_angle == 90 {
                for r in 0..hh {
                    let dst = (py + r) * stride + px;
                    st.planes[plane][dst..dst + ww].copy_from_slice(&above_f[1..=ww]);
                }
            } else if p_angle == 180 {
                for r in 0..hh {
                    let dst = (py + r) * stride + px;
                    st.planes[plane][dst..dst + ww].fill(left_f[1 + r]);
                }
            } else if p_angle < 90 {
                let dx = DR_INTRA_DERIVATIVE[p_angle as usize];
                let max_base_x = w + h - 1;
                for r in 0..hh {
                    for c in 0..ww {
                        let idx = (r + 1) as i32 * dx;
                        let base = (idx >> 6) + c as i32;
                        let shift = (idx >> 1) & 0x1F;
                        let val = if base < max_base_x as i32 {
                            let a0 = if upsample_above {
                                i32::from(up_above[(2 * (base as usize + 1)).min(258)])
                            } else {
                                i32::from(above_f[base as usize + 1])
                            };
                            let a1 = if upsample_above {
                                i32::from(up_above[(2 * (base as usize + 1) + 2).min(258)])
                            } else {
                                i32::from(above_f[base as usize + 2])
                            };
                            let _ = shift;
                            if upsample_above {
                                let idx_u = (r + 1) as i32 * dx;
                                let b_u = (idx_u >> 5) + (c as i32 * 2);
                                let sh_u = idx_u & 0x1F;
                                let p0 = i32::from(up_above[(b_u + 2).clamp(0, 258) as usize]);
                                let p1 = i32::from(up_above[(b_u + 3).clamp(0, 258) as usize]);
                                round2(p0 * (32 - sh_u) + p1 * sh_u, 5)
                            } else {
                                round2(a0 * (32 - shift) + a1 * shift, 5)
                            }
                        } else {
                            i32::from(above_f[max_base_x + 1])
                        };
                        st.planes[plane][(py + r) * stride + px + c] = clip1(val);
                    }
                }
            } else if p_angle > 180 {
                let dy = DR_INTRA_DERIVATIVE[(270 - p_angle) as usize];
                let max_base_y = w + h - 1;
                for r in 0..hh {
                    for c in 0..ww {
                        let idx = (c + 1) as i32 * dy;
                        let base = (idx >> 6) + r as i32;
                        let shift = (idx >> 1) & 0x1F;
                        let val = if base < max_base_y as i32 {
                            if upsample_left {
                                let b_u = (idx >> 5) + (r as i32 * 2);
                                let sh_u = idx & 0x1F;
                                let p0 = i32::from(up_left[(b_u + 2).clamp(0, 258) as usize]);
                                let p1 = i32::from(up_left[(b_u + 3).clamp(0, 258) as usize]);
                                round2(p0 * (32 - sh_u) + p1 * sh_u, 5)
                            } else {
                                let l0 = i32::from(left_f[base as usize + 1]);
                                let l1 = i32::from(left_f[base as usize + 2]);
                                round2(l0 * (32 - shift) + l1 * shift, 5)
                            }
                        } else {
                            i32::from(left_f[max_base_y + 1])
                        };
                        st.planes[plane][(py + r) * stride + px + c] = clip1(val);
                    }
                }
            } else {
                // Zone 2: 90 < p_angle < 180
                let dx = DR_INTRA_DERIVATIVE[(180 - p_angle) as usize];
                let dy = DR_INTRA_DERIVATIVE[(p_angle - 90) as usize];
                for r in 0..hh {
                    for c in 0..ww {
                        let y_idx = ((c as i32) << 6) - (r as i32 + 1) * dx;
                        let base_x = y_idx >> 6;
                        let val = if base_x >= -1 {
                            let shift = (y_idx >> 1) & 0x1F;
                            if upsample_above {
                                let b_u = (((c as i32) << 6) - (r as i32 + 1) * dx) >> 5;
                                let sh_u = y_idx & 0x1F;
                                let p0 = i32::from(up_above[(b_u + 2).clamp(0, 258) as usize]);
                                let p1 = i32::from(up_above[(b_u + 3).clamp(0, 258) as usize]);
                                round2(p0 * (32 - sh_u) + p1 * sh_u, 5)
                            } else {
                                let a0 = i32::from(above_f[(base_x + 1).clamp(0, 129) as usize]);
                                let a1 = i32::from(above_f[(base_x + 2).clamp(0, 129) as usize]);
                                round2(a0 * (32 - shift) + a1 * shift, 5)
                            }
                        } else {
                            let x_idx = ((r as i32) << 6) - (c as i32 + 1) * dy;
                            let base_y = x_idx >> 6;
                            let shift = (x_idx >> 1) & 0x1F;
                            if upsample_left {
                                let b_u = x_idx >> 5;
                                let sh_u = x_idx & 0x1F;
                                let p0 = i32::from(up_left[(b_u + 2).clamp(0, 258) as usize]);
                                let p1 = i32::from(up_left[(b_u + 3).clamp(0, 258) as usize]);
                                round2(p0 * (32 - sh_u) + p1 * sh_u, 5)
                            } else {
                                let l0 = i32::from(left_f[(base_y + 1).clamp(0, 129) as usize]);
                                let l1 = i32::from(left_f[(base_y + 2).clamp(0, 129) as usize]);
                                round2(l0 * (32 - shift) + l1 * shift, 5)
                            }
                        };
                        st.planes[plane][(py + r) * stride + px + c] = clip1(val);
                    }
                }
            }
        }
    }
}

fn smooth_weights(n: usize) -> &'static [i32] {
    match n {
        4 => &SM_WEIGHTS_4,
        8 => &SM_WEIGHTS_8,
        16 => &SM_WEIGHTS_16,
        32 => &SM_WEIGHTS_32,
        _ => &SM_WEIGHTS_64,
    }
}

fn filter_edge_strength(blk_wh: usize, p_angle: i32, is_above: bool, filter_type: u8) -> u32 {
    let d = if is_above {
        (p_angle - 90).abs()
    } else {
        (p_angle - 180).abs()
    };
    let mut s = 0u32;
    if filter_type == 0 {
        if blk_wh <= 8 {
            if d >= 56 {
                s = 1;
            }
        } else if blk_wh <= 16 {
            if d >= 40 {
                s = 1;
            }
        } else if blk_wh <= 24 {
            if d >= 8 {
                s = 1;
            }
            if d >= 16 {
                s = 2;
            }
            if d >= 32 {
                s = 3;
            }
        } else if blk_wh <= 32 {
            s = 1;
            if d >= 4 {
                s = 2;
            }
            if d >= 32 {
                s = 3;
            }
        } else {
            s = 3;
        }
    } else if blk_wh <= 8 {
        if d >= 40 {
            s = 1;
        }
        if d >= 64 {
            s = 2;
        }
    } else if blk_wh <= 16 {
        if d >= 20 {
            s = 1;
        }
        if d >= 48 {
            s = 2;
        }
    } else if blk_wh <= 24 {
        if d >= 4 {
            s = 3;
        }
    } else {
        s = 3;
    }
    s
}

fn should_upsample(blk_wh: usize, p_angle: i32, is_above: bool, filter_type: u8) -> bool {
    let d = if is_above {
        (p_angle - 90).abs()
    } else {
        (p_angle - 180).abs()
    };
    if d <= 0 || d >= 40 {
        false
    } else if filter_type == 0 {
        blk_wh <= 16
    } else {
        blk_wh <= 8
    }
}

fn filter_edge(edge: &mut [u8; 130], sz: usize, strength: u32) {
    let kern: [i32; 5] = match strength {
        1 => [0, 4, 8, 4, 0],
        2 => [0, 5, 6, 5, 0],
        _ => [2, 4, 4, 4, 2],
    };
    let orig = *edge;
    for i in 1..sz {
        let mut s = 0i32;
        for (j, &kj) in kern.iter().enumerate() {
            let idx = (i as i32 + j as i32 - 2).clamp(0, sz as i32 - 1) as usize;
            s += i32::from(orig[idx]) * kj;
        }
        edge[i] = clip1((s + 8) >> 4);
    }
}

fn upsample_edge(src: &[u8; 130], dst: &mut [u8; 260], num_px: usize) {
    // AV1 Spec Section 7.11.2.11: buf[k] stored at dst[(k + 2) as usize].
    // src[0] = AboveRow[-1], src[1..=num_px] = AboveRow[0..num_px].
    let mut dup = [0i32; 132];
    dup[0] = i32::from(src[0]);
    for i in 0..=num_px {
        dup[i + 1] = i32::from(src[i]);
    }
    dup[num_px + 2] = i32::from(src[num_px]);
    dst[0] = src[0]; // buf[-2]
    for i in 0..num_px {
        let s = -dup[i] + 9 * dup[i + 1] + 9 * dup[i + 2] - dup[i + 3];
        dst[2 * i + 1] = clip1(round2(s, 4)); // buf[2*i - 1]
        dst[2 * i + 2] = dup[i + 2] as u8; // buf[2*i]
    }
}

// ---- Exact AV1 Section 7.13 1D/2D inverse transforms & dequantization ----
#[inline]
fn butterfly(t: &mut [i32], a: usize, b: usize, angle: i32, flip: bool) {
    let c = cos128(angle);
    let s = sin128(angle);
    let x = round2_i64(
        i64::from(t[a]) * i64::from(c) - i64::from(t[b]) * i64::from(s),
        12,
    );
    let y = round2_i64(
        i64::from(t[a]) * i64::from(s) + i64::from(t[b]) * i64::from(c),
        12,
    );
    if flip {
        t[a] = y;
        t[b] = x;
    } else {
        t[a] = x;
        t[b] = y;
    }
}

#[inline]
fn hadamard(t: &mut [i32], a: usize, b: usize, flip: bool, r: u32) {
    let lo = -(1i32 << (r - 1));
    let hi = (1i32 << (r - 1)) - 1;
    let (a, b) = if flip { (b, a) } else { (a, b) };
    let x = t[a];
    let y = t[b];
    t[a] = clip3(lo, hi, x + y);
    t[b] = clip3(lo, hi, x - y);
}

fn inv_dct(t: &mut [i32], n: u32, r: u32) {
    let len = 1usize << n;
    let mut tmp = [0i32; 64];
    tmp[..len].copy_from_slice(&t[..len]);
    for i in 0..len {
        t[i] = tmp[brev(n, i)];
    }
    if n == 6 {
        for i in 0..16 {
            butterfly(t, 32 + i, 63 - i, 63 - 4 * brev(4, i) as i32, false);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            butterfly(t, 16 + i, 31 - i, 6 + ((brev(3, 7 - i) as i32) << 3), false);
        }
    }
    if n == 6 {
        for i in 0..16 {
            hadamard(t, 32 + i * 2, 33 + i * 2, (i & 1) != 0, r);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            butterfly(t, 8 + i, 15 - i, 12 + ((brev(2, 3 - i) as i32) << 4), false);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            hadamard(t, 16 + 2 * i, 17 + 2 * i, (i & 1) != 0, r);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..2 {
                butterfly(
                    t,
                    62 - i * 4 - j,
                    33 + i * 4 + j,
                    60 - 16 * brev(2, i) as i32 + 64 * j as i32,
                    true,
                );
            }
        }
    }
    if n >= 3 {
        for i in 0..2 {
            butterfly(t, 4 + i, 7 - i, 56 - 32 * i as i32, false);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            hadamard(t, 8 + 2 * i, 9 + 2 * i, (i & 1) != 0, r);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..2 {
                butterfly(
                    t,
                    30 - 4 * i - j,
                    17 + 4 * i + j,
                    24 + ((j as i32) << 6) + (((1 - i) as i32) << 5),
                    true,
                );
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            for j in 0..2 {
                hadamard(t, 32 + i * 4 + j, 35 + i * 4 - j, (i & 1) != 0, r);
            }
        }
    }
    for i in 0..2 {
        butterfly(t, 2 * i, 2 * i + 1, 32 + 16 * i as i32, i == 0);
    }
    if n >= 3 {
        for i in 0..2 {
            hadamard(t, 4 + 2 * i, 5 + 2 * i, i != 0, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            butterfly(t, 14 - i, 9 + i, 48 + 64 * i as i32, true);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            for j in 0..2 {
                hadamard(t, 16 + 4 * i + j, 19 + 4 * i - j, (i & 1) != 0, r);
            }
        }
    }
    if n == 6 {
        for i in 0..2 {
            for j in 0..4 {
                butterfly(
                    t,
                    61 - i * 8 - j,
                    34 + i * 8 + j,
                    56 - i as i32 * 32 + (j as i32 >> 1) * 64,
                    true,
                );
            }
        }
    }
    for i in 0..2 {
        hadamard(t, i, 3 - i, false, r);
    }
    if n >= 3 {
        butterfly(t, 6, 5, 32, true);
    }
    if n >= 4 {
        for i in 0..2 {
            for j in 0..2 {
                hadamard(t, 8 + 4 * i + j, 11 + 4 * i - j, i != 0, r);
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            butterfly(t, 29 - i, 18 + i, 48 + (i as i32 >> 1) * 64, true);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..4 {
                hadamard(t, 32 + 8 * i + j, 39 + 8 * i - j, (i & 1) != 0, r);
            }
        }
    }
    if n >= 3 {
        for i in 0..4 {
            hadamard(t, i, 7 - i, false, r);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            butterfly(t, 13 - i, 10 + i, 32, true);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..4 {
                hadamard(t, 16 + i * 8 + j, 23 + i * 8 - j, i != 0, r);
            }
        }
    }
    if n == 6 {
        for i in 0..8 {
            butterfly(t, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true);
        }
    }
    if n >= 4 {
        for i in 0..8 {
            hadamard(t, i, 15 - i, false, r);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            butterfly(t, 27 - i, 20 + i, 32, true);
        }
    }
    if n == 6 {
        for i in 0..8 {
            hadamard(t, 32 + i, 47 - i, false, r);
            hadamard(t, 48 + i, 63 - i, true, r);
        }
    }
    if n >= 5 {
        for i in 0..16 {
            hadamard(t, i, 31 - i, false, r);
        }
    }
    if n == 6 {
        for i in 0..8 {
            butterfly(t, 55 - i, 40 + i, 32, true);
        }
        for i in 0..32 {
            hadamard(t, i, 63 - i, false, r);
        }
    }
}

fn adst_in_perm(t: &mut [i32], n: u32) {
    let n0 = 1usize << n;
    let mut copy = [0i32; 16];
    copy[..n0].copy_from_slice(&t[..n0]);
    for i in 0..n0 {
        let idx = if (i & 1) != 0 { i - 1 } else { n0 - i - 1 };
        t[i] = copy[idx];
    }
}

fn adst_out_perm(t: &mut [i32], n: u32) {
    let n0 = 1usize << n;
    let mut copy = [0i32; 16];
    copy[..n0].copy_from_slice(&t[..n0]);
    for i in 0..n0 {
        let a = (i >> 3) & 1;
        let b = ((i >> 2) & 1) ^ a;
        let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
        let d = (i & 1) ^ ((i >> 1) & 1);
        let idx = ((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n);
        t[i] = if (i & 1) != 0 { -copy[idx] } else { copy[idx] };
    }
}

fn inv_adst(t: &mut [i32], n: u32, r: u32) {
    match n {
        2 => {
            const S1: i64 = 1321;
            const S2: i64 = 2482;
            const S3: i64 = 3344;
            const S4: i64 = 3803;
            let t0 = i64::from(t[0]);
            let t1 = i64::from(t[1]);
            let t2 = i64::from(t[2]);
            let t3 = i64::from(t[3]);
            let s0 = S1 * t0 + S4 * t2 + S2 * t3;
            let s1 = S2 * t0 - S1 * t2 - S4 * t3;
            let s3 = S3 * t1;
            let s2 = S3 * (t0 - t2 + t3);
            t[0] = round2_i64(s0 + s3, 12);
            t[1] = round2_i64(s1 + s3, 12);
            t[2] = round2_i64(s2, 12);
            t[3] = round2_i64(s0 + s1 - s3, 12);
        }
        3 => {
            adst_in_perm(t, 3);
            for i in 0..4 {
                butterfly(t, 2 * i, 2 * i + 1, 60 - 16 * i as i32, true);
            }
            for i in 0..4 {
                hadamard(t, i, 4 + i, false, r);
            }
            for i in 0..2 {
                butterfly(t, 4 + 3 * i, 5 + i, 48 - 32 * i as i32, true);
            }
            for j in 0..2 {
                for i in 0..2 {
                    hadamard(t, 4 * j + i, 2 + 4 * j + i, false, r);
                }
            }
            for i in 0..2 {
                butterfly(t, 2 + 4 * i, 3 + 4 * i, 32, true);
            }
            adst_out_perm(t, 3);
        }
        _ => {
            adst_in_perm(t, 4);
            for i in 0..8 {
                butterfly(t, 2 * i, 2 * i + 1, 62 - 8 * i as i32, true);
            }
            for i in 0..8 {
                hadamard(t, i, 8 + i, false, r);
            }
            for i in 0..2 {
                butterfly(t, 8 + 2 * i, 9 + 2 * i, 56 - 32 * i as i32, true);
                butterfly(t, 13 + 2 * i, 12 + 2 * i, 8 + 32 * i as i32, true);
            }
            for j in 0..2 {
                for i in 0..4 {
                    hadamard(t, 8 * j + i, 4 + 8 * j + i, false, r);
                }
            }
            for j in 0..2 {
                for i in 0..2 {
                    butterfly(
                        t,
                        4 + 8 * j + 3 * i,
                        5 + 8 * j + i,
                        48 - 32 * i as i32,
                        true,
                    );
                }
            }
            for j in 0..4 {
                for i in 0..2 {
                    hadamard(t, 4 * j + i, 2 + 4 * j + i, false, r);
                }
            }
            for i in 0..4 {
                butterfly(t, 2 + 4 * i, 3 + 4 * i, 32, true);
            }
            adst_out_perm(t, 4);
        }
    }
}

fn inv_wht(t: &mut [i32], shift: u32) {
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

fn inv_idtx(t: &mut [i32], n: u32) {
    let len = 1usize << n;
    match n {
        2 => {
            for v in &mut t[..len] {
                *v = round2(*v * 5793, 12);
            }
        }
        3 => {
            for v in &mut t[..len] {
                *v *= 2;
            }
        }
        4 => {
            for v in &mut t[..len] {
                *v = round2(*v * 11586, 12);
            }
        }
        _ => {
            for v in &mut t[..len] {
                *v *= 4;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dequant_and_inv_tx_add(
    st: &mut FrameState,
    tctx: &mut TileCtx,
    plane: usize,
    py: usize,
    px: usize,
    tx_sz: usize,
    tx_type: u8,
    lossless: bool,
    dc_q: i32,
    ac_q: i32,
) {
    let log2_w = TX_WIDTH_LOG2[tx_sz] as u32;
    let log2_h = TX_HEIGHT_LOG2[tx_sz] as u32;
    let w = 1usize << log2_w;
    let h = 1usize << log2_h;
    let tw = w.min(32);
    let th = h.min(32);
    let dq_denom = match tx_sz {
        TX_32X32 | TX_16X32 | TX_32X16 => 2,
        TX_64X64 | TX_32X64 | TX_64X32 | TX_16X64 | TX_64X16 => {
            if tx_sz == TX_16X64 || tx_sz == TX_64X16 {
                2
            } else {
                4
            }
        }
        _ => 1,
    };

    for i in 0..th {
        for j in 0..tw {
            let q = if i == 0 && j == 0 { dc_q } else { ac_q };
            let dq = i64::from(tctx.quant_buf[i * tw + j]) * i64::from(q);
            let sign = if dq < 0 { -1i32 } else { 1i32 };
            let dq2 = sign * (((dq.abs() & 0xFF_FFFF) / i64::from(dq_denom)) as i32);
            tctx.dequant_buf[i * tw + j] = clip3(-32768, 32767, dq2);
        }
    }

    let row_shift = if lossless {
        0
    } else {
        TRANSFORM_ROW_SHIFT[tx_sz]
    };
    let col_shift = if lossless { 0 } else { 4 };
    let row_clamp = 16u32; // BitDepth(8) + 8
    let col_clamp = 16u32;
    let rect_scale = (log2_w as i32 - log2_h as i32).abs() == 1;

    let mut line = [0i32; 64];
    for i in 0..h {
        for j in 0..w {
            let mut v = if i < 32 && j < 32 {
                tctx.dequant_buf[i * tw + j]
            } else {
                0
            };
            if rect_scale && !lossless {
                v = round2(v * 2896, 12);
            }
            line[j] = v;
        }
        if lossless {
            inv_wht(&mut line[..4], 2);
        } else {
            match tx_type {
                DCT_DCT | ADST_DCT | FLIPADST_DCT | H_DCT => {
                    inv_dct(&mut line[..w], log2_w, row_clamp)
                }
                DCT_ADST | ADST_ADST | DCT_FLIPADST | FLIPADST_FLIPADST | ADST_FLIPADST
                | FLIPADST_ADST | H_ADST | H_FLIPADST => {
                    inv_adst(&mut line[..w], log2_w, row_clamp)
                }
                _ => inv_idtx(&mut line[..w], log2_w),
            }
        }
        for j in 0..w {
            let r = round2(line[j], row_shift);
            tctx.residual_buf[i * w + j] = clip3(-32768, 32767, r);
        }
    }

    for j in 0..w {
        for i in 0..h {
            line[i] = tctx.residual_buf[i * w + j];
        }
        if lossless {
            inv_wht(&mut line[..4], 0);
        } else {
            match tx_type {
                DCT_DCT | DCT_ADST | DCT_FLIPADST | V_DCT => {
                    inv_dct(&mut line[..h], log2_h, col_clamp)
                }
                ADST_DCT | ADST_ADST | FLIPADST_DCT | FLIPADST_FLIPADST | ADST_FLIPADST
                | FLIPADST_ADST | V_ADST | V_FLIPADST => {
                    inv_adst(&mut line[..h], log2_h, col_clamp)
                }
                _ => inv_idtx(&mut line[..h], log2_h),
            }
        }
        for i in 0..h {
            tctx.residual_buf[i * w + j] = round2(line[i], col_shift);
        }
    }

    let flip_ud = matches!(
        tx_type,
        FLIPADST_DCT | FLIPADST_ADST | V_FLIPADST | FLIPADST_FLIPADST
    );
    let flip_lr = matches!(
        tx_type,
        DCT_FLIPADST | ADST_FLIPADST | H_FLIPADST | FLIPADST_FLIPADST
    );
    let stride = st.plane_stride(plane);
    let ph = st.plane_height(plane);
    for i in 0..h {
        let yy = if flip_ud { h - i - 1 } else { i };
        if py + yy >= ph {
            continue;
        }
        for j in 0..w {
            let xx = if flip_lr { w - j - 1 } else { j };
            if px + xx >= stride {
                continue;
            }
            let dst = &mut st.planes[plane][(py + yy) * stride + (px + xx)];
            *dst = clip1(i32::from(*dst) + tctx.residual_buf[i * w + j]);
        }
    }
}

// ---- In-loop Deblocking Filter (Section 7.14) ----
fn apply_loop_filter(hdr: &Av1FrameHeader, st: &mut FrameState) {
    if hdr.loop_filter_level[0] == 0 && hdr.loop_filter_level[1] == 0 {
        return;
    }
    let sharp = hdr.loop_filter_sharpness;
    for plane in 0..3 {
        if plane > 0 && hdr.loop_filter_level[1 + plane] == 0 {
            continue;
        }
        let sub = if plane == 0 { 0 } else { 1 };
        let row_step = 1usize << sub;
        let col_step = 1usize << sub;
        let stride = st.plane_stride(plane);
        let max_w = st.plane_stride(plane);
        let max_h = st.plane_height(plane);

        // pass 0 = vertical edges, pass 1 = horizontal edges
        for pass in 0..2 {
            let is_vert = pass == 0;
            let mut row = 0usize;
            while row < hdr.mi_rows {
                let mut col = 0usize;
                while col < hdr.mi_cols {
                    let on_frame_edge = if is_vert { col == 0 } else { row == 0 };
                    if !on_frame_edge {
                        let pr = row | sub;
                        let pc = col | sub;
                        let cur_idx = st.mi_idx(pr.min(hdr.mi_rows - 1), pc.min(hdr.mi_cols - 1));
                        let prev_idx = if is_vert {
                            st.mi_idx(
                                pr.min(hdr.mi_rows - 1),
                                (pc.saturating_sub(col_step)).min(hdr.mi_cols - 1),
                            )
                        } else {
                            st.mi_idx(
                                (pr.saturating_sub(row_step)).min(hdr.mi_rows - 1),
                                pc.min(hdr.mi_cols - 1),
                            )
                        };
                        let cur_p_stride = if plane == 0 {
                            hdr.mi_cols
                        } else {
                            (hdr.mi_cols + 1) >> 1
                        };
                        let cur_pr = (pr >> sub).min(if plane == 0 {
                            hdr.mi_rows - 1
                        } else {
                            ((hdr.mi_rows + 1) >> 1) - 1
                        });
                        let cur_pc = (pc >> sub).min(cur_p_stride - 1);
                        let prev_pr = if is_vert {
                            cur_pr
                        } else {
                            cur_pr.saturating_sub(1)
                        };
                        let prev_pc = if is_vert {
                            cur_pc.saturating_sub(1)
                        } else {
                            cur_pc
                        };
                        let cur_tx = st.lf_tx_sizes[plane][cur_pr * cur_p_stride + cur_pc] as usize;
                        let prev_tx =
                            st.lf_tx_sizes[plane][prev_pr * cur_p_stride + prev_pc] as usize;
                        let tx_len_cur = if is_vert {
                            TX_WIDTH[cur_tx]
                        } else {
                            TX_HEIGHT[cur_tx]
                        };
                        let tx_len_prev = if is_vert {
                            TX_WIDTH[prev_tx]
                        } else {
                            TX_HEIGHT[prev_tx]
                        };
                        let edge_coord = if is_vert {
                            (col >> sub) * 4
                        } else {
                            (row >> sub) * 4
                        };
                        // In intra frames, isIntra == 1 always, so applyFilter on every tx edge (Section 7.14.2)
                        if edge_coord % tx_len_cur == 0 {
                            let dir_idx = if plane == 0 { pass } else { 1 + plane };
                            let mut lvl = st.loop_filter_levels[cur_idx][dir_idx];
                            if lvl == 0 {
                                lvl = st.loop_filter_levels[prev_idx][dir_idx];
                            }
                            if lvl > 0 {
                                let min_tx = tx_len_cur.min(tx_len_prev);
                                let filter_len = if plane > 0 {
                                    if min_tx >= 8 {
                                        6
                                    } else {
                                        4
                                    }
                                } else if min_tx >= 16 {
                                    14
                                } else if min_tx >= 8 {
                                    8
                                } else {
                                    4
                                };
                                let (limit, blimit, thresh) = filter_limits(lvl, sharp);
                                let x = (col >> sub) * 4;
                                let y = (row >> sub) * 4;
                                for i in 0..4 {
                                    if is_vert {
                                        if y + i < max_h && x >= 2 && x + 1 < max_w {
                                            filter_1d_edge(
                                                &mut st.planes[plane],
                                                (y + i) * stride + x,
                                                1,
                                                filter_len,
                                                limit,
                                                blimit,
                                                thresh,
                                                x,
                                                max_w,
                                            );
                                        }
                                    } else if x + i < max_w && y >= 2 && y + 1 < max_h {
                                        filter_1d_edge(
                                            &mut st.planes[plane],
                                            y * stride + (x + i),
                                            stride,
                                            filter_len,
                                            limit,
                                            blimit,
                                            thresh,
                                            y,
                                            max_h,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    col += col_step;
                }
                row += row_step;
            }
        }
    }
}

#[inline]
fn filter_limits(lvl: i32, sharpness: i32) -> (i32, i32, i32) {
    let mut limit = lvl;
    if sharpness > 0 {
        limit >>= if sharpness > 4 { 2 } else { 1 };
        limit = limit.min(9 - sharpness);
    }
    limit = limit.max(1);
    let blimit = 2 * (lvl + 2) + limit;
    let thresh = lvl >> 4;
    (limit, blimit, thresh)
}

#[allow(clippy::too_many_arguments)]
fn filter_1d_edge(
    plane: &mut [u8],
    center: usize,
    step: usize,
    filter_len: usize,
    limit: i32,
    blimit: i32,
    thresh: i32,
    coord: usize,
    max_coord: usize,
) {
    let get = |p: &[u8], off: isize| -> i32 {
        let idx = center as isize + off * step as isize;
        i32::from(p[idx as usize])
    };
    let set = |p: &mut [u8], off: isize, v: i32| {
        let idx = center as isize + off * step as isize;
        p[idx as usize] = clip1(v);
    };
    if coord < 2 || coord + 2 > max_coord {
        return;
    }
    let p1 = get(plane, -2);
    let p0 = get(plane, -1);
    let q0 = get(plane, 0);
    let q1 = get(plane, 1);

    // AV1 Spec Section 7.14.6.2 filterMask
    let mut mask = (p1 - p0).abs() > limit
        || (q1 - q0).abs() > limit
        || (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) > blimit;
    if filter_len >= 6 && coord >= 3 && coord + 3 <= max_coord {
        let p2 = get(plane, -3);
        let q2 = get(plane, 2);
        mask |= (p2 - p1).abs() > limit || (q2 - q1).abs() > limit;
    }
    if filter_len >= 8 && coord >= 4 && coord + 4 <= max_coord {
        let p3 = get(plane, -4);
        let p2 = get(plane, -3);
        let q2 = get(plane, 2);
        let q3 = get(plane, 3);
        mask |= (p3 - p2).abs() > limit || (q3 - q2).abs() > limit;
    }
    if mask {
        return;
    }
    let hev = (p1 - p0).abs() > thresh || (q1 - q0).abs() > thresh;
    let max_half = filter_len / 2;
    // Apply exact AV1 Spec Section 7.14.6.3 / 7.14.6.4 filters
    let is_luma = filter_len >= 8;
    let is_flat = if filter_len >= 6 && coord >= 3 && coord + 3 <= max_coord {
        let p2 = get(plane, -3);
        let q2 = get(plane, 2);
        let mut fm = (p1 - p0).abs() <= 1
            && (q1 - q0).abs() <= 1
            && (p2 - p0).abs() <= 1
            && (q2 - q0).abs() <= 1;
        if is_luma {
            if coord >= 4 && coord + 4 <= max_coord {
                let p3 = get(plane, -4);
                let q3 = get(plane, 3);
                fm = fm && (p3 - p0).abs() <= 1 && (q3 - q0).abs() <= 1;
            } else {
                fm = false;
            }
        }
        fm
    } else {
        false
    };

    if filter_len >= 6 && is_flat {
        let is_flat2 = max_half >= 7 && coord >= 7 && coord + 7 <= max_coord && {
            let p6 = get(plane, -7);
            let p5 = get(plane, -6);
            let p4 = get(plane, -5);
            let q4 = get(plane, 4);
            let q5 = get(plane, 5);
            let q6 = get(plane, 6);
            (p6 - p0).abs() <= 1
                && (p5 - p0).abs() <= 1
                && (p4 - p0).abs() <= 1
                && (q4 - q0).abs() <= 1
                && (q5 - q0).abs() <= 1
                && (q6 - q0).abs() <= 1
        };
        let (log2_size, n, n2): (u32, i32, i32) = if filter_len >= 14 && is_flat2 {
            (4, 6, 1)
        } else if is_luma {
            (3, 3, 0)
        } else {
            (3, 2, 1)
        };
        let mut out = [0i32; 12];
        for i in -n..n {
            let mut t = 0i32;
            for j in -n..=n {
                let p = clip3(-(n + 1), n, i + j);
                let tap = if j.abs() <= n2 { 2 } else { 1 };
                t += get(plane, p as isize) * tap;
            }
            out[(i + n) as usize] = round2(t, log2_size);
        }
        for i in -n..n {
            set(plane, i as isize, out[(i + n) as usize]);
        }
        return;
    }

    // Narrow filter (Section 7.14.6.3)
    let ps1 = p1 - 128;
    let ps0 = p0 - 128;
    let qs0 = q0 - 128;
    let qs1 = q1 - 128;
    let mut filter = if hev { clip3(-128, 127, ps1 - qs1) } else { 0 };
    filter = clip3(-128, 127, filter + 3 * (qs0 - ps0));
    let filter1 = clip3(-128, 127, filter + 4) >> 3;
    let filter2 = clip3(-128, 127, filter + 3) >> 3;
    set(plane, -1, clip3(-128, 127, ps0 + filter2) + 128);
    set(plane, 0, clip3(-128, 127, qs0 - filter1) + 128);
    if !hev {
        let f = round2(filter1, 1);
        set(plane, -2, clip3(-128, 127, ps1 + f) + 128);
        set(plane, 1, clip3(-128, 127, qs1 - f) + 128);
    }
}

// ---- In-loop CDEF (Section 7.15) ----
fn apply_cdef(hdr: &Av1FrameHeader, st: &mut FrameState) {
    let damping = hdr.cdef_damping as i32;
    let cdef_cols = st.cdef_cols();
    let src_planes = st.planes.clone();
    let h_y = hdr.mi_rows * 4;
    let w_y = hdr.mi_cols * 4;

    for r8 in (0..hdr.mi_rows).step_by(2) {
        for c8 in (0..hdr.mi_cols).step_by(2) {
            let idx = st.cdef_idx[(r8 / 16) * cdef_cols + (c8 / 16)];
            if idx < 0 {
                continue;
            }
            // Section 7.15.1: skip CDEF on 8x8 block if all 4 MI units have skip == 1
            let r1 = (r8 + 1).min(hdr.mi_rows - 1);
            let c1 = (c8 + 1).min(hdr.mi_cols - 1);
            if st.skips[st.mi_idx(r8, c8)]
                && st.skips[st.mi_idx(r1, c8)]
                && st.skips[st.mi_idx(r8, c1)]
                && st.skips[st.mi_idx(r1, c1)]
            {
                continue;
            }
            let idx = idx as usize;
            let y_pri = hdr.cdef_y_pri_strength[idx];
            let y_sec = hdr.cdef_y_sec_strength[idx];
            let uv_pri = hdr.cdef_uv_pri_strength[idx];
            let uv_sec = hdr.cdef_uv_sec_strength[idx];
            if y_pri == 0 && y_sec == 0 && uv_pri == 0 && uv_sec == 0 {
                continue;
            }
            // Find direction & variance from 8x8 luma block (Section 7.15.2)
            let sy = st.plane_stride(0);
            let suv = st.plane_stride(1);
            let (y_dir, var) = cdef_find_dir(&src_planes[0], sy, r8 * 4, c8 * 4, w_y, h_y);
            // Filter luma 8x8
            if y_pri > 0 || y_sec > 0 {
                let var_str = if (var >> 6) != 0 {
                    floor_log2((var >> 6) as u32).min(12) as i32
                } else {
                    0
                };
                // AV1 Spec Section 7.15.1: dir uses UNADJUSTED cdef_y_pri_strength[idx] before var scaling!
                let dir_y = if y_pri == 0 { 0 } else { y_dir };
                let pri_adj = if var != 0 {
                    (y_pri * (4 + var_str) + 8) >> 4
                } else {
                    0
                };
                cdef_filter_block(
                    &src_planes[0],
                    &mut st.planes[0],
                    sy,
                    r8 * 4,
                    c8 * 4,
                    8,
                    8,
                    w_y,
                    h_y,
                    pri_adj,
                    y_sec,
                    dir_y,
                    damping,
                );
            }
            // Filter chroma 4x4
            if uv_pri > 0 || uv_sec > 0 {
                let w_uv = ((hdr.mi_cols + 1) >> 1) * 4;
                let h_uv = ((hdr.mi_rows + 1) >> 1) * 4;
                let dir_uv = if uv_pri == 0 { 0 } else { y_dir };
                for p in 1..3 {
                    cdef_filter_block(
                        &src_planes[p],
                        &mut st.planes[p],
                        suv,
                        (r8 >> 1) * 4,
                        (c8 >> 1) * 4,
                        4,
                        4,
                        w_uv,
                        h_uv,
                        uv_pri,
                        uv_sec,
                        dir_uv,
                        damping - 1,
                    );
                }
            }
        }
    }
}

fn cdef_find_dir(
    src: &[u8],
    stride: usize,
    y0: usize,
    x0: usize,
    w: usize,
    h: usize,
) -> (usize, i64) {
    let mut cost = [0i64; 8];
    let mut partial = [[0i32; 15]; 8];
    for i in 0..8 {
        for j in 0..8 {
            let x = i32::from(src[(y0 + i).min(h - 1) * stride + (x0 + j).min(w - 1)]) - 128;
            partial[0][i + j] += x;
            partial[1][i + j / 2] += x;
            partial[2][i] += x;
            partial[3][3 + i - j / 2] += x;
            partial[4][7 + i - j] += x;
            partial[5][3 - i / 2 + j] += x;
            partial[6][j] += x;
            partial[7][i / 2 + j] += x;
        }
    }
    const DIV_TABLE: [i64; 9] = [0, 840, 420, 280, 210, 168, 140, 120, 105];
    for i in 0..8 {
        cost[2] += i64::from(partial[2][i] * partial[2][i]);
        cost[6] += i64::from(partial[6][i] * partial[6][i]);
    }
    cost[2] *= DIV_TABLE[8];
    cost[6] *= DIV_TABLE[8];
    for i in 0..7 {
        cost[0] +=
            i64::from(partial[0][i] * partial[0][i] + partial[0][14 - i] * partial[0][14 - i])
                * DIV_TABLE[i + 1];
        cost[4] +=
            i64::from(partial[4][i] * partial[4][i] + partial[4][14 - i] * partial[4][14 - i])
                * DIV_TABLE[i + 1];
    }
    cost[0] += i64::from(partial[0][7] * partial[0][7]) * DIV_TABLE[8];
    cost[4] += i64::from(partial[4][7] * partial[4][7]) * DIV_TABLE[8];
    for i in (1..8).step_by(2) {
        for j in 0..5 {
            cost[i] += i64::from(partial[i][3 + j] * partial[i][3 + j]);
        }
        cost[i] *= DIV_TABLE[8];
        for j in 0..3 {
            cost[i] +=
                i64::from(partial[i][j] * partial[i][j] + partial[i][10 - j] * partial[i][10 - j])
                    * DIV_TABLE[2 * j + 2];
        }
    }
    let mut best_dir = 0usize;
    let mut best_cost = -1i64;
    for (i, &c) in cost.iter().enumerate() {
        if c > best_cost {
            best_cost = c;
            best_dir = i;
        }
    }
    let sec_cost = cost[(best_dir + 4) & 7];
    let var = (best_cost - sec_cost) >> 10;
    (best_dir, var)
}

#[inline]
fn cdef_constrain(diff: i32, strength: i32, damping: i32) -> i32 {
    if strength == 0 {
        return 0;
    }
    let shift = (damping - floor_log2(strength as u32) as i32).max(0);
    let sign = if diff < 0 { -1 } else { 1 };
    let adiff = diff.abs();
    let v = (strength - (adiff >> shift)).max(0);
    sign * adiff.min(v)
}

#[allow(clippy::too_many_arguments)]
fn cdef_filter_block(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    y0: usize,
    x0: usize,
    bw: usize,
    bh: usize,
    max_w: usize,
    max_h: usize,
    pri_str: i32,
    sec_str: i32,
    dir: usize,
    damping: i32,
) {
    let pri_taps = if (pri_str & 1) != 0 {
        [3i32, 3i32]
    } else {
        [4i32, 2i32]
    };
    let sec_taps = [2i32, 1i32];
    let sample = |y: i32, x: i32| -> Option<i32> {
        if y < 0 || x < 0 || (y as usize) >= max_h || (x as usize) >= max_w {
            None
        } else {
            Some(i32::from(src[y as usize * stride + x as usize]))
        }
    };
    for i in 0..bh {
        for j in 0..bw {
            let y = (y0 + i) as i32;
            let x = (x0 + j) as i32;
            let cur = i32::from(src[(y0 + i) * stride + (x0 + j)]);
            let mut sum = 0i32;
            let mut max_v = cur;
            let mut min_v = cur;
            for k in 0..2 {
                for &sign in &[-1i32, 1i32] {
                    let dy = sign * i32::from(CDEF_DIRECTIONS[dir][k][0]);
                    let dx = sign * i32::from(CDEF_DIRECTIONS[dir][k][1]);
                    if let Some(p) = sample(y + dy, x + dx) {
                        sum += pri_taps[k] * cdef_constrain(p - cur, pri_str, damping);
                        max_v = max_v.max(p);
                        min_v = min_v.min(p);
                    }
                    let dy1 = sign * i32::from(CDEF_DIRECTIONS[(dir + 2) & 7][k][0]);
                    let dx1 = sign * i32::from(CDEF_DIRECTIONS[(dir + 2) & 7][k][1]);
                    if let Some(p) = sample(y + dy1, x + dx1) {
                        sum += sec_taps[k] * cdef_constrain(p - cur, sec_str, damping);
                        max_v = max_v.max(p);
                        min_v = min_v.min(p);
                    }
                    let dy2 = sign * i32::from(CDEF_DIRECTIONS[(dir + 6) & 7][k][0]);
                    let dx2 = sign * i32::from(CDEF_DIRECTIONS[(dir + 6) & 7][k][1]);
                    if let Some(p) = sample(y + dy2, x + dx2) {
                        sum += sec_taps[k] * cdef_constrain(p - cur, sec_str, damping);
                        max_v = max_v.max(p);
                        min_v = min_v.min(p);
                    }
                }
            }
            let out = cur + ((8 + sum - i32::from(sum < 0)) >> 4);
            dst[(y0 + i) * stride + (x0 + j)] = clip3(min_v, max_v, out) as u8;
        }
    }
}

// ---- Superres (Section 7.16) ----
fn apply_superres(hdr: &Av1FrameHeader, st: &mut FrameState) {
    let denom = hdr.superres_denom as i32;
    if denom == 8 {
        return;
    }
    let old_planes = st.planes.clone();
    for plane in 0..3 {
        let sub = if plane == 0 { 0 } else { 1 };
        let w = (hdr.frame_width as usize + sub) >> sub;
        let up_w = (hdr.upscaled_width as usize + sub) >> sub;
        let h = (hdr.frame_height as usize + sub) >> sub;
        let stride = st.plane_stride(plane);
        if up_w > stride {
            continue;
        }
        for r in 0..h {
            for c in 0..up_w {
                let src_pos = (c as i32 * 8 + 4) * 16384 / denom;
                let idx = (src_pos >> 14).clamp(0, w as i32 - 1) as usize;
                st.planes[plane][r * stride + c] = old_planes[plane][r * stride + idx];
            }
        }
    }
}

// ---- In-loop Loop Restoration: Wiener & SGR (Section 7.17) ----
fn lr_sample(
    src_cdef: &[u8],
    src_pre: &[u8],
    stride: usize,
    pw: usize,
    ph: usize,
    stripe_y0: i32,
    stripe_y1: i32,
    y: i32,
    x: i32,
) -> i32 {
    // AV1 Spec Section 7.17.6: get_source_sample
    let xx = x.clamp(0, pw as i32 - 1) as usize;
    let yy = y.clamp(0, ph as i32 - 1);
    if yy < stripe_y0 {
        let cy = yy.max(stripe_y0 - 2).clamp(0, ph as i32 - 1) as usize;
        i32::from(src_pre[cy * stride + xx])
    } else if yy > stripe_y1 {
        let cy = yy.min(stripe_y1 + 2).clamp(0, ph as i32 - 1) as usize;
        i32::from(src_pre[cy * stride + xx])
    } else {
        i32::from(src_cdef[yy as usize * stride + xx])
    }
}

fn apply_loop_restoration(
    hdr: &Av1FrameHeader,
    st: &mut FrameState,
    pre_cdef: Option<&[Vec<u8>; 3]>,
) {
    let src_planes = st.planes.clone();
    for plane in 0..3 {
        if hdr.frame_restoration_type[plane] == RESTORE_NONE {
            continue;
        }
        let pre_plane = pre_cdef
            .map(|p| p[plane].as_slice())
            .unwrap_or_else(|| src_planes[plane].as_slice());
        let sub = if plane == 0 { 0 } else { 1 };
        let pw = (hdr.upscaled_width as usize + sub) >> sub;
        let ph = (hdr.frame_height as usize + sub) >> sub;
        let stride = st.plane_stride(plane);
        let unit_sz = hdr.loop_restoration_size[plane];
        let cols = st.lr_cols[plane];
        let rows = st.lr_rows[plane];
        let offset = 8usize >> sub;
        let stripe_h = 64usize >> sub;
        let mut sy0 = 0usize;
        while sy0 < ph {
            let stripe_num = (sy0 + offset) / stripe_h;
            let stripe_start = -(offset as i32) + (stripe_num * stripe_h) as i32;
            let stripe_end = stripe_start + stripe_h as i32 - 1;
            let sy1 = ((stripe_end + 1) as usize).min(ph);
            let ur = ((sy0 + offset) / unit_sz).min(rows - 1);
            for uc in 0..cols {
                let x0 = uc * unit_sz;
                let x1 = if uc + 1 == cols {
                    pw
                } else {
                    (x0 + unit_sz).min(pw)
                };
                if x0 >= x1 {
                    continue;
                }
                let u = st.lr_units[plane][ur * cols + uc];
                match u.lr_type {
                    RESTORE_WIENER => apply_wiener(
                        &src_planes[plane],
                        pre_plane,
                        &mut st.planes[plane],
                        stride,
                        pw,
                        ph,
                        stripe_start,
                        stripe_end,
                        sy0,
                        sy1,
                        x0,
                        x1,
                        &u.wiener_v,
                        &u.wiener_h,
                    ),
                    RESTORE_SGRPROJ => apply_sgr(
                        &src_planes[plane],
                        pre_plane,
                        &mut st.planes[plane],
                        stride,
                        pw,
                        ph,
                        stripe_start,
                        stripe_end,
                        sy0,
                        sy1,
                        x0,
                        x1,
                        u.sgr_set,
                        &u.sgr_xqd,
                    ),
                    _ => {}
                }
            }
            sy0 = sy1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_wiener(
    src: &[u8],
    src_pre: &[u8],
    dst: &mut [u8],
    stride: usize,
    pw: usize,
    ph: usize,
    stripe_y0: i32,
    stripe_y1: i32,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
    taps_v: &[i32; 3],
    taps_h: &[i32; 3],
) {
    let w_v = [
        taps_v[0],
        taps_v[1],
        taps_v[2],
        128 - 2 * (taps_v[0] + taps_v[1] + taps_v[2]),
        taps_v[2],
        taps_v[1],
        taps_v[0],
    ];
    let w_h = [
        taps_h[0],
        taps_h[1],
        taps_h[2],
        128 - 2 * (taps_h[0] + taps_h[1] + taps_h[2]),
        taps_h[2],
        taps_h[1],
        taps_h[0],
    ];
    let bw = x1 - x0;
    let bh = y1 - y0;
    // AV1 Spec Section 7.17.4 (8-bit: InterRound0 = 3, InterRound1 = 11, FILTER_BITS = 7)
    let offset = 1i32 << (8 + 7 - 3 - 1); // 2048
    let limit = (1i32 << (8 + 1 + 7 - 3)) - 1; // 8191
    let mut inter = vec![0i32; bw * (bh + 6)];
    for r in 0..(bh + 6) {
        let yy = y0 as i32 + r as i32 - 3;
        for c in 0..bw {
            let mut sum = 0i32;
            for k in 0..7 {
                let xx = x0 as i32 + c as i32 + k as i32 - 3;
                sum +=
                    lr_sample(src, src_pre, stride, pw, ph, stripe_y0, stripe_y1, yy, xx) * w_h[k];
            }
            let v = round2(sum, 3);
            inter[r * bw + c] = clip3(-offset, limit - offset, v);
        }
    }
    for r in 0..bh {
        for c in 0..bw {
            let mut sum = 0i32;
            for k in 0..7 {
                sum += inter[(r + k) * bw + c] * w_v[k];
            }
            dst[(y0 + r) * stride + (x0 + c)] = clip1(round2(sum, 11));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_sgr(
    src: &[u8],
    src_pre: &[u8],
    dst: &mut [u8],
    stride: usize,
    pw: usize,
    ph: usize,
    stripe_y0: i32,
    stripe_y1: i32,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
    set: usize,
    xqd: &[i32; 2],
) {
    let bw = x1 - x0;
    let bh = y1 - y0;
    let r0 = SGR_PARAMS[set][0];
    let e0 = SGR_PARAMS[set][1];
    let r1 = SGR_PARAMS[set][2];
    let e1 = SGR_PARAMS[set][3];
    let flt0 = sgr_box_filter(
        src, src_pre, stride, pw, ph, stripe_y0, stripe_y1, y0, x0, bw, bh, r0, e0, 0,
    );
    let flt1 = sgr_box_filter(
        src, src_pre, stride, pw, ph, stripe_y0, stripe_y1, y0, x0, bw, bh, r1, e1, 1,
    );
    let w0 = xqd[0];
    let w1 = xqd[1];
    let w2 = (1 << SGRPROJ_PRJ_BITS) - w0 - w1;
    // AV1 Spec Section 7.17.2: v = w1 * u + w0 * flt0 + w2 * flt1
    for r in 0..bh {
        for c in 0..bw {
            let i = r * bw + c;
            let u = i32::from(src[(y0 + r) * stride + (x0 + c)]) << SGRPROJ_RST_BITS;
            let mut v = w1 * u;
            v += w0 * if r0 != 0 { flt0[i] } else { u };
            v += w2 * if r1 != 0 { flt1[i] } else { u };
            let out = round2(v, SGRPROJ_PRJ_BITS + SGRPROJ_RST_BITS);
            dst[(y0 + r) * stride + (x0 + c)] = clip1(out);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sgr_box_filter(
    src: &[u8],
    src_pre: &[u8],
    stride: usize,
    pw: usize,
    ph: usize,
    stripe_y0: i32,
    stripe_y1: i32,
    y0: usize,
    x0: usize,
    bw: usize,
    bh: usize,
    rad: i32,
    eps: i32,
    pass: usize,
) -> Vec<i32> {
    if rad == 0 {
        return Vec::new();
    }
    const SGRPROJ_MTABLE_BITS: u32 = 20;
    let n = ((2 * rad + 1) * (2 * rad + 1)) as i64;
    let n2e = n * n * i64::from(eps);
    let s = ((1i64 << SGRPROJ_MTABLE_BITS) + n2e / 2) / n2e;
    let one_over_n = ((1i64 << SGRPROJ_RECIP_INV) + (n / 2)) / n;
    let aw = bw + 2;
    let ah = bh + 2;
    let mut a_arr = vec![0i64; aw * ah];
    let mut b_arr = vec![0i64; aw * ah];
    // AV1 Spec Section 7.17.3: i = -1..=bh, j = -1..=bw (shifted by +1)
    // Parity check uses absolute row coordinate (y0 + i)!
    for ii in 0..ah {
        let i = ii as i32 - 1;
        if pass == 0 && ((y0 as i32 + i) & 1) == 0 {
            continue;
        }
        for jj in 0..aw {
            let j = jj as i32 - 1;
            let mut a = 0i64;
            let mut b = 0i64;
            for dy in -rad..=rad {
                let yy = y0 as i32 + i + dy;
                for dx in -rad..=rad {
                    let xx = x0 as i32 + j + dx;
                    let c = i64::from(lr_sample(
                        src, src_pre, stride, pw, ph, stripe_y0, stripe_y1, yy, xx,
                    ));
                    a += c * c;
                    b += c;
                }
            }
            let p = (a * n - b * b).max(0);
            let z = ((p * s) + (1i64 << (SGRPROJ_MTABLE_BITS - 1))) >> SGRPROJ_MTABLE_BITS;
            let a2 = if z >= 255 {
                256i64
            } else if z == 0 {
                1i64
            } else {
                ((z << SGRPROJ_SGR_BITS) + (z / 2)) / (z + 1)
            };
            let b2 = ((1i64 << SGRPROJ_SGR_BITS) - a2) * b * one_over_n;
            a_arr[ii * aw + jj] = a2;
            b_arr[ii * aw + jj] = (b2 + (1i64 << (SGRPROJ_RECIP_INV - 1))) >> SGRPROJ_RECIP_INV;
        }
    }
    let mut out = vec![0i32; bw * bh];
    for i in 0..bh {
        let abs_y = y0 as i32 + i as i32;
        let shift = if pass == 0 && (abs_y & 1) != 0 {
            4u32
        } else {
            5u32
        };
        let rshift = SGRPROJ_SGR_BITS + shift - SGRPROJ_RST_BITS;
        for j in 0..bw {
            let mut a = 0i64;
            let mut b = 0i64;
            for dy in -1i32..=1i32 {
                let ii = (i as i32 + 1 + dy) as usize;
                for dx in -1i32..=1i32 {
                    let jj = (j as i32 + 1 + dx) as usize;
                    let weight = if pass == 0 {
                        if ((abs_y + dy) & 1) != 0 {
                            if dx == 0 {
                                6
                            } else {
                                5
                            }
                        } else {
                            0
                        }
                    } else if dx == 0 || dy == 0 {
                        4
                    } else {
                        3
                    };
                    if weight != 0 {
                        a += weight * a_arr[ii * aw + jj];
                        b += weight * b_arr[ii * aw + jj];
                    }
                }
            }
            let u = i64::from(src[(y0 + i) * stride + (x0 + j)]);
            let v = a * u + b;
            out[i * bw + j] = round2_i64(v, rshift);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb128_and_av1c_roundtrip() {
        let (v, n) = read_leb128_slice(&[0xE5, 0x8E, 0x26]).expect("leb128");
        assert_eq!((v, n), (624_485, 3));
        let cfg = parse_av1c_config(&[0x81, 0x04, 0x0C, 0x00, 0x0A, 0x01, 0x00]).expect("av1C");
        assert_eq!(cfg.version, 1);
        assert_eq!(cfg.seq_profile, 0);
        assert_eq!(cfg.chroma_subsampling_x, 1);
        assert_eq!(cfg.chroma_subsampling_y, 1);
        assert_eq!(cfg.config_obus, vec![0x0A, 0x01, 0x00]);
    }

    #[test]
    fn inv_dct_4x4_dc_impulse() {
        let mut t = [1024, 0, 0, 0];
        inv_dct(&mut t, 2, 16);
        assert_eq!(t[0], t[1]);
        assert_eq!(t[1], t[2]);
        assert_eq!(t[2], t[3]);
    }

    fn decode_hex(s: &str) -> Vec<u8> {
        let b = s.as_bytes();
        let mut out = Vec::with_capacity(b.len() / 2);
        let mut i = 0usize;
        while i + 1 < b.len() {
            let nib = |c: u8| match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'f' => c - b'a' + 10,
                _ => c - b'A' + 10,
            };
            out.push((nib(b[i]) << 4) | nib(b[i + 1]));
            i += 2;
        }
        out
    }

    fn fnv1a64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    #[test]
    fn verify_embedded_ffmpeg_streams() {
        // 14 real AV1 Main Profile keyframes (libaom-av1 and libsvtav1 across IVF,
        // MP4 av01/av1C, and WebM V_AV1) verified byte-for-byte against ffmpeg 8.0.1.
        let cases: &[(&str, &str, u32, u32, usize, u64, &str)] = &[
            (
                "flat_64.ivf",
                "ivf",
                64,
                64,
                6144,
                0xb4acb28144e70325,
                concat!(
                    "444b4946000020004156303140004000190000000100000001000000000000001a00000000000000000000001200",
                    "0a0a00000002afff835f0008320a1000bc00000280090be8",
                ),
            ),
            (
                "grad_64_simple.ivf",
                "ivf",
                64,
                64,
                6144,
                0xfdbc2e0da92e3602,
                concat!(
                    "444b4946000020004156303140004000190000000100000001000000000000004400000000000000000000001200",
                    "0a0a00000002afff835f000832341000bc0041000028b516e5cebffdbeaec76494e5cbc03691f6e4471cf7367eeb",
                    "2edbf323f3ae1f7e3391fa29de59fe99bfb474ae",
                ),
            ),
            (
                "testsrc_64_full.ivf",
                "ivf",
                64,
                64,
                6144,
                0x4983c44bad8b0d0b,
                concat!(
                    "444b4946000020004156303140004000190000000100000001000000000000007002000000000000000000001200",
                    "0a0a00000002afff9b5f300832df0414002f000821c589028808dddda39023c84a71550ba8e115e97b9beba9a6fa",
                    "4082af10b22196fb5bcc9b0b647259d39ba50bee3e3fd5b2c70ecc25f5ca7afa05f660417da99b0c484c9f13a0e4",
                    "fd75e98efe83937cc594452811199ffaff0ae73834aabc8bd1b061efbe927b335150e38847f22c3d7ad3556c582c",
                    "340fc454811db1b37d6d868683bed6f2601a4f12492923a2aea8949ffbd5cd414027622481f9b1d65f0bef0bd7f7",
                    "403fe1d5f10479a7405a1282fc22634e99fcb571770f651ace23e4489b9bb688987bb9fd37fff18b92fda307cac1",
                    "2bbb8744aabb526bf24d873f70588b6c0b0e668170d7a3d067854eabbe3172fc15c5d564f66f86f63c1f3c04a840",
                    "0f05bb5584d603367aef89657df35f5fc521254faf6279c895cb8a26dcc575e1ef3d9113779accf3a1a74db1e98f",
                    "76b58d206ff5a30ecb880a761b5803af655273947edff2922fdf2e8c2bd9b89814bbe54cc04cc2a02fa7fcd33286",
                    "0213da53eed7e267b9229d20720c8610d2a61daaa0ed83c65127efb5fe5f615090b8eb0db2fb3de6a57eeba81cd8",
                    "f829fa8496a6896cf6fcbcfae218db3fe8315f58007c85e612daa0ee10c110069c105dcd030611dd2e135686439a",
                    "c5bb42873e129a77420ab2be613d4b1c405bffa0d8676dbb0074009015383ff324ac697ae4bf9edf5a57da3cf935",
                    "43193f52a0c3671187272c4012a3074fce45cf1c6216be09a67088b1b53191e37c87436c79fa92c03991f2fc17a3",
                    "7764535f5628ffb5c7a6221f7ae8ca2e96ce4a9bd158922b437afcd3c8b059078f08b7d4751b137e66f73e84bf38",
                    "66748155e30beb3e1fd96711ae051624ce20b6b7ecd0ec55",
                ),
            ),
            (
                "testsrc_64_nopal.ivf",
                "ivf",
                64,
                64,
                6144,
                0xfe1422a36d126b3d,
                concat!(
                    "444b4946000020004156303140004000010000000100000001000000000000003403000000000000000000001200",
                    "0a0618157ffd800832a70645e001c724b140dd98e44b2e9df14e17b4705ded10d0c4f1bec4e37ab278415a05f02d",
                    "084751c10e2421f908f9bed120f4f2e689cec91e6ba08b4a2817beb67ec5e2b72a7a44d9a4cec52804d0b93a70dd",
                    "4edaf01d7973893bacc7b0b44563d5763d1370ab69d72be869d6de79b976a0f48f8aa8cb73db0f50b9107751ad53",
                    "f93b7f0768b014fb43ff9accfdf7991b6f772f07a4a8597caf64f4e0786f5944d335c07eb86274399792fc6c47c5",
                    "ea04fa7439e394438572eb178758887dbda79b03c0efc68610f28be99d1754d014dc41c26cea05eed3603df0d412",
                    "c28b761c33bd9cc7b44a8a49bb7e230a3ab38005c76c4b220108a3cc82d2c135a33d31de05af5a501418fff6d324",
                    "3edf17f48287546cd581a2cc6fd3ca43a859b9447aa60b50140f2f48c18473b6951842efc61dec4306d0d59aed74",
                    "8ffd95301db3852d4eb346f66dad5d6cf60be5317219d44bdca0cc17de2382b11a7671674f2625196bc04bd5f251",
                    "e84c55f2799e64731266f424ed1907091ce52837a638e29e6f351a839a238316fd166c21ded7dd437eb92f5dfe53",
                    "8fbdbcdfb497fe742372d2dc0ba1a9b69012402516c06f689081b60e7861a18f3090a4c833aa564067a2b5d34ca9",
                    "a206c384bda6d88b9f46bcf89811d365b097b00d0a68dbc6e65a63a869a167eeefc45671c3c4cb3c4aca6676ff44",
                    "bef8812771bce153a39f23398657e340e61610d73a3f98be2c9bbbdb14a12ad7e734e21cdd02f34e505d342f5efd",
                    "3e3e81e1ac1d3ffcc246b43167160de9e5cac14870706fe0ba454da4d97efab540f1445674d2c977355e179a89df",
                    "aeb1aa7ba41a239ac53f3554ee609d1db3860cdd570d2c019e3a425e6f38652e9f2317f35e9c49aea264ae59093c",
                    "00b4abc73aa19fd50c47d9f42acde851246bda80b6d7814f80081ca2e594f7de00cd2c07a89bad4f8f81b7c6060d",
                    "d798c61a8d543b7e65618cc25248aab04103b0e6ea40baea6c52e41d03fccd90d77f2e2a77f05288c0cb08465fbc",
                    "d2d76165907a7918b47af583aaa52996322c2f5bbac1de4fe61b7c291a14929fbdcbbe51dd404092caf61c5b2853",
                    "472f339ffaa871596f4364e41ec9251d4266daee8594aeefcb2d52150e1e55088a3f9b80",
                ),
            ),
            (
                "lossless_64.ivf",
                "ivf",
                64,
                64,
                6144,
                0xf67e190e99f2b4a1,
                concat!(
                    "444b494600002000415630314000400019000000010000000100000000000000e405000000000000000000001200",
                    "0a0a00000002afff9b5f300832d30b1400200000dd350069cfe20b317d46272adc794e0f66dd7afb2de214a6c140",
                    "d5f10eb387c4146e358493a74c0a06bb1741385553567ae491b3dbd662c6edeef97a31d24df27341d7afc6d9922d",
                    "2946336346f2516edb53d690675e710f278a6ee5346f8785c9c5361714d750334760cfdb39d7d3fb773365336e90",
                    "384aadecf3eda6ee51f41d41bfd2cb8ab2eaa9ae3348ad2aab15b7b00804f45a21dfb1ad545113642ad4c4f87ca4",
                    "14c8f37672b049e5808b9d861e53193cc7be9b279f6413e9bc5421ef476955d752f8a0a481b66e6ad60ca13f0b2d",
                    "cb8b65113e722974af68eed767fa9807d29388e847c910cc91aa2f4c3c3e13f0ff06a31c5a114bc6b2b79e8f7a73",
                    "acdbb4f4a410f8c67f40a7fc1cea7344690059c7aa58293b8a3a09a939fc5842fe412db64cd51ea05bb68dabe134",
                    "e8d919b818d682af35d5176dde7ad2619f78c43aa7db87c51e19377455e54af7a2c929459b1ce5845491c4e00bcc",
                    "5d1562dc63147c87fa7237718d4c90ea8f12091079eb35ed15c40342fcd0c3e8e3641d9e970addb1a49c5e6a9198",
                    "7c46f8a6b6c5f1de18450b8d10772ad824535f69f7916f1dc4a9426390c4bd50fa0a487644c0334505e6306e0e1c",
                    "8a2fc4651db681439712d762dc4d4ea3df13bfe5aad3663fe9152c0fe73e716c7a703c273255d3576fed1c031610",
                    "ca0cbc4a371ea618fbdd66ceca4119f208ec19e4d17f411fbd91503da80690d991ff657c7b37defeede45282d6dd",
                    "cf50bf26e272904d0910502797691acf8823155a7b917270215aac88de0a8513dbd454c4fd0baac0c1e2202e65b4",
                    "f8d2a46c7369bc4f5bc68871631446f79a08116ef297fce70663bb2d4549295786ed5db8921e16866af94b90407d",
                    "a2620699eefbd7b25069f723376ed7e0b719ec0072c1853674a45a184086328dc051bc94fe79f33559643a9a2ed6",
                    "4e0ed556b439544ffdf81a0348447e244aeb6389cbc9b420f2d8c8b49526eecc8619b79e31b4335c4c398640dff8",
                    "3a193cd4d26b112551f6b04b67b07fd6de8e148d55a302287e3a24b6a0afadf9257ea452faf66b774419bb019929",
                    "c5a8e3fc2cf1efc274cb4850ecc787f8c4bcaddeb46737704c11d21fe2522206d32dc4dd109484ee6a62b16481ec",
                    "c6f4be64ce36c7426874945433957a7adc57851e4a5a71af151bc8fee3569b034f034f397d5868b8abe731a02c6a",
                    "b31fa9ef097ec233b66435174784026b708a83776466d24a1b4a135cd3e383d162bc2192b55d60ec067dff749cfa",
                    "c65ef3ea08877ae96ea9164ae503e71740becade589d793f6495ed7704b910524530d6b5a3a0bf5862d563923039",
                    "3c7190c748d6a1368b196408c06135603b6bd1f142208ba1d3b077e1d0f7da4983bb5c0a04296a9269578676f876",
                    "09a65976bb64e7620fd5daa977f75279f57a8394c29c61a7b3afd3573c76664104680a05d58387337b062eafcb4a",
                    "d846116c6b1db463efe8db235a6ad0c281b547e79dab1299e14c8203c8c8a0b9f429bde653041d49d80ae92857f3",
                    "21722f705537c45ba4319ff0146e9d79d4994e1a0f3cde9af6ff99b207b3cb9063935f669b3f089094d2932e24b1",
                    "831a587f86ca231314e6a276d41a5043c129d165d1cafcfb0b043d7d27d418e10c73f6538e4eeb0d48c973d3a53a",
                    "22d7b1c3ee52e3c7c1c79771faf36f75a2c6ab383550323ce9f7939c1531a96c10976360000fdfb5aece5d56a173",
                    "57164f86f5caf8a2faadf00c89e68daa314ed9331a7a0f0bfbc95a1bb90e7392dbbcbfdc4be31f43e133c7f3eee8",
                    "c3996506ae2b741c1cce6cb6e28bf411f1c818c77af1a4d83b4fd31450c4038444687d422ff3e4a27ec9faf55dd3",
                    "f0552fdfdce17c009232f6d85d6ac044b7e9ff6cd57b88c9883f2f4ae291a4fe96d5211cdf097904f9bd42cf2a4e",
                    "71a637e893dcbedcceacc0dcab72c7f8e02e389014b1139437694040e5d7e37a1c83c16d41d3779c0b3afbfcc739",
                    "c1ebe9dcf06eaa89096e65a4fde98527af08cac83f5b5026154627f32595e53a76f1b6cf3e0ffdd16a98592d07f4",
                    "8c8680da014f6f4a4ab0ea567c370e2c7bb17a6f2d2e93023f575e481030545fe6e0",
                ),
            ),
            (
                "odd_160x120.ivf",
                "ivf",
                160,
                120,
                28800,
                0x00777df2217ccb41,
                concat!(
                    "444b49460000200041563031a000780019000000010000000100000000000000f503000000000000000000001200",
                    "0a0a00000003b4ff736be60132e407140023c0028a392244a202d876d4dea7b2ff8bea013e3899e8c9cbacc16288",
                    "ccd17a0db795ef23ef9da149fb625a70651a159ff6cf09dd81ec1f3b1d578103df876656a7af67a16fcace67ebf0",
                    "3db76d2f6280bcd3749f012dde6e779ba58ec1bc0522fd8562bb5280898d471341f194bcbf9793416b673a884373",
                    "8d446b86f9fea014b01b1827b8aa2cbbe6f0c61a94d4cd5a0f30f329e15ad7dea7d3f424e80e95da3337f4ce0d63",
                    "c9abbbf74804028f1806ca922b3e3f1b81c24099f265b06fe088bedf38bf782dfad30fd4474a73920489140ba281",
                    "0c3bc4290b15ea4bd4f80d566f6de5d4276a216d32f788d6443c7b6a989df36be206735fa154bac56c3b291b0443",
                    "b43737b21c446ca73f61e958629b761390c19ddb143b651ec49ebcc1520b87371937d6302022a156cd9bde875a6f",
                    "3163037c331e5ddb7b8b1b804ff8135f8834aa9da2ffa48bfddb14bb2d8a07b35834cdca9f62ce9b513a69190062",
                    "42fbbdb36b45d8135a5fdc77e2beb9193528015f31b9a5196147d790804883c97365969b12a7aadacdaea32ed651",
                    "ff93846a5a6218d846882c8872ea665038f5ce5bda7de096efe346af8b279aa86b7044750bc764c3bcbf4366f0e2",
                    "16ce9956096fcfd2944056c192a699be152269ac61fefdf4b8fd1e04ab58d47e318c676d7ec8cbba770c4964d0d9",
                    "368730f704079fb814b16e5738d8d7dbb10d3375e6958f86f576f1b703e7ce47411a7fbb6728d8c803889fb61620",
                    "6fc34235300dd35b630e0e057ef648304b7fae4a4fc5488770d515b3546dcd3fcd93589c807f035a180cbd6a9e5c",
                    "5db82543b1ea2a735d31b4c57e79c1ff60198f25c3992b65a8c0e0a8df410c8ecffe71265a7590be9ad2b27331ae",
                    "6e525400cdea62545cb05dab63af84a98988b11beb4968745891ed6af46723dd81017f5edeaf43ff39ea7252fcab",
                    "45f21cc279c4f994959d1ca0eaa4e3cf1ebaa294e1bdaec8d817caec0ccc0744c99851199f103655acd2fe5bf8fc",
                    "bc42bd8a5cdcf1a8057fdb98e8454cc6bf1c69884fb67775e02383caf22e3107b7acce991fca44c03db0e5eb501a",
                    "dd56d5977e8c4c68644f36c442da0c2351bcb5261db209b070c25b70de4ee46a28ec5b4c89588ed4ecbfcc880ba5",
                    "d812fe4ef0af6b3f9713bf65d66fa7f412ee053b5c2d41aaf0bcffb5736cd4cea213691c1731d79427a7922eacde",
                    "b21fd2a64dc36e9cf2f38431d43c380b569214a2372d1a43d29a6bea3bbbd246f7151cf7a4843be862e3bb7163f3",
                    "6506260f98271fa1bfa0aefb4296db9e864adf2e488c32654dfd36973bade420fb3f319922d6b8c31cc6fd3fc3b7",
                    "60fe1080ff478537fdbee69f42f0ec1de0d8a80c141756a7633cdbc70d4baf462caed0d25f5f5f5abcff1e94c0",
                ),
            ),
            (
                "odd_170x114.ivf",
                "ivf",
                170,
                114,
                29070,
                0x345df8e473a9a085,
                concat!(
                    "444b49460000200041563031aa007200190000000100000001000000000000001004000000000000000000001200",
                    "0a0a00000003b54f136be60132ff07140023c0038e696242ba02db71c0fe8fa22dfa306319eb2d0eff47c967efe4",
                    "82b635ce6bcb2fc06ab6e9bd3f9059136b17d3d86d5f0ad4761c18cb5dcf5d016da774b7b7a89f6c9a990d150f94",
                    "d1c021eb0cf6cb0d6d15bfa84700bbc5e6d6f7e713e00897a442a2d6986cd793c4271a93ce473d845e4f96da2ccd",
                    "564b723760cd96554368c5c29e52cfb5112507b660794991beaa4c4f0cb9f850aa3b898ec57aa847d26026056041",
                    "3b393199e2244397aceea3f8cdf74bb72763110057f5d3e259f06be6f0e570abdda4a1ae2c24d1895372a8beb77e",
                    "d375a1f77249d7fb60b1dadc4e36d9303da0be94eb3b5cc098da1078aca2f175acfb4a6cfc626bbc1382bfdc671a",
                    "6f72670ba504f7579acb7c02182a02f6890c3657245132e8514410c8a3e7f530f91b853349ffff2814f4c1d6950d",
                    "6557f10db996e768ccf697e56e18f63f6af95217e14b2dcee0107d0164d753056b568e33e983b48f77205e631a72",
                    "116b7410b904b2a4303cdd855ad4ecc40f2394796ccab8df18e40dbeacc240b9bf263066c7b2d4e8fd1c02ae2c29",
                    "41d7d81aeb2aeca297f73d126299acbf49af392191a3b7aa68516f3180ffbb778cee124bc8f81b4e1a0bb5e7f299",
                    "78da5d75e8c10409ecf3a5aa423a6af1d7c6d5011004e17315ed17efb671ee93f3db9da585bed84c9ff62b0af0c2",
                    "5f9ebd8cc8420549dbc37888794974269c3046b50c5f2c37816f6102e4e7d5c45bac7035566b7d77ad48ebd2670c",
                    "c96d4bcbac7f8a168b847eb2f5b6ca6f7f5b989f257cf861ed3c6aaa82152b7ffb83f1a0816ec57f3210b50b2b12",
                    "828fea89a14c9fd80d2925849e3fe5317ce5960c8c69aa13665772314993e5f14e4ed463a13a63925dc3d5041f6d",
                    "de053113c4c17c91f757218403a8ec19b0291153bce7bdc30fd458536b2dbd6be304f9e0e845be1a8b5d6100926a",
                    "893d33b1b7dc9952228b94757e9b71a9a2220e2cce26d46e28c7b48a4004f54df53590da94b26dac142cb289d9cf",
                    "3f9050a304c2b7b2101025b079b670cdaeae88451e0bceba98a15e371708cfb7377edc5f8eaa6b75bd01f55a071b",
                    "103ca166ba20ce2b32be8a068f9fd3ef9c8cd6a8e05c37ff2a36481f0312f98cd594e3da0ecd1a7acd0bf87c53eb",
                    "f6a05975370223d182efd3aafa04b4052a842bc036aa51768f6e64c2eb4e48473b487eff24f16b512147f9873d5d",
                    "1bc64dc12e1499ef154886bc7ff86e5777c5fbc2ed6388df3b4f24ee3bd338316cf84ad394e78144de18714b77cd",
                    "c8e3d6476185b1c1729e77424fc1cc566ca317c37feb2d004fda2df08d7fd0f4796b2c198ff33d79133b47abb647",
                    "ae734b1baffdbab18bcffd6496ef89c32cc3f38bcb432c3eb7c2602a8204294b0b36359387723903a0878313e1f2",
                    "0bbf04184a24dd312256784e61589da757c6119b79aa50547432",
                ),
            ),
            (
                "tiles_256x128.ivf",
                "ivf",
                256,
                128,
                49152,
                0x32d9df93fd865ac0,
                concat!(
                    "444b4946000020004156303100018000190000000100000001000000000000000605000000000000000000001200",
                    "0a0a00000003b7fff36be60132f509140032bc001868942508283a02002d02db5c7cff477b7e8718318cf596877f",
                    "a3e4b3f7f2415b1e31930a9f70d93a6c2f84248cfaf9cbe55633b27d23d76ae23c556df89a4c29f336f3ae524ee6",
                    "dc34159e20bd04c7f2e1022650bd4f26211df95f25ebed31db16675558dfc84b1a2c71d2cdf2c1957c746d781c50",
                    "174e4212eab80ea3604bb8f95df0ec701c0ca3aab711413805d1e0753aa1b164d8e4edc9277ae58b5a10ab14d0a4",
                    "33e548bae886711bede9f5ed04a9099f11d2ac8f40468c698a731c7f3c4b4af6d1c8ab65a4a78a16dbf1dd97de3b",
                    "912cfbc94b2d0f54d0dcc209e999906d03d2de88b45ce93557f2df01ba8294795029e2f9d6969d1e26734f0bdffb",
                    "4209e41c0339e0c6d42f81375d6bc48bce256235ef67a45064c60b94da8fdaf053c3bfe8fe5053287f0f1fe44026",
                    "f9d3d297316c846053c7522322ad3685f7c25a11f49b326a292a19a6437dfbb8c4ec7ae7215caaf05dbcfd0001cc",
                    "58f4253c16513218b9d80fa0e58eb279fa9012dbf022d94eaf7c927b5b63b1284ba1a69c664484a9f917d9498cee",
                    "a912686f80650a10d4aa2dd29c55825f2d523e0c6047046b05441446b530f12540ec96edf654a8494cd8f89efdf9",
                    "9fd78865ba787375907e2695f9aac18ab7e3725bd9313ad3ebbb4114e4cb7eac20855f0a5a6acd8de61c7c134592",
                    "9f142708c06116eecc499aa40c778eaaf9bc0f4473bb0a44dd0b6111898ac2a6955d3cf50d242be75bf0872344ff",
                    "2efb29d707986b5e3f61cc643407c50207304a3f8a56e7f94fad422e369f9ec0bdb46c07c0c220f657e4f087d252",
                    "ef8a5cd3954505ce173006784a49d57d3dc8cfc4409c6c8b440d680998ba41d4f369c714949f9da6ecf0c33f4eb5",
                    "df96e2cb5e6ee34661e82868b24c57a9e0b4c869ffa4acb37a02e53b934b3c6f7cd11aa0e926f68b5342d97e35cd",
                    "b1582835cc9f7fd9f4fac9e90aadbf07b0f65558d12e32a270b349e8e2a7ceaf4ad62302f600bee9a374e53c479d",
                    "3c372a448ae99e1a135a253f6b59be9a50a3ad8a956a0aab1b53afbbbe40d10302f6c1d224b01ba4942583728180",
                    "98fb70fe9fc0958557dd94be8b86055f875714b115feff1751a62e231f164fbde1a199b20ad62d5aa16157c41801",
                    "120e07b6d3a42d4319a28db3fa7bfe4356264639152ca4534dce9fa385b02c2687d4a31a9094c8c9e1bef261a8a9",
                    "1f995cc5a0eaad3a39980721356ea868d02c0d6a6ccf7950a0f6bd48269e3b8ca6dbda2e39fb2e0a5df084d903cf",
                    "d62a0875daa9a1dc430ebc211d07e7a9b420fbd8ac2972edd289b848c7e4aac62693edb5fb8b00054731c9ed86a1",
                    "81384e18182b0c2378d43f9bb7e3be25c3a8791572142f12dccf1f038b7a9b7df35c1adfacec3aa130a7b04ebe0c",
                    "c501bc5d52d344085f4864be4936e89473f5acaa5adc347bd8c55307049dd0fa1e8cdedcd922c2da5f8922be5e61",
                    "0308f354cbea9745feaba33f70985c4482ea4599443728ca0119c6427232985c22b1e59530887202a0dbbccdb6e5",
                    "baccadad4de7bfdee2860773f108b6c3605f2261541c9b9dfaedeab708278465b97e658ccee517368f0986b51e00",
                    "41ef33772012cfbed28e0b3c01f1cda76419f80290aaadf5d70b79375442f379ccac48a84112ad2b3b2978ab2480",
                    "8382e0e757ec48b7a01b97d9b2baade5cd1d814662f2ebfaf2bd01f2a1aa985fb185117027029277f81cbf17bdf4",
                    "3ff3283d290111aaaf121a145d7c5e7d6128b36b65ba13bd1fc6a5aea7ef69d3dd0031510aa9a17158a1",
                ),
            ),
            (
                "lr_320x240.ivf",
                "ivf",
                320,
                240,
                115200,
                0x1e7277efd8c97115,
                concat!(
                    "444b494600002000415630314001f00001000000010000000100000000000000ce05000000000000000000001200",
                    "0a071821e7fdfd804032c00b449800918e4450b9e040f9bb33c725a0690547618c4b158ceb6dd1a31c7c397ec63d",
                    "863740023553fbdfb1a014fa4b250bbf39a0d2051d030b67ca49242fa3b213b678d16516b252e72ce0b15819b207",
                    "2ca8c7669d30faf0ef1ebbe8f35214ef0d485f71157b2b2a9f5f7b4759de7b86e6e8a5f7879f6696ae8255e022d3",
                    "9faa62803ae5f799b871c102ddd1e014d45018b997ed12ddd2d7847576abb31e166e1cf50aea478db1abb1897f75",
                    "42c56d094c4544c441b5b1e8c5c31432a2fb21faa854944cf000220d2ad7018cd7ea71d108775e24251e9afb9161",
                    "dd7ae004869c10bcb37cc5f53e3ac6d8370c1a146c65aacbd795e1c742c2bb970cb999ec0f5795655be848252b98",
                    "1cae9f9aa3531cd3708204be6d8fc30bcf6ed49e14f2cc73e2e38260562258358636795debc16ff71cb2b9547f57",
                    "fb7aa88632a941554aa79d80a8ec0b869982c2ad54c8bcc9c5e9aa473a87e418b757994bbda16dc40d952e655ec3",
                    "c72da711f3075e7c187dde78eba77cdc349e03cf9604e712b51b198986dbf92a3a95bd7c704138b7ff58ed870a74",
                    "14812de85394964a20469aa069ae1155fbb7955866ec8ee5e226f2d312b76c2b0ed45cd8420433690c89bc42da4b",
                    "84cc94295441509c8c9dfa74a696145f06399bc21e187f759cfd2526133b7b1447903771587c06f0debf2926f257",
                    "3095751899b8212cda415332d9214c280097e2556380d4d65b21a591de503e1488702ad03f813916037bff67d3f5",
                    "300e67ce47188d6fbaac6cca9b73271b38c91c4fd49b91a1ef29dbcd0653ce84a88e7d513f26e8f99bc1651057f7",
                    "7b2c36fd91ae9e8adab7701c344061efe6fb058674c9c43835cfcaef4a7a4b5b145c84fd16989f2cfabe9d4dbee7",
                    "5a330f5c15fb6239080be636da3024a22778c78f8e78d03a41c43fd085ef862f89e58069cfd58f44c6c6e09cabb4",
                    "60f63a91aa9238197c14132596ad814acfaae80d8a41faed4497a265322b0764d8a103638a35b4f84eeb627dc9ae",
                    "010d6a75006349608481aa7a1d916d29f43a8d0c3ee2280b45fab98ec2c106e135bc17f723ecd4da20a6f97747e9",
                    "d812124af784321ca0f3e212e0e9e37f1a1562108afe1a50981b42bc396e53d7a3a6b758b155e13c8d80934045dd",
                    "00606114df40cd7784152096df452759da1eb2937b057c1f966d73ffc12f8aedf2094e526fa96d1ef6682cef6054",
                    "bda2ed2249fa144b2e2b68f5199032f51a56ca20918233c5436205e70bdaad12abdd5f9ec91a9ce33db66a502a33",
                    "381ec78a1fb268e9ef023622e819d29eff698816a1c097643d2c2004acc15e2cd206308ea1303438a4e26784a207",
                    "e43f35af9112b45abdd659ab206a6d0150d7182e60afd9228365e5c7d1eccf93e87f393d7e704370403119b21b78",
                    "45a1d092e1b565f448e5ed0f1c3150932b712261d91393a2d04876459abfaaeda31b685271f9eacbf3cb005b6768",
                    "376bfc64fb6dd3330cd9394050a455d38f16a4d14c998f71b35c7424b3c19d118f672e787bfc6e28d356e9b1498c",
                    "c336361f2183252182773da041c6b2a170f23ab3f998a29c91cf32e7a1f6b4c466a777499507d90f5efd23fb5738",
                    "633ecf603247cb6cad1222c88e100347a85a82e0cdcba2eb625c3a8f0386a7215f3e10cf4ccdc9f39773fa5419f9",
                    "e078591af450f547f41f251e014e2ca04ac586dff0026997a8de9c141ba2b5d12248073ed8a2faf650c845a5e024",
                    "42be368be77138c7cbd1912064636ad4f654c5ff11fe4b1c8566937707f673ead8d37fdd61aac560d759b9bec010",
                    "e12f48297eedf9588ed5b45e0de70b17d1048c654da18ee0e47f884a57a6e00f911f8c5d230ab5340debf1819abd",
                    "ef49d380baa9cd3328f7d246ad664db5c8274daa7621565ecc83e36a14cb7b2bb580856df1a5f66ad440a44ec8ca",
                    "5f59ac5749ece93525fe095d93cd5171f3b5a5ddb4ee773a56f1f1098ec2dd47d4e42bba68cbd23fb56c92bfdd80",
                    "310ad48389a8f806808bd10b71d3e373d45703d4910c31c88519bb13c6df04051a576cf689d16e083de89bef5f13",
                    "82b482de998ed59aa6f52ea0",
                ),
            ),
            (
                "mandel_256.ivf",
                "ivf",
                256,
                256,
                98304,
                0xaf721d5112a080bb,
                concat!(
                    "444b494600002000415630310001000101000000010000000100000000000000530d000000000000000000001200",
                    "0a07181dfffff9008032c51a1280040f61417740d115d87d932ec877756f42b6890cc1cfb437605d5c401c57d8d3",
                    "15d1dfcb3d69c0e1bd9121c54f62e597ee35e68d5ea56c18bc16355039a8066ad732a5b6cc9f4223aa5a28dd46bf",
                    "1fc0825f4027f45b1a468229c3bbc54451e1a01a7c289c82870f45970dec1fdeeb2880b3f968aa2da7f20d3f0164",
                    "a095bcdcf5eb165798d2c90e5385a00b00980ed6e83c8a6991cb81ef03486409da3de61ddf2d3c287374201c52aa",
                    "6895e9b1af57fe9c278d9c4ace898893a738c521d19c43a6af6cc2250c5b4b09225eedb055d20a359c7e431d339f",
                    "6cf08d57079e398d9ac521ffd80fda2cffd6447e1d0f85a8cda294e9a1853880b52fd6511a2bca6a69a566e00070",
                    "b27d6c78715267bea896bc64610ed35e05252e6107165b95c55ceba72bd3f3ecd19a10f1046170ba11d220dc2d2a",
                    "12537fa9a905ba5ed7f1f0f537277505ddae12c36c17bf591446affcd215b1518c0efa083b76556e21d093036106",
                    "561a00aab1815cb415b2c4fba1c8660640907c8209324caa6070d2d33544d14283f0522243eb8405a7746a9276c5",
                    "5ff69d28a8034621d5f9c7ea99f516f4efef3a3a834efbbc0f18c4eb82af5964ed701ada7967d20a1c4105933551",
                    "43a1b35a60da5fbdee0fa89103530ea4eb1928626316ae2d561aaf5a2558f4ee8687e486f3e2cb580e7ccf7f2ba9",
                    "8b862ce8f4be501ac7fbac6b569244611a8a8f177c890804462997b94773d34a332b6d1cd42962220aa746ecc3da",
                    "23c37e6a0e045915eee71088d7933760ffc51433364c17eb1b17110bf71ab8e9871e4517b6b4b5c69172eed4fe92",
                    "d423d53a55d7caa6ccfd7a815cdef53cdc032aaef0d4ca4b304642be2a7563c92230fcc93f29c628beca4b479c39",
                    "a85b7774d0ba4925ef2d2bc2efa668528ad1de073edcbbb201b0ed415e271b5fec0bfc63f2177d1347e74df6e022",
                    "1629dda3ec1af596ef6e91f28b684cdf163848bffd427e6f5e659f240b997b4b3e350a8d1ca95f4b2762cbc0f0f2",
                    "1c9ccf451f59f86e2e66d0e5b0ea70c44b205d8bccdf5b134f656581d2dfa0e0ac6a433ec7d227a3878e23a7fa80",
                    "3751d98e5a453cbf2eee5fd0588a7bfb36e2fc8cbc30d4a3b1950500971c0d41ca0030eb21f4406409633f690dae",
                    "7be58ab860ada3078936bff319653d615a28c296d71b31e499dfdaf5a3a87abfaaddaca7f71baac00e4b4b1c1f54",
                    "935d46fd8027fd6c00a41399f6c532dd7d1e18082a3cd5d1e6c09694b67aef5cf966c96e403437156df3f4846efa",
                    "42eb2f0236d09b91d8e3002575d98edb6b611668612b072a9e56ba002f1316dc57f90d5d980f38fbd852e01ff6c5",
                    "debdc9dac63d345592be3abdc329dce3a3c18f3f88f0e6baa32f634651abec2081bbd22b05ee0a8110e221739111",
                    "1750c4a23a6212990633724fd72acfddbc13c1758215199169ef783eae390e52b65a4be513c95bc0518d63c1d9df",
                    "8ea8cb70bf29955f1f50c7d3b1d1acbe5099da2d4150130c794710368561942f542207997a5fdb47d9bb2f86e027",
                    "a0c340066590540a93ca12e20e5a65e81e0a580dc97226ff4723c0fa04fb0cce0bfa4d8d332dba29fa3ff27e14fc",
                    "444811af28a1e38b32a67d66e86e8fc947ad49ee65d3a0024062574537684a8ef89fe4f2529c5186b2ec05b952e2",
                    "5e1a6afe3701f61898acbbfbd059267256f6329918948c5ca7fcf730c02dfd21664241003d63e4c45de4ecd5e3e9",
                    "9046a6dd85f779d800286369d465859be3ed3fe1efdad4d293c8fb37104d60ac8964fbf29cfe660488d2591dd375",
                    "f5ab836080796b293f9da729d50f7b78cf45dd14ac3c816b2c816aba636bf2ecd94e6c5037c1ade1686a872a1ad3",
                    "bd805713e1116d8393624efc0bd9b94fb49484cf59f508686d7a11a37e7facff2778886a859bc9bf7d207ea69b49",
                    "56bf6f108da0e13d177ed6be54bc4efbe3c686589638832eae3247e22938bbd0e309b28d721e2dae0cdf5e090e89",
                    "cf6e487c9de65f37b3e903bbf742e599fd7952668c68a95f87de950459331b5614fe0a0ea670ef1133109680cbde",
                    "c6f7b0a8a31388566e9309ee085d24e42e9eea9e5614e99f8854c80109b364bbfe238980d1e54c0e6fb9e0484997",
                    "703aee4d2398b6c2f4e1325b81014a1091291c6e114107e6288771b8e8a9260f4511fa745c72233924cfa5e46912",
                    "be247a662462eb19a6f28848def340740bef378cca0f9a03a06dd8578575c174fba1c00dcbe325bbee10f91927e4",
                    "359ce00ac5070ae23e883b69d8e61be3b7249d0e78525341c9351f552e5e16cd67361be5298e394060287b13884c",
                    "62195b6a2dde7a7f5f2b164fa86b79cc1fe534280ab05abeadb00d7655d876201864533f282da45b22554d3494a7",
                    "24edfb505e2b0cc9a021f51192af4769b3077519b97d02ddd64f12c394d5e1af4e5d81ae6ec5f9da567a7466e25a",
                    "832e055121a582897b8ff2d030edfbb0445202251963f58bdf0e7f17a028e1ab086ed70f45e47af05479c20a1922",
                    "69040e4212aefbbf74971f3ecf1b38f153fe2c4385f3045b5bb3f38e0567ada8d107f96c88182d3fb75ea1e403cd",
                    "eace06881184e36bcc16d2cb2ae39c722225fcdeb116925a54fd8240251faffdb8cd5c39e9094cbef42d9f2a7e1f",
                    "0629ec9cbdb4e5bc70801f7c8f12f1ac40db1a74040c1fb9eb2a5e0edde0340057b4c3837271ad771ec554c6621d",
                    "e33a1a542ea8a51cfba02f67bfac7a25b28a8b4ebf46dc46cd86ddc62e5feca49002e99fad7bf39c66bfe55f0778",
                    "b865e4c25706cdaa890814550e784e0c067097e41b6756642e9a9bb1fb0734edd18b7a3bc7a69b08e869c20eb797",
                    "7b693c301408971f17b28b057bbae2c2265b30eb66466dab27bfcc296162440d7f9d0b265a30b64ce04ac87b90b1",
                    "dcd31fbd7443c6738a95060465ba32dcc158f519a69945da3f89f3d9fb3c8544e4deb6fd47f2354531336821161a",
                    "ff8691e54e3d1e9dcb4d78250f4732cfc562b0d3f69b80904e88bc0e08e4de523b81612e997e370a11d35a7e2e1c",
                    "988d940baef5fdd79204970b81f5ee53630214d9c7c99475387ff5e75011008e745ef717f9b7e66030c035492cba",
                    "e023a315d352589b49ef631b6899f123897c8fd2583d0f629114c23f6e9e9aefcbf7c0bd62ffae8ea64402da9b92",
                    "03ff2f053048ef3bdcdd1b893e717a20582d8b7069466839f01a780dec2a2b76fcd74ae3e9371d185e28d9feda05",
                    "5dc7b82ab6c66c229d6aefef5df24d7edb7cf8550000365d19f4c6dcf3e5296a6467ac4df5f23f7f8fcfb7329460",
                    "48ad3c86b46730eece380b94c822cb23fd94c24389bea9d0623f623361f1d142b23074983c46f6e0d72b524198f7",
                    "65c0e5c52b63ac7eb6574ce9a8790b947e3cc6b4683ea5d3fe7282b40a9b520efa8b3b9e2d168efd9eb8db10488e",
                    "5afac3e274979c707f3251e02334690b420efb55ff4073742490f8396f55a4133132d872880651f99e04a66e2f51",
                    "8ac48a6263365bc7a8e883b542d8fa429efcbaa71780502aa99c2a814671d7003637d236af64b7b58549598fbbb2",
                    "bb1953b9d820e32d1bdbbab51c148db65b633bd60ecd4a07a665785742c06cf3ac51723b8177e05eb292a2af4a04",
                    "a095864f7f20bf822e5b0210fcb996966e66be5c8e920f2a9655f7985aa0406ede76fa8cce335eaab5c38fe8c30c",
                    "ca46e5d37ff0ec67771f3f7529120406c51593874536ffff714a8d9025966ebae5af30016663762354083e80b0bb",
                    "0d4115ad32d70244d46b037e6cb3e643bafb7378cd9da69993f588d586dc099c4b98a60b1b4b6aa872aee51ae871",
                    "2737fa6e8b11d9bc6900edd688823e9595fe065b09b1a8c76840fda6b3c82682cd284aaa4bcb0b123704c4743e5d",
                    "07d15f4588ff220b347067af2713e287a0e11fe029146dc35007ff24556be7d9400ba484d30a247c020d5ecc3fc2",
                    "40bdf13400f8a0a867f13ddf1504b080ebe1cdd40de94a204ec562b71298b10cd17bd6e1b032fe5288da7a9cfb8c",
                    "696c236c681c250cadcf7c25b008c0973204ffa00a782217b8d497014f5b4d067a2aeff63ad988120fae8bd991a5",
                    "4f991b0239111fa98d5a467e2ef0e9729ae93b2d4de9238f973bf547dcbb5c159a022cec54462667228642b213bd",
                    "a42a67f44960851422eab6aba8688dc0e60f7d7296fc1a6ed3457ea88f18dec4548c7b5642730989b02c0cec32ee",
                    "86a3c5b025d5cf9397aedf5453d4bc212b43d41800f9992cafa4f2cbad77ea42884822300151140e31db5cb2e0a4",
                    "98b97d1fde216fce0cbe95ab7d6f4a2ed68f4fff0835f7d267997e79b26a37d3bb564691b85cf9dfcc7493ed5ead",
                    "5398ab9668ccda0eec7e9695ac56d3fb67100b480e1b4a447072d2ad249117020b9fd3eccb115ce150ff4a55fa57",
                    "1d8e791abe4c63b89b6c2e097618c210059e0103dc6430546334815c2927cc2161510f22a4293b54b3cabcec1c07",
                    "1a905ef662c1f9543db7e23103bfd4fa5e82fbad7eb25811216168f44336706ba608c6d8db5067217c1d388963e3",
                    "6687559abd1b23723f84b0dc7cb320c446a4f156091e6f9fa2b2ddf96e5f0546b89fd46bb474a6fdaaaca34785b3",
                    "b03495b6706b4de79fc438eb34e9bc2e1be0fa19b59a0d0d74e400fa529985626dc7f05e0395fd7a18f300f5d4e9",
                    "f22a898b8fc513905edcf688b1a8efeb9395aef08985b87ae3db38b6f68d467f0ad5906e4321f955793c4cd92985",
                    "e76f74222e0ef0e948fc301029fc84ba7507c30342987b703721a4c00965f5c8ea28196b91e2c862c6ca58b7bfdc",
                    "853c686d6e",
                ),
            ),
            (
                "svt_64_min.ivf",
                "ivf",
                64,
                64,
                6144,
                0x95cae02de94b95ac,
                concat!(
                    "444b4946000020004156303140004000010000000100000001000000000000001b04000000000000000000001200",
                    "0a0a00000002afff8d5f0008328a081000978010408210dd2b9406d458f49e4b592db407c0cb790ad84b32bb370d",
                    "c28cbdb3b199bf75b74a37c766e4ccbfb5821e13f77c735924f3652066dd65704fbcbd9a46799ae718e9cf2a1f11",
                    "a856ea747cb961d6d428868a55d35c3be00010bec6b622c54e0be73d9adf22c910205cd13ef08f322b5d65a5259d",
                    "c1411ee8a2ba94040aaecd96472dd043ebd74cb56c9898dfb3c41cbf003586a50f150d9f9012337ffff96127d8e4",
                    "aebe352ce1e2bb7de527807ccf1eb1ddc23698738249a0bf9f2be5feae6b93589a10eba2b77b89133298e9d6596b",
                    "05f36d38896ab1e227507fb7c9dc9a6e23750b3bc1b28a0adad837d5332c7b2f2d7776a463f722f84e9a63ec21c2",
                    "90758b4a027dba28fdc64b517ebcef07cffbfdf59b9f172d89addcbaec781e751cf5d5f2c55bb49c6043674fcf59",
                    "da025bddf431e1804cfdfbf69c120f9f87a873d53955c02d55557c6afe69029c0dd2e6d4ac130384a1275057fe25",
                    "f16c3f4ce3b710070d8a68a15bc739c3a1396b5a2e12f80ab8fe88185cbbc4532abae631d3b42a9fcae8f7a53033",
                    "4cdf20d21cd1497e692236b4bad2760b9f88fa5e3dac9f28fc8bbabbd9886949fbed5173346267ae02b6d06004ec",
                    "2748862f693155e77ac91a9d9ac0741550c0f1fcfb4b4738b083b701e858c0999c3e2ad23b715a59f75522320fa6",
                    "1edfa3901391f1f2b1a3afff4ce56baebaebc4e9c90b8901df5f85cc474e70d77a087a3b67d7f24736bebc2a37ec",
                    "1de65bb49ed459bdaa35ef943604a089dde6629d0fb9ceb03182bf19373a0ae22d2ae8ee0261f9db0f07a9999601",
                    "440f25566400235fdd65a633b1fe80949f53a9be23a2f1dfd3d73c863edcaf4456c797ce3f391aeb1f5a1b63784a",
                    "25b7f383872713279a8d104cd03a60c3fb76f88eedcbae339df33a7155fd20c4d5b2c012e0019551d6bff1d0c557",
                    "dcfa5c846aff109d396e05a1bf610d58fc4a89df8fd7d73bee3102a7f7480650689ba6e804032f758149aa172447",
                    "7af2a183691fafb409267bbae1ccaceb22cf32fa37b6ca0990a28e45ffdd106232336240f73a9759f89012c5f963",
                    "9d4dd7bbacc1c06a4028303a1325361fca54eb36d150492ff287723399b36c84015706770462b47d42158d15e937",
                    "84796815e8b24a6b4fab06e9218eebc21ea93fb254ae078f26dca0cd2aa08aec5402d1cc628b473073dedd993118",
                    "24fa57d824d708ff0301839bb7ead8f06f8755e42225334d504292a3d0950f89bf5830db9ec37c6c5383147fa6b8",
                    "f35d31e059813b698acf34b12589170ff4b5223924da29b45a585cb731207d8b5ccbd1ea809fbe5b43f4537152a8",
                    "f067f217f5e48f44aaac3dcb2f09e15c28701928e0579468e9dac0d13c9a08c44a03dd2676ff88130ba7f9bfc4f4",
                    "5274a43dc585fc5f36126c19b5c1b9729c59ad8a02a46916f9d47ed22452811d01f670d3e2",
                ),
            ),
            (
                "svt_128.ivf",
                "ivf",
                128,
                128,
                24576,
                0xa1d02b56ad64b289,
                concat!(
                    "444b494600002000415630318000800019000000010000000100000000000000b206000000000000000000001200",
                    "0a0a0000000337ffe357cc0232a10d1400230020514208102f0080d92da2eacb763922bd6854d3e1e5d20feac470",
                    "6b3b04aba1703ca1def270ad5ded6ec3ac1c10342a99d1a151136cb4aa3e5f348dea6f05a3394b51432c96f18a27",
                    "e584d58c739055c454f3597ba6c30db553da68f21d7c8fda10c6cb4ef388c19b718b34f57f1b3a115ef05350b967",
                    "3f440ff0b59f7013789bb76a98a288901620b54d9d14993144952a98d57d5422bdb63b9afc5234ea7d2bf836eb91",
                    "e735fd1d01ba2df0b176143f699589b7a0630ec04a1fd1a180db20462127afbdb47769f5e98dac8fdfbf616d3cbc",
                    "f013f75e728deee0a9238b9a35e68e4728d981cf04092d23454f82ca70a63c11daf123c083620d0b8b801c86c85e",
                    "455d6f66a2a799ff8ebbfac46499022b2f660e6e9512a24d839553b556aa1c2dc7d9826b0e346b1eb6fa9de0f0d3",
                    "e90fd34255d06c53fc6f470cc344dcdfd9d7c1ce29b48b19ffc322440fec6c91312841c473a2b68d36b6e9560647",
                    "b4a1d0c49e987c07d137b1ad2e119558ed0c85e701a48b4a324cabe0800a24471ba3b2946541877ffd0097a327ef",
                    "5b330a72e983f7e58d579b992eee7c3565449517897ccac08a044037bf64087ef3a8d7b5547d1fb7e1406d7a6add",
                    "9c8c08a2dbdc39f0ca8286f3d58911752f9fdf062aa5c6582a63581f07f9b08d79c1927921a081c6ebc5dcc098d4",
                    "b7cd7377815c42f471aa9269f3e4919198bd43e0c71847ece3f2bfdfbf2cc8437e69c1f4acafb8636b10f9f3e817",
                    "691d6e6da866cf80178423741351f8ff4e412f24d1df4968b5f7df1ccb9dd80f7cd005d5a08279720f621f075a37",
                    "fd85b062fd4fb8c35913a578f5079014cba64eafa507704358320b378a1a544fb38ae5759970a8c217127b6753f1",
                    "41ce01b1683bf630ccee20ecf0b2359fef30d1908751526b497a9866acb199610989905e4229a3ee50b4a4e81af3",
                    "3a0b7dde5fe857d6e658d380d2db97c10c825dc2e3cbfbb5d8a1d5f9975d7b506025764daeb6228f8090992d5790",
                    "eaa1e677433cb70f634f6a59fa13d3982cca181e1195a34576bb2a8b154448c63ce40d9d07df7f90f1889acbf7b3",
                    "b7a2f9640e65ee1578b0eb93afa1de14f56078b1fd67b8e3aade644e568d17d29f3a37f2f1de0dd935951bd558fa",
                    "cf4392be347f6950795b3f5513163a3341c56f7c3a407e59341c471f5fbca8066df6a03bc651348a90677064d13b",
                    "e111162a6bcd221ad3ce358896bd593b122c635b4e62a93eb108ccf94dce1b22952b7bf37b550e49aed013093f90",
                    "bb1c60a662b9aa3af9cc8761d207860e9343d37df8629f529f3cf0cade6c80e5f2589c78254e51ebfd34a61f58da",
                    "39303d9ec97cc43f46adb2e83e8ad8c66d01786aaa6c946a2aa4cd84fddbca258f12638cf26521b9720aa10d8b4e",
                    "df3178ade39d6483993e619851393811cb02dabdfef4da6576a0ddae3ef3258ac47efdffe5a02dbcd6e4ff00b9e8",
                    "d9a08fd6b8aa019f1c17efe62c065efa2540e4ab76aa907d4277cd10cf9ac0191ca3a4e4cef817777b569e099642",
                    "9c923d65ca7ddb7c41a5acc7efff7dd140f5864a12953d1634102139188c71ea94b73bd82f59225b60b9c238104a",
                    "a77126f78fd69ce64c0efa1d714af28231d080636d5a9d13efc50de5e7c6e44ea9564c2c0bf96a7a5e2640c35b60",
                    "9ded4d0e13e372577938e9c38e663a81295a748213473927ba161ff90f6ae81a9f7a11cb64cf3880250ea8467f3f",
                    "2866873ff3c663f67ca042ba67f180a179d0861a9bb8b9a71be650874dbc1779afee8c9d503b25f4def1a1cff6f3",
                    "a81e8a00a6efedb72b5d5ea61822adfb73e68bc5d9a2175a2529f5e0b0464d7baef804eeff9269324506064626c9",
                    "f6027fc87bec6aea9568b44e3110e912791e4a89f29ea3a654c5e36ac99d08a12d915b0c5ae8b20ca2b80271047f",
                    "1e3dc9bff4740aabf67a6132091db1da34698a6f3351a809eb3e46d7e562d21e7e302ff90fdd4f6276131c53b8cb",
                    "25b8ea5c15967653d04b14501bb479c5449c48a4ecd873ceca93b783a9b29af0b28861c7c8aeb7a33f3e2495157f",
                    "e299b5792abc0f73db9fa1c48c4ca68770c74731bd1fee4704c876939cd05493d081faecf583aac537661b564787",
                    "741359553bdb9a0cb67126efd1bf1dc82ddf0b61a57a837eb575fbed7a27cb226f1117597d6632d5f80554617557",
                    "53e0f00b38866b7446531bc69a0b9df870fd2f3f492c063c6febf7b2d40be159f44e89bee86f0f18bfe4b91a4285",
                    "9e49e94f677767510dbed659742ea5641fa3ef6532987e799707224eb791dc5f0c1adc38a205c9ef63399d4f7911",
                    "1f58f6b14e878e579f755df79f85c5ed3e41934c56ac81aa3f18669d94ccaeb0ed8a41056657801f4e99042117a1",
                    "4c1aefa78ac5562f4c08",
                ),
            ),
            (
                "testsrc_64.mp4",
                "mp4",
                64,
                64,
                6144,
                0x4983c44bad8b0d0b,
                concat!(
                    "000000206674797069736f6d0000020069736f6d6176303169736f326d7034310000000866726565000002766d64",
                    "61740a0a00000002afff9b5f300832df0414002f000821c589028808dddda39023c84a71550ba8e115e97b9beba9",
                    "a6fa4082af10b22196fb5bcc9b0b647259d39ba50bee3e3fd5b2c70ecc25f5ca7afa05f660417da99b0c484c9f13",
                    "a0e4fd75e98efe83937cc594452811199ffaff0ae73834aabc8bd1b061efbe927b335150e38847f22c3d7ad3556c",
                    "582c340fc454811db1b37d6d868683bed6f2601a4f12492923a2aea8949ffbd5cd414027622481f9b1d65f0bef0b",
                    "d7f7403fe1d5f10479a7405a1282fc22634e99fcb571770f651ace23e4489b9bb688987bb9fd37fff18b92fda307",
                    "cac12bbb8744aabb526bf24d873f70588b6c0b0e668170d7a3d067854eabbe3172fc15c5d564f66f86f63c1f3c04",
                    "a8400f05bb5584d603367aef89657df35f5fc521254faf6279c895cb8a26dcc575e1ef3d9113779accf3a1a74db1",
                    "e98f76b58d206ff5a30ecb880a761b5803af655273947edff2922fdf2e8c2bd9b89814bbe54cc04cc2a02fa7fcd3",
                    "32860213da53eed7e267b9229d20720c8610d2a61daaa0ed83c65127efb5fe5f615090b8eb0db2fb3de6a57eeba8",
                    "1cd8f829fa8496a6896cf6fcbcfae218db3fe8315f58007c85e612daa0ee10c110069c105dcd030611dd2e135686",
                    "439ac5bb42873e129a77420ab2be613d4b1c405bffa0d8676dbb0074009015383ff324ac697ae4bf9edf5a57da3c",
                    "f93543193f52a0c3671187272c4012a3074fce45cf1c6216be09a67088b1b53191e37c87436c79fa92c03991f2fc",
                    "17a37764535f5628ffb5c7a6221f7ae8ca2e96ce4a9bd158922b437afcd3c8b059078f08b7d4751b137e66f73e84",
                    "bf3866748155e30beb3e1fd96711ae051624ce20b6b7ecd0ec55000003026d6f6f760000006c6d76686400000000",
                    "0000000000000000000003e800000028000100000100000000000000000000000001000000000000000000000000",
                    "00000001000000000000000000000000000040000000000000000000000000000000000000000000000000000000",
                    "000000020000022d7472616b0000005c746b68640000000300000000000000000000000100000000000000280000",
                    "00000000000000000000000000000001000000000000000000000000000000010000000000000000000000000000",
                    "40000000004000000040000000000024656474730000001c656c7374000000000000000100000028000000000001",
                    "0000000001a56d646961000000206d646864000000000000000000000000000032000000020055c400000000002d",
                    "68646c72000000000000000076696465000000000000000000000000566964656f48616e646c657200000001506d",
                    "696e6600000014766d68640000000100000000000000000000002464696e660000001c6472656600000000000000",
                    "010000000c75726c2000000001000001107374626c000000ac7374736400000000000000010000009c6176303100",
                    "0000000000000100000000000000000000000000000000004000400048000000480000000000000001184c617663",
                    "36322e31312e313030206c6962616f6d2d617631000000000000000018ffff000000186176314381000c000a0a00",
                    "000002afff9b5f30080000000a6669656c0100000000107061737000000001000000010000001462747274000000",
                    "000001e5f0000000000000001873747473000000000000000100000001000002000000001c737473630000000000",
                    "000001000000010000000100000001000000147374737a000000000000026e00000001000000147374636f000000",
                    "0000000001000000300000006175647461000000596d657461000000000000002168646c7200000000000000006d",
                    "6469726170706c0000000000000000000000002c696c737400000024a9746f6f0000001c64617461000000010000",
                    "00004c61766636322e332e313030",
                ),
            ),
            (
                "testsrc_128.webm",
                "webm",
                128,
                128,
                24576,
                0x6093ae2da90d51ec,
                concat!(
                    "1a45dfa39f4286810142f7810142f2810442f381084282847765626d428781024285810218538067010000000000",
                    "0800114d9b74ba4dbb8b53ab841549a96653ac81a14dbb8b53ab841654ae6b53ac81d64dbb8c53ab841254c36753",
                    "ac8203154dbb8c53ab841c53bb6b53ac8207eaec0100000000000059000000000000000000000000000000000000",
                    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "000000000000000000000000000000000000000000000000001549a966b02ad7b1830f42404d808c4c6176663632",
                    "2e332e31303057418c4c61766636322e332e31303044898840440000000000001654ae6b4239ae01000000000002",
                    "30d7810173c5882d11de05b430f1cb9c810022b59c83756e648881008685565f41563183810123e3838402625a00",
                    "e090b08180ba81809a810255b08455b9810163a29081000c000a0a0000000337ffe6d7cc02ec01000000000001d5",
                    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "0000000000000000001254c367407f73739f63c08067c89945a387454e434f44455244878c4c61766636322e332e",
                    "3130307373da63c08b63c5882d11de05b430f1cb67c8a545a387454e434f4445524487984c61766336322e31312e",
                    "313030206c6962616f6d2d61763167c8a145a3884455524154494f4e44879330303a30303a30302e303430303030",
                    "303030001f43b675444ae78100a34444810000800a0a0000000337ffe6d7cc0232b108140023c00082312258022b",
                    "a020dda46843a93a9ca1acab9843a3620ac4c569e3ebb43d6303906fa721babb2e059aadc6331c592013c09cb650",
                    "f3557ad130c6b78aeaab43def24daf6079668c38a2e5b58ddabb9a8e7d632c18c0f312594f4a3f6f9ae46655feb4",
                    "c9272204ab5ad84d518b8e6ae07716c4a48f0a1f396d1f299b6e8cf2a8f53905e2608c86b6ae9317104b4bdc375b",
                    "f17f13c3a12018a5305e7c2295befb2b294b25f8cc69d54fe44ec35491e564a244672990e19b787e455a09c656ea",
                    "e9bb4c4a78c6a3b8d4c962bf8a8fccd1fe5623b26c9ac1b421eb81ca7bce422a35c27d27d7919d593bd98818cd24",
                    "c02a4aeafeb4bfbc5db2488288d3379d436c42ec85943d2fa39252349a71a0e10eb79fc1465955202490eb0bda93",
                    "93e3dfc8e5859ec917a0f56f52cd5e7cc461c28f78acf93db630548c732161298d50dc19bdd479069dd4e4bdf219",
                    "fae7dc72c7a409598774164a82696b1dab1fc94a9fad2a7982fcdb5ed8b3e9c4c1d6030108444ed52afe4a34f613",
                    "bd71271da5ab5eb6bae7d40b3c42c7739d2b4e252712f70e6c73a0c891e05d7d9365ecd963a9a780cc46d56471f1",
                    "baf661983925be668fe8bca9d263f67c0f4e81a42080a9153638a97f00dccd77fea8b755ae57595a5413747445ef",
                    "e25d3f3b4118adf034b6db70a034f2a2edf635bf3bb73f38b99670002c078b54f13fc0c61080de553e8735b0429e",
                    "ca74e2311d5d0edbb07607426546fc998214eda5dce083e2cf7a842ec3196fe211469e187744a357faf355257637",
                    "4bae708249ba123ff9b8633bdd694bd967e02dbac4130fa2711bc8b91bcbef3db275a242a727b040c252a12991fb",
                    "73ee0d5c47d6e7e2fa7923fa36612288e145edf8c8d245433e6336f96d695f6cc16c48fe820e0a4687b5c4d6c879",
                    "3bc85f4fc37d782de0133b2c62e30d7836d508dc60583c5391107257d0adc8afe2dec23f2d29607e89e54d04493d",
                    "e9fe7acfaa9d77cd44b6f4d13ec5c17d8163d22d07c5c92a373367c89b33e6d1614ee42408ddd7d1bdcd4d97c3d0",
                    "162e53a1c5a87ad32da483580ef5ac80290f3161ad56e194af8cfbb5bee535d825d63ae7791bf9c755085ff7978e",
                    "91fbf68d4f89bc09b32a4321e5aa13de983e8a9c9fb2dab22ab3e68ca75cb3efe0e45a388c05dfafb9a627ea4f0d",
                    "4e34a679da69db8eab238d69f05e8d02f9a5dd015636d163cd786b05b8ea26ea9100bfd8f492eede34b68c482bb4",
                    "466b0d984215548c5170e7573fd7bc7af6fa8e04fd5cdcb9ee12ca04415e36090cacabef8cc95bb76ede4d07c040",
                    "a43af964946023a344934d464f011d08eb8340ac9d4ee800805b3f45332fd5802b4be47d2a4ead634b6518572fed",
                    "53fb0e51089b1e56e8f54d184147e4adc7f01445a731986e4901ea9fb7ff32eff8c6fb97310363cb7ac219759f92",
                    "1fbc4461fa9811d37ff468e552c8d8408ac228cadcaf479db37a33f7f4d8f35e6cd7395fa4f74358ee29120217ee",
                    "579e99a01c53bb6b91bb8fb38100b78af78101f182039af08103",
                ),
            ),
        ];
        for &(name, kind, exp_w, exp_h, exp_len, exp_hash, hex_data) in cases {
            let raw = decode_hex(hex_data);
            let frame = match kind {
                "ivf" => Av1Decoder::decode_ivf_first_frame(&raw),
                "mp4" => Av1Decoder::decode_mp4_first_frame(&raw),
                _ => Av1Decoder::decode_webm_first_frame(&raw),
            }
            .unwrap_or_else(|e| panic!("{name} failed with 0x{:08X}", e as u32));
            assert_eq!((frame.width, frame.height), (exp_w, exp_h), "{name} dims");
            let i420 = frame.to_i420();
            assert_eq!(i420.len(), exp_len, "{name} len");
            assert_eq!(fnv1a64(&i420), exp_hash, "{name} FNV-1a mismatch");
        }
    }
}
