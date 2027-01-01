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
#[path = "mfplat_av1_inter.rs"]
mod inter;
#[path = "mfplat_av1_tables.rs"]
mod tables;

use crate::mfplat_com::{MF_E_INVALIDMEDIATYPE, MF_E_UNSUPPORTED_BYTESTREAM_TYPE};
pub use crate::mfplat_h264::DecodedVideoFrame;
use ec::{floor_log2, read_leb128_slice, Av1BitReader, Av1SymbolDecoder};
use inter::*;
use tables::*;

const MAX_AV1_WIDTH: u32 = 4096;
const MAX_AV1_HEIGHT: u32 = 4096;
const MAX_TILE_COLS: usize = 64;
const MAX_TILE_ROWS: usize = 64;
const MAX_MP4_BOX_DEPTH: usize = 16;
const MAX_MP4_SAMPLES: usize = 65_536;
const MAX_CONTAINER_TOTAL_BYTES: usize = 64 * 1024 * 1024;
const MAX_OBUS_PER_TU: usize = 65_536;
const MAX_FRAMES_PER_TU: usize = 16;
const MAX_PENDING_TILE_BYTES: usize = 64 * 1024 * 1024;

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
const TX_SET_INTER_1: u8 = 3;
const TX_SET_INTER_2: u8 = 4;
const TX_SET_INTER_3: u8 = 5;

const TX_TYPE_INTRA_INV_SET1: [u8; 7] =
    [IDTX, DCT_DCT, V_DCT, H_DCT, ADST_ADST, ADST_DCT, DCT_ADST];
const TX_TYPE_INTRA_INV_SET2: [u8; 5] = [IDTX, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST];
const TX_TYPE_INTER_INV_SET1: [u8; 16] = [
    IDTX,
    V_DCT,
    H_DCT,
    V_ADST,
    H_ADST,
    V_FLIPADST,
    H_FLIPADST,
    DCT_DCT,
    ADST_DCT,
    DCT_ADST,
    FLIPADST_DCT,
    DCT_FLIPADST,
    ADST_ADST,
    FLIPADST_FLIPADST,
    ADST_FLIPADST,
    FLIPADST_ADST,
];
const TX_TYPE_INTER_INV_SET2: [u8; 12] = [
    IDTX,
    V_DCT,
    H_DCT,
    DCT_DCT,
    ADST_DCT,
    DCT_ADST,
    FLIPADST_DCT,
    DCT_FLIPADST,
    ADST_ADST,
    FLIPADST_FLIPADST,
    ADST_FLIPADST,
    FLIPADST_ADST,
];
const TX_TYPE_INTER_INV_SET3: [u8; 2] = [IDTX, DCT_DCT];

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
fn clip1(v: i32, bit_depth: u8) -> u16 {
    let max_val = (1i32 << bit_depth) - 1;
    v.clamp(0, max_val) as u16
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
        if out.len() >= MAX_OBUS_PER_TU {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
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
            let sz = usize::try_from(sz).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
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
                let Ok(total_sz) = usize::try_from(sz64) else {
                    break;
                };
                (16usize, total_sz)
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
                            if esz < 8 || p.checked_add(esz).map_or(true, |end| end > body.len()) {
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
                        if count > MAX_MP4_SAMPLES {
                            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                        }
                        stsz.clear();
                        if def_sz != 0 {
                            if count
                                .checked_mul(def_sz as usize)
                                .map_or(true, |total| total > MAX_CONTAINER_TOTAL_BYTES)
                            {
                                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                            }
                            stsz.resize(count, def_sz as usize);
                        } else if count
                            .checked_mul(4)
                            .and_then(|n| n.checked_add(12))
                            .is_some_and(|need| body.len() >= need)
                        {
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
                        if count > MAX_MP4_SAMPLES {
                            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                        }
                        stco.clear();
                        if count
                            .checked_mul(4)
                            .and_then(|n| n.checked_add(8))
                            .is_some_and(|need| body.len() >= need)
                        {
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
                        if count > MAX_MP4_SAMPLES {
                            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                        }
                        stco.clear();
                        if count
                            .checked_mul(8)
                            .and_then(|n| n.checked_add(8))
                            .is_some_and(|need| body.len() >= need)
                        {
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
                    if count > MAX_MP4_SAMPLES {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    stsc.clear();
                    if count
                        .checked_mul(12)
                        .and_then(|n| n.checked_add(8))
                        .is_some_and(|need| body.len() >= need)
                    {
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

    let mut frames = Vec::with_capacity(stsz.len().min(MAX_MP4_SAMPLES));
    let mut total_extracted = 0usize;
    let mut sample_idx = 0usize;
    for (ci, &chunk_off) in stco.iter().enumerate() {
        let chunk_num = (ci + 1) as u32;
        let mut spc = 1u32;
        for &(fc, s) in &stsc {
            if chunk_num >= fc {
                spc = s;
            }
        }
        let Ok(mut off) = usize::try_from(chunk_off) else {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        };
        for _ in 0..spc {
            if sample_idx >= stsz.len() {
                break;
            }
            let sz = stsz[sample_idx];
            if off.saturating_add(sz) > data.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            total_extracted = total_extracted.saturating_add(sz);
            if total_extracted > MAX_CONTAINER_TOTAL_BYTES {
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
                let mut frames = Vec::with_capacity(samples.len().min(MAX_MP4_SAMPLES));
                let mut total_extracted = 0usize;
                for s in samples {
                    if frames.len() >= MAX_MP4_SAMPLES {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    let start = s.offset;
                    let end = start.saturating_add(s.size);
                    if end > data.len() {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    total_extracted = total_extracted.saturating_add(s.size);
                    if total_extracted > MAX_CONTAINER_TOTAL_BYTES {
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
        let bit_depth = if seq_profile == 2 && high_bitdepth {
            let twelve_bit = br.read_bit()? != 0;
            if twelve_bit {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            10u8
        } else if high_bitdepth {
            10u8
        } else {
            8u8
        };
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
    pub frame_to_show_map_idx: usize,
    pub frame_type: u8,
    pub frame_is_intra: bool,
    pub show_frame: bool,
    pub showable_frame: bool,
    pub error_resilient_mode: bool,
    pub disable_cdf_update: bool,
    pub disable_frame_end_update_cdf: bool,
    pub allow_screen_content_tools: bool,
    pub force_integer_mv: bool,
    pub allow_high_precision_mv: bool,
    pub current_frame_id: u32,
    pub order_hint: u32,
    pub primary_ref_frame: usize,
    pub refresh_frame_flags: u8,
    pub ref_frame_idx: [u8; REFS_PER_FRAME],
    pub ref_order_hints: [u32; NUM_REF_FRAMES],
    pub ref_frame_sign_bias: [u8; NUM_REF_FRAMES],
    pub interpolation_filter: u8,
    pub is_motion_mode_switchable: bool,
    pub use_ref_frame_mvs: bool,
    pub allow_warped_motion: bool,
    pub reference_select: bool,
    pub skip_mode_present: bool,
    pub skip_mode_frame: [i8; 2],
    pub gm_params: [GlobalMotionParams; NUM_REF_FRAMES],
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
        let empty = RefFrameStore::new();
        Self::parse_with_refs(seq, data, &empty)
    }

    pub(crate) fn parse_with_refs(
        seq: &Av1SequenceHeader,
        data: &[u8],
        refs: &RefFrameStore,
    ) -> Result<Self, i32> {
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
        let mut showable_frame = false;
        let error_resilient_mode;
        let mut frame_size_override_flag = false;
        let mut allow_intrabc = false;
        let mut current_frame_id = 0u32;
        let mut order_hint = 0u32;
        let mut primary_ref_frame = 7usize;
        let mut refresh_frame_flags = all_frames;
        let mut ref_frame_idx = [0u8; REFS_PER_FRAME];
        let mut force_integer_mv: bool;
        let mut allow_high_precision_mv = false;

        if seq.reduced_still_picture_header {
            frame_type = KEY_FRAME;
            show_frame = true;
            error_resilient_mode = false;
        } else {
            let show_existing_frame = br.read_bit()? != 0;
            if show_existing_frame {
                let frame_to_show_map_idx = br.read_bits(3)? as usize;
                let mut hdr = Self::empty_show_existing(frame_to_show_map_idx);
                if seq.decoder_model_info_present_flag && !seq.timing_info_present_flag {
                    // frame_presentation_time skipped if present
                }
                if seq.frame_id_numbers_present_flag {
                    br.skip_bits(id_len as usize)?;
                }
                if let Some(slot) = refs.slots[frame_to_show_map_idx].as_ref() {
                    if slot.frame_type == KEY_FRAME {
                        hdr.refresh_frame_flags = all_frames;
                        hdr.order_hint = slot.order_hint;
                    } else {
                        hdr.refresh_frame_flags = 0;
                        hdr.order_hint = slot.order_hint;
                    }
                    hdr.frame_width = slot.frame_width;
                    hdr.frame_height = slot.frame_height;
                    hdr.upscaled_width = slot.upscaled_width;
                    hdr.render_width = slot.render_width;
                    hdr.render_height = slot.render_height;
                }
                hdr.header_bytes = br.bit_pos().div_ceil(8);
                return Ok(hdr);
            }
            frame_type = br.read_bits(2)? as u8;
            show_frame = br.read_bit()? != 0;
            if show_frame && seq.decoder_model_info_present_flag && !seq.timing_info_present_flag {
                // frame_presentation_time not expected unless equal_picture_interval==0
            }
            if !show_frame {
                showable_frame = br.read_bit()? != 0;
            }
            if frame_type == SWITCH_FRAME || (frame_type == KEY_FRAME && show_frame) {
                error_resilient_mode = true;
            } else {
                error_resilient_mode = br.read_bit()? != 0;
            }
        }
        let frame_is_intra = frame_type == KEY_FRAME || frame_type == INTRA_ONLY_FRAME;
        let disable_cdf_update = br.read_bit()? != 0;
        let allow_screen_content_tools = if seq.seq_force_screen_content_tools == 2 {
            br.read_bit()? != 0
        } else {
            seq.seq_force_screen_content_tools != 0
        };
        if allow_screen_content_tools {
            if seq.seq_force_integer_mv == 2 {
                force_integer_mv = br.read_bit()? != 0;
            } else {
                force_integer_mv = seq.seq_force_integer_mv != 0;
            }
        } else {
            force_integer_mv = false;
        }
        if frame_is_intra {
            force_integer_mv = true;
        }
        if !seq.reduced_still_picture_header {
            if seq.frame_id_numbers_present_flag {
                current_frame_id = br.read_bits(id_len)?;
            }
            if frame_type == SWITCH_FRAME {
                frame_size_override_flag = true;
            } else {
                frame_size_override_flag = br.read_bit()? != 0;
            }
            if seq.enable_order_hint {
                order_hint = br.read_bits(seq.order_hint_bits as u32)?;
            }
            if !frame_is_intra && !error_resilient_mode {
                primary_ref_frame = br.read_bits(3)? as usize;
            } else {
                primary_ref_frame = 7;
            }
            if !(frame_type == KEY_FRAME && show_frame) {
                if frame_type == SWITCH_FRAME {
                    refresh_frame_flags = all_frames;
                } else {
                    refresh_frame_flags = br.read_bits(8)? as u8;
                }
            }
            if (!frame_is_intra || refresh_frame_flags != all_frames)
                && error_resilient_mode
                && seq.enable_order_hint
            {
                for _ in 0..NUM_REF_FRAMES {
                    br.skip_bits(seq.order_hint_bits as usize)?;
                }
            }
        }

        // frame_size() / frame_size_with_refs() & render_size()
        let mut upscaled_width = seq.max_frame_width;
        let mut frame_height = seq.max_frame_height;
        let frame_width;
        let superres_denom;
        let mut render_width;
        let mut render_height;
        let mut ref_order_hints = [0u32; NUM_REF_FRAMES];
        let mut ref_frame_sign_bias = [0u8; NUM_REF_FRAMES];

        if frame_is_intra {
            if frame_size_override_flag {
                upscaled_width = br.read_bits(u32::from(seq.frame_width_bits_minus_1) + 1)? + 1;
                frame_height = br.read_bits(u32::from(seq.frame_height_bits_minus_1) + 1)? + 1;
            }
            superres_denom = parse_superres(&mut br, seq, upscaled_width)?;
            frame_width = (upscaled_width * 8 + (superres_denom / 2)) / superres_denom;
            let (rw, rh) = parse_render_size(&mut br, upscaled_width, frame_height)?;
            render_width = rw;
            render_height = rh;
            if allow_screen_content_tools && upscaled_width == frame_width {
                allow_intrabc = br.read_bit()? != 0;
            }
            if allow_intrabc {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
        } else {
            let frame_refs_short_signaling = if seq.enable_order_hint {
                br.read_bit()? != 0
            } else {
                false
            };
            if frame_refs_short_signaling {
                let last_frame_idx = br.read_bits(3)? as usize;
                let gold_frame_idx = br.read_bits(3)? as usize;
                ref_frame_idx = find_short_signaling_refs(
                    seq,
                    refs,
                    order_hint,
                    last_frame_idx,
                    gold_frame_idx,
                );
            }
            for i in 0..REFS_PER_FRAME {
                if !frame_refs_short_signaling {
                    ref_frame_idx[i] = br.read_bits(3)? as u8;
                }
                if seq.frame_id_numbers_present_flag {
                    let n = u32::from(seq.delta_frame_id_length_minus_2) + 2;
                    let _delta_frame_id_minus_1 = br.read_bits(n)?;
                }
            }
            for i in 0..REFS_PER_FRAME {
                let slot = refs.slots[ref_frame_idx[i] as usize].as_ref();
                let roh = slot.map(|s| s.order_hint).unwrap_or(0);
                ref_order_hints[LAST_FRAME as usize + i] = roh;
                if seq.enable_order_hint {
                    ref_frame_sign_bias[LAST_FRAME as usize + i] =
                        u8::from(get_relative_dist(seq, roh, order_hint) > 0);
                }
            }

            if frame_size_override_flag && !error_resilient_mode {
                let mut found_ref = false;
                render_width = seq.max_frame_width;
                render_height = seq.max_frame_height;
                for i in 0..REFS_PER_FRAME {
                    if br.read_bit()? != 0 {
                        if let Some(slot) = refs.slots[ref_frame_idx[i] as usize].as_ref() {
                            upscaled_width = slot.upscaled_width;
                            frame_height = slot.frame_height;
                            render_width = slot.render_width;
                            render_height = slot.render_height;
                        }
                        found_ref = true;
                        break;
                    }
                }
                if !found_ref {
                    upscaled_width = br.read_bits(u32::from(seq.frame_width_bits_minus_1) + 1)? + 1;
                    frame_height = br.read_bits(u32::from(seq.frame_height_bits_minus_1) + 1)? + 1;
                    superres_denom = parse_superres(&mut br, seq, upscaled_width)?;
                    frame_width = (upscaled_width * 8 + (superres_denom / 2)) / superres_denom;
                    let (rw, rh) = parse_render_size(&mut br, upscaled_width, frame_height)?;
                    render_width = rw;
                    render_height = rh;
                } else {
                    superres_denom = parse_superres(&mut br, seq, upscaled_width)?;
                    frame_width = (upscaled_width * 8 + (superres_denom / 2)) / superres_denom;
                }
            } else {
                if frame_size_override_flag {
                    upscaled_width = br.read_bits(u32::from(seq.frame_width_bits_minus_1) + 1)? + 1;
                    frame_height = br.read_bits(u32::from(seq.frame_height_bits_minus_1) + 1)? + 1;
                }
                superres_denom = parse_superres(&mut br, seq, upscaled_width)?;
                frame_width = (upscaled_width * 8 + (superres_denom / 2)) / superres_denom;
                let (rw, rh) = parse_render_size(&mut br, upscaled_width, frame_height)?;
                render_width = rw;
                render_height = rh;
            }
            if !force_integer_mv {
                allow_high_precision_mv = br.read_bit()? != 0;
            }
        }

        if frame_width == 0
            || upscaled_width == 0
            || frame_height == 0
            || frame_width > MAX_AV1_WIDTH
            || upscaled_width > MAX_AV1_WIDTH
            || frame_height > MAX_AV1_HEIGHT
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        let mut interpolation_filter = EIGHTTAP;
        let mut is_motion_mode_switchable = false;
        let mut use_ref_frame_mvs = false;
        if !frame_is_intra {
            if br.read_bit()? != 0 {
                interpolation_filter = SWITCHABLE;
            } else {
                interpolation_filter = br.read_bits(2)? as u8;
            }
            is_motion_mode_switchable = br.read_bit()? != 0;
            if !error_resilient_mode && seq.enable_ref_frame_mvs {
                use_ref_frame_mvs = br.read_bit()? != 0;
            }
        }

        let mi_cols = 2 * ((frame_width as usize + 7) >> 3);
        let mi_rows = 2 * ((frame_height as usize + 7) >> 3);

        let disable_frame_end_update_cdf = if seq.reduced_still_picture_header || disable_cdf_update
        {
            true
        } else {
            br.read_bit()? != 0
        };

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
        let tile_cols = mi_col_starts.len().saturating_sub(1);
        let tile_rows = mi_row_starts.len().saturating_sub(1);
        if tile_cols == 0
            || tile_rows == 0
            || tile_cols > MAX_TILE_COLS
            || tile_rows > MAX_TILE_ROWS
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let (context_update_tile_id, tile_size_bytes) = if tile_cols_log2 > 0 || tile_rows_log2 > 0
        {
            let tid = br.read_bits((tile_rows_log2 + tile_cols_log2) as u32)? as usize;
            if tid >= tile_cols * tile_rows {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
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
        let mut seg_temporal_update = false;
        let mut seg_update_data = false;
        let mut seg_feature_enabled = [[false; SEG_LVL_MAX]; 8];
        let mut seg_feature_data = [[0i32; SEG_LVL_MAX]; 8];
        let mut seg_id_pre_skip = false;
        let mut last_active_seg_id = 0usize;
        if seg_enabled {
            if primary_ref_frame == 7 {
                seg_update_map = true;
                seg_temporal_update = false;
                seg_update_data = true;
            } else {
                seg_update_map = br.read_bit()? != 0;
                if seg_update_map {
                    seg_temporal_update = br.read_bit()? != 0;
                }
                seg_update_data = br.read_bit()? != 0;
            }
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
            } else if primary_ref_frame < 7 {
                let slot_idx = ref_frame_idx[primary_ref_frame] as usize;
                if let Some(slot) = refs.slots[slot_idx].as_ref() {
                    seg_feature_enabled = slot.saved_seg_feature_enabled;
                    seg_feature_data = slot.saved_seg_feature_data;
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
        if primary_ref_frame < 7 {
            let slot_idx = ref_frame_idx[primary_ref_frame] as usize;
            if let Some(slot) = refs.slots[slot_idx].as_ref() {
                loop_filter_ref_deltas = slot.saved_lf_ref_deltas;
                loop_filter_mode_deltas = slot.saved_lf_mode_deltas;
            }
        }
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

        // frame_reference_mode() (Section 5.9.23)
        let reference_select = if frame_is_intra {
            false
        } else {
            br.read_bit()? != 0
        };

        // skip_mode_params() (Section 5.9.25) - computed below once header struct exists
        let mut skip_mode_present = false;
        let mut allow_warped_motion = false;
        let mut temp_hdr = Self::empty_show_existing(0);
        temp_hdr.frame_type = frame_type;
        temp_hdr.reference_select = reference_select;
        temp_hdr.order_hint = order_hint;
        temp_hdr.ref_order_hints = ref_order_hints;
        temp_hdr.allow_high_precision_mv = allow_high_precision_mv;
        let (skip_mode_allowed, skip_mode_frame) = compute_skip_mode_frames(seq, &temp_hdr);
        if skip_mode_allowed {
            skip_mode_present = br.read_bit()? != 0;
        }

        // allow_warped_motion (Section 5.9.2)
        if !(frame_is_intra || error_resilient_mode || !seq.enable_warped_motion) {
            allow_warped_motion = br.read_bit()? != 0;
        }

        let reduced_tx_set = br.read_bit()? != 0;

        // global_motion_params() (Section 5.9.24)
        let prev_gm = if primary_ref_frame < 7 {
            let slot_idx = ref_frame_idx[primary_ref_frame] as usize;
            refs.slots[slot_idx]
                .as_ref()
                .map(|s| s.saved_gm_params)
                .unwrap_or([GlobalMotionParams::identity(); NUM_REF_FRAMES])
        } else {
            [GlobalMotionParams::identity(); NUM_REF_FRAMES]
        };
        let gm_params = parse_global_motion_params(&mut br, &temp_hdr, &prev_gm)?;

        // film_grain_params() -> parse and skip if present
        if seq.film_grain_params_present && show_frame {
            parse_skip_film_grain(&mut br)?;
        }

        // Trailing byte alignment for uncompressed header
        br.byte_align()?;
        let header_bytes = br.byte_pos();

        Ok(Self {
            show_existing_frame: false,
            frame_to_show_map_idx: 0,
            frame_type,
            frame_is_intra,
            show_frame,
            showable_frame,
            error_resilient_mode,
            disable_cdf_update,
            disable_frame_end_update_cdf,
            allow_screen_content_tools,
            force_integer_mv,
            allow_high_precision_mv,
            current_frame_id,
            order_hint,
            primary_ref_frame,
            refresh_frame_flags,
            ref_frame_idx,
            ref_order_hints,
            ref_frame_sign_bias,
            interpolation_filter,
            is_motion_mode_switchable,
            use_ref_frame_mvs,
            allow_warped_motion,
            reference_select,
            skip_mode_present,
            skip_mode_frame,
            gm_params,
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

    fn empty_show_existing(frame_to_show_map_idx: usize) -> Self {
        Self {
            show_existing_frame: true,
            frame_to_show_map_idx,
            frame_type: INTER_FRAME,
            frame_is_intra: false,
            show_frame: true,
            showable_frame: false,
            error_resilient_mode: false,
            disable_cdf_update: true,
            disable_frame_end_update_cdf: true,
            allow_screen_content_tools: false,
            force_integer_mv: false,
            allow_high_precision_mv: false,
            current_frame_id: 0,
            order_hint: 0,
            primary_ref_frame: 7,
            refresh_frame_flags: 0,
            ref_frame_idx: [0; REFS_PER_FRAME],
            ref_order_hints: [0; NUM_REF_FRAMES],
            ref_frame_sign_bias: [0; NUM_REF_FRAMES],
            interpolation_filter: EIGHTTAP,
            is_motion_mode_switchable: false,
            use_ref_frame_mvs: false,
            allow_warped_motion: false,
            reference_select: false,
            skip_mode_present: false,
            skip_mode_frame: [REF_NONE; 2],
            gm_params: [GlobalMotionParams::identity(); NUM_REF_FRAMES],
            frame_width: 0,
            frame_height: 0,
            upscaled_width: 0,
            render_width: 0,
            render_height: 0,
            superres_denom: 8,
            mi_cols: 0,
            mi_rows: 0,
            tile_cols: 0,
            tile_rows: 0,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            mi_col_starts: Vec::new(),
            mi_row_starts: Vec::new(),
            context_update_tile_id: 0,
            tile_size_bytes: 0,
            base_q_idx: 0,
            delta_q_y_dc: 0,
            delta_q_u_dc: 0,
            delta_q_u_ac: 0,
            delta_q_v_dc: 0,
            delta_q_v_ac: 0,
            using_qmatrix: false,
            seg_enabled: false,
            seg_update_map: false,
            seg_temporal_update: false,
            seg_update_data: false,
            seg_feature_enabled: [[false; SEG_LVL_MAX]; 8],
            seg_feature_data: [[0; SEG_LVL_MAX]; 8],
            seg_id_pre_skip: false,
            last_active_seg_id: 0,
            delta_q_present: false,
            delta_q_res: 0,
            delta_lf_present: false,
            delta_lf_res: 0,
            delta_lf_multi: false,
            coded_lossless: false,
            all_lossless: false,
            lossless_array: [false; 8],
            seg_qm_level: [[15; 8]; 3],
            loop_filter_level: [0; 4],
            loop_filter_sharpness: 0,
            loop_filter_delta_enabled: false,
            loop_filter_ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1],
            loop_filter_mode_deltas: [0; 2],
            cdef_damping: 3,
            cdef_bits: 0,
            cdef_y_pri_strength: [0; 8],
            cdef_y_sec_strength: [0; 8],
            cdef_uv_pri_strength: [0; 8],
            cdef_uv_sec_strength: [0; 8],
            frame_restoration_type: [RESTORE_NONE; 3],
            loop_restoration_size: [256; 3],
            uses_lr: false,
            uses_chroma_lr: false,
            tx_mode: TX_MODE_LARGEST,
            reduced_tx_set: false,
            allow_intrabc: false,
            header_bytes: 0,
        }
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
    fn get_dc_quant(&self, plane: usize, qindex: i32, bit_depth: u8) -> i32 {
        let delta = match plane {
            0 => self.delta_q_y_dc,
            1 => self.delta_q_u_dc,
            _ => self.delta_q_v_dc,
        };
        let q = clip3(0, 255, qindex + delta) as usize;
        if bit_depth == 10 {
            i32::from(DC_QLOOKUP_10[q])
        } else {
            i32::from(DC_QLOOKUP_8[q])
        }
    }

    #[inline]
    fn get_ac_quant(&self, plane: usize, qindex: i32, bit_depth: u8) -> i32 {
        let delta = match plane {
            0 => 0,
            1 => self.delta_q_u_ac,
            _ => self.delta_q_v_ac,
        };
        let q = clip3(0, 255, qindex + delta) as usize;
        if bit_depth == 10 {
            i32::from(AC_QLOOKUP_10[q])
        } else {
            i32::from(AC_QLOOKUP_8[q])
        }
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
pub(crate) struct Av1Cdfs {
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
    // Inter CDFs (Section 9.3)
    segment_id_predicted: [[u16; 3]; 3],
    skip_mode: [[u16; 3]; 3],
    is_inter: [[u16; 3]; 4],
    comp_mode: [[u16; 3]; 5],
    comp_ref_type: [[u16; 3]; 5],
    uni_comp_ref: [[[u16; 3]; 3]; 3],
    comp_ref: [[[u16; 3]; 3]; 3],
    comp_bwd_ref: [[[u16; 3]; 2]; 3],
    single_ref: [[[u16; 3]; 6]; 3],
    new_mv: [[u16; 3]; 6],
    zero_mv: [[u16; 3]; 2],
    ref_mv: [[u16; 3]; 6],
    drl_mode: [[u16; 3]; 3],
    compound_mode: [[u16; 9]; 8],
    interp_filter: [[u16; 4]; 16],
    motion_mode: [[u16; 4]; 22],
    use_obmc: [[u16; 3]; 22],
    inter_intra: [[u16; 3]; 3],
    inter_intra_mode: [[u16; 5]; 3],
    wedge_inter_intra: [[u16; 3]; 22],
    comp_group_idx: [[u16; 3]; 6],
    compound_idx: [[u16; 3]; 6],
    compound_type: [[u16; 3]; 22],
    wedge_index: [[u16; 17]; 22],
    mv_joint: [u16; 5],
    mv_class: [[u16; 12]; 2],
    mv_class0_bit: [[u16; 3]; 2],
    mv_class0_fr: [[[u16; 5]; 2]; 2],
    mv_class0_hp: [[u16; 3]; 2],
    mv_bit: [[[u16; 3]; 10]; 2],
    mv_fr: [[u16; 5]; 2],
    mv_hp: [[u16; 3]; 2],
    mv_sign: [[u16; 3]; 2],
    inter_tx_type_set1: [[u16; 17]; 2],
    inter_tx_type_set2: [u16; 13],
    inter_tx_type_set3: [[u16; 3]; 4],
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
            segment_id_predicted: DEFAULT_SEGMENT_ID_PREDICTED_CDF,
            skip_mode: DEFAULT_SKIP_MODE_CDF,
            is_inter: DEFAULT_IS_INTER_CDF,
            comp_mode: DEFAULT_COMP_MODE_CDF,
            comp_ref_type: DEFAULT_COMP_REF_TYPE_CDF,
            uni_comp_ref: DEFAULT_UNI_COMP_REF_CDF,
            comp_ref: DEFAULT_COMP_REF_CDF,
            comp_bwd_ref: DEFAULT_COMP_BWD_REF_CDF,
            single_ref: DEFAULT_SINGLE_REF_CDF,
            new_mv: DEFAULT_NEW_MV_CDF,
            zero_mv: DEFAULT_ZERO_MV_CDF,
            ref_mv: DEFAULT_REF_MV_CDF,
            drl_mode: DEFAULT_DRL_MODE_CDF,
            compound_mode: DEFAULT_COMPOUND_MODE_CDF,
            interp_filter: DEFAULT_INTERP_FILTER_CDF,
            motion_mode: DEFAULT_MOTION_MODE_CDF,
            use_obmc: DEFAULT_USE_OBMC_CDF,
            inter_intra: DEFAULT_INTER_INTRA_CDF,
            inter_intra_mode: DEFAULT_INTER_INTRA_MODE_CDF,
            wedge_inter_intra: DEFAULT_WEDGE_INTER_INTRA_CDF,
            comp_group_idx: DEFAULT_COMP_GROUP_IDX_CDF,
            compound_idx: DEFAULT_COMPOUND_IDX_CDF,
            compound_type: DEFAULT_COMPOUND_TYPE_CDF,
            wedge_index: DEFAULT_WEDGE_INDEX_CDF,
            mv_joint: DEFAULT_MV_JOINT_CDF,
            mv_class: DEFAULT_MV_CLASS_CDF,
            mv_class0_bit: [DEFAULT_MV_CLASS0_BIT_CDF; 2],
            mv_class0_fr: DEFAULT_MV_CLASS0_FR_CDF,
            mv_class0_hp: [DEFAULT_MV_CLASS0_HP_CDF; 2],
            mv_bit: [DEFAULT_MV_BIT_CDF; 2],
            mv_fr: DEFAULT_MV_FR_CDF,
            mv_hp: [DEFAULT_MV_HP_CDF; 2],
            mv_sign: [DEFAULT_MV_SIGN_CDF; 2],
            inter_tx_type_set1: DEFAULT_INTER_TX_TYPE_SET1_CDF,
            inter_tx_type_set2: DEFAULT_INTER_TX_TYPE_SET2_CDF,
            inter_tx_type_set3: DEFAULT_INTER_TX_TYPE_SET3_CDF,
        }
    }

    /// Resets the adaptation symbol count (last element) of every CDF array to 0
    /// per AV1 Spec Section 6.8.2 (`load_cdfs`).
    fn reset_counts(&mut self) {
        macro_rules! rc {
            ($x:expr) => {
                if let Some(last) = $x.last_mut() {
                    *last = 0;
                }
            };
        }
        for a in self.intra_frame_y_mode.iter_mut() {
            for b in a.iter_mut() {
                rc!(b);
            }
        }
        for b in &mut self.y_mode {
            rc!(b);
        }
        for b in &mut self.uv_mode_cfl_not_allowed {
            rc!(b);
        }
        for b in &mut self.uv_mode_cfl_allowed {
            rc!(b);
        }
        for b in &mut self.angle_delta {
            rc!(b);
        }
        for b in &mut self.partition_w8 {
            rc!(b);
        }
        for b in &mut self.partition_w16 {
            rc!(b);
        }
        for b in &mut self.partition_w32 {
            rc!(b);
        }
        for b in &mut self.partition_w64 {
            rc!(b);
        }
        for b in &mut self.partition_w128 {
            rc!(b);
        }
        for b in &mut self.tx_8x8 {
            rc!(b);
        }
        for b in &mut self.tx_16x16 {
            rc!(b);
        }
        for b in &mut self.tx_32x32 {
            rc!(b);
        }
        for b in &mut self.tx_64x64 {
            rc!(b);
        }
        for b in &mut self.txfm_split {
            rc!(b);
        }
        rc!(self.filter_intra_mode);
        for b in &mut self.filter_intra {
            rc!(b);
        }
        for b in &mut self.segment_id {
            rc!(b);
        }
        for b in &mut self.skip {
            rc!(b);
        }
        for b in &mut self.palette_y_size {
            rc!(b);
        }
        for b in &mut self.palette_uv_size {
            rc!(b);
        }
        for b in &mut self.palette_y_color_2 {
            rc!(b);
        }
        for b in &mut self.palette_y_color_3 {
            rc!(b);
        }
        for b in &mut self.palette_y_color_4 {
            rc!(b);
        }
        for b in &mut self.palette_y_color_5 {
            rc!(b);
        }
        for b in &mut self.palette_y_color_6 {
            rc!(b);
        }
        for b in &mut self.palette_y_color_7 {
            rc!(b);
        }
        for b in &mut self.palette_y_color_8 {
            rc!(b);
        }
        for b in &mut self.palette_uv_color_2 {
            rc!(b);
        }
        for b in &mut self.palette_uv_color_3 {
            rc!(b);
        }
        for b in &mut self.palette_uv_color_4 {
            rc!(b);
        }
        for b in &mut self.palette_uv_color_5 {
            rc!(b);
        }
        for b in &mut self.palette_uv_color_6 {
            rc!(b);
        }
        for b in &mut self.palette_uv_color_7 {
            rc!(b);
        }
        for b in &mut self.palette_uv_color_8 {
            rc!(b);
        }
        for a in &mut self.palette_y_mode {
            for b in a {
                rc!(b);
            }
        }
        for b in &mut self.palette_uv_mode {
            rc!(b);
        }
        rc!(self.delta_q);
        rc!(self.delta_lf);
        for b in &mut self.delta_lf_multi {
            rc!(b);
        }
        for a in self.intra_tx_type_set1.iter_mut() {
            for b in a.iter_mut() {
                rc!(b);
            }
        }
        for a in self.intra_tx_type_set2.iter_mut() {
            for b in a.iter_mut() {
                rc!(b);
            }
        }
        rc!(self.cfl_sign);
        for b in &mut self.cfl_alpha {
            rc!(b);
        }
        rc!(self.use_wiener);
        rc!(self.use_sgrproj);
        rc!(self.restoration_type);
        for a in self.txb_skip.iter_mut() {
            for b in a.iter_mut() {
                rc!(b);
            }
        }
        for a in &mut self.eob_pt_16 {
            for b in a {
                rc!(b);
            }
        }
        for a in &mut self.eob_pt_32 {
            for b in a {
                rc!(b);
            }
        }
        for a in &mut self.eob_pt_64 {
            for b in a {
                rc!(b);
            }
        }
        for a in &mut self.eob_pt_128 {
            for b in a {
                rc!(b);
            }
        }
        for a in &mut self.eob_pt_256 {
            for b in a {
                rc!(b);
            }
        }
        for b in &mut self.eob_pt_512 {
            rc!(b);
        }
        for b in &mut self.eob_pt_1024 {
            rc!(b);
        }
        for a in self.eob_extra.iter_mut() {
            for b in a.iter_mut() {
                for c in b.iter_mut() {
                    rc!(c);
                }
            }
        }
        for a in &mut self.dc_sign {
            for b in a {
                rc!(b);
            }
        }
        for a in self.coeff_base_eob.iter_mut() {
            for b in a.iter_mut() {
                for c in b.iter_mut() {
                    rc!(c);
                }
            }
        }
        for a in self.coeff_base.iter_mut() {
            for b in a.iter_mut() {
                for c in b.iter_mut() {
                    rc!(c);
                }
            }
        }
        for a in self.coeff_br.iter_mut() {
            for b in a.iter_mut() {
                for c in b.iter_mut() {
                    rc!(c);
                }
            }
        }
        for b in &mut self.segment_id_predicted {
            rc!(b);
        }
        for b in &mut self.skip_mode {
            rc!(b);
        }
        for b in &mut self.is_inter {
            rc!(b);
        }
        for b in &mut self.comp_mode {
            rc!(b);
        }
        for b in &mut self.comp_ref_type {
            rc!(b);
        }
        for a in &mut self.uni_comp_ref {
            for b in a {
                rc!(b);
            }
        }
        for a in &mut self.comp_ref {
            for b in a {
                rc!(b);
            }
        }
        for a in &mut self.comp_bwd_ref {
            for b in a {
                rc!(b);
            }
        }
        for a in &mut self.single_ref {
            for b in a {
                rc!(b);
            }
        }
        for b in &mut self.new_mv {
            rc!(b);
        }
        for b in &mut self.zero_mv {
            rc!(b);
        }
        for b in &mut self.ref_mv {
            rc!(b);
        }
        for b in &mut self.drl_mode {
            rc!(b);
        }
        for b in &mut self.compound_mode {
            rc!(b);
        }
        for b in &mut self.interp_filter {
            rc!(b);
        }
        for b in &mut self.motion_mode {
            rc!(b);
        }
        for b in &mut self.use_obmc {
            rc!(b);
        }
        for b in &mut self.inter_intra {
            rc!(b);
        }
        for b in &mut self.inter_intra_mode {
            rc!(b);
        }
        for b in &mut self.wedge_inter_intra {
            rc!(b);
        }
        for b in &mut self.comp_group_idx {
            rc!(b);
        }
        for b in &mut self.compound_idx {
            rc!(b);
        }
        for b in &mut self.compound_type {
            rc!(b);
        }
        for b in &mut self.wedge_index {
            rc!(b);
        }
        rc!(self.mv_joint);
        for b in &mut self.mv_class {
            rc!(b);
        }
        for b in &mut self.mv_class0_bit {
            rc!(b);
        }
        for a in &mut self.mv_class0_fr {
            for b in a {
                rc!(b);
            }
        }
        for b in &mut self.mv_class0_hp {
            rc!(b);
        }
        for a in &mut self.mv_bit {
            for b in a {
                rc!(b);
            }
        }
        for b in &mut self.mv_fr {
            rc!(b);
        }
        for b in &mut self.mv_hp {
            rc!(b);
        }
        for b in &mut self.mv_sign {
            rc!(b);
        }
        for b in &mut self.inter_tx_type_set1 {
            rc!(b);
        }
        rc!(self.inter_tx_type_set2);
        for b in &mut self.inter_tx_type_set3 {
            rc!(b);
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
    bit_depth: u8,
    mi_cols: usize,
    mi_rows: usize,
    w_y: usize,
    h_y: usize,
    w_uv: usize,
    h_uv: usize,
    planes: [Vec<u16>; 3],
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
    palette_colors_cache: [Vec<[u16; 8]>; 3],
    // Tile-local contexts
    above_level_ctx: [Vec<u8>; 3],
    left_level_ctx: [Vec<u8>; 3],
    above_dc_ctx: [Vec<u8>; 3],
    left_dc_ctx: [Vec<u8>; 3],
    // Inter frame per-4x4 metadata & temporal motion field
    is_inters: Vec<bool>,
    skip_modes: Vec<bool>,
    ref_frames: Vec<[i8; 2]>,
    mvs: Vec<[MotionVector; 2]>,
    interp_filters: Vec<[u8; 2]>,
    prev_segment_ids: Vec<u8>,
    above_seg_pred_ctx: Vec<bool>,
    left_seg_pred_ctx: Vec<bool>,
    comp_group_idxs: Vec<u8>,
    compound_idxs: Vec<u8>,
    mf_mvs: [Vec<MotionVector>; NUM_REF_FRAMES],
    last_diffwtd_mask: Vec<u8>,
}

impl FrameState {
    fn new(hdr: &Av1FrameHeader, bit_depth: u8) -> Self {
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
        let mid = 1u16 << (bit_depth - 1);
        Self {
            bit_depth,
            mi_cols,
            mi_rows,
            w_y: y_stride,
            h_y: y_h,
            w_uv: uv_stride,
            h_uv: uv_h,
            planes: [
                vec![mid; y_stride * y_h],
                vec![mid; uv_stride * uv_h],
                vec![mid; uv_stride * uv_h],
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
                vec![[0u16; 8]; mi_count],
                vec![[0u16; 8]; mi_count],
                vec![[0u16; 8]; mi_count],
            ],
            above_level_ctx: [vec![0u8; mi_cols], vec![0u8; mi_cols], vec![0u8; mi_cols]],
            left_level_ctx: [vec![0u8; mi_rows], vec![0u8; mi_rows], vec![0u8; mi_rows]],
            above_dc_ctx: [vec![0u8; mi_cols], vec![0u8; mi_cols], vec![0u8; mi_cols]],
            left_dc_ctx: [vec![0u8; mi_rows], vec![0u8; mi_rows], vec![0u8; mi_rows]],
            is_inters: vec![false; mi_count],
            skip_modes: vec![false; mi_count],
            ref_frames: vec![[INTRA_FRAME, REF_NONE]; mi_count],
            mvs: vec![[MotionVector::ZERO; 2]; mi_count],
            interp_filters: vec![[EIGHTTAP; 2]; mi_count],
            prev_segment_ids: vec![0u8; mi_count],
            above_seg_pred_ctx: vec![false; mi_cols],
            left_seg_pred_ctx: vec![false; mi_rows],
            comp_group_idxs: vec![0u8; mi_count],
            compound_idxs: vec![1u8; mi_count],
            mf_mvs: std::array::from_fn(|_| {
                vec![
                    MotionVector {
                        row: INVALID_MV,
                        col: INVALID_MV,
                    };
                    (mi_cols >> 1) * (mi_rows >> 1)
                ]
            }),
            last_diffwtd_mask: Vec::new(),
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

#[derive(Clone)]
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
    palette_colors_y: [u16; 8],
    palette_colors_u: [u16; 8],
    palette_colors_v: [u16; 8],
    palette_color_map_y: Vec<u8>,
    palette_color_map_uv: Vec<u8>,
    // Inter block state
    is_inter: bool,
    skip_mode: bool,
    seg_id_predicted: bool,
    ref_frame: [i8; 2],
    mv: [MotionVector; 2],
    ref_mv_idx: usize,
    interp_filter: [u8; 2],
    motion_mode: u8,
    compound_type: u8,
    comp_group_idx: u8,
    compound_idx: u8,
    interintra: bool,
    interintra_mode: u8,
    wedge_interintra: bool,
    wedge_index: u8,
    wedge_sign: u8,
    mask_type: u8,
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
            is_inter: false,
            skip_mode: false,
            seg_id_predicted: false,
            ref_frame: [INTRA_FRAME, REF_NONE],
            mv: [MotionVector::ZERO; 2],
            ref_mv_idx: 0,
            interp_filter: [EIGHTTAP; 2],
            motion_mode: SIMPLE,
            compound_type: COMPOUND_AVERAGE,
            comp_group_idx: 0,
            compound_idx: 1,
            interintra: false,
            interintra_mode: II_DC_PRED,
            wedge_interintra: false,
            wedge_index: 0,
            wedge_sign: 0,
            mask_type: 0,
            quant_buf: [0; 1024],
            dequant_buf: [0; 1024],
            residual_buf: [0; 4096],
            cfl_luma_buf: [0; 1024],
        }
    }
}

/// Standalone stateful AV1 Main Profile (8-bit 4:2:0) decoder supporting
/// keyframes, intra-only, switch, show-existing, and inter frames.
#[derive(Debug, Default)]
pub struct Av1Decoder {
    seq: Option<Av1SequenceHeader>,
    refs: RefFrameStore,
}

impl Av1Decoder {
    pub fn new() -> Self {
        Self {
            seq: None,
            refs: RefFrameStore::new(),
        }
    }

    /// Resets reference frame state for seeking or stream flush.
    pub fn reset(&mut self) {
        self.refs.clear();
    }

    /// Returns the active sequence header, if parsed.
    pub fn sequence_header(&self) -> Option<&Av1SequenceHeader> {
        self.seq.as_ref()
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
    /// all displayed decoded frames (`show_frame` or `show_existing_frame`).
    pub fn decode_temporal_unit(&mut self, data: &[u8]) -> Result<Vec<DecodedVideoFrame>, i32> {
        let obus = parse_obus(data)?;
        let mut frames = Vec::new();
        let mut pending_hdr: Option<Av1FrameHeader> = None;
        let mut pending_tiles: Vec<u8> = Vec::new();

        for obu in obus {
            match obu.obu_type {
                OBU_TEMPORAL_DELIMITER | OBU_METADATA | OBU_PADDING => {}
                OBU_SEQUENCE_HEADER => {
                    let new_seq = Av1SequenceHeader::parse(obu.payload)?;
                    self.seq = Some(new_seq);
                    pending_hdr = None;
                    pending_tiles.clear();
                }
                OBU_FRAME_HEADER | OBU_REDUNDANT_FRAME_HEADER => {
                    if obu.obu_type == OBU_REDUNDANT_FRAME_HEADER && pending_hdr.is_some() {
                        continue;
                    }
                    let hdr = {
                        let seq = self.seq.as_ref().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                        Av1FrameHeader::parse_with_refs(seq, obu.payload, &self.refs)?
                    };
                    if hdr.show_existing_frame {
                        if let Some(frame) = self.emit_show_existing(&hdr) {
                            if frames.len() >= MAX_FRAMES_PER_TU {
                                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                            }
                            frames.push(frame);
                        }
                        pending_hdr = None;
                        pending_tiles.clear();
                    } else {
                        pending_hdr = Some(hdr);
                        pending_tiles.clear();
                    }
                }
                OBU_TILE_GROUP => {
                    let Some(hdr) = pending_hdr.as_ref() else {
                        continue;
                    };
                    let num_tiles = hdr.tile_cols * hdr.tile_rows;
                    let (_, _, is_last, body) = parse_tile_group_header(obu.payload, num_tiles)?;
                    if pending_tiles.len().saturating_add(body.len()) > MAX_PENDING_TILE_BYTES {
                        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                    }
                    pending_tiles.extend_from_slice(body);
                    if is_last {
                        let (frame_opt, slot) = {
                            let seq = self.seq.as_ref().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                            decode_frame_tiles(seq, hdr, &self.refs, &pending_tiles)?
                        };
                        if let Some(hdr_clone) = pending_hdr.take() {
                            self.update_reference_frames(&hdr_clone, slot);
                        }
                        if let Some(frame) = frame_opt {
                            if frames.len() >= MAX_FRAMES_PER_TU {
                                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                            }
                            frames.push(frame);
                        }
                        pending_tiles.clear();
                    }
                }
                OBU_FRAME => {
                    let hdr = {
                        let seq = self.seq.as_ref().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                        Av1FrameHeader::parse_with_refs(seq, obu.payload, &self.refs)?
                    };
                    if hdr.show_existing_frame {
                        if let Some(frame) = self.emit_show_existing(&hdr) {
                            if frames.len() >= MAX_FRAMES_PER_TU {
                                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                            }
                            frames.push(frame);
                        }
                    } else {
                        let tile_data = if hdr.header_bytes <= obu.payload.len() {
                            &obu.payload[hdr.header_bytes..]
                        } else {
                            &[]
                        };
                        let num_tiles = hdr.tile_cols * hdr.tile_rows;
                        let (_, _, _, body) = parse_tile_group_header(tile_data, num_tiles)?;
                        let (frame_opt, slot) = {
                            let seq = self.seq.as_ref().ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                            decode_frame_tiles(seq, &hdr, &self.refs, body)?
                        };
                        self.update_reference_frames(&hdr, slot);
                        if let Some(frame) = frame_opt {
                            if frames.len() >= MAX_FRAMES_PER_TU {
                                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                            }
                            frames.push(frame);
                        }
                    }
                    pending_hdr = None;
                    pending_tiles.clear();
                }
                _ => {}
            }
        }
        Ok(frames)
    }

    fn emit_show_existing(&mut self, hdr: &Av1FrameHeader) -> Option<DecodedVideoFrame> {
        let slot_idx = hdr.frame_to_show_map_idx;
        let slot = self.refs.slots[slot_idx].as_ref()?.clone();
        let frame = slot_to_decoded_frame(&slot);
        if slot.frame_type == KEY_FRAME {
            for s in &mut self.refs.slots {
                *s = Some(slot.clone());
            }
        }
        Some(frame)
    }

    fn update_reference_frames(&mut self, hdr: &Av1FrameHeader, slot: RefFrameSlot) {
        let mask = if hdr.frame_type == KEY_FRAME && hdr.show_frame {
            0xFFu8
        } else {
            hdr.refresh_frame_flags
        };
        let boxed = Box::new(slot);
        for i in 0..NUM_REF_FRAMES {
            if (mask & (1 << i)) != 0 {
                self.refs.slots[i] = Some(boxed.clone());
            }
        }
    }

    /// Convenience helper: decodes all displayed frames from an IVF buffer.
    pub fn decode_ivf_all_frames(data: &[u8]) -> Result<Vec<DecodedVideoFrame>, i32> {
        let ivf = parse_ivf_frames(data)?;
        let mut dec = Self::new();
        let mut all = Vec::new();
        for f in ivf.frames {
            all.extend(dec.decode_temporal_unit(&f)?);
        }
        Ok(all)
    }

    /// Convenience helper: decodes all displayed frames from an MP4 (`av01`/`av1C`) buffer.
    pub fn decode_mp4_all_frames(data: &[u8]) -> Result<Vec<DecodedVideoFrame>, i32> {
        let (cfg, samples) = parse_mp4_av1_frames(data)?;
        let mut dec = Self::new();
        if !cfg.config_obus.is_empty() {
            dec.set_config_obus(&cfg.config_obus)?;
        }
        let mut all = Vec::new();
        for s in samples {
            all.extend(dec.decode_temporal_unit(&s)?);
        }
        Ok(all)
    }

    /// Convenience helper: decodes all displayed frames from a WebM (`V_AV1`) buffer.
    pub fn decode_webm_all_frames(data: &[u8]) -> Result<Vec<DecodedVideoFrame>, i32> {
        let (cfg, samples) = parse_webm_av1_frames(data)?;
        let mut dec = Self::new();
        if let Some(c) = cfg {
            if !c.config_obus.is_empty() {
                dec.set_config_obus(&c.config_obus)?;
            }
        }
        let mut all = Vec::new();
        for s in samples {
            all.extend(dec.decode_temporal_unit(&s)?);
        }
        Ok(all)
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

fn slot_to_decoded_frame(slot: &RefFrameSlot) -> DecodedVideoFrame {
    let sy = slot.y_stride;
    let suv = slot.uv_stride;
    let out_w = (slot.upscaled_width as usize).min(sy);
    let out_h = (slot.frame_height as usize).min(slot.y_h);
    let out_cw = ((out_w + 1) >> 1).min(suv);
    let out_ch = ((out_h + 1) >> 1).min(slot.uv_h);
    if slot.bit_depth > 8 {
        let mut y16 = Vec::with_capacity(out_w * out_h);
        let mut u16 = Vec::with_capacity(out_cw * out_ch);
        let mut v16 = Vec::with_capacity(out_cw * out_ch);
        for r in 0..out_h {
            let src = r * sy;
            y16.extend_from_slice(&slot.planes[0][src..src + out_w]);
        }
        for r in 0..out_ch {
            let src = r * suv;
            u16.extend_from_slice(&slot.planes[1][src..src + out_cw]);
            v16.extend_from_slice(&slot.planes[2][src..src + out_cw]);
        }
        return DecodedVideoFrame::from_10bit(
            out_w as u32,
            out_h as u32,
            y16,
            u16,
            v16,
            slot.color_range,
            slot.matrix_coefficients,
        );
    }
    let mut y = Vec::with_capacity(out_w * out_h);
    let mut u = Vec::with_capacity(out_cw * out_ch);
    let mut v = Vec::with_capacity(out_cw * out_ch);
    for r in 0..out_h {
        let src = r * sy;
        for &s in &slot.planes[0][src..src + out_w] {
            y.push(s as u8);
        }
    }
    for r in 0..out_ch {
        let src = r * suv;
        for &s in &slot.planes[1][src..src + out_cw] {
            u.push(s as u8);
        }
        for &s in &slot.planes[2][src..src + out_cw] {
            v.push(s as u8);
        }
    }
    DecodedVideoFrame {
        width: out_w as u32,
        height: out_h as u32,
        y,
        u,
        v,
        full_range: slot.color_range,
        matrix_coefficients: slot.matrix_coefficients,
        bit_depth: 8,
        y16: None,
        u16: None,
        v16: None,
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
        if s > e || e >= num_tiles {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        (s, e)
    } else {
        (0, num_tiles - 1)
    };
    br.byte_align()?;
    let off = br.byte_pos();
    if off > data.len() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let is_last = tg_end + 1 >= num_tiles;
    Ok((tg_start, tg_end, is_last, &data[off..]))
}

fn decode_frame_tiles(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    refs: &RefFrameStore,
    tile_data: &[u8],
) -> Result<(Option<DecodedVideoFrame>, RefFrameSlot), i32> {
    if tile_data.is_empty() {
        return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
    }
    let mut st = FrameState::new(hdr, seq.bit_depth);
    // Load previous segment_ids from primary_ref_frame when available (Section 7.2)
    if hdr.primary_ref_frame < 7 {
        let slot_idx = hdr.ref_frame_idx[hdr.primary_ref_frame] as usize;
        if let Some(slot) = refs.slots[slot_idx].as_ref() {
            if slot.mi_cols == hdr.mi_cols
                && slot.mi_rows == hdr.mi_rows
                && slot.saved_segment_ids.len() == st.prev_segment_ids.len()
            {
                st.prev_segment_ids.copy_from_slice(&slot.saved_segment_ids);
            }
        }
    }
    if !hdr.seg_update_map && hdr.seg_enabled {
        st.segment_ids.copy_from_slice(&st.prev_segment_ids);
    }

    // Setup temporal motion field (Section 7.9)
    if !hdr.frame_is_intra && hdr.use_ref_frame_mvs {
        setup_motion_field(seq, hdr, refs, &mut st);
    }

    let base_cdfs = if hdr.primary_ref_frame < 7 {
        let slot_idx = hdr.ref_frame_idx[hdr.primary_ref_frame] as usize;
        if let Some(s) = refs.slots[slot_idx].as_ref() {
            let mut c = s.saved_cdfs.clone();
            c.reset_counts();
            c
        } else {
            Av1Cdfs::from_defaults(hdr.base_q_idx)
        }
    } else {
        Av1Cdfs::from_defaults(hdr.base_q_idx)
    };
    let mut saved_cdfs = base_cdfs.clone();

    let num_tiles = hdr.tile_cols * hdr.tile_rows;
    let mut pos = 0usize;

    for tile_num in 0..num_tiles {
        let tr = tile_num / hdr.tile_cols;
        let tc = tile_num % hdr.tile_cols;
        let sz = if tile_num + 1 == num_tiles {
            tile_data.len().saturating_sub(pos)
        } else {
            let b = hdr.tile_size_bytes;
            if !(1..=4).contains(&b) || pos.saturating_add(b) > tile_data.len() {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let mut v = 0usize;
            for i in 0..b {
                v |= usize::from(tile_data[pos + i]) << (i * 8);
            }
            pos += b;
            v.checked_add(1).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
        };
        if pos.saturating_add(sz) > tile_data.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let slice = &tile_data[pos..pos + sz];
        pos += sz;

        let mut sym = Av1SymbolDecoder::new(slice, hdr.disable_cdf_update);
        let mut cdfs = base_cdfs.clone();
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
        // Reset segment prediction context for tile
        for c in tctx.mi_col_start..tctx.mi_col_end.min(st.above_seg_pred_ctx.len()) {
            st.above_seg_pred_ctx[c] = false;
        }

        let sb_step = if seq.use_128x128_superblock { 32 } else { 16 };
        let sb_size = if seq.use_128x128_superblock {
            BLOCK_128X128
        } else {
            BLOCK_64X64
        };

        let mut mi_row = tctx.mi_row_start;
        while mi_row < tctx.mi_row_end {
            st.clear_left_context(mi_row, (mi_row + sb_step).min(hdr.mi_rows));
            for r in mi_row..(mi_row + sb_step).min(st.left_seg_pred_ctx.len()) {
                st.left_seg_pred_ctx[r] = false;
            }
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
                    seq, hdr, refs, &mut st, &mut tctx, &mut sym, &mut cdfs, mi_row, mi_col,
                    sb_size,
                );
                mi_col += sb_step;
            }
            mi_row += sb_step;
        }
        sym.exit_symbol()?;
        if !hdr.disable_frame_end_update_cdf && tile_num == hdr.context_update_tile_id {
            saved_cdfs = cdfs;
        }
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

    let (saved_ref_frames, saved_mvs) = compute_saved_mf_mvs(seq, hdr, &st.ref_frames, &st.mvs);
    let slot = RefFrameSlot {
        valid: true,
        frame_type: hdr.frame_type,
        frame_id: hdr.current_frame_id,
        frame_width: hdr.frame_width,
        frame_height: hdr.frame_height,
        upscaled_width: hdr.upscaled_width,
        render_width: hdr.render_width,
        render_height: hdr.render_height,
        mi_cols: hdr.mi_cols,
        mi_rows: hdr.mi_rows,
        y_stride: st.plane_stride(0),
        y_h: st.plane_height(0),
        uv_stride: st.plane_stride(1),
        uv_h: st.plane_height(1),
        planes: st.planes,
        bit_depth: seq.bit_depth,
        order_hint: hdr.order_hint,
        ref_order_hints: hdr.ref_order_hints,
        saved_cdfs,
        saved_gm_params: hdr.gm_params,
        saved_lf_ref_deltas: hdr.loop_filter_ref_deltas,
        saved_lf_mode_deltas: hdr.loop_filter_mode_deltas,
        saved_segment_ids: st.segment_ids,
        saved_seg_feature_enabled: hdr.seg_feature_enabled,
        saved_seg_feature_data: hdr.seg_feature_data,
        saved_ref_frames,
        saved_mvs,
        color_range: seq.color_range,
        matrix_coefficients: seq.matrix_coefficients,
    };

    let frame = if hdr.show_frame {
        Some(slot_to_decoded_frame(&slot))
    } else {
        None
    };

    Ok((frame, slot))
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
    refs: &RefFrameStore,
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
            decode_block(seq, hdr, refs, st, tctx, sym, cdfs, r, c, sub_size);
        }
        PARTITION_HORZ => {
            decode_block(seq, hdr, refs, st, tctx, sym, cdfs, r, c, sub_size);
            if has_rows {
                decode_block(
                    seq,
                    hdr,
                    refs,
                    st,
                    tctx,
                    sym,
                    cdfs,
                    r + half_block,
                    c,
                    sub_size,
                );
            }
        }
        PARTITION_VERT => {
            decode_block(seq, hdr, refs, st, tctx, sym, cdfs, r, c, sub_size);
            if has_cols {
                decode_block(
                    seq,
                    hdr,
                    refs,
                    st,
                    tctx,
                    sym,
                    cdfs,
                    r,
                    c + half_block,
                    sub_size,
                );
            }
        }
        PARTITION_SPLIT => {
            decode_partition(seq, hdr, refs, st, tctx, sym, cdfs, r, c, sub_size);
            decode_partition(
                seq,
                hdr,
                refs,
                st,
                tctx,
                sym,
                cdfs,
                r,
                c + half_block,
                sub_size,
            );
            decode_partition(
                seq,
                hdr,
                refs,
                st,
                tctx,
                sym,
                cdfs,
                r + half_block,
                c,
                sub_size,
            );
            decode_partition(
                seq,
                hdr,
                refs,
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
            decode_block(seq, hdr, refs, st, tctx, sym, cdfs, r, c, split_size);
            decode_block(
                seq,
                hdr,
                refs,
                st,
                tctx,
                sym,
                cdfs,
                r,
                c + half_block,
                split_size,
            );
            decode_block(
                seq,
                hdr,
                refs,
                st,
                tctx,
                sym,
                cdfs,
                r + half_block,
                c,
                sub_size,
            );
        }
        PARTITION_HORZ_B => {
            decode_block(seq, hdr, refs, st, tctx, sym, cdfs, r, c, sub_size);
            decode_block(
                seq,
                hdr,
                refs,
                st,
                tctx,
                sym,
                cdfs,
                r + half_block,
                c,
                split_size,
            );
            decode_block(
                seq,
                hdr,
                refs,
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
            decode_block(seq, hdr, refs, st, tctx, sym, cdfs, r, c, split_size);
            decode_block(
                seq,
                hdr,
                refs,
                st,
                tctx,
                sym,
                cdfs,
                r + half_block,
                c,
                split_size,
            );
            decode_block(
                seq,
                hdr,
                refs,
                st,
                tctx,
                sym,
                cdfs,
                r,
                c + half_block,
                sub_size,
            );
        }
        PARTITION_VERT_B => {
            decode_block(seq, hdr, refs, st, tctx, sym, cdfs, r, c, sub_size);
            decode_block(
                seq,
                hdr,
                refs,
                st,
                tctx,
                sym,
                cdfs,
                r,
                c + half_block,
                split_size,
            );
            decode_block(
                seq,
                hdr,
                refs,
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
                    refs,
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
                    refs,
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
    refs: &RefFrameStore,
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
    let bw = bw4 * 4;
    let bh = bh4 * 4;
    tctx.mi_row = mi_row;
    tctx.mi_col = mi_col;
    tctx.mi_size = mi_size;
    tctx.avail_u = mi_row > tctx.mi_row_start;
    tctx.avail_l = mi_col > tctx.mi_col_start;
    tctx.is_inter = false;
    tctx.skip_mode = false;
    tctx.seg_id_predicted = false;
    tctx.ref_frame = [INTRA_FRAME, REF_NONE];
    tctx.mv = [MotionVector::ZERO; 2];
    tctx.interp_filter = [EIGHTTAP; 2];
    tctx.motion_mode = SIMPLE;
    tctx.compound_type = COMPOUND_AVERAGE;
    tctx.interintra = false;
    tctx.wedge_interintra = false;

    // 1. segment_id, skip_mode, skip (Section 5.11.5 / 5.11.10)
    if hdr.frame_is_intra {
        tctx.segment_id = if hdr.seg_enabled && hdr.seg_update_map && hdr.seg_id_pre_skip {
            read_segment_id(hdr, st, tctx, sym, cdfs)
        } else {
            0
        };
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
    } else {
        read_inter_segment_id(hdr, st, tctx, sym, cdfs, true);
        tctx.skip_mode = read_skip_mode(hdr, st, tctx, sym, cdfs);
        tctx.skip = if tctx.skip_mode
            || (hdr.seg_enabled && hdr.seg_feature_enabled[tctx.segment_id][SEG_LVL_SKIP])
        {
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
        if !hdr.seg_id_pre_skip {
            read_inter_segment_id(hdr, st, tctx, sym, cdfs, false);
        }
        if hdr.seg_enabled && hdr.seg_update_map && hdr.seg_temporal_update {
            for i in 0..bw4 {
                if mi_col + i < st.above_seg_pred_ctx.len() {
                    st.above_seg_pred_ctx[mi_col + i] = tctx.seg_id_predicted;
                }
            }
            for i in 0..bh4 {
                if mi_row + i < st.left_seg_pred_ctx.len() {
                    st.left_seg_pred_ctx[mi_row + i] = tctx.seg_id_predicted;
                }
            }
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

    // 6. mode_info() (intra_frame_mode_info / inter_frame_mode_info)
    let mut is_palette_y = false;
    let mut is_palette_uv = false;
    tctx.use_filter_intra = false;
    tctx.filter_intra_mode = 0;
    tctx.angle_delta_y = 0;
    tctx.angle_delta_uv = 0;
    tctx.cfl_alpha_u = 0;
    tctx.cfl_alpha_v = 0;
    tctx.palette_size_y = 0;
    tctx.palette_size_uv = 0;

    if !hdr.frame_is_intra {
        tctx.is_inter = read_is_inter(hdr, st, tctx, sym, cdfs);
    }

    if tctx.is_inter {
        let _ = read_inter_block_mode_info(seq, hdr, st, tctx, sym, cdfs);
    } else {
        tctx.ref_frame = [INTRA_FRAME, REF_NONE];
        tctx.mv = [MotionVector::ZERO; 2];
        tctx.motion_mode = SIMPLE;
        tctx.interintra = false;
        tctx.wedge_interintra = false;
        tctx.skip_mode = false;
        tctx.compound_type = COMPOUND_AVERAGE;
        tctx.comp_group_idx = 0;
        tctx.compound_idx = 1;
        tctx.interp_filter = [EIGHTTAP; 2];
        if hdr.frame_is_intra {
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
        } else {
            let sg = SIZE_GROUP[mi_size];
            tctx.y_mode = sym.read_symbol(&mut cdfs.y_mode[sg]) as u8;
        }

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
        if seq.enable_filter_intra
            && tctx.y_mode == DC_PRED
            && !is_palette_y
            && bw <= 32
            && bh <= 32
        {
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
    }

    // 7. read_block_tx_size() (AFTER mode_info() and palette_tokens()!)
    let max_rect_tx = MAX_TX_SIZE_RECT[mi_size];
    let use_var_tx = hdr.tx_mode == TX_MODE_SELECT
        && !tctx.lossless
        && tctx.is_inter
        && !tctx.skip
        && mi_size > BLOCK_4X4;
    if use_var_tx {
        let mut r_tx = max_rect_tx;
        while TX_WIDTH[r_tx] > 64 || TX_HEIGHT[r_tx] > 64 {
            r_tx = SPLIT_TX_SIZE[r_tx];
        }
        tctx.tx_size = r_tx;
        let tw4 = TX_WIDTH[r_tx] >> 2;
        let th4 = TX_HEIGHT[r_tx] >> 2;
        let mut y4 = 0usize;
        while y4 < bh4 && mi_row + y4 < hdr.mi_rows {
            let mut x4 = 0usize;
            while x4 < bw4 && mi_col + x4 < hdr.mi_cols {
                read_var_tx_size(hdr, st, tctx, sym, cdfs, mi_row + y4, mi_col + x4, r_tx, 0);
                x4 += tw4;
            }
            y4 += th4;
        }
    } else if tctx.lossless {
        tctx.tx_size = TX_4X4;
    } else if !tctx.is_inter && mi_size > BLOCK_4X4 && hdr.tx_mode == TX_MODE_SELECT {
        tctx.tx_size = read_tx_size_intra(st, tctx, sym, cdfs, max_rect_tx, mi_size);
    } else {
        tctx.tx_size = max_rect_tx;
    }
    // Store per-MI metadata
    let qidx = hdr.get_qindex(false, tctx.segment_id, tctx.current_qindex);
    let lf = compute_block_lf_levels_full(
        hdr,
        tctx.segment_id,
        &tctx.delta_lf,
        tctx.ref_frame[0],
        tctx.y_mode,
    );
    let end_r = (mi_row + bh4).min(hdr.mi_rows);
    let end_c = (mi_col + bw4).min(hdr.mi_cols);
    for r in mi_row..end_r {
        for c in mi_col..end_c {
            let idx = st.mi_idx(r, c);
            st.mi_sizes[idx] = mi_size as u8;
            st.skips[idx] = tctx.skip;
            st.skip_modes[idx] = tctx.skip_mode;
            st.is_inters[idx] = tctx.is_inter;
            st.ref_frames[idx] = tctx.ref_frame;
            st.mvs[idx] = tctx.mv;
            st.interp_filters[idx] = tctx.interp_filter;
            st.comp_group_idxs[idx] = tctx.comp_group_idx;
            st.compound_idxs[idx] = tctx.compound_idx;
            st.segment_ids[idx] = tctx.segment_id as u8;
            st.y_modes[idx] = tctx.y_mode;
            st.uv_modes[idx] = if has_chroma && !tctx.is_inter {
                tctx.uv_mode
            } else {
                st.uv_modes[idx]
            };
            if !use_var_tx {
                st.tx_sizes[idx] = tctx.tx_size as u8;
                st.inter_tx_sizes[idx] = tctx.tx_size as u8;
                st.lf_tx_sizes[0][idx] = tctx.tx_size as u8;
            } else {
                st.tx_sizes[idx] = st.inter_tx_sizes[idx];
                st.lf_tx_sizes[0][idx] = st.inter_tx_sizes[idx];
            }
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
    if tctx.is_inter {
        // Inter prediction first (for Y, and U/V if has_chroma)
        if tctx.interintra {
            let im = match tctx.interintra_mode {
                II_V_PRED => V_PRED,
                II_H_PRED => H_PRED,
                II_SMOOTH_PRED => SMOOTH_PRED,
                _ => DC_PRED,
            };
            predict_intra_block(
                seq,
                hdr,
                st,
                tctx,
                0,
                mi_row * 4,
                mi_col * 4,
                bw,
                bh,
                im,
                0,
                false,
                0,
            );
            if has_chroma {
                let cw = (bw >> 1).max(4);
                let ch = (bh >> 1).max(4);
                let cx = (mi_col >> 1) * 4;
                let cy = (mi_row >> 1) * 4;
                for p in 1..3 {
                    predict_intra_block(seq, hdr, st, tctx, p, cy, cx, cw, ch, im, 0, false, 0);
                }
            }
        }
        predict_inter_block(seq, hdr, refs, st, tctx, 0, mi_col * 4, mi_row * 4, bw, bh);
        if has_chroma {
            let cw = (bw >> 1).max(4);
            let ch = (bh >> 1).max(4);
            let cx = (mi_col >> 1) * 4;
            let cy = (mi_row >> 1) * 4;
            let (mut pred_w, mut pred_h) = (bw >> 1, bh >> 1);
            let mut cand_r0 = mi_row & !1;
            let mut cand_c0 = mi_col & !1;
            let mut some_intra = false;
            if pred_w < cw || pred_h < ch {
                let c_nw = (cw >> 2) << 1;
                let c_nh = (ch >> 2) << 1;
                for rr in 0..c_nh {
                    for cc in 0..c_nw {
                        let r = (cand_r0 + rr).min(hdr.mi_rows - 1);
                        let c = (cand_c0 + cc).min(hdr.mi_cols - 1);
                        if st.ref_frames[st.mi_idx(r, c)][0] <= INTRA_FRAME {
                            some_intra = true;
                        }
                    }
                }
                if some_intra {
                    pred_w = cw;
                    pred_h = ch;
                    cand_r0 = mi_row;
                    cand_c0 = mi_col;
                }
            } else {
                cand_r0 = mi_row;
                cand_c0 = mi_col;
            }
            for p in 1..3 {
                let mut r_off = 0usize;
                let mut y = 0usize;
                while y < ch {
                    let mut c_off = 0usize;
                    let mut x = 0usize;
                    while x < cw {
                        let cr = (cand_r0 + r_off).min(hdr.mi_rows - 1);
                        let cc = (cand_c0 + c_off).min(hdr.mi_cols - 1);
                        if cr == mi_row && cc == mi_col && pred_w == cw && pred_h == ch {
                            predict_inter_block(
                                seq,
                                hdr,
                                refs,
                                st,
                                tctx,
                                p,
                                cx + x,
                                cy + y,
                                pred_w,
                                pred_h,
                            );
                        } else {
                            let idx = st.mi_idx(cr, cc);
                            let mut sub_ctx = (*tctx).clone();
                            sub_ctx.ref_frame = st.ref_frames[idx];
                            sub_ctx.mv = st.mvs[idx];
                            sub_ctx.y_mode = st.y_modes[idx];
                            sub_ctx.interp_filter = st.interp_filters[idx];
                            sub_ctx.motion_mode = SIMPLE;
                            sub_ctx.interintra = false;
                            sub_ctx.mi_row = cr;
                            sub_ctx.mi_col = cc;
                            predict_inter_block(
                                seq,
                                hdr,
                                refs,
                                st,
                                &sub_ctx,
                                p,
                                cx + x,
                                cy + y,
                                pred_w,
                                pred_h,
                            );
                        }
                        c_off += 1;
                        x += pred_w;
                    }
                    r_off += 1;
                    y += pred_h;
                }
            }
        }
        // Decode luma residuals using exact AV1 Spec Section 5.11.37 transform_tree()
        if use_var_tx {
            let mut r_tx = max_rect_tx;
            while TX_WIDTH[r_tx] > 64 || TX_HEIGHT[r_tx] > 64 {
                r_tx = SPLIT_TX_SIZE[r_tx];
            }
            let chunk_w = TX_WIDTH[r_tx];
            let chunk_h = TX_HEIGHT[r_tx];
            let mut cy = 0usize;
            while cy < bh && mi_row * 4 + cy < hdr.mi_rows * 4 {
                let mut cx = 0usize;
                while cx < bw && mi_col * 4 + cx < hdr.mi_cols * 4 {
                    transform_tree(
                        seq,
                        hdr,
                        st,
                        tctx,
                        sym,
                        cdfs,
                        mi_col * 4 + cx,
                        mi_row * 4 + cy,
                        chunk_w.min(bw - cx),
                        chunk_h.min(bh - cy),
                        has_chroma,
                        mi_row,
                        mi_col,
                    );
                    cx += chunk_w;
                }
                cy += chunk_h;
            }
        } else {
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
                        false,
                    );
                    x4 += tx_w4;
                }
                y4 += tx_h4;
            }
        }
    } else {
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
        if !tctx.is_inter && tctx.uv_mode == UV_CFL_PRED {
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

fn get_above_tx_width(st: &FrameState, tctx: &TileCtx, row: usize, col: usize) -> usize {
    if row == tctx.mi_row {
        if !tctx.avail_u {
            return 64;
        }
        let idx = st.mi_idx(row - 1, col);
        if st.skips[idx] && st.is_inters[idx] {
            return NUM_4X4_W[st.mi_sizes[idx] as usize] * 4;
        }
    }
    if row == 0 {
        return 64;
    }
    TX_WIDTH[st.inter_tx_sizes[st.mi_idx(row - 1, col)] as usize]
}

fn get_left_tx_height(st: &FrameState, tctx: &TileCtx, row: usize, col: usize) -> usize {
    if col == tctx.mi_col {
        if !tctx.avail_l {
            return 64;
        }
        let idx = st.mi_idx(row, col - 1);
        if st.skips[idx] && st.is_inters[idx] {
            return NUM_4X4_H[st.mi_sizes[idx] as usize] * 4;
        }
    }
    if col == 0 {
        return 64;
    }
    TX_HEIGHT[st.inter_tx_sizes[st.mi_idx(row, col - 1)] as usize]
}

#[allow(clippy::too_many_arguments)]
fn transform_tree(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &mut FrameState,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    start_x: usize,
    start_y: usize,
    w: usize,
    h: usize,
    has_chroma: bool,
    blk_mi_row: usize,
    blk_mi_col: usize,
) {
    let max_x = hdr.mi_cols * 4;
    let max_y = hdr.mi_rows * 4;
    if start_x >= max_x || start_y >= max_y {
        return;
    }
    let row = start_y >> 2;
    let col = start_x >> 2;
    let luma_tx_sz = st.inter_tx_sizes[st.mi_idx(row, col)] as usize;
    let luma_w = TX_WIDTH[luma_tx_sz];
    let luma_h = TX_HEIGHT[luma_tx_sz];
    if w <= luma_w && h <= luma_h {
        reconstruct_tx_block(
            seq,
            hdr,
            st,
            tctx,
            sym,
            cdfs,
            0,
            row,
            col,
            luma_tx_sz,
            has_chroma,
            row == blk_mi_row && col == blk_mi_col,
            false,
        );
    } else if w > h {
        transform_tree(
            seq,
            hdr,
            st,
            tctx,
            sym,
            cdfs,
            start_x,
            start_y,
            w / 2,
            h,
            has_chroma,
            blk_mi_row,
            blk_mi_col,
        );
        transform_tree(
            seq,
            hdr,
            st,
            tctx,
            sym,
            cdfs,
            start_x + w / 2,
            start_y,
            w / 2,
            h,
            has_chroma,
            blk_mi_row,
            blk_mi_col,
        );
    } else if w < h {
        transform_tree(
            seq,
            hdr,
            st,
            tctx,
            sym,
            cdfs,
            start_x,
            start_y,
            w,
            h / 2,
            has_chroma,
            blk_mi_row,
            blk_mi_col,
        );
        transform_tree(
            seq,
            hdr,
            st,
            tctx,
            sym,
            cdfs,
            start_x,
            start_y + h / 2,
            w,
            h / 2,
            has_chroma,
            blk_mi_row,
            blk_mi_col,
        );
    } else {
        transform_tree(
            seq,
            hdr,
            st,
            tctx,
            sym,
            cdfs,
            start_x,
            start_y,
            w / 2,
            h / 2,
            has_chroma,
            blk_mi_row,
            blk_mi_col,
        );
        transform_tree(
            seq,
            hdr,
            st,
            tctx,
            sym,
            cdfs,
            start_x + w / 2,
            start_y,
            w / 2,
            h / 2,
            has_chroma,
            blk_mi_row,
            blk_mi_col,
        );
        transform_tree(
            seq,
            hdr,
            st,
            tctx,
            sym,
            cdfs,
            start_x,
            start_y + h / 2,
            w / 2,
            h / 2,
            has_chroma,
            blk_mi_row,
            blk_mi_col,
        );
        transform_tree(
            seq,
            hdr,
            st,
            tctx,
            sym,
            cdfs,
            start_x + w / 2,
            start_y + h / 2,
            w / 2,
            h / 2,
            has_chroma,
            blk_mi_row,
            blk_mi_col,
        );
    }
}

fn read_var_tx_size(
    hdr: &Av1FrameHeader,
    st: &mut FrameState,
    tctx: &TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    row: usize,
    col: usize,
    tx_sz: usize,
    depth: usize,
) {
    if row >= hdr.mi_rows || col >= hdr.mi_cols {
        return;
    }
    let split = if tx_sz == TX_4X4 || depth >= 2 {
        false
    } else {
        let above = usize::from(get_above_tx_width(st, tctx, row, col) < TX_WIDTH[tx_sz]);
        let left = usize::from(get_left_tx_height(st, tctx, row, col) < TX_HEIGHT[tx_sz]);
        let bw = NUM_4X4_W[tctx.mi_size] * 4;
        let bh = NUM_4X4_H[tctx.mi_size] * 4;
        let size = 64usize.min(bw.max(bh));
        let max_tx_sz = find_tx_size(size, size);
        let tx_sz_sqr_up = TX_SIZE_SQR_UP[tx_sz];
        let s_ctx = (usize::from(tx_sz_sqr_up != max_tx_sz) * 3
            + 4usize.saturating_sub(max_tx_sz) * 6
            + above
            + left)
            .min(20);
        sym.read_symbol(&mut cdfs.txfm_split[s_ctx]) != 0
    };
    let w4 = TX_WIDTH[tx_sz] >> 2;
    let h4 = TX_HEIGHT[tx_sz] >> 2;
    if split {
        let sub_tx = SPLIT_TX_SIZE[tx_sz];
        let step_w = TX_WIDTH[sub_tx] >> 2;
        let step_h = TX_HEIGHT[sub_tx] >> 2;
        let mut i = 0usize;
        while i < h4 {
            let mut j = 0usize;
            while j < w4 {
                read_var_tx_size(
                    hdr,
                    st,
                    tctx,
                    sym,
                    cdfs,
                    row + i,
                    col + j,
                    sub_tx,
                    depth + 1,
                );
                j += step_w;
            }
            i += step_h;
        }
    } else {
        for i in 0..h4 {
            for j in 0..w4 {
                if row + i < hdr.mi_rows && col + j < hdr.mi_cols {
                    let idx = st.mi_idx(row + i, col + j);
                    st.inter_tx_sizes[idx] = tx_sz as u8;
                }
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
    let above_w = if tctx.avail_u && st.is_inters[st.mi_idx(tctx.mi_row - 1, tctx.mi_col)] {
        NUM_4X4_W[st.mi_sizes[st.mi_idx(tctx.mi_row - 1, tctx.mi_col)] as usize] * 4
    } else if tctx.avail_u {
        get_above_tx_width(st, tctx, tctx.mi_row, tctx.mi_col)
    } else {
        0
    };
    let left_h = if tctx.avail_l && st.is_inters[st.mi_idx(tctx.mi_row, tctx.mi_col - 1)] {
        NUM_4X4_H[st.mi_sizes[st.mi_idx(tctx.mi_row, tctx.mi_col - 1)] as usize] * 4
    } else if tctx.avail_l {
        get_left_tx_height(st, tctx, tctx.mi_row, tctx.mi_col)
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

fn get_palette_cache(st: &FrameState, tctx: &TileCtx, plane: usize) -> (Vec<u16>, usize) {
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
            [0u16; 8]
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
            [0u16; 8]
        },
    );
    let mut cache = Vec::with_capacity(above_n + left_n);
    let mut push_unique = |v: u16| {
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
    let bd = st.bit_depth;
    let max_val = (1u32 << bd) - 1;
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
        tctx.palette_colors_y[idx] = sym.read_literal(u32::from(bd)) as u16;
        idx += 1;
    }
    if idx < n {
        let mut palette_bits = u32::from(bd - 3) + sym.read_literal(2);
        while idx < n {
            let delta = sym.read_literal(palette_bits) + 1;
            let val = clip1(i32::from(tctx.palette_colors_y[idx - 1]) + delta as i32, bd);
            tctx.palette_colors_y[idx] = val;
            let range = max_val.saturating_sub(u32::from(val));
            palette_bits = palette_bits.min(ceil_log2(range.max(1)));
            idx += 1;
        }
    }
    tctx.palette_colors_y[..n].sort_unstable();
}

fn read_palette_colors_uv(st: &FrameState, tctx: &mut TileCtx, sym: &mut Av1SymbolDecoder<'_>) {
    let bd = st.bit_depth;
    let modulo = 1i32 << bd;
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
        tctx.palette_colors_u[idx] = sym.read_literal(u32::from(bd)) as u16;
        idx += 1;
    }
    if idx < n {
        let mut palette_bits = u32::from(bd - 3) + sym.read_literal(2);
        while idx < n {
            let delta = sym.read_literal(palette_bits);
            let val = clip1(i32::from(tctx.palette_colors_u[idx - 1]) + delta as i32, bd);
            tctx.palette_colors_u[idx] = val;
            let range = (modulo as u32).saturating_sub(u32::from(val));
            palette_bits = palette_bits.min(ceil_log2(range.max(1)));
            idx += 1;
        }
    }
    tctx.palette_colors_u[..n].sort_unstable();
    // V plane
    let delta_encode = sym.read_bool() != 0;
    if delta_encode {
        let palette_bits = u32::from(bd - 4) + sym.read_literal(2);
        tctx.palette_colors_v[0] = sym.read_literal(u32::from(bd)) as u16;
        for i in 1..n {
            let mut delta = sym.read_literal(palette_bits) as i32;
            if delta != 0 && sym.read_bool() != 0 {
                delta = -delta;
            }
            let mut val = i32::from(tctx.palette_colors_v[i - 1]) + delta;
            if val < 0 {
                val += modulo;
            }
            if val >= modulo {
                val -= modulo;
            }
            tctx.palette_colors_v[i] = clip1(val, bd);
        }
    } else {
        for i in 0..n {
            tctx.palette_colors_v[i] = sym.read_literal(u32::from(bd)) as u16;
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

    // 1. Intra prediction (fills st.planes[plane][py..py+h, px..px+w]) for intra blocks only
    if tctx.is_inter {
        // Inter prediction already populated st.planes[plane]
    } else if is_palette {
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
                *dst = clip1(i32::from(*dst) + scaled, st.bit_depth);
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
    let dc_q = hdr.get_dc_quant(plane, qindex, st.bit_depth);
    let ac_q = hdr.get_ac_quant(plane, qindex, st.bit_depth);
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

fn get_tx_set(hdr: &Av1FrameHeader, tctx: &TileCtx, tx_sz: usize) -> u8 {
    let tx_sqr = TX_SIZE_SQR[tx_sz];
    let tx_sqr_up = TX_SIZE_SQR_UP[tx_sz];
    if tx_sqr_up > TX_32X32 {
        return TX_SET_DCTONLY;
    }
    if tctx.is_inter {
        if hdr.reduced_tx_set || tx_sqr_up == TX_32X32 {
            TX_SET_INTER_3
        } else if tx_sqr == TX_16X16 {
            TX_SET_INTER_2
        } else {
            TX_SET_INTER_1
        }
    } else if tx_sqr_up == TX_32X32 {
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
    let tx_set = get_tx_set(hdr, tctx, tx_sz);
    if plane == 0 {
        return st.tx_types[st.mi_idx(y4, x4)];
    }
    if tctx.is_inter {
        let tx_idx = (y4 << 1).max(tctx.mi_row).min(hdr.mi_rows - 1);
        let cx_idx = (x4 << 1).max(tctx.mi_col).min(hdr.mi_cols - 1);
        let t = st.tx_types[st.mi_idx(tx_idx, cx_idx)];
        let iset = (tx_set.saturating_sub(TX_SET_INTER_1)) as usize;
        if iset < 3 && TX_TYPE_IN_SET_INTER[iset + 1][t as usize] != 0 {
            t
        } else {
            DCT_DCT
        }
    } else {
        let t = MODE_TO_TXFM[tctx.uv_mode as usize];
        if TX_TYPE_IN_SET_INTRA[tx_set as usize][t as usize] == 0 {
            DCT_DCT
        } else {
            t
        }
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
        let set = get_tx_set(hdr, tctx, tx_sz);
        let qidx = hdr.get_qindex(true, tctx.segment_id, tctx.current_qindex);
        let tx_type = if set > 0 && qidx > 0 {
            if tctx.is_inter {
                let sqr = TX_SIZE_SQR[tx_sz];
                if set == TX_SET_INTER_1 {
                    let s = sym.read_symbol(&mut cdfs.inter_tx_type_set1[sqr.min(1)]);
                    TX_TYPE_INTER_INV_SET1[s]
                } else if set == TX_SET_INTER_2 {
                    let s = sym.read_symbol(&mut cdfs.inter_tx_type_set2);
                    TX_TYPE_INTER_INV_SET2[s]
                } else {
                    let s = sym.read_symbol(&mut cdfs.inter_tx_type_set3[sqr.min(3)]);
                    TX_TYPE_INTER_INV_SET3[s]
                }
            } else {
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
    let _ = ();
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
        cul_level = cul_level.saturating_add(level);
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
    let _ = ();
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
            mag += q[((rr as usize) << bwl) + cc as usize].abs().min(16);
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
    let bd = seq.bit_depth;
    let mid = 1u16 << (bd - 1);
    let mut above = [mid - 1; 130]; // index 0 = top-left (-1), 1..=w+h = above
    let mut left = [mid + 1; 130]; // index 0 = top-left (-1), 1..=w+h = left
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
        mid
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
                            clip1(round2_signed(pr, 4), bd);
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
                ((sum + (n >> 1)) / n) as u16
            } else if have_top {
                let sum: u32 = above[1..=w].iter().map(|&v| u32::from(v)).sum();
                ((sum + (w as u32 >> 1)) / w as u32) as u16
            } else if have_left {
                let sum: u32 = left[1..=h].iter().map(|&v| u32::from(v)).sum();
                ((sum + (h as u32 >> 1)) / h as u32) as u16
            } else {
                mid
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
                    st.planes[plane][(py + r) * stride + px + c] = clip1((sm + 256) >> 9, bd);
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
                    st.planes[plane][(py + r) * stride + px + c] = clip1((sm + 128) >> 8, bd);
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
                    st.planes[plane][(py + r) * stride + px + c] = clip1((sm + 128) >> 8, bd);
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
            let mut up_above = [0u16; 260];
            let mut up_left = [0u16; 260];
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
                if (91..180).contains(&p_angle) && (w + h) >= 24 {
                    let corner = clip1(
                        round2(
                            i32::from(left_f[1]) * 5
                                + i32::from(above_f[0]) * 6
                                + i32::from(above_f[1]) * 5,
                            4,
                        ),
                        bd,
                    );
                    above_f[0] = corner;
                    left_f[0] = corner;
                }
                if have_top {
                    let s = filter_edge_strength(w + h, p_angle, true, filter_type);
                    let num_px =
                        (w.min(max_x + 1 - px) + if p_angle < 90 { h } else { 0 } + 1).min(129);
                    if s > 0 {
                        filter_edge(&mut above_f, num_px, s, bd);
                    }
                }
                if have_left {
                    let sl = filter_edge_strength(w + h, p_angle, false, filter_type);
                    let num_px =
                        (h.min(max_y + 1 - py) + if p_angle > 180 { w } else { 0 } + 1).min(129);
                    if sl > 0 {
                        filter_edge(&mut left_f, num_px, sl, bd);
                    }
                }
            }
            if upsample_above {
                let num_px = (w + if p_angle < 90 { h } else { 0 }).min(128);
                upsample_edge(&above_f, &mut up_above, num_px, bd);
            }
            if upsample_left {
                let num_px = (h + if p_angle > 180 { w } else { 0 }).min(128);
                upsample_edge(&left_f, &mut up_left, num_px, bd);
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
                        st.planes[plane][(py + r) * stride + px + c] = clip1(val, bd);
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
                        st.planes[plane][(py + r) * stride + px + c] = clip1(val, bd);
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
                        st.planes[plane][(py + r) * stride + px + c] = clip1(val, bd);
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
    if !(1..40).contains(&d) {
        false
    } else if filter_type == 0 {
        blk_wh <= 16
    } else {
        blk_wh <= 8
    }
}

fn filter_edge(edge: &mut [u16; 130], sz: usize, strength: u32, bit_depth: u8) {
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
        edge[i] = clip1((s + 8) >> 4, bit_depth);
    }
}

fn upsample_edge(src: &[u16; 130], dst: &mut [u16; 260], num_px: usize, bit_depth: u8) {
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
        dst[2 * i + 1] = clip1(round2(s, 4), bit_depth); // buf[2*i - 1]
        dst[2 * i + 2] = dup[i + 2] as u16; // buf[2*i]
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

    let bd = st.bit_depth;
    let max_coeff = (1i32 << (bd + 7)) - 1;
    let min_coeff = -(1i32 << (bd + 7));
    for i in 0..th {
        for j in 0..tw {
            let q = if i == 0 && j == 0 { dc_q } else { ac_q };
            let dq = i64::from(tctx.quant_buf[i * tw + j]) * i64::from(q);
            let sign = if dq < 0 { -1i32 } else { 1i32 };
            let dq2 = sign * (((dq.abs() & 0xFF_FFFF) / i64::from(dq_denom)) as i32);
            tctx.dequant_buf[i * tw + j] = clip3(min_coeff, max_coeff, dq2);
        }
    }

    let row_shift = if lossless {
        0
    } else {
        TRANSFORM_ROW_SHIFT[tx_sz]
    };
    let col_shift = if lossless { 0 } else { 4 };
    let row_clamp = u32::from(bd) + 8;
    let col_clamp = u32::from(bd) + 8;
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
            tctx.residual_buf[i * w + j] = clip3(min_coeff, max_coeff, r);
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
            *dst = clip1(i32::from(*dst) + tctx.residual_buf[i * w + j], bd);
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
                    let lx = col * 4;
                    let ly = row * 4;
                    let on_screen = lx < hdr.frame_width as usize
                        && ly < hdr.frame_height as usize
                        && !(is_vert && lx == 0)
                        && !(!is_vert && ly == 0);
                    if on_screen {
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
                        // AV1 Spec Section 7.14.2: isBlockEdge, isTxEdge, applyFilter
                        let plane_sz =
                            get_plane_residual_size(st.mi_sizes[cur_idx] as usize, plane);
                        let is_block_edge = if is_vert {
                            edge_coord % (NUM_4X4_W[plane_sz] * 4) == 0
                        } else {
                            edge_coord % (NUM_4X4_H[plane_sz] * 4) == 0
                        };
                        let is_tx_edge = edge_coord % tx_len_cur == 0;
                        let is_intra = st.ref_frames[cur_idx][0] <= INTRA_FRAME;
                        let apply_filter =
                            is_tx_edge && (is_block_edge || !st.skips[cur_idx] || is_intra);
                        if apply_filter {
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
                                                st.bit_depth,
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
                                            st.bit_depth,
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
    plane: &mut [u16],
    center: usize,
    step: usize,
    filter_len: usize,
    limit: i32,
    blimit: i32,
    thresh: i32,
    coord: usize,
    max_coord: usize,
    bit_depth: u8,
) {
    let shift = u32::from(bit_depth - 8);
    let limit = limit << shift;
    let blimit = blimit << shift;
    let thresh = thresh << shift;
    let flat_thr = 1i32 << shift;
    let half = 1i32 << (bit_depth - 1);
    let min_s = -half;
    let max_s = half - 1;
    let get = |p: &[u16], off: isize| -> i32 {
        let idx = center as isize + off * step as isize;
        i32::from(p[idx as usize])
    };
    let set = |p: &mut [u16], off: isize, v: i32| {
        let idx = center as isize + off * step as isize;
        p[idx as usize] = clip1(v, bit_depth);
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
        let mut fm = (p1 - p0).abs() <= flat_thr
            && (q1 - q0).abs() <= flat_thr
            && (p2 - p0).abs() <= flat_thr
            && (q2 - q0).abs() <= flat_thr;
        if is_luma {
            if coord >= 4 && coord + 4 <= max_coord {
                let p3 = get(plane, -4);
                let q3 = get(plane, 3);
                fm = fm && (p3 - p0).abs() <= flat_thr && (q3 - q0).abs() <= flat_thr;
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
            (p6 - p0).abs() <= flat_thr
                && (p5 - p0).abs() <= flat_thr
                && (p4 - p0).abs() <= flat_thr
                && (q4 - q0).abs() <= flat_thr
                && (q5 - q0).abs() <= flat_thr
                && (q6 - q0).abs() <= flat_thr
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
    let ps1 = p1 - half;
    let ps0 = p0 - half;
    let qs0 = q0 - half;
    let qs1 = q1 - half;
    let mut filter = if hev {
        clip3(min_s, max_s, ps1 - qs1)
    } else {
        0
    };
    filter = clip3(min_s, max_s, filter + 3 * (qs0 - ps0));
    let filter1 = clip3(min_s, max_s, filter + 4) >> 3;
    let filter2 = clip3(min_s, max_s, filter + 3) >> 3;
    set(plane, -1, clip3(min_s, max_s, ps0 + filter2) + half);
    set(plane, 0, clip3(min_s, max_s, qs0 - filter1) + half);
    if !hev {
        let f = round2(filter1, 1);
        set(plane, -2, clip3(min_s, max_s, ps1 + f) + half);
        set(plane, 1, clip3(min_s, max_s, qs1 - f) + half);
    }
}

// ---- In-loop CDEF (Section 7.15) ----
fn apply_cdef(hdr: &Av1FrameHeader, st: &mut FrameState) {
    let bd = st.bit_depth;
    let coeff_shift = u32::from(bd - 8);
    let damping = hdr.cdef_damping as i32 + coeff_shift as i32;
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
            let y_pri = hdr.cdef_y_pri_strength[idx] << coeff_shift;
            let y_sec = hdr.cdef_y_sec_strength[idx] << coeff_shift;
            let uv_pri = hdr.cdef_uv_pri_strength[idx] << coeff_shift;
            let uv_sec = hdr.cdef_uv_sec_strength[idx] << coeff_shift;
            if y_pri == 0 && y_sec == 0 && uv_pri == 0 && uv_sec == 0 {
                continue;
            }
            // Find direction & variance from 8x8 luma block (Section 7.15.2)
            let sy = st.plane_stride(0);
            let suv = st.plane_stride(1);
            let (y_dir, var) = cdef_find_dir(&src_planes[0], sy, r8 * 4, c8 * 4, w_y, h_y, bd);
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
                    coeff_shift,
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
                        coeff_shift,
                    );
                }
            }
        }
    }
}

fn cdef_find_dir(
    src: &[u16],
    stride: usize,
    y0: usize,
    x0: usize,
    w: usize,
    h: usize,
    bit_depth: u8,
) -> (usize, i64) {
    let shift = u32::from(bit_depth - 8);
    let mut cost = [0i64; 8];
    let mut partial = [[0i32; 15]; 8];
    for i in 0..8 {
        for j in 0..8 {
            let x =
                (i32::from(src[(y0 + i).min(h - 1) * stride + (x0 + j).min(w - 1)]) >> shift) - 128;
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
    src: &[u16],
    dst: &mut [u16],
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
    coeff_shift: u32,
) {
    let pri_taps = if ((pri_str >> coeff_shift) & 1) != 0 {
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
            dst[(y0 + i) * stride + (x0 + j)] = clip3(min_v, max_v, out) as u16;
        }
    }
}

// ---- Superres (Section 7.16) ----
fn apply_superres(hdr: &Av1FrameHeader, st: &mut FrameState) {
    let denom = hdr.superres_denom as i64;
    if denom <= 8 {
        return;
    }
    let old_planes = st.planes.clone();
    let old_strides = [st.w_y, st.w_uv, st.w_uv];
    let old_heights = [st.h_y, st.h_uv, st.h_uv];
    for plane in 0..3 {
        let sub = if plane == 0 { 0 } else { 1 };
        let w = ((hdr.frame_width as usize + sub) >> sub).max(1);
        let up_w = ((hdr.upscaled_width as usize + sub) >> sub).max(1);
        let h = ((hdr.frame_height as usize + sub) >> sub).min(old_heights[plane]);
        let old_stride = old_strides[plane];
        if old_stride == 0 || old_planes[plane].len() < h.saturating_mul(old_stride) {
            continue;
        }
        let new_stride = up_w.max(old_stride);
        if new_stride != old_stride {
            let mut resized = vec![0u16; new_stride.saturating_mul(old_heights[plane])];
            for r in 0..h {
                for c in 0..up_w {
                    let src_pos = (c as i64 * 8 + 4) * 16384 / denom;
                    let idx = (src_pos >> 14).clamp(0, (w - 1).min(old_stride - 1) as i64) as usize;
                    resized[r * new_stride + c] = old_planes[plane][r * old_stride + idx];
                }
            }
            st.planes[plane] = resized;
            if plane == 0 {
                st.w_y = new_stride;
            } else {
                st.w_uv = new_stride;
            }
        } else {
            for r in 0..h {
                for c in 0..up_w {
                    let src_pos = (c as i64 * 8 + 4) * 16384 / denom;
                    let idx = (src_pos >> 14).clamp(0, (w - 1).min(old_stride - 1) as i64) as usize;
                    st.planes[plane][r * old_stride + c] = old_planes[plane][r * old_stride + idx];
                }
            }
        }
    }
}

// ---- In-loop Loop Restoration: Wiener & SGR (Section 7.17) ----
fn lr_sample(
    src_cdef: &[u16],
    src_pre: &[u16],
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
    pre_cdef: Option<&[Vec<u16>; 3]>,
) {
    let bd = st.bit_depth;
    let src_planes = st.planes.clone();
    for plane in 0..3 {
        if hdr.frame_restoration_type[plane] == RESTORE_NONE {
            continue;
        }
        let pre_plane = pre_cdef
            .and_then(|p| {
                if p[plane].len() == src_planes[plane].len() {
                    Some(p[plane].as_slice())
                } else {
                    None
                }
            })
            .unwrap_or_else(|| src_planes[plane].as_slice());
        let sub = if plane == 0 { 0 } else { 1 };
        let stride = st.plane_stride(plane);
        let plane_h = st.plane_height(plane);
        let pw = ((hdr.upscaled_width as usize + sub) >> sub).min(stride);
        let ph = ((hdr.frame_height as usize + sub) >> sub).min(plane_h);
        if pw == 0 || ph == 0 {
            continue;
        }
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
                        bd,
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
                        bd,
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
    src: &[u16],
    src_pre: &[u16],
    dst: &mut [u16],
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
    bit_depth: u8,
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
    // AV1 Spec Section 7.17.4 (8/10-bit: InterRound0 = 3, InterRound1 = 11, FILTER_BITS = 7)
    let offset = 1i32 << (u32::from(bit_depth) + 7 - 3 - 1);
    let limit = (1i32 << (u32::from(bit_depth) + 1 + 7 - 3)) - 1;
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
            dst[(y0 + r) * stride + (x0 + c)] = clip1(round2(sum, 11), bit_depth);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_sgr(
    src: &[u16],
    src_pre: &[u16],
    dst: &mut [u16],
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
    bit_depth: u8,
) {
    let bw = x1 - x0;
    let bh = y1 - y0;
    let r0 = SGR_PARAMS[set][0];
    let e0 = SGR_PARAMS[set][1];
    let r1 = SGR_PARAMS[set][2];
    let e1 = SGR_PARAMS[set][3];
    let flt0 = sgr_box_filter(
        src, src_pre, stride, pw, ph, stripe_y0, stripe_y1, y0, x0, bw, bh, r0, e0, 0, bit_depth,
    );
    let flt1 = sgr_box_filter(
        src, src_pre, stride, pw, ph, stripe_y0, stripe_y1, y0, x0, bw, bh, r1, e1, 1, bit_depth,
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
            dst[(y0 + r) * stride + (x0 + c)] = clip1(out, bit_depth);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sgr_box_filter(
    src: &[u16],
    src_pre: &[u16],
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
    bit_depth: u8,
) -> Vec<i32> {
    if rad == 0 {
        return Vec::new();
    }
    const SGRPROJ_MTABLE_BITS: u32 = 20;
    let bd_shift = u32::from(bit_depth - 8);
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
            let (a_sc, b_sc) = if bd_shift > 0 {
                let ash = 2 * bd_shift;
                (
                    (a + (1i64 << (ash - 1))) >> ash,
                    (b + (1i64 << (bd_shift - 1))) >> bd_shift,
                )
            } else {
                (a, b)
            };
            let p = (a_sc * n - b_sc * b_sc).max(0);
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
pub(crate) mod tests {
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

    // 8 real multi-frame AV1 Main Profile Inter streams (libaom-av1 and libsvtav1 across
    // IVF, MP4 av01/av1C, and WebM V_AV1) covering Inter, alt-ref, show_existing_frame,
    // compound, global motion, local warp, OBMC, and odd dimensions, verified byte-for-byte
    // (0 diffs, max_err = 0) against ffmpeg 8.0.1.
    type InterCase = (
        &'static str,
        &'static str,
        u32,
        u32,
        usize,
        usize,
        u64,
        &'static str,
    );
    const INTER_CASES: &[InterCase] = &[
            (
                "p_64_default.ivf",
                "ivf",
                64,
                64,
                8,
                49152,
                0x7f86f9793c40a0b2,
                concat!(
                    "444b49460000200041563031400040001e0000000100000008000000000000007502000000000000000000001200",
                    "0a0a00000002afff9b5f200832e4041400256008200108000adc8528f5217d127cba2823fa0df4b083fffc6a1939",
                    "44b056946e26a5c2734f413857247fb4cce26eef573d1b9908d85fafcb2e0325e5fd1bd4de6ede5dd46d3af93435",
                    "c3b94049a0bce1f49d5b426609071b4632b4398aafa1548303df0716be41abb2ad22f519ef42fcd13ffb108fca24",
                    "8b36f14117697b56d63a6bd4bb07700d989bf013bfd0d8481a3cb021d3225136af4f3c14f49e071023bc387c5d00",
                    "c32968121849783bc4447f26db18c9d9f7f76ff1b25525e3624a453ce7e25ea98cc5f6ba75f971c8f5d32261e44d",
                    "198d40ebb13f3d13d62bbfdbd0a3d1e59000dc16fa40f0ff33511e7bc0c099a9f21a6a981a5eae6ef848f2aae4b7",
                    "9d1275cdb232471a999e2946011201fe038ae58169769b5136853642b598f55a4c66c5b1fb30c9410e173741178c",
                    "40ea2d666c1d865528b0381bcb766e9ebf79fae04d27d85c06e30fad28ab67a7d43018ab1fda1253a5d66d0da91d",
                    "8bc3e8680d47c3f21bbae2ae38d3f17e8d72516a625424865a812daeae156735db9b612eb90684263255b070ff74",
                    "3949fc93066a4239fb434e0518c4bce63f447f38e231b6c17b8b185b514046365d15d9925a1bdbcdc87b9699209c",
                    "de9dd16dd984e698cb12b91e2fd0025efa28e64a61c1a6ef95117ee9a4bc0184128780c9fbf2113bca3ad4bf820a",
                    "ee181d785736bebd7e1ad2cbc5695f380c8f4245cf6a27d6e10e4a526d9890a45f3ab439c473ff7366162acf9e1b",
                    "83684a8f1c439e840aee5582646d7fc693cc834139e69ded9fe4dab802968eedb1692b60f7e30b4805fe82d3d0ff",
                    "a18d3927d8aaeea78ef4cec8fd17ad8aa1875bb9fe0707567952f9e3602100000001000000000000001200321d32",
                    "01e0400000234c80000100401000d00ae591f72a6c1fa81664cc55aa370000000200000000000000120032333202",
                    "00820000234dc0000105805000cd071447aa15d10db9732406c6168c9a188df5bdcbda52c31cc1dfff2cb22b21ae",
                    "e8f64028000000030000000000000012003224320301044000234f40000100571000c9dfeba211654cd777ed9858",
                    "a3231f316a143b85d72b0000000400000000000000120032273204e20688002350c0000120411000d0bfc2dc3af6",
                    "a764093429a1121bef88477ee0cb6a75ff702300000005000000000000001200321f320504068c00235380000120",
                    "401000c654ae5da4bb8eeb1d07beab891f29e02000000006000000000000001200321c3206080ad4042357c00001",
                    "20401000c27233df68ea88223db7b78d901d0000000700000000000000120032193207100d5c08a35e0000012040",
                    "1000bf05284008d5e4779e40",
                ),
            ),
            (
                "p_64_comp.ivf",
                "ivf",
                64,
                64,
                8,
                49152,
                0x70aca4ca0fb40ba6,
                concat!(
                    "444b49460000200041563031400040001e0000000100000008000000000000006103000000000000000000001200",
                    "0a0a00000002afff9a5f000832d006140024e00618008add2b3a9dbbc401cef3fe3b5d8c5e13eb889fffa48e01a2",
                    "3e0eb0d231fc880576fb7d866408e23925199040608fab4bbf726e178af21094ca57b7fb00e31553ec5f7db9ca05",
                    "439a4024d9f1eb59fa17b6d28f4ff685bf75ffbb2eb8767589c48e99540e7e7b18e14af6a415b240b07cf6c9005d",
                    "7666aa535c41a04e8167a3f5bd3cb7a249764c4d48dec7eecb6e01b4259eb91b26e3b06e15bd74f21f2d751983f6",
                    "606ba04cfa249ee674eacc0a76a1f71c9078162489c18cdafc02c5d6f3e86380bcdea58224a7b0cc9d31176b6aa7",
                    "dfa6d728a7451a705150e9a5bed87e20d289fa5e435a81323f3b02dae93342a13ec20bcd40f4c91029cbe4f9608c",
                    "b6a43f2864aa86b2390730d1323929e779086e9f14ba0239861ea0d7d9ed5641dab95b24f56b59c599e5b1cd2c12",
                    "53338a245fdb2d495b9b3f297383cecf06f2e8f93d9bf9b4983fea39af3e8495c59a6f27ecbd06b25860a2a74ff5",
                    "ffb59d9d5adc504234fa2e68fc501247ff51739bd83ce03466a599e5ae629ecdbd6df1016a9de3f550b8f0f32112",
                    "8cf20f847e6d58c0bc4d1ff44a8b2e160d8d6d7b15552998011698d3eef30a626c2649fb94dcec8809f8cd68c870",
                    "a9057643d93fef4bad160a8a33e07fb83aa3c086d1555645df1c14d7ad86e537823ff77852e86d124a27ea84dea7",
                    "8d16d6b54dbe6358afea90dc0a66d1564acb3b6128c7c75bb83d17108ace74dac4a56cd0315691869c2db9dc30bb",
                    "71f9f9290f1a75ab7268769cd67b2eff4610de45e974db249ad9d81afd968c87dc48e5de3bb78dd8050f248e099a",
                    "2b3d5982a6841ddc944f40c8fcbb0ad8d5087c990fa85baa95f1c6ba8cd447653451175c32dfa53b36419d9439a8",
                    "861a0e9694b06169756473cfaab8d552fdc4564a13a3cfb259b6ffb6cea86b84f78ce99635a656f754cd102574e7",
                    "2cb7aef83e3d96b3d8f6002ed9014e1ff154acb776612a8cb968b59db9e0737d18dede07bf6e1280a3570e0157be",
                    "f255b12fa055bc92162b374c8449d6ab0db4719281a71cecace8480b891cee4fc4cc85e7c33a4df452b57a9206e5",
                    "c18114994c8deb8d19349a4da22b1e6cfe3ae0afebc5d47f4bfe3c0780de958dea7b0799a021d95caf70fcb0abc7",
                    "65fbe46c99ad9faa11571bc22cb49f9f730e46750f249cac1a77e44effaa72616f18c02e00000001000000000000",
                    "001200322a3201e0400000214b400c30011000d00b21a1b5a6818392827f3452592fb915a3ed4b351cd3378a223a",
                    "6f28000000020000000000000012003224320200820000214c8000014000cd0a116ada5773f11a86087c3e8abe18",
                    "938e8fc4b000802d000000030000000000000012003229320301044000214d4000010000c9f1a9576fd4ae1242c0",
                    "6ac2ee48732e2cf705c381e30bf547e52ab02d0000000400000000000000120032293204e2068800214f00000100",
                    "00d0bff7a1300953ca6dea1042252dc685790bcdf7a04af6e8a96e3e532e00000005000000000000001200322a32",
                    "0504068c0021510000010000cc1c6373a86de5a68e4cb08c7e93225e13afbfb003ee07f85ec3d8cc602500000006",
                    "00000000000000120032213206080ad40421558000010000caa349074a386713aa56c7f743ff0b4f9e409e201700",
                    "00000700000000000000120032133207100d5c08a15c0000014000bf5c1cfef040",
                ),
            ),
            (
                "p_64_altref.ivf",
                "ivf",
                64,
                64,
                10,
                61440,
                0xdd5d74f13b30c106,
                concat!(
                    "444b49460000200041563031400040001e000000010000000a000000000000002304000000000000000000001200",
                    "0a0a00000002afff9b5f300832920814002a40082104090a483900b275a83cdda6b94ca1583e7c5fc4e38af2341d",
                    "1077ba2b8add4ac6e36bada359bac6d7d3cfa2392887966d6ae657dfe228cdecd851c13030e73d009fa6c826d841",
                    "fdb46f39dc033f98333a722195eeefa3e770a48aa3298d1d18764645f84e44831a162d1f84418c393a4dd9d04d52",
                    "912fb1b4ec6169ea3287763561fb2fde1048dadf0c8bbc6b7e5df6cda940934e69046c8a0a9c16537aba79454348",
                    "0dfd98003f6b221a51c7e660c432e2c36f1d1002f28ee223e6c23de749871593e572bdd1f09477429daccdcf31be",
                    "c3d0ef1624699fe67b47719c65a09ef2f688be8e89325d48695c6c1bc9d1a94d72aef7a6ddef7adbefa2fbfd49fa",
                    "ed406281da66b0b9be7b388d5096405f7a520f26b664590d2701f752abb43ea858a3f2e02c2a28610c9034a4ce0c",
                    "dc46febfdd63ed618355c2fd525139eaed5dbac08e500fafa82e322408b458ac45d1fd28e605bec4e15106ce6b86",
                    "17fcf2c25a0506b6bd5aea50e8feca8b5e4b55332cc023c3ea544c8be4ad91cd9fed80dc8a6577d0e460f1ff369e",
                    "2cb8a6632c1c4d704c1e8afac8921fbd3910a2f361c28ee894f216d74fc57aa50938d1afd0829056a64bd153c251",
                    "727210ace043559bd2eece8fb6d6b60090d18c182cb71c1dd45ec9d06e6b727378697f0806101d03e2de34e568e6",
                    "0c097e9781adb53428a4f5d000ef30626203d016753e7c43fb0474601b59518aaaf4c75ed4d905a0385e9fe9cd30",
                    "2ebaa3c128a48885c1bb6c0b8e7aa58cdfc2bd79e40ac8416ea2f71375bbe3246d989c7aea9de22a4256507d82fa",
                    "8d590fb958ac2927970d9b282632b0c7d84a2a3240b328392214057f42026fdf5878ea802b1110b30581ec6c3026",
                    "08b42864de6080983bc5be21eee5926bc9e7aa58a6dc4232177cb1a948bab38e625d1741d87c4454fce118acdf71",
                    "be9ea43e3ec13cff43b81e8fcb52edf107e8c41b113124040b0cda16b86c3c32cd6548ca58b2f8a450acbe361a12",
                    "1314214e4e642fa67f02dfc961c03d1dd579f99f26c36a941823af40e23ba2dddcab02247229a47f11437fe3cf98",
                    "c39df72b62334d05b2cc697eab87a120d152184e215fb7b746c4f1d5bd24a61bb22493b90e63b59454fc58a5cc5b",
                    "e7fc6a484f14535a0b80116c059b22d5f3722e64e64400aa652c2aa13b3cc3c8ad8b85452e4af943a17b2f0503a2",
                    "46ea137dad0c75043c0bd34e359ae3c0b82ecf5895389a9f3cc03d4e6013ca0a2fcd0b02935f868311403e5c1a03",
                    "9f676aa2fc335bafda67898326871c2167513ed48631bd74ae53961708913671bde199a0b9415be5564b23d62fa7",
                    "4a188e5296e96db48d479b784dfccb6fd391057069ec9109bac9a82bba82cfb305eb634c920f389c5aa1ed729df7",
                    "ff91e498f95d37e71d5da86c57e6401c9207b1e162d91a328e0656d2ffe7ddf6112dcfaf8efc29bb38f6d5254c55",
                    "0400000100000000000000120032bd0329047020000011aa601041060912880a00dd8ab030aadf9ce81e31dc8d84",
                    "8445fe537d77d08a0caa1fb4d8a43527e685dc09cff00023c1a7ee4f315abf36d6c6c66ed53b808240c7e21f0ea4",
                    "3809e3f1a987d538a35c818b3dcf35a1425e8ce7edb05cb349fb8e4b92912f359318bc1daacd018b4cc3342fa406",
                    "3198b8eb4b4793ed789a3052c4d013efe82bc43887f9f5c132d7ba23b71c2c217a97700347edd66181330bdb42c1",
                    "af2784d189225aeaddecd89545227a4ac06498537bd0855e10d687253f6bcf38cefc36101b5944ea51094a2f5e44",
                    "3657e7e0afebb94ce0bba37bd86c5ea6d7b6491853d8a16716407bb9f41d50bb5613d25c15cc3c88a864e7722e48",
                    "d9f7f90a81f3931acf30b56a5c2a8691d853ec39c73463fd246fafa0a6d6101192fde4384a265d7e3f50912190c5",
                    "760294d1dbfe2707a3953c0220c521be4c8d7e0f16fc80c196637c7635e8d4577ddb0212aa2c29185996c929f2da",
                    "279c192d09ca01466502027d23da95b611ca39d76ac1029f94bbf5cc14cb66fd1dccb750870fed734537c25f4272",
                    "09b36af4ed225e2e25f5e8ec92ccec7bab57b54e763d3bd5b6dc5423d4f249197c0126a2b6a2f9407ff4f1860aed",
                    "80328b0229027040000051ac60082104090ae80700dc13f73862b0e7f04576ad967a0300d4eef906cb3af95f0fc6",
                    "cecb5a763cbb60e7132b9bdf5a8af678c8d93c09f81db3a6380258097ba7b1dbec6138f70b2cf27091c34f071c67",
                    "b4908d81299c4b3f17e60073abd7d6b5640ef751a3e8014778051d556f5f81e6f5699e0a4ca81641c0a79cfbf431",
                    "8fa68fb1ceb40a2bb9a62bd5eb7a9ae371da46ab8d37a548b09209737298ac12d5908d6dec482d64f441d28a338b",
                    "a6a808dd287324bd0f73611d10206983f2ec62d12ad161f8d63319738b65e7a567e7b12edd234d02df7132d85736",
                    "7f681e2477a1c3f81e4cc9cb917590c46240e58cafc80cc829f508d6ac5d402e9d57e98d53a91f9ec032d8012901",
                    "4080002051ac20082084090a000700dd688f76219b8bf9e071948fdb6a849d9d56eb25c18f8b46e1baa445e60d11",
                    "c0c6c5712abcce48e77d92e13ab3cf2e73008b1e3dbbc659555767c0c38c0b6e19fd934278037b73d98ceb2dc17b",
                    "37a041c287b0f618939a600eaedda3bc4244c156100e481b85271aa1089449bdd598ce334c2271d389ef38af2abd",
                    "8997efc3ab8519b1e8a2a953fb2306e9260e5ac7e5b48804b905cafb58f4e74e2f5b0b61c21e601e7b541409b200",
                    "72a2c2d70d6bce20aa5e1deace7a65aac287a4cb8933c5044c5acca4808032a7013201e2000068a35bc030c10812",
                    "41100e00d4868c24e26b8708372d0d77376fedf0991d43ec2d00773267630f1312de77019094f3f4f43febf9b33a",
                    "3d8906902e2951f6f25098e7cd8e2263a5a260f3daa653e6ba5d45aa27894a21d6aba49e24e7a8575792c0ae5898",
                    "4448b304ff089068a11e6a4dc73e43ea4e21c32a7fc45c09dc11bd74d0d72b5fd6c6497fb944b4f0000f60f21e73",
                    "387ead47a6ea3e42c9cbff1eb4f515d205000000020000000000000012001a01b8af000000030000000000000012",
                    "0032aa01320324070040a35bc02082041205d00e00dddf300d15304e6a96ac2fc5d189790b8919023afe1ed629a4",
                    "028953a24781dd5e87ce7ef026f4600e67861242cc1952609637fbce5141dba94e8c1772951d350e7f357caff2da",
                    "73472f41301f98f5b25c9998c2b71bd461c54c1bba1305fe223e3f219d5943b4a9e3658e0b71e9f2bd3f785b8c46",
                    "c9ac811a1e8f4f6af0a9a76ccf785ea3256f7c714e569fedbb1d9c78bc156cff4727778005000000040000000000",
                    "000012001a01a8830100000500000000000000120032d50129032402ac4051ad600820820912280700dc8a611cd1",
                    "8f802537160ada74f9e41e8bce729f8825803fa12d5dcd33db8dbf61bdb2d51e38ae556b7cabadc7e23007d05932",
                    "85900c2ec7eec904de228db464b2b0548fccf8f2099aade3631086e7ef6349f09fbbb46b32e1031e05891e6b4cd0",
                    "e7f858d8afdc6b2d78c609997df391dda2f1ff99d66a411e3aa729537c369491d17521e3b66530c823b7ee1ae0e4",
                    "ad98a83331a34655438ec124cf069fd93b6df9ff25c8533eb1c770926d8892842f2afea0632d5187c2fefc4716d4",
                    "fe53b3e7f541b032a6013205300558d0a35c0020830c1211d00e00d02971691a53f83d876689475ba4924d4cf37c",
                    "2073bd1c455e10e74218d3a4592ff523d281b3d49c583a96b592b13af504655474f479d5299d8d58014cd8dd86d1",
                    "b31a1aece641ec7934abb404adbe7aa542d81bd1d9a3501837e7cf40e168fafd678caa21c71e4aafd342e7af1290",
                    "7383409f2f8af9e925eba604e9f6f018830916a0e1cb6a7c2b64472fbdd18f8728423e3a7b220500000006000000",
                    "0000000012001a01e8a300000007000000000000001200329e013207220dd0aca35c002083081210101a00cd24cd",
                    "64bee708f36644b8d9a5dfe2ff98d23c747acda5b2987042b34d8e6534a4f1487ae521de9d39fd35a6573f0fe4c7",
                    "c0c3d31369f821fba9838616920eb4966d3c26b51b5d80b4871734ca18e8b1e299e5397402ef4284b8bd2bdf3e9f",
                    "bc0f3116bded45233411340287bf041a79d5423bee436f92729add7ff6f6b5b0f7a50e9dfd02fa008e07335da902",
                    "05000000080000000000000012001a0198d80000000900000000000000120032d30132098109b90aa35c00208108",
                    "1214901400da33b1415d6c6cb6f0e908801ea38537c0849b87aa90b61bd20e7014da841e2bcd866cc27aff6c5781",
                    "5322e80938e4d542123801686c7c1aa362cc6fef4634df05dab6a016b21e2d6c8b8b49760581186e8de099de6a70",
                    "0db397909d5a0ccdc5398036636d49e391efa70afeb980770ebd065ff761b279e6fdfee9862ea5c295cbbf88c614",
                    "d887439b942d8ceb36ce16448b0b3ea24470f4a4453f692940e2538193404df0232711902d3df8ac0bcaa01289df",
                    "24a98ce5eb25d68dea474bcd0e2030",
                ),
            ),
            (
                "p_128_gm.ivf",
                "ivf",
                128,
                128,
                8,
                196608,
                0xc31036f6e1b07d92,
                concat!(
                    "444b49460000200041563031800080001e000000010000000800000000000000a20c000000000000000000001200",
                    "0a0a0000000337ffe6d7cc02329119100086e0c2071871088450661c8621006a6c778bba496bd74cdaab857a2ba6",
                    "142cad762e2164151487c80ee11a535c6525b5babcc2a813ef37e2de496c1ab24b29bffa6859e0086c297cd2274f",
                    "c958e4480d8e793361a3be1c2d06cb25692066387f60436a66456646d69203a2b403d21c0f16478ede69f5d3779a",
                    "d163ff4844c29c89fbc66dea9590a550e46f4a6cb43f21a7cdbadb801a4d4644334e5bd0d1fd6ae03d365069bd6f",
                    "6177df0a2bf06f43640377cd0d52f7515c25ee01e9b89efd15f31e999a2a3783f8ca83d5a1a7c5cf70cbde35138d",
                    "28f26d909bde99e4c527fbcb7a4f7319f22473f7c8d0eb0bf01a650c6aa6df88a95f9464384029fc8fa35672a0fe",
                    "1822ce7b4c298a30bfa52e959abb9bad235d0bae167faa95678f1c9ec0cf72bc7f3bf8a9749296f7e4fe59443840",
                    "271fbf93e03c0c0722b4ab81564951046f2ec53c6b55b631c1e8c8453628e74d4086778d22ba9cf04e0cad79682c",
                    "484db582aca3dae576f6907642211bcffd036f92faa8985aced277fed9e7105eda6e4141808a1dc00c9a8d9f3c50",
                    "e4b0cb5c477fb45e53cf8ef7801bc21bd519166e363df63ba9d9f30806e21d18837852cfadf84fe0a79567d11b19",
                    "61b722409e1a890a8028e6f252dc842dae2c261bd89ab75b56bfb9ebda734d05af9c9b02fc2598c27475140069b3",
                    "8a2d9c655fdb209980621b687a4069f7cb5b0a105b42c26567695f5042fbbc9171bd6c16ba5da2ffef5ba18ab2ea",
                    "fc1cdc1bef07d2ee421a8c445807f9d156b4a7bee9ab38c7e62fce2c0065bcaf0f49951e242126fe036b7a520986",
                    "b92ac6be5d2b62f9fc6375dfd83b9fb715c05cdef85e85f8022fb6e0f8089df00f72175a52fc6c77faec6f5c0362",
                    "5a829825040db3172dd62d53c179ca77bce8b2018d356b40f1a0041cfd2d09e932878d968ee903ea95d34ec5d964",
                    "e6549dcd7e6dcfb75ff9e447d935b6330f4ca1f2d2ff06b81bb18905931a668370ea9465cde8665f23ada92781a2",
                    "d4b1128a8fe8eabb2ad4363a48a74a3cb465191dea3e0dc5b717d9bcfd1d019c98cc98e2325124a4083dba57a8b3",
                    "808ea4352a535a68f0268ae19223a0c30cfadd47fa8d6690c269d503e3abc00f2812e7f23731fa04f9e024bcf057",
                    "cf8fcfe0006dac8c0d72f83e027005c83bec997834a7a8c2c7646ffc36657a59934ddef64fdd6a244923985190ac",
                    "1ac754cbafe93fb865f8efc7ccab4dcfe17e9862a8eeb156e0c5a060424a0806f414d7c1d318bfaf87b39fc0d499",
                    "e26d2ae768cc12e0968efac0e9038ada6b9856543733fcfee0d3c902f2c539e015cb56c86d225437c4f00e8e0e37",
                    "037b209670dde04224c491f47dcb2e37b84b934d9645867f988c89af4c00d425701615d0445ad64b345972047575",
                    "9775df95ff9b5e98e4a68e7e9d25599b04ab17730f8658ad923b008b169a0507acc57fb6a059af55716664f26789",
                    "928168c6d38244a09a5c8d34be9b38f061dd621f4456034911f392c725eb0af6c17ce3cb7131a49259de83a11d5c",
                    "548cfb6c26e0f1390eb1955064277cba83072e05abc0e834a14e920c52594cff34b9ead6f0fc243b996bb0fbc0b8",
                    "248b464c8ea22c7b2c157bcf1e0d3f77ccc6a27b449702ffddcf071839404086f74566074ec8070ab46490fe9aee",
                    "1e39a00b0febea05254b8ce6ce14c9c8ddc6be860a694ca8718929013efa4783480959073493e9c8efa913cdbdb1",
                    "ee07f299ac8db2f24ce91764c19184edbe933b23b4e863206ef12dd8bdd2edbda6190b0df8da04fa7d06b7a090ee",
                    "35aa9db97f43ea49367e1effb9a404a091a36581190712e51597d49d4cffb06b5dadd98bd14e8463f0f7a99273b7",
                    "ec282f8e41389a1c7d041991579aad2a7a7f9f73ff1dce86b7c2e6978984dea9778c911b6901b0301c8d04415b66",
                    "8c767562b2cb0f83b20d998a6c26b2610d12b6626680ca82a79aea4ef65e7d4c7859f96d1a5f7ca332cecbac8645",
                    "dd6099d755ded149eea10beba09d86774c503fe7d16474c0360977020c5ef9c845340b13380ed7ef9e910197d447",
                    "f6bb062e5762bf1df64bdcc3f9ae13aeec1b90ec8af5fffe7932c6c5429f02da69b5327958b17cca24b39cfbf49a",
                    "86e86611d0f0b42dad589018c073e4a633d562cfa12b8b24cc81c57af73bc06e88eb36a0a96d8f8c3f357305df38",
                    "a430399134dba0ba0f5ab006fa1f631af8954af8a864934a70f4ffaddc9dc59826665a6eaa58f16c82b825409c9f",
                    "7fad4f5a3bd342235058e30bd86e3dfd6e15f5bfb8a3444d4551f084f16622dbb5ef036afa3d4fb3c48f5ef48643",
                    "f05b15c168fae464c7fed6eb31483411b72ce6cf850243717ba9a9faa17065a93e56997d886dd80a6bdbe42815ec",
                    "f7e7309add16214d49ed23606fa0935dd0e9aabf4bbe6e99f72a0dfba5bd2b5ef82015cc6313aaeac469cab3fdb5",
                    "edf23ab8cba34e004e54cdc19e3a9558d3fc97978963f62d022d9a1bfb274b7f406f19e78bcc624aa494a646bb96",
                    "acb322ec906336ce122ef211995a1a9bede78c99dd2b1b91a2c848bc86ed2654a7de333a0b89018369b3c8b0be92",
                    "b839c97cb30fea0877b4170b11ec3ee88d1afa9b2a01a087d15fab2f1da86ede0d2e98a5de12c0db58defc701561",
                    "e33a0368f51f9e73b4f35978d51f7f5268df38b9da819fb39ae37b50b9ca832d802e7666f1e4166484897204f09a",
                    "0bb574ba03fe9939b25b2762e96a51822535f1655a0b14de8238e788a4e569148f87f234463469d03ee8d5d0a37b",
                    "5a96c3073d5fc4a493bcc0c4ec494339140b7e4207b0c05b409e6059696c6682cb3185f7091dfa698b324af5596d",
                    "48d329eac2c4ab51802862e73060a379d8d74c6bc7c6aff6476413f30caa5dc215f3d1b6550e09ee45861615e140",
                    "8ac0d20788abc8d8ff830a7baf7d354cd48cf669dadbb9e33f92d78201b14bb44614f214bd2ca8a9a18ae779a8b8",
                    "9405b111a8e5730e95f76a46af9fc8324c82a6d4ae77cd43e7728cbf9aadd9a5a89947febea58fe41805d2c1d791",
                    "e9be66507fa7415b12e2b91f67b8cfce86dc146b9d2bf8cbc1e0f0c8bf22cc2343c09ab973191a419dc433243b21",
                    "bc4a74df5e220dd6d4bcdb038364ced2f1ccc6e7c3538f2ba3a6221836a447de0652ccf78d1139d4da314270976b",
                    "7aef8c11463bf353a02b22c3a37e2ece6b1bc341477665b24d9dddd85eeeef91bcbae6baa6f679aac8923a7d3a80",
                    "5b5d76cd892425e47830cc74fde5a6e2fd0f2b674a4d5db5de7d77ad3c143fc6d7858a38c8b31f5ceb6a1430ec1d",
                    "86203107ef07de908b6294cb7613e8d05d25dac9c592545171585bde4e47258fd1d6ab5ecb546b4e0c9a1f012974",
                    "66845ef0fe2bcecf141034f963990d973e3795487d1214abdffe0b35dbb312f2136c03bb345c6d33c0fd028376f5",
                    "c35cdb14dcbbcec024733786fbfc960c66d9bbed53c1849e7d9dd848a6a96de43e1911755eea3daa1981c9204e66",
                    "feeee21bcc9992917c12c8d7a788fb963dc2a248adfe8a696f945298c4b28453a0faea99d3aa780a4b94ceef0ec0",
                    "a735ee256c08eaac14889e4d5e5813b4c60d91f1bf974ef5515f9deed2bbe3e5eb9b0590d5a59bc1e0cc48c165e7",
                    "cd3715a4c60b4f6491aa43cfb09c16636ca9bdfa28608f55b674870ab7883f442dfa57760a780b54ac761dad9e71",
                    "832fcdb29e09e1c22c64c744f3ab025b92ec4623aff7dc5baddee06d5b9b6b4fdfd296ffd2d7bbd4d8c3367be8ba",
                    "f45d5865d27ede6ebf70d9bc275da4636f69fc32d2b2c563c793f5f22d96db53c965a0275114851e7cee46e82941",
                    "c6ce97f11cad189e784b1fe87425229ca28a0467b306e1c3fa504f5a1dc1ca1125a8223fdf177152fd0e1312b534",
                    "15141d1e219c211dff8e071bd6742e1ec5c0cdfe7d383d45788c625b99e17f0e36d2d3e01a5c2eeeb4ef0abaeb78",
                    "5fba5e3e334da822a2652c5de565871d4a4e26e6627a107b34f9c50629f677ac9a0f641cb4c45c47007891b52318",
                    "76810e83715b6b8003d1ca0a00295b481f36844316586398dee93a2e50f050d89a2191ec0a239437672413f9c232",
                    "85e64fc6b22a47fa82a4030145bd23277c45029a6ffba14af9ec7353078ae33a4d01bed8efcba9459390c5f4123a",
                    "91dc8f2790fe53c3526130e75346d7f5be550d5b1ed3a344648c7e81ac8702d8d55c2b4114f59df65a7ec3e0ebe8",
                    "6a9cfdd7988517dcf81d001b28753b443e01c0eb7c754e834ec932e243fae20a38101efa59866e044747f58149d8",
                    "b89f3085c8bc02ebb52962d0ecc18e5b6d05390fab1d16166cc1b113abdc3d89992a9d74f776dd3303fdcf5b14f7",
                    "34d06433533cec750516654685b267345481501b9d767f5d7f362a5f31c00646c69be64a258669a06a996a6cddd8",
                    "febcce4a61ceb2ac1a41c0ff36b6f00d130658e51fd55d5bcbc9e70693802a2573903111d0e141d5c75cfb77ae5d",
                    "a695abaff7b0fc55728fdb5db0ed4a0445d01a60cba0ea45c565aee2948002dcda1d995cddf0abbd3899862e01ef",
                    "d259bfec600a85dc107da616e30300000100000000000000120032c7042806e04000002346c061e59230900100af",
                    "fe2676fc4df8c000d0b7f430217a4c7f7978c40f23de92bb3473cae533bfe0b3108f060a9189ace20f28fcf503f2",
                    "b0b1d63588f62e17c5ebf00912b3c8855241d3d217ce818027e354866b43b77aac204888c6f7f3c0dac60da93541",
                    "a9f03682407132507a6343ecd5134af3ba0f86a993bbe7eb36dd3f2241e3d970746b42b6f5da081ddd4c6c399da6",
                    "afc662898029f826d838e5ee6db28e0269636cdf0d38911713189ea7c83c6fd8ff687a7370475498cb5a04f4f522",
                    "f980481c6b196874fa3c4dd6128df9f598fd766440588844dde3b10f4b8c5ef1690f715b6b4e3c996976dd3d243a",
                    "da317c2a296ff7228932fe8a8edd1c007280f88ff5cd6568cf0c77e96022ba920a470bb5f10376af8772ecc6ffac",
                    "8bdaa8ebb14022ee6ab0859b8003af32c3285492a0cd2f3c2a136552be90aa5008bb169a9268788d33acf51f43f0",
                    "a058eb848150656c319473b177b164b6cf7579a5f7a50a8bcf50381d10ef7e021720dde126fdd6f81230df746fda",
                    "cb7aae10f7fad6da509e28d327acded24b36cbaf6f6ad066f61dcf1ddc4f6c9f9bc47be2a7147d3b4ae5ed70afd1",
                    "9a792e22c2b408d939ecb6d25244d93d26ce3cd9e5d2ce75266d9e1e83910993978dd554a29c134618e508a05a24",
                    "b58e3d29444f4f40029346df534de5ce06686c01acfb61fb04de63a5ac33619603f5f02645a292a21f83ba061e86",
                    "4f11b1890035f4e579460f7e2d496375ea27620b8f2e4f7622cf0f5b73b2ccfb89d337b08670121e49e099af0ba7",
                    "81fa8531006d9ab679c9dd58194632f7022803e08000008346800b2472c480b803bff073d4f71f0a00d0b7b4e0f1",
                    "1e4988f0e79dc9845a76d57e5e430f77c9e26673730245be410e7629178bad519c316c1937235a4ee45a07e17b9f",
                    "72ff91c48c4028ca8d602c26209ab62d428a3998576255a780aa23feae3debd78329657809f22b2ba2905c133a93",
                    "5685c1a88e14e9d3f55fe866d5cb15ea8708df34fe3e4d71cbb755e9df8401e13fdb65c1c0dcdbd8293307dabb05",
                    "e623f0208312c0a815e77f97ce6e2049234452b03da8e30015de48380079d2f2c8901040c9dd00e74c815137b442",
                    "cf75fb018f727a0614d5d4ccbab07eceb05568f6ce30f24df92dc99dd41554033a035a9db4ffb07385f0c905f3cc",
                    "cdfe360812e9b93781a7e59dd40d91bca1a1475d1d29c564ef97d953fb81641568451af12505bedd4628f4d4267f",
                    "d0e9bb9ef1f18ebc991e56c30a7405d61b21bbd800e31681f0880b68a67864f9841a1f0d9043e087bbc5b47aed9e",
                    "74f98641f42c9924fd1b907f3b23f92be8278213ed708e10321b3003c2000081068b60125065890000020ffc237a",
                    "1f5ff0f09844075b0000000200000000000000120032573004040c0081068de00e60e70904a005009a1b159d82de",
                    "f3b2da71611c4ad00f1cd763a33c85b52e63412734c8014c72ce60ec268ca28e23edfe8c782d9c37e1806e26b380",
                    "265d00ae573059122a2950c36277b269169005000000030000000000000012001a01a86801000004000000000000",
                    "00120032e3023008480a3001068d801668a58900180d00ce373281300f0195d078180eee134f498438fdff342f78",
                    "bfb1000720b63dcf9ae073b644cab275bfc42f23bd442636a3049bd7ead115d4477243c5516d53835c763d3f6e2c",
                    "4890909ea4a5d81a3def6c2f3dc82417ea36ed75a0a48dd4c815f563afa550d63d1e9fa88546480d350985471242",
                    "e5772d498f3d9a873061decf0a72fe29b08263d064c38a865682067c31aa4cb6030400653b77dd98042aedc494eb",
                    "2df0d39eff83010264cf6fc421348e96f65903e2080395628c38680180dd7ec9bd87f7e24a6f139489c64e202ee8",
                    "a5bff575d855981f304a8ed3a392cf991eac482a7a6b9c948756f64730b77864268bca5a7cd9353ce30d7123a569",
                    "9b880d0eaee7a8fda02a9be7822da215bf5f863743bcabd9f922372288bb19d86c29a164c41b06277d60796f7820",
                    "3e29ac0f28a900409be75d0fc6868ea80852e47b366ce9bd48a7c4a3d065957caf0d59deb8e13014010000050000",
                    "00000000001200328f02300a101540c1068e0010714209011c0500c4fbb75b7f4a28e70b7bf43a978588ed3db71b",
                    "83eaf1f786bd8ab05afe22fdb5408b0b7068f2298adea2cdb45287ff9fc642f0e64c89fe43b4ce9ee4276562be29",
                    "4255376712bed782d5ed57233f144547acbd5c213dda4266eff8baa209cb3cd2d0e774e9b1f9931cac6eac50f407",
                    "6f48851c6885c528dc1a58a29befc876829726bf495f15b1eea5e673a8d6265198ef75fb756b87cad4f5efb42106",
                    "93ae8dbd60153ae4dd008d97894454724ea579695f8f75032f5ec6548f8e9bf7ced253505986f23b52e52eee9a82",
                    "9020324add2f9f6ccc5d336035fe6b58507905d21d5a311b875b821c9159ef1e8022a95b98f70ed49be3c973c708",
                    "64de50ff8005000000060000000000000012001a0198b90100000700000000000000120032b403300f201aa22306",
                    "8e001650430904140a00cd80c144ec53bcc13a33c54ec88a47fafe5dc2ad4d44643baa97fe618d1ee1fac8b370e4",
                    "66859b4790b53f0ccff084d74221d2af15e91b9455bed86db521245b2219d7de3c687e7bed33eee30d666b3208b3",
                    "084609858c88207292f9972cb2b52cca7f507373c818031dc98042b0f4d5f4396177d63d91d1cb8894bf1289d8c7",
                    "d687de18890f7e50ab2f16c4cfc49a2eefe6d9c8e96a489531d5ac1d72f0b9752c3c8fd7ff055a6264747ebca58d",
                    "0e7ab0224bc1d2941911d72466f023d634eacd2537f5a2d795b394dea4b17003d996839387ae1200be4fde825f6f",
                    "ce0285cc6deb3f5cc08e177b48ab33588d51eab8d3823609e071a92532386d0517b3c993202ed9bd9705d77cf619",
                    "388bbd16d9e821662954f2d25746f52e774be3bd8a571d672f8f030433e69de440d96403feaaacf17f0794044bc5",
                    "cd724bb561cb5e142d48f6afabc4a478edf51a46d4c27512529e5db96e1a469760f856a1c327edb5241f768e5b77",
                    "546c2e6ceeba37da88f0f61cd2cf79327cbb8d83546f9cf9cccf7422accc387971cc031cd7599f7c12cb4be377b1",
                    "4b7aeb4a22b514967205689f726940",
                ),
            ),
            (
                "p_170x114_odd.ivf",
                "ivf",
                170,
                114,
                8,
                232560,
                0xd90dbba9759be511,
                concat!(
                    "444b49460000200041563031aa0072001e0000000100000008000000000000003907000000000000000000001200",
                    "0a0a00000003b54f136be60132a80e140022c0305146184b1745246480ef9673c883cb0f0df6d262cf6644dd6d8c",
                    "29f3943ada4aac507174b3b12b33f21d5cc3544857c5fa3c9dc8e3f70db7be7cc65217cdec7cbec77a3d6d6d47a6",
                    "f02d8bbf52def0605bf1f71a29bf2741752ff3df9c73aa9ce0727a4fd8a3653f4f535bc2ac88c6be1b6b4481eca5",
                    "bdb5dd5425baa208d2b1789b31fd869415772a9397877b2d02f688b3fa9934c4a7379d043737a8da00254a507abf",
                    "7e3cfa3a1dce085ca4557dd53933a55287f9a3709621e4cbc1f987a6b6c2501e2c2ff346bb8ad310914f6efd8564",
                    "83f7c010b3cfd22cf0a44816624201eae080aa8c8d2d569e1dbe2a9456149bc9c192f01cb12cf78ac70496bfbad6",
                    "bf1f5a4ceb62886dddbb6662b28798c10ff0301afce1f13d849d5869429989401fc79c6b8693e72abe27db416345",
                    "29d937e5b370e73e894be4ac91e00801649713bfb3849e940e69fa961781bd52003842129ccb3d3ad9387ca40e0e",
                    "84e2e2e140271c593b38d42a019deff136dce707559cbfe6e9464961e106bdb5fc0c2b4cfd9c9a99d268a44bd39a",
                    "20af4fe4ff513f791da95219da475a2278bd47eb5ea48971c147a1b79887ef3e4ab671023d350b878dcd244e6eae",
                    "7985968f1e86e726fd333c17d0993cf5ed0c304bead5ae2a6cd3a58f9651e67ff967bfc7b4291e5eb1e306f2a824",
                    "9089307a99f89d8795878d339d1331283a1e724bb26fa96318fbe09858c998f0332a23c92192ad6a0961ee60599c",
                    "98affaad004e72a67d81a3f60bd3235cf763776700fcb98064031122f65e3f1d2545c17eb5b3ab64c08db4207e79",
                    "061256adf6b24c23f66318ef7826b2d9fa57d96c411bd6dc5c8119d6ecb1ea06195395977480dacc92f34ba20dad",
                    "49b4cd3db88b2b0ca62beb9cee7f9d2fe90c60153ae01865a9a74bbdc289dbaaf8ff4a0641092fa66b3881968906",
                    "adc15f8e3974a788f2223d45e2fb0db7932ae5ce816dfa3018a1c8dee337ee35334756865953c659d980fd033f69",
                    "d91ddb1e3f58bdc9157686c27c2c46d49165e8e09a9c6978eb0c276126e0cf96c14809e38c5fbda5c2f05a07ddf1",
                    "53f2a720584a057576fe1d243b43b0e57e62aae41308b06bb6500c7be740c57b539104cc97b6ad0a996a50765294",
                    "68dd5d167ace9f611fc0e7212fb823d91bbb9c2a072c02f9fa3c5ab7ddb6d1b90a91272bdca72fbc82b112e03570",
                    "9dc16921e7f04dd683e5e7e3274d605bbb0fe88b54608a29367058f9e70191d873a720f77670fe4671966986d454",
                    "fa7f175e85c07c8d5299c04493e2d90a0f6f69b6848d6efb8f8a16fb298753072585a4d2945f7c46fb8490b5e9d5",
                    "7f414795c8713841e6fb13c585f3e2d85d3fe7e509ad103b4644cc473aa7f81310e8730ccb9e9f24545f9f19a31e",
                    "c4fd5e38353db31baef735542311d58163ef387db358b397d9d77c98188e8116848c669966470d3540a8ee9347c0",
                    "8d6e207e4c70d0ece57f076bdf8415435ae83942bc70bc58e6bc3b9ef8422812876ea63398638ded271fcd7bae11",
                    "a67c7c8e650dad9c3c9d5431f91f0b855f9e54eba132f52a2ec93116f255ebc445bc0fcce603cd7a3be699d0acd0",
                    "2515e4b96cb75a671feeabd2ba4b5284124c568b683c0b748c741242558b3f36f6f4220ad89ab63f89e8f97109c8",
                    "27fee2f6c56f396beaa2d510130fff115ff6edd49454bba7cf04743ccb8ffd5abc125768229c0e18235ad4add372",
                    "dea64cb4d605912584cb482f5653f37fe2c44ef7b93ad56c5c98365b91fffde6f1e93a4e31730cb7cf32bac21a5f",
                    "ca3c26c409e6d1e0265311e2fe5848cdd2fdf58c85ddf9f8a8628830bcb0e461d62e89476c059d097e59fc1d203c",
                    "7aed7ee5bda1aad2742a51cc05bd0a7f30e5a5e107ab25009c8ba35c956bd978e58268b5f060667c14eeec1a5afc",
                    "2001391cd632ea8b1aff2ea244ef9908c26c1555ecff79592e6f8305d866775225d26bcdc550565b0758a11c117a",
                    "1c662d70695479f6c8d3bbf122aa435d5074cce6897e1c1bbb7e4670c755801cca2b41b1f5fa5f02984c638174bd",
                    "74433f043c52a273a771e7adc2bffa98fb1df21c140d61778d4b7a1cbea6b3057b1c43eb101c1febe4a21b2b0d54",
                    "406ba8447261e6d4d9f4fc3b347c92f4ee61feb65c97bff4d6f272758d726fb0bad90be0dd10ef6d9d73e1f5b061",
                    "e61556a1e9e94b38916d5f2f98a9f6a679776baf5a5217ce9c524b2eff941092a5a5ad330f432ae3217ff2344ddb",
                    "ffd931f9ef6454b68c9a581b8f3375c866d8a53e6ab41f0daf7256734e8915bc4eae0a8cd8054d1d2ef4ab1100fb",
                    "43b63dc4bf12edf7431bb5b128b9597800417114a2b8ed46b7f3e1109f7612cc380210dde24fabc26b7fd63bcb30",
                    "a7d0f326012955bf753be058bea0d489fc7c7b4a3f1d05ad07ea1b8d85e2de61b9c5deec29fcd1df5280d72cc082",
                    "2589584424cc1af0bfae2cd177696b5bd5efaad275e1c37fcc079952fca59b78aaaa799890453e6fd84f50d85378",
                    "e7bf17aa21ddcb97aa66c4fca056b8bc1abf8024892841a8fdac75e3e693cc8960593e53918ca2ca555bea2b3c00",
                    "ba2352aeea064a3d0600000100000000000000120032970621037020000011a34030514e384912405000dd6ce345",
                    "a9c0971b8a6ab890d13b00cee8cf0153780bef0157c4156137e6d5aed68212724be6d839505f6ffe4d7a805fcd64",
                    "c3c75da2bcc2c008c42dccafcd38bb6c3c145971fc01876b2ad314a818c1041e35ada661416ec10cb35de129618c",
                    "b8b17969810bf47b5e75627c42eb99b942d10e808d94668008d2513095165107811eb09951b9c2a46dfc86c75cb6",
                    "306e3c753997f7f60f9d40b312be537d9f9fc760e0e931cf2dc660f735161dfa59bead752331798cbf17f6bb9beb",
                    "023890e3ba1f992741021ffe7d17517098e7d5f1eae3cf869360c2b849d0906b2e7745f038e6b26f56206669834f",
                    "31d62ce501d3ca0c7ba70a3d0fc012d44120cf3e7cccd33388c5c04d0f9ce980065d4c47dd14be17ec2e0c528aa9",
                    "690b07a85758bbaeb2aa73a7850fc4a6ca310a1bdb8a2d1f3980ab0234e9dfa7aa8f75fd5ad1a435d4f96f6ab23e",
                    "581effbbac5e585001edc97d6613f8a123552444ccfc3c5a22d8eb790ba316f03dc04a9fcda4e9638b4fef4ac7aa",
                    "8e158a54105333f9126065fb5bde56bc6b5e43b1eb19a1b224fceb910bb03cab526c752b1dd172ed7004c278594f",
                    "5382bf2dafd91c57a48a9959ce3f86cc66a3632ed4553b3d3f00ce3fa2632581255f7f916107f1386b255db0ae1f",
                    "c7afcda072f730c57fd64856a3d7f16bce08aae8411d44aaecc1ad45628880ca478497ea0bf7938d82f850f68d8f",
                    "e8b50792a2aa0347648729cb8b58ce02e7ac9b604788f059c48480363deed83cfed8f31b2b1b9bdcdb959c8b3f36",
                    "5c3aadc2b5c03800f468ffa35489334907841980193f6bb3cb8b585ec44fe8c27148dc39cf99005f29345921b52a",
                    "1572e5218bf625374b22c7ff950298ac382b19fedf9567c8f7535a9ae537ff668f103c260f8e380df214b11ea5f6",
                    "aeba184a12ec24b7e5674828428b5d7faaf46887d06ec8d7978650066dc4286aeeffadcb1b3ceb5fda8ca0a8b160",
                    "3ba5faac9eb362139a1180d936b922ca7bf4ca9cd06229cbe7b7f1690993d013515dd845921760bb8457671b3175",
                    "57a85ca27306590210cc2a78be1e646ce4f891a03541805844440dd0e83414d43a32ec032901f040000051a32030",
                    "514a284894403800dda032f3d667ca220d634808e6a70df34a25e9a701ff805d18dfaa68dba7fc48bccd015d4a3b",
                    "56f5713feff5145ef14a70f5830f0c1a24e3b20733123131dae63bd42df460004e2e4cfb36888d6fb1ddcee3cb23",
                    "9e87206fbce661f72e334d5e47afb3f395c48d1b6cf831206445efa746c58df737d1e5cfe7cb0a45d1fac5839254",
                    "fd9b4216dfcc61cd9e937244ae3e41bbd42ea0eb479ef1af0315f64d73f7fe6ab78c09806727be7157af92481bb8",
                    "b3984abd40ccc3ca4fe5c16a83f3c2d561301ede449d58ba506cc97a28f53e3a985b6fb4a9c5ef0479c1b3a5d6bb",
                    "026c259200d594a86dfbfe7ec0bb69703679aead66b3314affa84c96818df8f46b2df0fda24385c4e1871a43ed49",
                    "d024ef4ae4567f52020269192720b39bf67091da2c142f689857b4b9cfab65c76d08ee1c7726c18461916e3eaf56",
                    "aef03ec2194ce4ebc3243d17252f387b0460de4a0cc6d1d011bfe0dc911bdef7f5297705a299ecf8e29c10960fd7",
                    "02661b45ad17794912fb0a41df7783070de01bda2ff9bd5f819abb0d3e7cc02101f55cbb1b4ea8ef22015931a35e",
                    "451ecffb2042ea943d0d344d862912e8226ec4e342db85c86890812822fea2902b772ecef6d921674a0827c273f3",
                    "c37cf485246fc747a4bcc3ab3fd52de04a45bde232aa32af023201e1000040a347400924a1849d04068000db3085",
                    "27670e3f3939da79232004319ab287dfbfcf4a187a5600ebccfdeecfda6e7c48090ca6c6ff2f4b0b5864973d7617",
                    "33467676907981af36b3b5e657408542a731d4e1d1b1e446e72cef068c081a88fc786eb5387e5752307bafec6c4d",
                    "14331df68b98c340bbecf8579d158697373576b065959534ae1c4e123f1e1bf25a8e89f79eedf32d4e538aca0d69",
                    "3d9503af6b93244b0a3bc78ce7fe074d807dd43776a7e3ec5ab1a50188df3de9b1d29d7727c2f70dc4a652db2bfc",
                    "4dcabce6fdbba213bfb147e4e8f2ece55d07e02f0907dbe88e6851b5513a585911db3021a12623b7bd6b33455ea3",
                    "d2f9d42a6696760cb460e176e80b68916513fe9019df6f31a0031162aae06543b1fe0f1b203bda3217e1712038cd",
                    "219818888e401c01000002000000000000001200329702320202060040a34750010461848514078000dd10880760",
                    "e9b3c5c23eadf9a31888eab921bb81177c45191fc2e3bbcc248a740513f528006708f9040ad1efe9fb120a7006ff",
                    "1dbb9da06286cf99b8bd42819bf430824a562b63408d46dd6c82035f4f84f63b92d085217299d111b537e6306b14",
                    "cb3115aebc83e377ec34c0e7ed599e73cafe4dc00fa8b4d0e12bb6d6158f2fbe56e27eafc8d4fe4123b66f9b70af",
                    "3e313c43010e4f9c8c97303d00fb835e46281fcbfcd39620fb79d1146337b5e5dd21dfedc34e085c5bd9d0b93de7",
                    "e26c6ff99677172721fea7ea01a7f6047e75957ec6e1b1f81b25d34826d46c3b3fd3a34b328d5e0e63c6cc132c0b",
                    "cdafa2e0b28a3f0edb34bd410d8bc182d4a2a7952e58312c978005000000030000000000000012001a01a81c0100",
                    "0004000000000000001200329702320424051800a347600514638491140500dc8a98645edcd280cc8151ce0b1ec2",
                    "4a7509bfec5c01f22e73357085106a8477010a13bdcdd7826672ab2de642758c745e71fbaf0e7ed7218aa79d2706",
                    "8c4c3fe65a3ae7533bf49bc2bf3101e37116ae3dbed71bfd6117690387c7a2320cd5456cb89c00b77bde21a03efe",
                    "4ad3a218c283e51cbb6589e02653eba76f1ddb1ca3d6e7545bfc6a10e1f280cc2632d9fb6d480f38a0fb377975fa",
                    "dd862cd6c296e4a00afba70bbb0e54ff398e719cc98abcfddd2f26acff9b6aa999d6ad50db9fca26dd120e614da9",
                    "e73b8544a28661e1000958382761115a9b966d0b4f4a82073918b0bb5338792049a24a264e6b8f17ea662ce1b848",
                    "aa06f213a7a21740f48a722fa41558bb21ec0000000500000000000000120032e7013205080aa060a347800514a1",
                    "848470038000d17173a378e6682f5c7c88f95b5514e6cb525c8b57200e6cd422991f61ce8287955ac28caed3ca5b",
                    "06a59c9b8a5e4f0896e8a421e0b41c74b9e80b59ecad4116cd10a7442ef1bfe83b2ff5f6de50fd97c2d280767f93",
                    "c74a62e987136b2213b3d5cc1778fe948ff0b820e049922beb81acac7e0b9050f3d10c0dcef4e6d720dbbed47c7d",
                    "407f7fd77cdcef551f7d53b146898b863c20ad5be076e85ead7b1d7841c21016ab301014b45a9502f826b6bcaaa8",
                    "70ded099d7657e5d7135756ffb13baff9f37e81cb9a033144e4b548bb58f31b74580f01700000006000000000000",
                    "00120032133206000d508ca34780092462848000010086294e0100000700000000000000120032c9023207900d51",
                    "11a347800514a28485140500db09304896fdbf73a3c3c5d4ec530b1c49da75cbc64d030127209bcbf3d485f8619e",
                    "ceb7ff265524e14b39cedcbec04a87c1b7d4684eb7683a0630a62c17c3d262f9cc8c9935e3d5cdc947df26c7f283",
                    "29a00cf2b9d3b6fea146878a5796fafabe0b29ac1261ab427466101e9955f9f8475d40215aa609afc056672209bf",
                    "743fcd8b5ef7b628d2b284e94d907abd1a2339944e3160d331351333a81a77d531ed2c447984345774e6f012703e",
                    "304d9d70cdcb074ada9a4383d2a14d05583cf9e53ffab6f6309ea28514cc021e71e9f4e5d63a852406966bc2a306",
                    "48f652304c11f921201de8607292ba5468886cee78593defce15b3dd30719821c6715451729cb61c93fb292814ab",
                    "ffc61ddcb92386ba404caf4cf709ac7bfd617f73815a7238184a54a37d01ee27ba9119978bdd9f5a5ed68f643514",
                    "9258",
                ),
            ),
            (
                "svt_128_ld.ivf",
                "ivf",
                128,
                128,
                8,
                196608,
                0xb3c64b2ef950579e,
                concat!(
                    "444b49460000200041563031800080001e0000000100000008000000000000000b09000000000000000000001200",
                    "0a0a0000000337ffe257c80232fa111000848002080000fc004040d7fec25ffa61e8040b9b68c02ca4fadc15d4a9",
                    "87e70b2f52578eb386c4b08d9ba45bf5e1743354043d5667c3732462d92ccb077ae6406ff4a519f76026345ca7b9",
                    "194fa6b6aa62a57adeca240874ee1e34c2e8e83ee4e27ea20b8e921cd2ff19460d6f375f692452ecea809a9c736b",
                    "9c54511f3dddd6b4602eb86db9eecc04f82cac2998b8c8c5a3ae1e53ba0b2fca39fa819930f6a6c1c1e24fa934ae",
                    "51bab0dd26b4b336192c684e4b335e975c3c2202fca72a92f870b18cf61bc7e1752b529820262a7e8357b485d82c",
                    "31e90ca347f5b7b6ad5c621bf20effaee28257fab9a4c6b89997b5459ef1f3f29db60bd88ca5d50ea517335f352d",
                    "3477efcb0a156b29cda8b1272225ffffd1bb7bae7df27aaebbaee99def025f3ad36905c133d38db23333750bbf6a",
                    "c13176d66f37b69157ca42e631d2e9fdc9a545dbf377a13e0eb62e6671b0e1650d0bd79c4392979570a853e690eb",
                    "098fb041ef5d01cd7b5ee4270b4db6b5477fce44a50703ecb5521b588b012575630db71da6a7b84e25cde6ecd097",
                    "b8292076a03245124492ea38bc2eb32a59e90156d166f55f98e5ffed5ebd7389577fb651bc80e0e7d017fce93c76",
                    "9bce7c00d3616b3ca780051df9ad136faa4d6069c653f96024fc0ad9e5d5a813dd8e2c3dcf01b855e9c8d4a2c0bb",
                    "199ca375e59bf207cc9cfdb438b8eae243f2f85ad8898da1b555e3346da01f18aaf35dab1e26b4b83fc3c619b5ae",
                    "9a1f0a89e41f5235e6c9b35ebf5e8805293c0d00b06a6ab97386657716ff956ea6c92cda11c342bcd6e9b07420c9",
                    "df743866e703b10892ff7ded3ebf175618ed8201a65bcd8cf797d8c7fedad4ddbbb1956e69f4953177612dc5c147",
                    "e478c456965549c38a6ff3faf603107223b23fcb579a010849be5b89594739c6d2f960b751ae41a6fa116a5396ba",
                    "3f44306e1aa1c9cf99b6e0dbaae0d8418dcb4db5786f7ac8a2344a7f91c27bf5042a29acfddc34067413f7223552",
                    "9304ba09a2e7ba1245498d0aeae4da19dcc4764f3e7463c5a7dda963c3d04f06024ba332c70c5b2cc1ca540426f4",
                    "bc497a95020d027dac12577ca38f2cf76b9c845784dabc103de8ac089d8f7dc56fdbdb0970efca934150b1560410",
                    "9b17c63d9da40326c49b14c3d2df25197244ed94ee9a46ac7c48891b81161b64cc71559408167f511cbb9e4581b8",
                    "689715c8b3d9e89d5982d0233c80d12ab2be64376c048bb1a44be0e61dfb036191bff9749d87afe7415c23754beb",
                    "dffdc406f50e384e771d063268494927a1a5d75c2667b48d2348d22e47bd428e69e9e9ec06f1c72230ad46118461",
                    "1a46cac9627909843d26eae43e6ed4845a39cd4e2ea740a4c41d5054e9cceb5d650ee9d96db1d14a18b669c2563e",
                    "42874a2476c8930faf14eec838db2d62b58bafb8dc91c205040ebcc6b2217c6980045357805720bec09f26d70c73",
                    "41ed792f24b2f66fd16bc9a868962b78916908796f9f630827cdcbb86e72390e533567a6756e120087294af7a8ba",
                    "5cfbe7357b325fa1dd02463e41a91f55cc64e8fe01fe7c76830fc5da90b94e322af7252ca656caa92bb4ca887273",
                    "1a4b28e36af42d663164f59381424f6e1ce955e56adefd025bc904de69fbc21d55bb70f7b8f289de15e681c6ec7d",
                    "519166b9fa63f27a61b92581dd3b908e654d0e9f3869cffa583826e8e4e2f804ee801036d1ba927fd8d3cd92cfd2",
                    "a91d4d5754787f571aca36b346c70ccfae4303eb709c4b0b52fa28ac351d10fdd533f948e5f16fabc8c8de48af8c",
                    "989267ed0a0c7eec1b18051faaa6fdc9535ffb705ea31e2c35910052ba3a5625516be4bcdde6508463ab8b49ef4b",
                    "5d09db4fc7bf309a53c532e4929f10c7d5c5d16c78b6893175623f6e0faaa8689ad0c05e861a6fb30c12bd4f09d2",
                    "33ca08a675325b85cf7ea5bd524e4117c5962ab9f3bb05cd7a89c8aade7b90eb36789599b034ddda286f34556405",
                    "f55abe3b66492f48869d2885f83da5d297d91395ae46e3e8364580776ada88b76929e01bbff24816d434881ffd69",
                    "3bbcc89b41bb7acd7b1821328972d6499b523c9421ee9bef9446423d2f503a093fda23f976aae31ae2c0051a67cc",
                    "7168c1187e36851632d6f97c6704467c297c297629099cbe2ed9cc9e415b4eb0f401dbda9b992154cb1537864521",
                    "b389aec21ea7933d3bc9e4eb960873300bb77bb6a473978055498fe9e8067cd2fe278df82e3fbf95b4808f21debd",
                    "a1ced5347dd559e41f4c966d3d6dc02d76b7d903b5cc5417b283629db79d68dee4b5fa4d37944967923d34471e97",
                    "ad1e7df139e9925d22452945eb524ec18dce01a5b29388bd661bfe5f7e8a4b778f58aa42dd404ab2cebff11bf34c",
                    "d1a768505c764fd835db98fd1bae34870041a7d07b781054212ef687a998512d5ae1528254fb62eb7d88f5d4a06b",
                    "34826fbf3eb48a412f449a910af290725d219156ffac61fd4b93bc7635ce8eff0c8422f6e629f75743a7f974eb7a",
                    "2b021de61104aee8a5a00d27f8a1caf738944d146ab05cb8e57b4c91d9120e0dc32742d93343828293c8b2cce940",
                    "a52e2e75886c59574b364cd84bbbf019869c9007e65c9b9802d39f59b6bcfa5b6806eb13ed722055e2c4d99ad258",
                    "a33483cc7b95e5aca801e81c4585478ee6eb6ed145e91315b26a95e43abb71f6595ffae8b77bd2a5e50ff0eac853",
                    "0c67b1e17168d87a927f094583845643e5729506ee25b4bedfebba362667a8944467abb12e3113c1e65dd4066421",
                    "e142f83e4fb02eb8eb3e4e96807ae23dc4b133e059f25f8786b5a1ded7d7bb8f6356d4e0fa5abc1f831bec79c4c7",
                    "1ae94c2e2e1b4773bd4dd8f1f8fe3d10b50cb041baec4f42162695c04aa82818e960c736750955d179856ee8d7aa",
                    "38e4c3ff90bd3f0ae082a576791f49ecbe725ee2e486d253784e9ac564e212beac02b5263fb60c3ed672a5df00ae",
                    "ac5050419641345d7ae282a1c2995f86fb391fe4ea92948ff12578c49c410ff6b6dd32a9a5be812632473476a8ac",
                    "432f486edcf5ac1efed3e8d71ad509f3f388720c52e75e23c03469d833525b18bac5d61faecd0dc27ce5a83a1fec",
                    "26a7e7b05404ff9d38274d7182df2fc1915a73fbb2489fd041963232fbdb4e8283b97e70a55f804996067c7079a4",
                    "fe2573fb8083f0a1b80c5a75c07b1fb539587ccea52c2e07f6b40d97e58dcb2660767d6310498cf7ed54d754d0e8",
                    "ad2231d35a74ef96eb960d1e282300000001000000000000001200321f3002000000002a40000001100080009242",
                    "f3d386eb693416b8b65c509a9b80550000000200000000000000120032513004008000006a350000009f00800092",
                    "4326f17b37662e168098decfc6c07a3ce9abef8f89e0e2d1b980f9815900fa1d19e82ee2eca6934696b9a317364d",
                    "0f34afbf85d8daef0bac646ec59514bcc36c80250000000300000000000000120032213006000492492a40000000",
                    "80008000963497336dd8811bd2c34e193b4764899b907700000004000000000000001200327330083f4000006a20",
                    "0020810409e0180092462bd61afb7767de6246d2b5db8643cdcc1af4b4ea6766ef0973e903e841a208360b911519",
                    "959dcb6dfd27aebfbae75f4f6f3b3c02b86590b6fdba5744e2807cc2ef66e19868e7d27a9391ec5bbd790ce6493c",
                    "a08e817395411a8a305aaf035396471c000000050000000000000012003218300a000000002a4000000080008000",
                    "87cac57e1c440309be55000000060000000000000012003251300c008000006a350000008000800087cc6a74a059",
                    "1f0867a96c36edf43702e8733ee1de426229632b3450a51932f236904d16ef61fd3c805f17b4f6e1389c9d5638ed",
                    "46063aa7043678fab6d65b7f34602100000007000000000000001200321d300e000492492a40000000800080008b",
                    "882e03ac9cd8795f6dc2296222",
                ),
            ),
            (
                "p_160x120.mp4",
                "mp4",
                160,
                120,
                8,
                230400,
                0xa9adf0f7010a08f1,
                concat!(
                    "000000206674797069736f6d0000020069736f6d6176303169736f326d703431000003366d6f6f760000006c6d76",
                    "6864000000000000000000000000000003e80000010b000100000100000000000000000000000001000000000000",
                    "00000000000000000001000000000000000000000000000040000000000000000000000000000000000000000000",
                    "00000000000000000002000002617472616b0000005c746b68640000000300000000000000000000000100000000",
                    "0000010b000000000000000000000000000000000001000000000000000000000000000000010000000000000000",
                    "0000000000004000000000a000000078000000000024656474730000001c656c737400000000000000010000010b",
                    "0000000000010000000001d96d646961000000206d64686400000000000000000000000000003c000000100055c4",
                    "00000000002d68646c72000000000000000076696465000000000000000000000000566964656f48616e646c6572",
                    "00000001846d696e6600000014766d68640000000100000000000000000000002464696e660000001c6472656600",
                    "000000000000010000000c75726c2000000001000001447374626c000000ac737473640000000000000001000000",
                    "9c6176303100000000000000010000000000000000000000000000000000a0007800480000004800000000000000",
                    "01184c61766336322e31312e313030206c6962616f6d2d617631000000000000000018ffff000000186176314381",
                    "000c000a0a00000003b4ff736be4010000000a6669656c0100000000107061737000000001000000010000001462",
                    "747274000000000000a9b00000000000000018737474730000000000000001000000080000020000000014737473",
                    "730000000000000001000000010000001c7374736300000000000000010000000100000008000000010000003473",
                    "74737a00000000000000000000000800000418000001020000001600000003000000170000001500000017000000",
                    "32000000147374636f0000000000000001000003660000006175647461000000596d657461000000000000002168",
                    "646c7200000000000000006d6469726170706c0000000000000000000000002c696c737400000024a9746f6f0000",
                    "001c6461746100000001000000004c61766636322e332e3130300000000866726565000005b06d6461740a0a0000",
                    "0003b4ff736be4013289081400219830514630401050cde16225bb10cc583679325ebcaf0bdf9344e5b54de81f93",
                    "a8ce7f76e79509d0873bf7c63e482847d60ec209ff5296bcc3ed79635fc0fac3c2b861297dd59d49ae0dbffffa07",
                    "2d3631e5ae0561e36a505e262b10248dc7ed2ff0a6476820bc363894833219254e6fa882004937e68896ba7a9204",
                    "a11eac3d326e1870a44b9439707b362b330a935236f32f9444ccf85e3dd67c9cb2135f70434209828d53c67d03d9",
                    "a6bf515e840f6bc4deba813a9ed8699b2906165d18bf42bf371da6ab3d101f1b0a7fa2e77f01a3fb6dd357938992",
                    "e5c00885cf5719a58138351902b1e54d36886f1d1d0b7ba024b78ce24492467d41c424cf8f95cff0effb3c07cda4",
                    "a36bba2915ca8e80b9e87cb9f031a70c9f13602e83cd72bd3a1a1aa7a64c977e326c69eccb0faa22d63cdfe7e50f",
                    "ed81fd931a9500801df0dc78ae06d9c55a256ea8ebaf3e984630cb12254f6362b4665c507996abde8fbb1f26257d",
                    "c68bfd909ae89f245618910e8a299b367b67e2fd68f873bed11c2ec6ad56f8a50fb447f530b9a4c0805b1ddf30ed",
                    "1a68ff11cb4a3e2f0394c928a50ae32e6fa61c5c88fe379e976fc4fbe49c8b7a8b3556ea045a63ba455c643e572c",
                    "972cdbc1eb1f58ff1a5096413504e1af5f2ac0ab31b9f4bdfe7bec99644cb45290b062d5e92e202713823a2b88df",
                    "491bb785712acce01273c65f6abc8f833fff9ec89a8872cb0bcd112e9c2a00142c3c1056d49e4575f14ef6e68db8",
                    "36d84f9eec8035322e179793f2034a8933cdf5d95878220f0556651e1d56880787a56dbe1e19bfb6708b16ac1728",
                    "ec988a4c8d2d65893d64decc09c0508d488f50b61b03398365f501f9b55ffcd308d76be63c7c46271cd8c4a71b8c",
                    "e0620cfe9833008475eac867e8df0062157692a87eb5deebc226203cf5eb794cb9ff78f05fd559f064f1aa37c7b8",
                    "980b678b19ace3239851564cfa1e41163b29048d640ff260aa0b2d185c55b3ad28733c85a01d0abb393ffa13fb80",
                    "61621b0440b01a2a38c9c08b2e62d722fb71841318222072c3f3a2374dc7a852e87291bc7dcc991b650548823381",
                    "480f0716ec8e49cfc5017163b5bc5151d27e4ef10066f041ea7043d5ca3974500f7dc296c77aad41a22756d981ca",
                    "0b26652c74793cbb5983a22db60ec44e2d6e5aba1d41d77d8de774ae0ba43726084b2d123a550d4b96f2e1c545d7",
                    "5231d3eb47ffff2d0d71de32cffdf6cc92455c4e881b645775cc5da549d6c17abc06447a28ee17d49d4370f343db",
                    "99559c44108155b922852544e2824dc320043f4ee42b8ddc8783b782a946a1429f5ed35ab7f3f63bffa5a527f29a",
                    "703b448709a5e6a1ab0b87324655af777df0ca6ca759ecb0e7e957441a029003ffc807ffdd730b25110c74c373f7",
                    "a4b2e517b1ae3a2b46f3820cb7ff7dde6a0cda64d4dfb85149ff003e57da205632b90121037020000011a3703114",
                    "4e3049705400992721ffdb14f0dc63286fe0c70b6d6b86d7077f78fb43f0b682ebf753e2de5edbfd5d81817c4804",
                    "4a2d8815aced4ac442b0c0b27d3ce34e8495818d6f554a3f0a6f16ac4b7f2e16cd876df196bffd3986104f44fb80",
                    "c93e585e6a346cb6e4093130428026d6f78cd69e0bc947d2e04d9dc9037653cf04214dc71b8cdc7417d6029517c6",
                    "3db39ad19e0583b7ef5b7f43bb52a80ccfc0e5e2919bc6ae6a406d6523227634767c9c40322c2901f040000051a3",
                    "2831144e3048101e009cf756e0d1e3c089771ae07611e6d422e9b31ceff232d7f0f89df432163201e1000040a347",
                    "800d34e3048000e0009cf58da4c032143202020600408348000d34e3050000e000a529401a01a832153204240518",
                    "00a347800d34e3048000e000abbbf49032133205080aa060a347e00d34e3048000e000b2b432153206000d508c83",
                    "48000d34a30500004000c48d561032303207900d51118348000d34e305010440009835598aaf638f09172c9afaf9",
                    "8028c966aefb3cadf54db303f42b1b8783d6",
                ),
            ),
            (
                "p_128_default.webm",
                "webm",
                128,
                128,
                8,
                196608,
                0xf3b8de7feb3351c5,
                concat!(
                    "1a45dfa39f4286810142f7810142f2810442f381084282847765626d428781024285810218538067010000000000",
                    "08dd114d9b74ba4dbb8b53ab841549a96653ac81a14dbb8b53ab841654ae6b53ac81d64dbb8c53ab841254c36753",
                    "ac8203154dbb8c53ab841c53bb6b53ac8208c7ec0100000000000059000000000000000000000000000000000000",
                    "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
                    "000000000000000000000000000000000000000000000000001549a966b02ad7b1830f42404d808c4c6176663632",
                    "2e332e31303057418c4c61766636322e332e3130304489884070a000000000001654ae6b4239ae01000000000002",
                    "30d7810173c58893928f55711cebb39c810022b59c83756e648881008685565f41563183810123e3838401fca055",
                    "e090b08180ba81809a810255b08455b9810163a29081000c000a0a0000000337ffe6d7c802ec01000000000001d5",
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
                    "3130307373da63c08b63c58893928f55711cebb367c8a545a387454e434f4445524487984c61766336322e31312e",
                    "313030206c6962616f6d2d61763167c8a145a3884455524154494f4e44879330303a30303a30302e323636303030",
                    "303030001f43b6754527e78100a343ec810000800a0a0000000337ffe6d7c80232d907140021480000200028d7fe",
                    "621822413ed005cdf82a0f5960c1fb52c12f531dd9d827f846c9ba28a7212cfc5900bb0e3a7104558fba00f8ba19",
                    "29bbbf07ffec042150359511e0342f448a836248862a0897d8f256dfe0760f09db839651f72fe11730478fd93da2",
                    "8f2678eb69bcb7cc2db0c8f4b154019db0d21604e26f355ab5125bccd689832544093dfc5196613c046f3993a24e",
                    "b3e9e24732433239e80d7d32d46c245d538af61b70fe756f3a159a2c6168848f28731afb9288575f8e40abe25de0",
                    "17c4e9f0932606d716d2f81e87c576619c80488ebe8c9a673e0f2cf51776cd7e228976180674f6a9f159ea8df200",
                    "51a183352fd5fe21b12b4432a1baf9d263950e1fbfcbc9d83d7ebb5603061d51c9bcd6b422f28e764363eb9592ce",
                    "bea0b35e7babcad4cbef95eda1a29e44f33d5ef792343d03ea2057567dbe56cdf69aaa83eccba4bc38e54405c2dd",
                    "5728041841951f546ef5665d95f0dd5477dcac83e5d1fd53f2e92d1c6a1ef3e50ae46ee492a6e9f83f07ee19f314",
                    "9cbe3f260a411f89bcb2e84723d1c52a305b30effa9d9f42dca1f3c609a14f585ac74783de835e09f154b24e0de7",
                    "b45bf9b02b7d4de13881ecd199c3e1ed53de937a5fce8cc1a480533da2b3d634981269396cbfbe08725ee247a7cd",
                    "198fad439c5cc88e2004092b595cf0df80e8306a37a6033dab887bfe924c222b16121c86cdc109fa811b127c5473",
                    "bfc0031a3828aaff17c298c8a27a82e741a6fd32cd1b7bb7037762ac9d6a9602f54b7e5a5733f4258a464e59d6d5",
                    "362819c65983d314c759db4957c556d6ae6ba9b1f4979e0854248d0efe8ea76a0c1517fdda8fb619102da6e6c777",
                    "c498b4aae8d4f1b541db82ae6e3b5be68436ec4ba0f5d7d0c706ddf7ac75ee4d2222b13a06f27a5b400c9edbffad",
                    "021344d406ed6d68090142b81261d7fb69936f2d38762a9e90e2a5708ef57f71532beaafce1e0997658b283e33e6",
                    "43182ba593b854f8ce2f9b1aa631fb10110ce53d6db714ae6012b83fc5e859864bf838080da560ab7fc8d32dac26",
                    "cf7b5b6c87494c55ddce23be3bb28abd017d56f859915531f70a95889cbdebbfc9d1a0c96410cff26b5bab27c43d",
                    "59278278a941b4b0a7ac571b44921bad3b8b3f4fff2823db5342846fb134f389015d8e0094184843699ad20c176c",
                    "f34457e2dbc33227a63ab10d85cae4df378f52087838501f23a7e28382bc7d78044ede6bfbff31f0b9c95af312c8",
                    "d9ae8e0905dc022b5df557e7b75157611fc961f3ba7522c7e426529b77be0faf8037e7a2e8e5f2a1753c0363bf09",
                    "9e8301f7e6c3a4932693562533bfd6a23a95c5fa6332f360e3a9a95ddb63c5fefb5d6afbc8a8f36d8c72acb32209",
                    "ede3f152059fd00ba3409b81002100325621037020000011a270300004960440009926a75fa3caf5ec8576dac37e",
                    "7010eece9b22e8452f3fe2affa3e02b88896bc7ff21fff5ea6b52df58acd1540b18696f28420f0debd143aec980d",
                    "c9267419e29af60d577b8a321f2901f040000051a2483000048000e0009cf54cc02d81ac47cba9ee91ed5ac0321c",
                    "3201e1000040a34690000048000e009cf49f4a98eb2b656a5d601c68a398810043003212320202060040a3478000",
                    "0048000e00962440a387810064001a01a8a398810085003212320424051800a345d0000048000e009c25e0a39881",
                    "00a70032123205080aa060a34750000048000e00a28b40a3988100c80032123206000d508ca34780000048000400",
                    "bd0ac0a3a48100e900321e3207900d5111a347800000480044009832c2349ce0df0707f5214d81a1301c53bb6b91",
                    "bb8fb38100b78af78101f182039af08103",
                ),
            ),
        ];
    #[cfg(test)]
    pub(crate) fn inter_fixture(target: &str) -> (Vec<u8>, u32, u32, usize, u64) {
        for &(name, _kind, w, h, nf, _bytes, hash, hex_data) in INTER_CASES {
            if name == target {
                return (decode_hex(hex_data), w, h, nf, hash);
            }
        }
        panic!("unknown inter fixture {target}");
    }

    #[test]
    fn verify_embedded_inter_streams() {
        for &(name, kind, exp_w, exp_h, exp_frames, exp_bytes, exp_hash, hex_data) in INTER_CASES {
            let data = decode_hex(hex_data);
            let mut frames = Vec::new();
            match kind {
                "ivf" => {
                    let mut dec = Av1Decoder::new();
                    let mut pos = 32usize;
                    while pos + 12 <= data.len() {
                        let sz =
                            u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                        pos += 12;
                        let chunk = &data[pos..pos + sz];
                        pos += sz;
                        frames.extend(
                            dec.decode_temporal_unit(chunk)
                                .unwrap_or_else(|e| panic!("{name}: 0x{e:08x}")),
                        );
                    }
                }
                "mp4" => {
                    let (cfg, samples) = parse_mp4_av1_frames(&data).expect(name);
                    let mut dec = Av1Decoder::new();
                    if !cfg.config_obus.is_empty() {
                        dec.set_config_obus(&cfg.config_obus).expect(name);
                    }
                    for s in samples {
                        frames.extend(
                            dec.decode_temporal_unit(&s)
                                .unwrap_or_else(|e| panic!("{name}: 0x{e:08x}")),
                        );
                    }
                }
                "webm" => {
                    let (cfg, samples) = parse_webm_av1_frames(&data).expect(name);
                    let mut dec = Av1Decoder::new();
                    if let Some(c) = cfg {
                        if !c.config_obus.is_empty() {
                            dec.set_config_obus(&c.config_obus).expect(name);
                        }
                    }
                    for s in samples {
                        frames.extend(
                            dec.decode_temporal_unit(&s)
                                .unwrap_or_else(|e| panic!("{name}: 0x{e:08x}")),
                        );
                    }
                }
                _ => unreachable!(),
            }
            assert_eq!(frames.len(), exp_frames, "{name} frame count");
            let mut yuv = Vec::with_capacity(exp_bytes);
            for f in &frames {
                assert_eq!((f.width, f.height), (exp_w, exp_h), "{name} dims");
                yuv.extend_from_slice(&f.to_i420());
            }
            assert_eq!(yuv.len(), exp_bytes, "{name} yuv len");
            assert_eq!(fnv1a64(&yuv), exp_hash, "{name} FNV-1a mismatch");
        }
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

    pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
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

    /// Embedded 64x64 AV1 Profile 0 10-bit (`yuv420p10le`, `av01`) MP4 clip (6 frames, `libaom-av1`).
    pub(crate) const AV1_10_IP_MP4_HEX: &str = concat!(
        "000000206674797069736f6d0000020069736f6d6176303169736f326d703431000000086672656500000c3e6d6461740a0a",
        "00000002afff9b5f380832910b140021a0000080208080dd350063ffc458623046b8d2e29914cb20f15adace446fbf2bd01e",
        "3452e3d7da6ee7758daa3177af2a78a495f8922511d735024d04e324a70410ed3484791070ff1039a6bfbf3a2e308c0fc05f",
        "09bc44e74fd81b8abd3356abdb82587cf04daf42df5b027eff089bd17d68421bb278aa88fd3566de3a0ac9028637c20da81c",
        "1d7f985d558d1836b380148703aeb51cd3cf230ba446203bbaeb7874ae5befa1b16e57be29cd112c69085dd1821e4e3ec00b",
        "ffeda7d836fdded92ca9fe782e8be58151c80836a6938e7470f298444c4427263df0b0cb87fba9875a1084720cb6a227d5b4",
        "d6a9400037eda9109ad98bd158bbd824cd9c1727f2b23b660b4dacb56361381bb6cc337faeacd9590152d4135fb68793e55a",
        "d1a2b2d40345f0c88acffb261aab6e6057f52227ddfbdaa736af12c4b1bd98be50af897713154d3aa65950c6485272b4ff2d",
        "1ae053c53de66e679b90df3ee90f210764d89d494957c2d369241d09fb77b0e5cb85338101d1e919fa93c0cf71ec142630ec",
        "ad4f714d556745df21f1564b661edfee5ddf393abce4e735c936e199e1878641a5d7a1fd205fba45ae9130344efcb58a6bb7",
        "66a7cf7642e991e3257fe2ca1c1b712b603b774adbf6c167c6a57f3064e094a609b19e231c4d9730e409573e5cd0c1f126e0",
        "86b095d94c10c17887854f672422f213de1478d71f69e48492d10371e571c5d43734115a4693a8b388f3b01c7d38af513391",
        "b605fadf3228dc095cf959d3fd745f91ded834525bbf0d8b0ffab0b027b14c893cd3a557027349539d942a6d2119a134c500",
        "83fbadc73d7f2dd3772d7da91a45883eafa0a540ccbb48029d6b67d229e39d089fe0235eb18f55070e9748d62d2a176386ea",
        "6737addc24a9d9d04c03d045d364664bf38d2b397b1b19997910b97f0c1f0f0359a8ae8b8c0854ea5f715b1bf317fbf14971",
        "e137d114529847f94e4610255d534a82e4e9ea2322cea11d7576b9fc6c33b52f4b2f98da770df11b6f917f64e97689247ab4",
        "17f70ad263a8c533aeeaa572f64c49baf2dbee4380782e3739a75f36ad587857790dfd5470a7bf3129e612f0e61efaa94530",
        "286412a2f1621afb37e17c464e8f0538241d0be2c877446a0ece7206cca0524a5c9aebbf0f8da650fd3f727d4462f623439f",
        "ef57058a62879dca0f7fba663cf8d56b202bf01443b0c1f7bcb942da0b01dee6e9fd6b426977f665155e159ef4b2add2e1b9",
        "6e5978b0883ae77c62d4b148005dfa1c0ab92610a4119be8c9e8162632ad824a39f04018b5628847d1c1133282b8899c0921",
        "5d08fa69012dc757c7df2516a67170539cab1093e911a4085abdc2c0eeb77f29ec81f81525d45cd91b503b8ada0f3f7832ab",
        "6746bc9997c632c5c55ec323df3709d886dd98aa30ddb1de13acfd055cd852f1b648df9bfc4d2a7d7128939c57b6af1a3f11",
        "9b643699bc75d428dad0461a1f53f656f960bb3cb9ac8d18640fdef51210cf373afb9c6a678127b269e9f3937efe5ddd0a13",
        "5331a37a75ffff19f06f7af9aa3c61e1a2cb54d008b28a69542002dbc589ec4196e8bcad34201a5b11f05bc2d6f982651f62",
        "2422893fc38b641b54f7bb0cea62ee2b2d88c5ea7e1e71d6e0fb83f485dee168a6b7c4b31b4768701cad3c6a58f79b70ed84",
        "9f7eb22c1620c83845d98ede280dee26952c9a8010ecfe5c81db84e4fa6809e54f3450f9ca08c0d6d84eef88cf3c3c0b73bf",
        "ca0339cb9e277093cab6911b30364e622b9361b56a68ad73c5caa4a0dcc5075dd050da35a824b5a694bddec17371860633de",
        "2fcad7d58ad79e7bb4ae6abb3819e13f3117646e05feca0ce66c356f9710587be95b9910b417dcc0712162154fa45d3eb64c",
        "be6be28e2ba7a0cdaf17b53b5ccedcf34bafdf59cfa294d2efe675dac775bc4d1758b6256d281e8f60e255bcc189de405755",
        "1581449fcff67d7fa43301f1a87e69598a8e5c4446546b7f96028c6402785a0c138e82eb1e4032f5023201c0400000234d00",
        "00010048014000dd70c9d9528c39ede3ac955b9390d7ffa5e714396752f6bf17be3914c54c391e2737a30315c57e3dc4d650",
        "289d514a5d44bb69c602e2872d69105cd4ae005a00a39840f8ccc927791caea6ff9291832ad429ab669812f8978dbf641221",
        "6b4c7c2cc2c070019acdc08250e5f9c50608ec2bd91ac4fe2f832e982cc2c7705bd563c0641815e724ed9ceb4f7d2fb5f580",
        "f7bc2c204a83c606e5590db4ff346e293f3b049cb476d7123b50f4c2f61b5525e30420c4adff069cb8f03eda8fb27aa49b99",
        "8779ed7609a6dcc65cea9bf5f9e4075c6b2c0bcf9818917fb2cd10c6a4c6c97cdd40ea6be1507c5e50240f1287dbb8de4ce8",
        "ab260cad8957f799668f91096357d8c7a5c82cccad0fee662e35c9367c05381ca32ad41bc9be5483514045b1767bbc9d9642",
        "05feb2ee0c2b1bf471d1b5cfed72f5a0a2f5d081482ea222e003136f69d42ce9b40abf4360161069ef6a94e94b861b9b793d",
        "09ec88cc5acd2aaaad1d441669b232c202320260800100234d001040021004801400db2647e30a7f619b3924c8b9e234340f",
        "c82da51b432521bd6a42216d938976a858dcffa0028ff7742b9800f6d000c751197d1176c129f4adfee01f7ff537253d3995",
        "1aea0e21e30e6b3a00ef4c71dbe374c8b919ffdbccda6b424970041556b58877ed7b10fd1ed5b05c6893d026797e6b289388",
        "59d146ee4304d36914ae88c0fe84f9e29a0c705b29abd85e4c79d9687b0c8679759f3f99fd03159b0cbd3a9c6f873e075c60",
        "574d8aad0a292e3ee5a405338deb58a1863b0ef8ad5676e6f5bc32fd8e9e86ab889ac36a8f3c427ebb5978456aee9aa6c6e5",
        "88d5336b2b0730f0d998bd1759df78d524a22f35f140a5fabc1cb2073083e0e8207ad1e0caccb7ac7b937969f6237bd68f2f",
        "6e95c0785234a4f5fdafc492fea286c367009c30de9708c4c82d6d428d2aa7d40ca11a8092d540329502320361020200234d",
        "001041061004100400dc1688cb0d3059a38cade2130dc0597bd5329c1816b3ac0c6a13aa9c49c60738bce49207186508f572",
        "3c66faf581180dd0309b969aad18579b34b5e38dd223b40e674b1268705e62ea4682056aac62baaecbaf09896995ca892f11",
        "b5c9a97ae5acea469c9e4c192828bfd589490a2a946cd46ba82161db1e7cba3063e71998261b64cc71f481c52c5dd4057750",
        "f3e613c87e69e9ccfc138dc8b67661913c21a3601bf48eaf4882e2d53ef3e1b5ed812df477cb2b146812b7c765325f0738a7",
        "2be2648125e67222ff16eb71e1fd9f5d58ed89c4c5660c586499a7986548191f4310c5c1bc4e67c2b26f1919813fcb457231",
        "cd5561946a2e7bd626634e91243e3faf3b8e8032e602320462044300234d0000010041014000db4e672a14ae17335e4df3b3",
        "22be37b95ce42467568448a4e6ffbf0c2557473e5e767e4987e2779ffcbbfb7cb91a38074212ff2258ccdd8465f0b026cf05",
        "a98e3508d0e4af08c74a78b155cdbfcf7e1b89919db7355e1ff0012a5169dcbe30ec85fa2a363fc1fac8ff4db9c66b1c80a2",
        "e95a78f8c53466f2c9952c95e44d24899763a074bdc0d1e304dfa28ec5590ad446adce67d354684f7d768e152ce1642e40dd",
        "f82208774b11357c8a92f2350f9d0680111ee777b0387fb05e7896ad246531be03e0191f93d5163fa49caf54f9c0350030db",
        "4e1bab454ab26d84265662e7d5a0882bf64a0c6cd177fee24ba5215a6ddf037d61c9091091aaf4b2f77af22a7b95d4c2f39a",
        "133afddff3906d7d06ff4fad6a64d3e5822f90a4d572d9a6c1c0fb8165207212d869dbd8a1593b875a91cac0deafc498b4e5",
        "f659d502b7081d2887d20574ef279b30142586d669e90ff24229d7b0d22832d502320564068c00234d001041041015101400",
        "dcf4201007de9c85c530e53196c1e600c83a7bff218a7eb88611a0ee8c758f0749cde2bd5f83dfed23ee65c98dedcb0ab9b6",
        "77e173ebb1e91ee390ec426065ef945dfed4c1c125f85cccd8987d30ce37f8a1aff1534c2ef99c5ca1f1d6285b8fad58f1e7",
        "78e8904dc31e695215b9f5e858783012314a0e30669f0892542d745c77e4ef29fc2886b31f78be8f1f53ab488f36c3d78ea5",
        "052bd90736e519ed2d65df62679dc4a1335af21cb74ce22f8ae30e2999efc65cd641d4600667c17e5a3608e2085eb9b12aa5",
        "20df0afd12d34e18bf89a54c85ab5c07f406ac2c22fabdf8bc71f02c02588b73e44381ad56994780360adb5b4a420f76e7e0",
        "53a8bb2f0d14067fa9bad2ca85a2dceb8409d222e093d65343b70c38219c69679f6e7887cbcbf86dc1b6f6b3d96896e40cd6",
        "92e7789a61fc6adcb415cb7ccca24333c4a8062c0b199775000003246d6f6f760000006c6d76686400000000000000000000",
        "0000000003e8000000c800010000010000000000000000000000000100000000000000000000000000000001000000000000",
        "000000000000000040000000000000000000000000000000000000000000000000000000000000020000024f7472616b0000",
        "005c746b68640000000300000000000000000000000100000000000000c80000000000000000000000000000000000010000",
        "0000000000000000000000000001000000000000000000000000000040000000004000000040000000000024656474730000",
        "001c656c73740000000000000001000000c80000000000010000000001c76d646961000000206d6468640000000000000000",
        "0000000000003c0000000c0055c400000000002d68646c720000000000000000766964650000000000000000000000005669",
        "64656f48616e646c657200000001726d696e6600000014766d68640000000100000000000000000000002464696e66000000",
        "1c6472656600000000000000010000000c75726c2000000001000001327374626c000000a273747364000000000000000100",
        "0000926176303100000000000000010000000000000000000000000000000000400040004800000048000000000000000100",
        "000000000000000000000000000000000000000000000000000000000000000018ffff000000186176314381004c000a0a00",
        "000002afff9b5f3808000000107061737000000001000000010000001462747274000000000001e8700001e8700000001873",
        "7474730000000000000001000000060000020000000014737473730000000000000001000000010000001c73747363000000",
        "00000000010000000100000006000000010000002c7374737a000000000000000000000006000005a0000001780000014500",
        "0001180000016900000158000000147374636f0000000000000001000000300000006175647461000000596d657461000000",
        "000000002168646c7200000000000000006d6469726170706c0000000000000000000000002c696c737400000024a9746f6f",
        "0000001c6461746100000001000000004c61766636322e332e313030",
    );

    pub(crate) const AV1_10_IP_MP4_HASHES: &[u64] = &[
        0x6ee211f75ba6279b,
        0x3c40c87214be4f3c,
        0xe71fc269adf81580,
        0xf637c70a6712bb8d,
        0x875b4f8f5cf0f659,
        0x2e2dc9c532e39027,
    ];

    /// Embedded 128x128 AV1 Profile 0 10-bit IVF clip with CDEF and Loop Restoration (4 frames).
    const AV1_10_LR_IVF_HEX: &str = concat!(
        "444b49460000200041563031800080001e000000010000000400000000000000a8080000000000000000000012000a0a0000",
        "000337ffe6d7ce02329711140020a000002108a00202dd300e01ffe22c3118235c69714c8a659078ad6d672237df95e74f9a",
        "39a4f786616a2beac3b1e4fd28531c2d892161f5f0ab64f154dc2a149a927467e658facd257b34098e4336ee83c3b2870591",
        "953708c3be171ad2dcb1e7382420b941a261a29e5efc406b37ceb4da527454cc3be36681ad0d504c5fce2aab003e60dcdd7b",
        "1855f48c073e732e359c423cfec76e8a0a4e1b38361ab6b06568774df08036be50a90e41af62a409d25850bc16c5d2144b9a",
        "1aa7afcf6d8ccc37441ca9d0162ffa0cd82497bafa45b6b8979bda4f0735719544eff3bc380205802ce2bef3684acc3226d3",
        "a926caf526b5e14043074be022907520f76cdfddd759f8ffc943d8ecbf38e33ac0cfbcf0e9cbf8b8766c6a37ec822e03d727",
        "32af9d61f9ce0f20a79a01aa9c0a9eaccfa582529a4e0960220f2a1d28d97798a1387cb89f9c719fb2701ef6ea27fd27172a",
        "bff3955f73ed15934a8b26630adfc8c04c05757df77e890f7abfb78e10bd69976a674c47f02ce83b5bf76fc6b47063169522",
        "6a5c31f15b32040f411a2310d8875cc9129367bfb4ed0def6d02daaf0216ee8819f6581ddcb436130b5767a5e02ae79153a2",
        "a0f67aad4a20d55bd3680adfbb71ccb3b0772a824ba794224f4ac0587705430bc310572020a033cfc07d2bc42a4bc1c01b79",
        "07ed456c06861acaffd7d9c37b10e30e7b745a66ed4c73558a0462b174eb07b825b658f20139806d2aa8de0207e2aee1d527",
        "a7cebecc5d6e3b86e6bb3132263050c1b3c152e0f7dde68d7bc7bdbf253cb1eae7ffb814e49a564d85b0c2efe417aa8d34d8",
        "0b9af23ee974e7fc830396d0eaa0707d49deab18cf4bce7c2e6e3272d4d27c319b54e360c908d68ef4e1149af89e5f445f43",
        "9e00ce80519987f87e8e8e9c8623af54d6c9de162813b196018641b65d5657ee18ffaa7a3706feb4a82ca5f6c48bc72ff110",
        "d176dac3c3301f29b31fcd9572cb6a58d5ecfa715fd3c90714fc9616429be99a0e725328f7eb26cef731474100ac44d74bd5",
        "9f6340a056e14ff7f5ffa61c87205fee4d2a8bb38a9937814ce871c4f22e700e48fbd9579152b967c541a86588e3cd7f23ae",
        "fd1f7e1d514270790929be68fd9c33a4c0c1b538092d1da47fef337ff5370247113317e370fc464214cdb8000fda62e51381",
        "039a589b42757be9b1c1cf64534ed62b67a71c36ce6d0ecd57962a1bf3bccd3264be4827dd32d3c7258418602426e7c70d1a",
        "7c285f26b4005a7c8e596c53adaf0f1e1a600738cc53da3d23b358f4a4544e746ea245a065a10505d942b83faeef4d1cce3c",
        "41902917093b92f19c1fff294039ce9657d69907a7c4c8175db1e11daff1b149fb8efe9ddae457a3a22e7dd7e416dab52427",
        "c4a7ba2f05439ead18bc719b737772eaa97b4246df3a1cc6c29bac17fb933f2875eb681a3411063b33a5a784d9c0fc892a98",
        "4736b42bb8bce236acda8d94318bb7ce2453150cb156d59684b510fe34f0e8dd87447634c37a6b2279dcb6481bd96405cbee",
        "7173b9b5200684152402dc60f434301d8f645431a815c8907e3427a177195422f48591e796cce7fa24fa3859aa99cec4b77b",
        "0f03fa060db4a7b925f1f6a12dcbd6be49d640bed7d140f580cd2f1ce11bf8edf7e20082a1e9935f194a0a7135d50b5e2a56",
        "b758aa9829625738449fd6e10afce4fad5ff3ec7ad3f9033d26c54f304d4dc45f498f7951950cb78c5d5a0684f50ac696419",
        "1928b997d0ee25d04b654c35c2b8a4bc12f4f6c40102bfc508642573d65ed778c74d584a72a66a3563adf432d2e651b1dd91",
        "b1bd6ee0e141e5d7e966ce6f98639653c1f96a6ffd60becae73bfb66f349bc33c06ac71dff3c888e37a41a8814a2f6ac03c2",
        "f08fd54350d4f56d038d0759a993ba94fd6dd21c51639d581cb577e60389ced445935706097a78cd214e2b8f87d7ba81b4e1",
        "b3ae72e2f1f448086485514ee3fa9f11d1447939d8164231d1e0b40540664d392dc1ed41952b16dd21befa96573b07b1ca5d",
        "3ea7e5e066162ed5029908c36a8641137da18016672304082aa3ddace0f1e855b880e0d22896e74373703062e95e44e9d0c0",
        "c2192542dce0736473a42d96a93364543ea422d65e78f1f8eb36128f93ab4778bf9f8c74dd3e83d0c5d5ac12e5447c27bfdb",
        "079e103845b0268ca8e73d21489294b6846ae6e6193aa9c704afff698ce5efabdb8df7b558c2b4a04de82c4a627900afa1be",
        "fd243b41680dd3e10751c3e2ec552d3bbf721b80943511b2df11cda51a86ea338b33bca05c4057e57d6f6ac6dd59a83ea352",
        "7d6fcf8a0ee5a38c01b5ac82519a510fba3caa8b09a949d0884adab645c2054733ece8f098bf995d3e3d7908dbffcaff6b02",
        "3fd001ef1b5c67d66e225d717ac58e0473fafda8b8a01821293bffc64f37be925bf2c2e1387449a52e9577f5d51b7396c4c0",
        "3d39a602af5dcd57e5a5b3bb39a3a5c28a5e53ba871c1e993a9ba7bd737949759ff8a6978202f6c922c57719e0e50cae2d9c",
        "44d34bd8f6ef2e5958d04b992058722519c4fc8ca844166c0bffbfa67202ba45bc77a322229a6bb661525629320390c20c54",
        "4c0c3342eab98c98ddbbb0ea7234cd9057cfdf43ae9b3c5d2be66a9a851edcf5facdaafaa0468a2d7fb47ee5aad8409b8907",
        "f4171118cda5c570c739f4ed80b0a9b6ac0ded950df80524e355ab158bede09a2d94062c4d6e75b4db278a1c479df89a3d45",
        "4e4aad5ee091d1bc85a064560b2481eabde5961a7f0acdd4c76f489ced8567e304b50c63dc38237db2de09fdf68c23709b91",
        "4d8744521f86f0a0283b99185e5f8625c405ec4f62b0173c99ac321754341199a73c290afd00a9a06fe98f307eae5edabf6c",
        "ff385ee11d479529938184763addd83ebe61d275105732780369119e21595512f843af7866623b1f332ba4ef131d15dd57ea",
        "6ed96b3497baed43997f88e477a212577c8a4ca1879431fac5153215339208af94644e1a40f8484290f4c5b20476904e5c93",
        "3eb20f468b00d28278000d27655a911456469af75eb0152c83de864c117f4baca92acaa5e8a6e9f8eea186054efe6be3b763",
        "742129db22bb4ea3d3387d0200000100000000000000120032f8043201c040000023454004105044a57480005000dd66139d",
        "2ada02821d509caf4f2bc45bd78317be913948c3c7daaf143996403a1540b25a0b2bf309ccde1209452d625b9d4d79997b06",
        "fd90e883d59ebbe23726c3fcb71659805cda25386353fd2223963667fa4e01548e005b81d7b19b3d148ee8e218d1541fe99a",
        "2969148035a596162869e18f1359a37210e4cebb6763c9c6a889ef9a7abc08904c08bf942a15322a7e43c2781faa222f65b9",
        "2beacb7c9f3338659bc88f0176428a332c4d2579cc383354edb8cb6e509dc2c7ad8eb52e2ddf4cc885bd2943147747242da0",
        "9f435be89c76b4298ee3820ab87743baabb822d8b04ea8413305006cac7b1abceb57bfbb36e618d4b741bb9e8c4a5787b14f",
        "2211b2f8cde80f350ebaefb2d2ccd8f15949c9d8424f7e43c38ecafcbbfc1dbf3ab53e7bbda4b1c4a7ca047624ae2250cc23",
        "6f27dc7ab55970818088214acb753859a20c285ae7db1b3bc0b8dce60ef93b47894fbef06064b79b2843242d9d3fcc4a93e7",
        "0c44120cd6f947f81f617ab507c090ddbccb07c56159d4f937ec1847235f20e851b0fa28378e20ddff6a7b3b72a293e635ac",
        "1d3c85f8dfb8a9fd4911f924cb2d1392d6e095c91d3601cc7d0ff5ea6662c837bac05c33bae514566cf9eab1b5e937ef80db",
        "12ed7bafa12a12ff25125fb758b060e4e90328f70ebe6b4be6a4ec25e774c6d7d4b1cfb1ebe2bd65e3016e5e2b05e45b279c",
        "6f1f5836f82b4406394d59731c8d91819f1ce77d33e3c2e6ef24a583c6c5bc92032dd8d257bac1b68f307679aacbd2789db8",
        "9da83452da5f4146b6d00d69698b08bfe997574103fcb261c47265c087a4bcb4b78eeb41d067720ad5ff28985cb6d9a1fcb7",
        "77c10779e19cd24620580200000200000000000000120032d30432026080010023452000004854405000ded9e69080880903",
        "55f9f11407e02e0e5b7716fefd8707c28fe40fa97e3c75ea0a6bf0a061996f77f2684226dcb49018ec8452909eca27e00064",
        "44eae9d40eb472a4ffc39aecec33f0318959d20544b09522d81ead681d83449bbb658135ee58c80bc21e7975d9b5f7870b3e",
        "c7b72df5f3bef6b80ce340ccd16a9cb760f934669068fc109ef0e7d50b9d1b6ba03875dc0dad7720d3bba219b6feb6b66607",
        "68afaee1a8f121ef189606355553eefef5d9018f75f2061532b8a63141fa81d1d93961f1c54b65ace70ca9393cf592311e3e",
        "aa2d21bad843febf71c668357c69abfb8bac017b4189d41d3aa7d2b7a9c158529d6a80091ef07f5a46f2df6c50b334322ee6",
        "22d141bf575242cde9b67af5b8cdd9cc716c19d9fea1783439daebe439c2e001725c77ff64eadc7604fdbf3f46d310084ec0",
        "f7d0461e9a0d10857bd85bd9e1e2dd40d13228b8ac6821960fded2efd994957b534f38e58793f576c2bcb30de25bd3233215",
        "b9b67617941a61af212b0c7aa05a0753b1d1ad80964a88261ddf5632d7c91bcdc470a0178f322986da65cfc6b9f679690be6",
        "36e7c75084f3dacf42e9c42f2a24e5f0ac81dc9fddfcf4bc4485f06297934bfce154f42a5ff70198d6a13f4213d516eaf0d1",
        "3a73e7728e4298a1ed1a8c2179eb91dd4dec07323888d5b375285d488e846574563f3969fc5d419272d4916b42480591cacf",
        "5705cca6ca77961a896d986e183d9b4069fc0116811a7c45f174bd9014c5e538f3916b1275394a7b747b2c47fcec9c095968",
        "95e90136fa20ce3ffb40b10702f5d0882b9d50cf0e520200000300000000000000120032cd04320361020200234520041091",
        "44a97411405000de675dc7dfd06f77743da63ffe798fc4d0a96aa013d0fcef7ad894bd500e88c2fe2456f82edf50c66ecf04",
        "059797ae7e7e71a43d5846b97f5de1c98dbf7a77cc51bc4ef1e83ff9340362b6e3c0f8b066973f95cc2b4b3b598ce768115e",
        "7ee058066ae528abac4e5577ee7b4db18092d616b402caf801fbd6893b16780809ccd8ed9d0ff11b2238566ecf941e7ceaec",
        "29bf347dd31a555a1d0f65e1ddd96e247ea817faf7f059c773c70598526f1b9c998702f5a3a6e0c363e4962baa4ef27eba1a",
        "fb583250803868d324dab0465a89b1dcb3e3c26672b0373dbf9cece7501c56e0be05df520f0229f24431208111226fff449a",
        "deee27446f7908ad578ab47a3fc748496f3cbf783876e3a9d3f9760db9572170ad5245e8e5613e55425c37aadf1038b149f9",
        "cebbdaab7df256288b5e5ee8663b535da5db7c6a28ead2165be50ca60611026d97bb70ba15232bc7a91ab3f83457cf02c664",
        "546015bc5ecfdfb7384ca146261ad9915e36ef99e6c448525997d743fdaf3ff7a5b13313a3ad81db75562cd3ac856449829c",
        "0efd4af2de3490a926f53b3ec8882f536c7ee42c77e5c66ad5a3cbbf4a7a0012604aa689e0b58bff0c08926a7f5504cdae5c",
        "275b6f7e2e524a7b7493e07f6f1106da722862ff5d44ea27b91536d816c50147da6607ad3f59a0456e32735ccf8c26c50a71",
        "568ad34a822c9bb3fada2d67dbe2309da1676f40322ddcf04f0ec66ab4d4db9fd9ef80209c919ea8366922e34480e881eee2",
        "d9fa993719dbaa177d179829b4b9110bd6284bd9e84b4ea406a0de",
    );

    const AV1_10_LR_IVF_HASHES: &[u64] = &[
        0xc180f77891b9b6f2,
        0x2158f3f75b753410,
        0x19a1d3b865ece8cc,
        0xd5887c58c6975234,
    ];

    #[test]
    fn av1_main_10bit_embedded_bit_exact_p010_and_nv12() {
        let mp4 = decode_hex(AV1_10_IP_MP4_HEX);
        let frames = Av1Decoder::decode_mp4_all_frames(&mp4).unwrap();
        assert_eq!(frames.len(), AV1_10_IP_MP4_HASHES.len());
        let mut saw_low2_nonzero = false;
        for (i, (f, &exp_hash)) in frames.iter().zip(AV1_10_IP_MP4_HASHES.iter()).enumerate() {
            assert_eq!(f.bit_depth, 10);
            assert_eq!((f.width, f.height), (64, 64));
            let p10 = f.to_yuv420p10le();
            assert_eq!(fnv1a64(&p10), exp_hash, "av1 10bit mp4 f{i}");
            let p010 = f.to_p010();
            assert_eq!(p010.len(), 64 * 64 * 3);
            let y16 = f.y16.as_ref().unwrap();
            for (idx, &sample) in y16.iter().enumerate() {
                if (sample & 3) != 0 {
                    saw_low2_nonzero = true;
                }
                let word = u16::from_le_bytes([p010[idx * 2], p010[idx * 2 + 1]]);
                assert_eq!(word & 0x3F, 0);
                assert_eq!(word >> 6, sample);
            }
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

        // 128x128 10-bit IVF clip with CDEF + Loop Restoration (4 frames).
        let lr = decode_hex(AV1_10_LR_IVF_HEX);
        let lr_frames = Av1Decoder::decode_ivf_all_frames(&lr).unwrap();
        assert_eq!(lr_frames.len(), AV1_10_LR_IVF_HASHES.len());
        for (i, (f, &exp_hash)) in lr_frames
            .iter()
            .zip(AV1_10_LR_IVF_HASHES.iter())
            .enumerate()
        {
            assert_eq!(f.bit_depth, 10);
            assert_eq!((f.width, f.height), (128, 128));
            assert_eq!(fnv1a64(&f.to_yuv420p10le()), exp_hash, "av1 10bit lr f{i}");
        }
    }

    #[test]
    fn av1_10bit_and_12bit_malformed_fuzz_safe() {
        let lr = decode_hex(AV1_10_LR_IVF_HEX);
        // Truncations across header and frame payloads.
        for cut in (0..lr.len()).step_by(64) {
            let _ = Av1Decoder::decode_ivf_all_frames(&lr[..cut]);
        }
        // Synthetic 12-bit sequence header (profile 2 + high_bitdepth=1 + twelve_bit=1) must fail safely.
        let mut seq12 = vec![0u8; 8];
        seq12[0] = 0b0100_0000; // seq_profile=2 (High), still=0, reduced=0
        seq12[1] = 0x00;
        let _ = Av1SequenceHeader::parse(&seq12);
        // Reject 12-bit av1C config safely.
        let bad_av1c = [0x81u8, 0x00, 0x60, 0x00]; // high_bitdepth=1, twelve_bit=1
        if let Ok(cfg) = parse_av1c_config(&bad_av1c) {
            assert!(cfg.high_bitdepth && cfg.twelve_bit);
        }
        // Deterministic bit-flip fuzz over 10-bit IVF clip.
        let mut state = 0x251a_10b1_u64;
        for _ in 0..64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut mutated = lr.clone();
            let idx = (state as usize) % mutated.len();
            mutated[idx] ^= ((state >> 24) as u8) | 1;
            let _ = Av1Decoder::decode_ivf_all_frames(&mutated);
        }
    }

    #[test]
    fn entry807_av1_mp4_stsz_oom_bomb_rejected() {
        fn mk_box(fourcc: &[u8; 4], body: &[u8]) -> Vec<u8> {
            let total = (8 + body.len()) as u32;
            let mut out = Vec::with_capacity(total as usize);
            out.extend_from_slice(&total.to_be_bytes());
            out.extend_from_slice(fourcc);
            out.extend_from_slice(body);
            out
        }
        let mut stsz_body = vec![0u8; 12];
        stsz_body[4..8].copy_from_slice(&1u32.to_be_bytes());
        stsz_body[8..12].copy_from_slice(&u32::MAX.to_be_bytes());
        let stsz = mk_box(b"stsz", &stsz_body);
        let mut stco_body = vec![0u8; 12];
        stco_body[4..8].copy_from_slice(&1u32.to_be_bytes());
        let stco = mk_box(b"stco", &stco_body);
        let av1c = mk_box(b"av1C", &[0x81, 0x04, 0x0C, 0x00]);
        let mut av01_body = vec![0u8; 78];
        av01_body.extend_from_slice(&av1c);
        let av01 = mk_box(b"av01", &av01_body);
        let mut stsd_body = vec![0u8; 8];
        stsd_body[4..8].copy_from_slice(&1u32.to_be_bytes());
        stsd_body.extend_from_slice(&av01);
        let stsd = mk_box(b"stsd", &stsd_body);
        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&stsd);
        stbl_body.extend_from_slice(&stsz);
        stbl_body.extend_from_slice(&stco);
        let mp4 = mk_box(
            b"moov",
            &mk_box(
                b"trak",
                &mk_box(b"mdia", &mk_box(b"minf", &mk_box(b"stbl", &stbl_body))),
            ),
        );
        assert!(parse_mp4_av1_frames(&mp4).is_err());
    }
}
