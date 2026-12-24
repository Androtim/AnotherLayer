//! Pure-Rust WebP Lossy (`VP8 `, RFC 6386) keyframe decoder for WIC (`windowscodecs.dll`).
//!
//! Zero external crates: uses Rust `std` plus shared helpers from `wic_com`.
//! Written strictly from the public RFC 6386 (VP8 Data Format and Decoding Guide)
//! and WebP Container Specification.
//!
//! Supports:
//! - RFC 6386 keyframe tag, start code `0x9D 0x01 0x2A`, dimensions, and scaling bits.
//! - Exact boolean arithmetic decoder (`read_bool`, `read_literal`, `read_signed`, trees).
//! - Segmentation map and feature updates (absolute and delta quantizer/loop filter).
//! - Loop filter header, mode/reference deltas, normal and simple deblocking filters.
//! - Multi-partition token streams (1, 2, 4, or 8 partitions).
//! - Base + delta quantizers (`y_ac`, `y_dc`, `y2_dc`, `y2_ac`, `uv_dc`, `uv_ac`).
//! - Token probability table updates and default RFC 6386 probability tables.
//! - All intra macroblock modes (`DC_PRED`, `V_PRED`, `H_PRED`, `TM_PRED`, `B_PRED` with
//!   all 10 4x4 luma subblock modes `B_DC_PRED`..`B_HU_PRED`, plus UV `DC`/`V`/`H`/`TM`).
//! - Inverse 4x4 Walsh-Hadamard transform (Y2) and inverse 4x4 DCT (Y, U, V).
//! - BT.601 limited-range YUV420p to WIC `BGRA32` conversion with fancy chroma upsampling.

use crate::d3d12_com::E_OUTOFMEMORY;
use crate::wic_com::{
    validate_image_dims, WIC_MAX_INPUT_BYTES, WINCODEC_ERR_BADHEADER, WINCODEC_ERR_BADIMAGE,
    WINCODEC_ERR_UNSUPPORTEDOPERATION,
};

const VP8_START_CODE: [u8; 3] = [0x9D, 0x01, 0x2A];

// Macroblock intra modes (Y 16x16 and UV 8x8).
const DC_PRED: u8 = 0;
const V_PRED: u8 = 1;
const H_PRED: u8 = 2;
const TM_PRED: u8 = 3;
const B_PRED: u8 = 4;

// Subblock intra modes (Y 4x4).
const B_DC_PRED: u8 = 0;
const B_TM_PRED: u8 = 1;
const B_VE_PRED: u8 = 2;
const B_HE_PRED: u8 = 3;
const B_LD_PRED: u8 = 4;
const B_RD_PRED: u8 = 5;
const B_VR_PRED: u8 = 6;
const B_VL_PRED: u8 = 7;
const B_HD_PRED: u8 = 8;
const B_HU_PRED: u8 = 9;

// Fixed keyframe mode probability tables (RFC 6386 Section 11.1, 11.2, 11.4).
const KF_YMODE_PROBS: [u8; 4] = [145, 156, 163, 128];
const KF_UV_MODE_PROBS: [u8; 3] = [142, 114, 183];

// Extra-bit probability tables for coefficient magnitude categories 1..=6 (RFC 6386 Section 13.2).
const P_CAT1: [u8; 1] = [159];
const P_CAT2: [u8; 2] = [165, 145];
const P_CAT3: [u8; 3] = [173, 148, 140];
const P_CAT4: [u8; 4] = [176, 155, 140, 135];
const P_CAT5: [u8; 5] = [180, 157, 141, 134, 130];
const P_CAT6: [u8; 11] = [254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129];

// Zigzag scan order and coefficient band mapping (RFC 6386 Section 13.3).
const ZIGZAG: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const COEFF_BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];

// Fixed-point IDCT constants (RFC 6386 Section 14.4).
const COSPI8SQRT2MINUS1: i64 = 20091;
const SINPI8SQRT2: i64 = 35468;

const DC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23,
    23, 24, 25, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42, 43, 44,
    45, 46, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91,
    93, 95, 96, 98, 100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118, 122, 124, 126, 128, 130,
    132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157,
];

const AC_QLOOKUP: [i32; 128] = [
    4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
    29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
    53, 54, 55, 56, 57, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94,
    96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140,
    143, 146, 149, 152, 155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205,
    209, 213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284,
];

const KF_BMODE_PROBS: [[[u8; 9]; 10]; 10] = [
    [
        [231, 120, 48, 89, 115, 113, 120, 152, 112],
        [152, 179, 64, 126, 170, 118, 46, 70, 95],
        [175, 69, 143, 80, 85, 82, 72, 155, 103],
        [56, 58, 10, 171, 218, 189, 17, 13, 152],
        [144, 71, 10, 38, 171, 213, 144, 34, 26],
        [114, 26, 17, 163, 44, 195, 21, 10, 173],
        [121, 24, 80, 195, 26, 62, 44, 64, 85],
        [170, 46, 55, 19, 136, 160, 33, 206, 71],
        [63, 20, 8, 114, 114, 208, 12, 9, 226],
        [81, 40, 11, 96, 182, 84, 29, 16, 36],
    ],
    [
        [134, 183, 89, 137, 98, 101, 106, 165, 148],
        [72, 187, 100, 130, 157, 111, 32, 75, 80],
        [66, 102, 167, 99, 74, 62, 40, 234, 128],
        [41, 53, 9, 178, 241, 141, 26, 8, 107],
        [104, 79, 12, 27, 217, 255, 87, 17, 7],
        [74, 43, 26, 146, 73, 166, 49, 23, 157],
        [65, 38, 105, 160, 51, 52, 31, 115, 128],
        [87, 68, 71, 44, 114, 51, 15, 186, 23],
        [47, 41, 14, 110, 182, 183, 21, 17, 194],
        [66, 45, 25, 102, 197, 189, 23, 18, 22],
    ],
    [
        [88, 88, 147, 150, 42, 46, 45, 196, 205],
        [43, 97, 183, 117, 85, 38, 35, 179, 61],
        [39, 53, 200, 87, 26, 21, 43, 232, 171],
        [56, 34, 51, 104, 114, 102, 29, 93, 77],
        [107, 54, 32, 26, 51, 1, 81, 43, 31],
        [39, 28, 85, 171, 58, 165, 90, 98, 64],
        [34, 22, 116, 206, 23, 34, 43, 166, 73],
        [68, 25, 106, 22, 64, 171, 36, 225, 114],
        [34, 19, 21, 102, 132, 188, 16, 76, 124],
        [62, 18, 78, 95, 85, 57, 50, 48, 51],
    ],
    [
        [193, 101, 35, 159, 215, 111, 89, 46, 111],
        [60, 148, 31, 172, 219, 228, 21, 18, 111],
        [112, 113, 77, 85, 179, 255, 38, 120, 114],
        [40, 42, 1, 196, 245, 209, 10, 25, 109],
        [100, 80, 8, 43, 154, 1, 51, 26, 71],
        [88, 43, 29, 140, 166, 213, 37, 43, 154],
        [61, 63, 30, 155, 67, 45, 68, 1, 209],
        [142, 78, 78, 16, 255, 128, 34, 197, 171],
        [41, 40, 5, 102, 211, 183, 4, 1, 221],
        [51, 50, 17, 168, 209, 192, 23, 25, 82],
    ],
    [
        [125, 98, 42, 88, 104, 85, 117, 175, 82],
        [95, 84, 53, 89, 128, 100, 113, 101, 45],
        [75, 79, 123, 47, 51, 128, 81, 171, 1],
        [57, 17, 5, 71, 102, 57, 53, 41, 49],
        [115, 21, 2, 10, 102, 255, 166, 23, 6],
        [38, 33, 13, 121, 57, 73, 26, 1, 85],
        [41, 10, 67, 138, 77, 110, 90, 47, 114],
        [101, 29, 16, 10, 85, 128, 101, 196, 26],
        [57, 18, 10, 102, 102, 213, 34, 20, 43],
        [117, 20, 15, 36, 163, 128, 68, 1, 26],
    ],
    [
        [138, 31, 36, 171, 27, 166, 38, 44, 229],
        [67, 87, 58, 169, 82, 115, 26, 59, 179],
        [63, 59, 90, 180, 59, 166, 93, 73, 154],
        [40, 40, 21, 116, 143, 209, 34, 39, 175],
        [57, 46, 22, 24, 128, 1, 54, 17, 37],
        [47, 15, 16, 183, 34, 223, 49, 45, 183],
        [46, 17, 33, 183, 6, 98, 15, 32, 183],
        [65, 32, 73, 115, 28, 128, 23, 128, 205],
        [40, 3, 9, 115, 51, 192, 18, 6, 223],
        [87, 37, 9, 115, 59, 77, 64, 21, 47],
    ],
    [
        [104, 55, 44, 218, 9, 54, 53, 130, 226],
        [64, 90, 70, 205, 40, 41, 23, 26, 57],
        [54, 57, 112, 184, 5, 41, 38, 166, 213],
        [30, 34, 26, 133, 152, 116, 10, 32, 134],
        [75, 32, 12, 51, 192, 255, 160, 43, 51],
        [39, 19, 53, 221, 26, 114, 32, 73, 255],
        [31, 9, 65, 234, 2, 15, 1, 118, 73],
        [88, 31, 35, 67, 102, 85, 55, 186, 85],
        [56, 21, 23, 111, 59, 205, 45, 37, 192],
        [55, 38, 70, 124, 73, 102, 1, 34, 98],
    ],
    [
        [102, 61, 71, 37, 34, 53, 31, 243, 192],
        [69, 60, 71, 38, 73, 119, 28, 222, 37],
        [68, 45, 128, 34, 1, 47, 11, 245, 171],
        [62, 17, 19, 70, 146, 85, 55, 62, 70],
        [75, 15, 9, 9, 64, 255, 184, 119, 16],
        [37, 43, 37, 154, 100, 163, 85, 160, 1],
        [63, 9, 92, 136, 28, 64, 32, 201, 85],
        [86, 6, 28, 5, 64, 255, 25, 248, 1],
        [56, 8, 17, 132, 137, 255, 55, 116, 128],
        [58, 15, 20, 82, 135, 57, 26, 121, 40],
    ],
    [
        [164, 50, 31, 137, 154, 133, 25, 35, 218],
        [51, 103, 44, 131, 131, 123, 31, 6, 158],
        [86, 40, 64, 135, 148, 224, 45, 183, 128],
        [22, 26, 17, 131, 240, 154, 14, 1, 209],
        [83, 12, 13, 54, 192, 255, 68, 47, 28],
        [45, 16, 21, 91, 64, 222, 7, 1, 197],
        [56, 21, 39, 155, 60, 138, 23, 102, 213],
        [85, 26, 85, 85, 128, 128, 32, 146, 171],
        [18, 11, 7, 63, 144, 171, 4, 4, 246],
        [35, 27, 10, 146, 174, 171, 12, 26, 128],
    ],
    [
        [190, 80, 35, 99, 180, 80, 126, 54, 45],
        [85, 126, 47, 87, 176, 51, 41, 20, 32],
        [101, 75, 128, 139, 118, 146, 116, 128, 85],
        [56, 41, 15, 176, 236, 85, 37, 9, 62],
        [146, 36, 19, 30, 171, 255, 97, 27, 20],
        [71, 30, 17, 119, 118, 255, 17, 18, 138],
        [101, 38, 60, 138, 55, 70, 43, 26, 142],
        [138, 45, 61, 62, 219, 1, 81, 188, 64],
        [32, 41, 20, 117, 151, 142, 20, 21, 163],
        [112, 19, 12, 61, 195, 128, 48, 4, 24],
    ],
];

const COEFF_UPDATE_PROBS: [[[[u8; 11]; 3]; 8]; 4] = [
    [
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [176, 246, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [223, 241, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 244, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [234, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 246, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [239, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 253, 255, 254, 255, 255, 255, 255, 255, 255],
            [250, 255, 254, 255, 254, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [217, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [225, 252, 241, 253, 255, 255, 254, 255, 255, 255, 255],
            [234, 250, 241, 250, 253, 255, 253, 254, 255, 255, 255],
        ],
        [
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [223, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [238, 253, 254, 254, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 248, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [247, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [186, 251, 250, 255, 255, 255, 255, 255, 255, 255, 255],
            [234, 251, 244, 254, 255, 255, 255, 255, 255, 255, 255],
            [251, 251, 243, 253, 254, 255, 254, 255, 255, 255, 255],
        ],
        [
            [255, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [236, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [251, 253, 253, 254, 254, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
    [
        [
            [248, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 254, 252, 254, 255, 255, 255, 255, 255, 255, 255],
            [248, 254, 249, 253, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [246, 253, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 254, 251, 254, 254, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 254, 252, 255, 255, 255, 255, 255, 255, 255, 255],
            [248, 254, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 255, 254, 254, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [245, 251, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [253, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 251, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [252, 253, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 252, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [249, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 254, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 253, 255, 255, 255, 255, 255, 255, 255, 255],
            [250, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
        [
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
            [255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255],
        ],
    ],
];

const DEFAULT_COEFF_PROBS: [[[[u8; 11]; 3]; 8]; 4] = [
    [
        [
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [253, 136, 254, 255, 228, 219, 128, 128, 128, 128, 128],
            [189, 129, 242, 255, 227, 213, 255, 219, 128, 128, 128],
            [106, 126, 227, 252, 214, 209, 255, 255, 128, 128, 128],
        ],
        [
            [1, 98, 248, 255, 236, 226, 255, 255, 128, 128, 128],
            [181, 133, 238, 254, 221, 234, 255, 154, 128, 128, 128],
            [78, 134, 202, 247, 198, 180, 255, 219, 128, 128, 128],
        ],
        [
            [1, 185, 249, 255, 243, 255, 128, 128, 128, 128, 128],
            [184, 150, 247, 255, 236, 224, 128, 128, 128, 128, 128],
            [77, 110, 216, 255, 236, 230, 128, 128, 128, 128, 128],
        ],
        [
            [1, 101, 251, 255, 241, 255, 128, 128, 128, 128, 128],
            [170, 139, 241, 252, 236, 209, 255, 255, 128, 128, 128],
            [37, 116, 196, 243, 228, 255, 255, 255, 128, 128, 128],
        ],
        [
            [1, 204, 254, 255, 245, 255, 128, 128, 128, 128, 128],
            [207, 160, 250, 255, 238, 128, 128, 128, 128, 128, 128],
            [102, 103, 231, 255, 211, 171, 128, 128, 128, 128, 128],
        ],
        [
            [1, 152, 252, 255, 240, 255, 128, 128, 128, 128, 128],
            [177, 135, 243, 255, 234, 225, 128, 128, 128, 128, 128],
            [80, 129, 211, 255, 194, 224, 128, 128, 128, 128, 128],
        ],
        [
            [1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [246, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [255, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
    ],
    [
        [
            [198, 35, 237, 223, 193, 187, 162, 160, 145, 155, 62],
            [131, 45, 198, 221, 172, 176, 220, 157, 252, 221, 1],
            [68, 47, 146, 208, 149, 167, 221, 162, 255, 223, 128],
        ],
        [
            [1, 149, 241, 255, 221, 224, 255, 255, 128, 128, 128],
            [184, 141, 234, 253, 222, 220, 255, 199, 128, 128, 128],
            [81, 99, 181, 242, 176, 190, 249, 202, 255, 255, 128],
        ],
        [
            [1, 129, 232, 253, 214, 197, 242, 196, 255, 255, 128],
            [99, 121, 210, 250, 201, 198, 255, 202, 128, 128, 128],
            [23, 91, 163, 242, 170, 187, 247, 210, 255, 255, 128],
        ],
        [
            [1, 200, 246, 255, 234, 255, 128, 128, 128, 128, 128],
            [109, 178, 241, 255, 231, 245, 255, 255, 128, 128, 128],
            [44, 130, 201, 253, 205, 192, 255, 255, 128, 128, 128],
        ],
        [
            [1, 132, 239, 251, 219, 209, 255, 165, 128, 128, 128],
            [94, 136, 225, 251, 218, 190, 255, 255, 128, 128, 128],
            [22, 100, 174, 245, 186, 161, 255, 199, 128, 128, 128],
        ],
        [
            [1, 182, 249, 255, 232, 235, 128, 128, 128, 128, 128],
            [124, 143, 241, 255, 227, 234, 128, 128, 128, 128, 128],
            [35, 77, 181, 251, 193, 211, 255, 205, 128, 128, 128],
        ],
        [
            [1, 157, 247, 255, 236, 231, 255, 255, 128, 128, 128],
            [121, 141, 235, 255, 225, 227, 255, 255, 128, 128, 128],
            [45, 99, 188, 251, 195, 217, 255, 224, 128, 128, 128],
        ],
        [
            [1, 1, 251, 255, 213, 255, 128, 128, 128, 128, 128],
            [203, 1, 248, 255, 255, 128, 128, 128, 128, 128, 128],
            [137, 1, 177, 255, 224, 255, 128, 128, 128, 128, 128],
        ],
    ],
    [
        [
            [253, 9, 248, 251, 207, 208, 255, 192, 128, 128, 128],
            [175, 13, 224, 243, 193, 185, 249, 198, 255, 255, 128],
            [73, 17, 171, 221, 161, 179, 236, 167, 255, 234, 128],
        ],
        [
            [1, 95, 247, 253, 212, 183, 255, 255, 128, 128, 128],
            [239, 90, 244, 250, 211, 209, 255, 255, 128, 128, 128],
            [155, 77, 195, 248, 188, 195, 255, 255, 128, 128, 128],
        ],
        [
            [1, 24, 239, 251, 218, 219, 255, 205, 128, 128, 128],
            [201, 51, 219, 255, 196, 186, 128, 128, 128, 128, 128],
            [69, 46, 190, 239, 201, 218, 255, 228, 128, 128, 128],
        ],
        [
            [1, 191, 251, 255, 255, 128, 128, 128, 128, 128, 128],
            [223, 165, 249, 255, 213, 255, 128, 128, 128, 128, 128],
            [141, 124, 248, 255, 255, 128, 128, 128, 128, 128, 128],
        ],
        [
            [1, 16, 248, 255, 255, 128, 128, 128, 128, 128, 128],
            [190, 36, 230, 255, 236, 255, 128, 128, 128, 128, 128],
            [149, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [1, 226, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [247, 192, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [240, 128, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [1, 134, 252, 255, 255, 128, 128, 128, 128, 128, 128],
            [213, 62, 250, 255, 255, 128, 128, 128, 128, 128, 128],
            [55, 93, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
        [
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
            [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
    ],
    [
        [
            [202, 24, 213, 235, 186, 191, 220, 160, 240, 175, 255],
            [126, 38, 182, 232, 169, 184, 228, 174, 255, 187, 128],
            [61, 46, 138, 219, 151, 178, 240, 170, 255, 216, 128],
        ],
        [
            [1, 112, 230, 250, 199, 191, 247, 159, 255, 255, 128],
            [166, 109, 228, 252, 211, 215, 255, 174, 128, 128, 128],
            [39, 77, 162, 232, 172, 180, 245, 178, 255, 255, 128],
        ],
        [
            [1, 52, 220, 246, 198, 199, 249, 220, 255, 255, 128],
            [124, 74, 191, 243, 183, 193, 250, 221, 255, 255, 128],
            [24, 71, 130, 219, 154, 170, 243, 182, 255, 255, 128],
        ],
        [
            [1, 182, 225, 249, 219, 240, 255, 224, 128, 128, 128],
            [149, 150, 226, 252, 216, 205, 255, 171, 128, 128, 128],
            [28, 108, 170, 242, 183, 194, 254, 223, 255, 255, 128],
        ],
        [
            [1, 81, 230, 252, 204, 203, 255, 192, 128, 128, 128],
            [123, 102, 209, 247, 188, 196, 255, 233, 128, 128, 128],
            [20, 95, 153, 243, 164, 173, 255, 203, 128, 128, 128],
        ],
        [
            [1, 222, 248, 255, 216, 213, 128, 128, 128, 128, 128],
            [168, 175, 246, 252, 235, 205, 255, 255, 128, 128, 128],
            [47, 116, 215, 255, 211, 212, 255, 255, 128, 128, 128],
        ],
        [
            [1, 121, 236, 253, 212, 214, 255, 255, 128, 128, 128],
            [141, 84, 213, 252, 201, 202, 255, 219, 128, 128, 128],
            [42, 80, 160, 240, 162, 185, 255, 205, 128, 128, 128],
        ],
        [
            [1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [244, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
            [238, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128],
        ],
    ],
];

// ---- Boolean Arithmetic Decoder (RFC 6386 Section 7.3) ----

struct BoolDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    range: u32,
    value: u32,
    bit_count: i32,
    overread_bytes: usize,
}

impl<'a> BoolDecoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        let b0 = data.first().copied().unwrap_or(0) as u32;
        let b1 = data.get(1).copied().unwrap_or(0) as u32;
        let pos = data.len().min(2);
        Self {
            data,
            pos,
            range: 255,
            value: (b0 << 8) | b1,
            bit_count: 8,
            overread_bytes: 2usize.saturating_sub(data.len()),
        }
    }

    #[inline]
    fn is_overread(&self, slack_bytes: usize) -> bool {
        self.overread_bytes > slack_bytes
    }

    #[inline]
    fn read_bool(&mut self, prob: u8) -> u8 {
        let split = 1 + (((self.range - 1) * u32::from(prob)) >> 8);
        let split_big = split << 8;
        let bit = if self.value >= split_big {
            self.range -= split;
            self.value -= split_big;
            1u8
        } else {
            self.range = split;
            0u8
        };
        while self.range < 128 {
            self.range <<= 1;
            self.value <<= 1;
            self.bit_count -= 1;
            if self.bit_count == 0 {
                self.bit_count = 8;
                if let Some(&b) = self.data.get(self.pos) {
                    self.value |= u32::from(b);
                    self.pos += 1;
                } else {
                    self.overread_bytes = self.overread_bytes.saturating_add(1);
                }
            }
        }
        bit
    }

    #[inline]
    fn read_flag(&mut self) -> bool {
        self.read_bool(128) != 0
    }

    #[inline]
    fn read_literal(&mut self, bits: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..bits {
            v = (v << 1) | u32::from(self.read_bool(128));
        }
        v
    }

    #[inline]
    fn read_signed(&mut self, mag_bits: u32) -> i32 {
        let mag = self.read_literal(mag_bits) as i32;
        if self.read_flag() {
            -mag
        } else {
            mag
        }
    }

    #[inline]
    fn read_extra(&mut self, probs: &[u8]) -> i32 {
        let mut v = 0i32;
        for &p in probs {
            v = (v << 1) | i32::from(self.read_bool(p));
        }
        v
    }

    #[inline]
    fn read_ymode(&mut self) -> u8 {
        // Keyframe Y mode tree (RFC 6386 Section 11.1):
        // B_PRED = "0", DC = "100", V = "101", H = "110", TM = "111".
        if self.read_bool(KF_YMODE_PROBS[0]) == 0 {
            B_PRED
        } else if self.read_bool(KF_YMODE_PROBS[1]) == 0 {
            if self.read_bool(KF_YMODE_PROBS[2]) == 0 {
                DC_PRED
            } else {
                V_PRED
            }
        } else if self.read_bool(KF_YMODE_PROBS[3]) == 0 {
            H_PRED
        } else {
            TM_PRED
        }
    }

    #[inline]
    fn read_uv_mode(&mut self) -> u8 {
        if self.read_bool(KF_UV_MODE_PROBS[0]) == 0 {
            DC_PRED
        } else if self.read_bool(KF_UV_MODE_PROBS[1]) == 0 {
            V_PRED
        } else if self.read_bool(KF_UV_MODE_PROBS[2]) == 0 {
            H_PRED
        } else {
            TM_PRED
        }
    }

    #[inline]
    fn read_bmode(&mut self, above: u8, left: u8) -> u8 {
        let p = &KF_BMODE_PROBS[usize::from(above)][usize::from(left)];
        if self.read_bool(p[0]) == 0 {
            B_DC_PRED
        } else if self.read_bool(p[1]) == 0 {
            B_TM_PRED
        } else if self.read_bool(p[2]) == 0 {
            B_VE_PRED
        } else if self.read_bool(p[3]) == 0 {
            if self.read_bool(p[4]) == 0 {
                B_HE_PRED
            } else if self.read_bool(p[5]) == 0 {
                B_RD_PRED
            } else {
                B_VR_PRED
            }
        } else if self.read_bool(p[6]) == 0 {
            B_LD_PRED
        } else if self.read_bool(p[7]) == 0 {
            B_VL_PRED
        } else if self.read_bool(p[8]) == 0 {
            B_HD_PRED
        } else {
            B_HU_PRED
        }
    }

    #[inline]
    fn read_segment_id(&mut self, probs: [u8; 3]) -> u8 {
        if self.read_bool(probs[0]) == 0 {
            self.read_bool(probs[1])
        } else {
            2 + self.read_bool(probs[2])
        }
    }
}

// ---- Segment & Quantizer Parameters ----

#[derive(Clone, Copy, Default)]
struct DequantFactors {
    y1_dc: i32,
    y1_ac: i32,
    y2_dc: i32,
    y2_ac: i32,
    uv_dc: i32,
    uv_ac: i32,
}

#[derive(Clone, Copy)]
struct SegmentState {
    enabled: bool,
    update_map: bool,
    update_data: bool,
    abs_mode: bool,
    quant_update: [i32; 4],
    lf_update: [i32; 4],
    probs: [u8; 3],
}

impl Default for SegmentState {
    fn default() -> Self {
        Self {
            enabled: false,
            update_map: false,
            update_data: false,
            abs_mode: false,
            quant_update: [0; 4],
            lf_update: [0; 4],
            probs: [255; 3],
        }
    }
}

#[derive(Clone, Copy, Default)]
struct LoopFilterState {
    simple: bool,
    level: i32,
    sharpness: i32,
    delta_enabled: bool,
    ref_deltas: [i32; 4],
    mode_deltas: [i32; 4],
}

#[derive(Clone, Copy)]
struct MacroblockInfo {
    y_mode: u8,
    segment_id: u8,
    has_nz_coeff: bool,
}

#[inline]
fn clamp_qindex(q: i32) -> usize {
    q.clamp(0, 127) as usize
}

fn build_dequant(
    base_q: i32,
    y_dc_delta: i32,
    y2_dc_delta: i32,
    y2_ac_delta: i32,
    uv_dc_delta: i32,
    uv_ac_delta: i32,
) -> DequantFactors {
    let y1_dc = DC_QLOOKUP[clamp_qindex(base_q + y_dc_delta)];
    let y1_ac = AC_QLOOKUP[clamp_qindex(base_q)];
    let y2_dc = DC_QLOOKUP[clamp_qindex(base_q + y2_dc_delta)] * 2;
    let y2_ac = ((AC_QLOOKUP[clamp_qindex(base_q + y2_ac_delta)] * 155) / 100).max(8);
    let uv_dc = DC_QLOOKUP[clamp_qindex(base_q + uv_dc_delta)].min(132);
    let uv_ac = AC_QLOOKUP[clamp_qindex(base_q + uv_ac_delta)];
    DequantFactors {
        y1_dc,
        y1_ac,
        y2_dc,
        y2_ac,
        uv_dc,
        uv_ac,
    }
}

// ---- Residual Token Decoder (RFC 6386 Section 13.2) ----

#[allow(clippy::too_many_arguments)]
#[inline]
fn decode_coeff_block(
    br: &mut BoolDecoder<'_>,
    coeff_probs: &[[[[u8; 11]; 3]; 8]; 4],
    ptype: usize,
    first: usize,
    dq_dc: i32,
    dq_ac: i32,
    initial_ctx: usize,
    out: &mut [i32; 16],
) -> bool {
    let mut ctx = initial_ctx;
    let mut has_nz = false;
    let mut check_eob = true;
    let table = &coeff_probs[ptype];

    for n in first..16 {
        let band = COEFF_BANDS[n];
        let p = &table[band][ctx];

        if check_eob && br.read_bool(p[0]) == 0 {
            break;
        }
        if br.read_bool(p[1]) == 0 {
            ctx = 0;
            check_eob = false;
            continue;
        }
        check_eob = true;
        let mag = if br.read_bool(p[2]) == 0 {
            ctx = 1;
            1i32
        } else {
            ctx = 2;
            if br.read_bool(p[3]) == 0 {
                if br.read_bool(p[4]) == 0 {
                    2
                } else if br.read_bool(p[5]) == 0 {
                    3
                } else {
                    4
                }
            } else if br.read_bool(p[6]) == 0 {
                if br.read_bool(p[7]) == 0 {
                    5 + br.read_extra(&P_CAT1)
                } else {
                    7 + br.read_extra(&P_CAT2)
                }
            } else if br.read_bool(p[8]) == 0 {
                if br.read_bool(p[9]) == 0 {
                    11 + br.read_extra(&P_CAT3)
                } else {
                    19 + br.read_extra(&P_CAT4)
                }
            } else if br.read_bool(p[10]) == 0 {
                35 + br.read_extra(&P_CAT5)
            } else {
                67 + br.read_extra(&P_CAT6)
            }
        };
        let signed = if br.read_flag() { -mag } else { mag };
        let dq = if n == 0 { dq_dc } else { dq_ac };
        out[ZIGZAG[n]] = signed * dq;
        has_nz = true;
    }

    has_nz
}

// ---- Inverse Transforms (RFC 6386 Sections 14.3 and 14.4) ----

fn inv_walsh4x4(input: &[i32; 16], output: &mut [i32; 16]) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let a1 = input[i].wrapping_add(input[i + 12]);
        let b1 = input[i + 4].wrapping_add(input[i + 8]);
        let c1 = input[i + 4].wrapping_sub(input[i + 8]);
        let d1 = input[i].wrapping_sub(input[i + 12]);
        tmp[i] = a1.wrapping_add(b1);
        tmp[i + 4] = c1.wrapping_add(d1);
        tmp[i + 8] = a1.wrapping_sub(b1);
        tmp[i + 12] = d1.wrapping_sub(c1);
    }
    for i in 0..4 {
        let r = i * 4;
        let a1 = tmp[r].wrapping_add(tmp[r + 3]);
        let b1 = tmp[r + 1].wrapping_add(tmp[r + 2]);
        let c1 = tmp[r + 1].wrapping_sub(tmp[r + 2]);
        let d1 = tmp[r].wrapping_sub(tmp[r + 3]);
        output[r] = a1.wrapping_add(b1).wrapping_add(3) >> 3;
        output[r + 1] = c1.wrapping_add(d1).wrapping_add(3) >> 3;
        output[r + 2] = a1.wrapping_sub(b1).wrapping_add(3) >> 3;
        output[r + 3] = d1.wrapping_sub(c1).wrapping_add(3) >> 3;
    }
}

#[inline]
fn clamp_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

fn idct4x4_add(coeffs: &[i32; 16], plane: &mut [u8], stride: usize, ox: usize, oy: usize) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let i0 = i64::from(coeffs[i]);
        let i1 = i64::from(coeffs[i + 4]);
        let i2 = i64::from(coeffs[i + 8]);
        let i3 = i64::from(coeffs[i + 12]);
        let a1 = i0 + i2;
        let b1 = i0 - i2;
        let t1 = (i1 * SINPI8SQRT2) >> 16;
        let t2 = i3 + ((i3 * COSPI8SQRT2MINUS1) >> 16);
        let c1 = t1 - t2;
        let t1b = i1 + ((i1 * COSPI8SQRT2MINUS1) >> 16);
        let t2b = (i3 * SINPI8SQRT2) >> 16;
        let d1 = t1b + t2b;
        tmp[i] = (a1 + d1) as i32;
        tmp[i + 12] = (a1 - d1) as i32;
        tmp[i + 4] = (b1 + c1) as i32;
        tmp[i + 8] = (b1 - c1) as i32;
    }

    for r in 0..4 {
        let ri = r * 4;
        let i0 = i64::from(tmp[ri]);
        let i1 = i64::from(tmp[ri + 1]);
        let i2 = i64::from(tmp[ri + 2]);
        let i3 = i64::from(tmp[ri + 3]);
        let a1 = i0 + i2;
        let b1 = i0 - i2;
        let t1 = (i1 * SINPI8SQRT2) >> 16;
        let t2 = i3 + ((i3 * COSPI8SQRT2MINUS1) >> 16);
        let c1 = t1 - t2;
        let t1b = i1 + ((i1 * COSPI8SQRT2MINUS1) >> 16);
        let t2b = (i3 * SINPI8SQRT2) >> 16;
        let d1 = t1b + t2b;
        let row_off = (oy + r) * stride + ox;
        plane[row_off] = clamp_u8(i32::from(plane[row_off]) + (((a1 + d1 + 4) >> 3) as i32));
        plane[row_off + 1] =
            clamp_u8(i32::from(plane[row_off + 1]) + (((b1 + c1 + 4) >> 3) as i32));
        plane[row_off + 2] =
            clamp_u8(i32::from(plane[row_off + 2]) + (((b1 - c1 + 4) >> 3) as i32));
        plane[row_off + 3] =
            clamp_u8(i32::from(plane[row_off + 3]) + (((a1 - d1 + 4) >> 3) as i32));
    }
}

// ---- Intra Prediction (RFC 6386 Section 12) ----

fn predict_mb(
    plane: &mut [u8],
    stride: usize,
    ox: usize,
    oy: usize,
    size: usize,
    shift: u32,
    mode: u8,
) {
    let has_above = oy > 0;
    let has_left = ox > 0;

    match mode {
        DC_PRED => {
            let val = match (has_above, has_left) {
                (true, true) => {
                    let mut sum = 0u32;
                    let a_row = (oy - 1) * stride + ox;
                    for c in 0..size {
                        sum += u32::from(plane[a_row + c]);
                    }
                    for r in 0..size {
                        sum += u32::from(plane[(oy + r) * stride + ox - 1]);
                    }
                    ((sum + size as u32) >> (shift + 1)) as u8
                }
                (true, false) => {
                    let mut sum = 0u32;
                    let a_row = (oy - 1) * stride + ox;
                    for c in 0..size {
                        sum += u32::from(plane[a_row + c]);
                    }
                    ((sum + (size as u32 >> 1)) >> shift) as u8
                }
                (false, true) => {
                    let mut sum = 0u32;
                    for r in 0..size {
                        sum += u32::from(plane[(oy + r) * stride + ox - 1]);
                    }
                    ((sum + (size as u32 >> 1)) >> shift) as u8
                }
                (false, false) => 128u8,
            };
            for r in 0..size {
                let row_off = (oy + r) * stride + ox;
                plane[row_off..row_off + size].fill(val);
            }
        }
        V_PRED => {
            let mut above = [127u8; 16];
            if has_above {
                let a_row = (oy - 1) * stride + ox;
                above[..size].copy_from_slice(&plane[a_row..a_row + size]);
            }
            for r in 0..size {
                let row_off = (oy + r) * stride + ox;
                plane[row_off..row_off + size].copy_from_slice(&above[..size]);
            }
        }
        H_PRED => {
            for r in 0..size {
                let val = if has_left {
                    plane[(oy + r) * stride + ox - 1]
                } else {
                    129u8
                };
                let row_off = (oy + r) * stride + ox;
                plane[row_off..row_off + size].fill(val);
            }
        }
        TM_PRED => {
            let mut above = [127u8; 16];
            if has_above {
                let a_row = (oy - 1) * stride + ox;
                above[..size].copy_from_slice(&plane[a_row..a_row + size]);
            }
            let top_left = if has_above && has_left {
                i32::from(plane[(oy - 1) * stride + ox - 1])
            } else if !has_above {
                127
            } else {
                129
            };
            for r in 0..size {
                let left = if has_left {
                    i32::from(plane[(oy + r) * stride + ox - 1])
                } else {
                    129
                };
                let base = left - top_left;
                let row_off = (oy + r) * stride + ox;
                for c in 0..size {
                    plane[row_off + c] = clamp_u8(base + i32::from(above[c]));
                }
            }
        }
        _ => {}
    }
}

#[inline]
fn avg2(x: u8, y: u8) -> u8 {
    ((u16::from(x) + u16::from(y) + 1) >> 1) as u8
}

#[inline]
fn avg3(x: u8, y: u8, z: u8) -> u8 {
    ((u16::from(x) + (u16::from(y) << 1) + u16::from(z) + 2) >> 2) as u8
}

#[allow(clippy::too_many_arguments)]
fn predict_4x4(
    y_plane: &mut [u8],
    stride: usize,
    mb_x: usize,
    mb_y: usize,
    bx: usize,
    by: usize,
    mode: u8,
) {
    let x = mb_x * 16 + bx * 4;
    let y = mb_y * 16 + by * 4;

    let mut a = [127u8; 8];
    let p: u8 = if y == 0 {
        127
    } else {
        let above_row = (y - 1) * stride;
        a[0..4].copy_from_slice(&y_plane[above_row + x..above_row + x + 4]);
        if bx < 3 {
            a[4..8].copy_from_slice(&y_plane[above_row + x + 4..above_row + x + 8]);
        } else if mb_y == 0 {
            a[4..8].fill(127);
        } else {
            // Per RFC 6386 Section 12.3, bx == 3 uses the macroblock's top-right 4 pixels.
            let mb_top_row = (mb_y * 16 - 1) * stride;
            let tr_x = mb_x * 16 + 16;
            if tr_x + 4 <= stride {
                a[4..8].copy_from_slice(&y_plane[mb_top_row + tr_x..mb_top_row + tr_x + 4]);
            } else {
                let edge = y_plane[mb_top_row + stride - 1];
                a[4..8].fill(edge);
            }
        }
        if x == 0 {
            129
        } else {
            y_plane[above_row + x - 1]
        }
    };

    let l = if x == 0 {
        [129u8; 4]
    } else {
        [
            y_plane[y * stride + x - 1],
            y_plane[(y + 1) * stride + x - 1],
            y_plane[(y + 2) * stride + x - 1],
            y_plane[(y + 3) * stride + x - 1],
        ]
    };

    let e = [l[3], l[2], l[1], l[0], p, a[0], a[1], a[2], a[3]];
    let mut b = [[0u8; 4]; 4];

    match mode {
        B_DC_PRED => {
            let mut sum = 4u16;
            for i in 0..4 {
                sum += u16::from(a[i]) + u16::from(l[i]);
            }
            let v = (sum >> 3) as u8;
            b = [[v; 4]; 4];
        }
        B_TM_PRED => {
            let p_i = i32::from(p);
            for r in 0..4 {
                let base = i32::from(l[r]) - p_i;
                for c in 0..4 {
                    b[r][c] = clamp_u8(base + i32::from(a[c]));
                }
            }
        }
        B_VE_PRED => {
            let c0 = avg3(p, a[0], a[1]);
            let c1 = avg3(a[0], a[1], a[2]);
            let c2 = avg3(a[1], a[2], a[3]);
            let c3 = avg3(a[2], a[3], a[4]);
            b = [[c0, c1, c2, c3]; 4];
        }
        B_HE_PRED => {
            let r0 = avg3(p, l[0], l[1]);
            let r1 = avg3(l[0], l[1], l[2]);
            let r2 = avg3(l[1], l[2], l[3]);
            let r3 = avg3(l[2], l[3], l[3]);
            b[0] = [r0; 4];
            b[1] = [r1; 4];
            b[2] = [r2; 4];
            b[3] = [r3; 4];
        }
        B_LD_PRED => {
            b[0][0] = avg3(a[0], a[1], a[2]);
            let v1 = avg3(a[1], a[2], a[3]);
            b[0][1] = v1;
            b[1][0] = v1;
            let v2 = avg3(a[2], a[3], a[4]);
            b[0][2] = v2;
            b[1][1] = v2;
            b[2][0] = v2;
            let v3 = avg3(a[3], a[4], a[5]);
            b[0][3] = v3;
            b[1][2] = v3;
            b[2][1] = v3;
            b[3][0] = v3;
            let v4 = avg3(a[4], a[5], a[6]);
            b[1][3] = v4;
            b[2][2] = v4;
            b[3][1] = v4;
            let v5 = avg3(a[5], a[6], a[7]);
            b[2][3] = v5;
            b[3][2] = v5;
            b[3][3] = avg3(a[6], a[7], a[7]);
        }
        B_RD_PRED => {
            b[3][0] = avg3(e[0], e[1], e[2]);
            let v1 = avg3(e[1], e[2], e[3]);
            b[3][1] = v1;
            b[2][0] = v1;
            let v2 = avg3(e[2], e[3], e[4]);
            b[3][2] = v2;
            b[2][1] = v2;
            b[1][0] = v2;
            let v3 = avg3(e[3], e[4], e[5]);
            b[3][3] = v3;
            b[2][2] = v3;
            b[1][1] = v3;
            b[0][0] = v3;
            let v4 = avg3(e[4], e[5], e[6]);
            b[2][3] = v4;
            b[1][2] = v4;
            b[0][1] = v4;
            let v5 = avg3(e[5], e[6], e[7]);
            b[1][3] = v5;
            b[0][2] = v5;
            b[0][3] = avg3(e[6], e[7], e[8]);
        }
        B_VR_PRED => {
            b[3][0] = avg3(e[1], e[2], e[3]);
            b[2][0] = avg3(e[2], e[3], e[4]);
            let v1 = avg3(e[3], e[4], e[5]);
            b[3][1] = v1;
            b[1][0] = v1;
            let v2 = avg2(e[4], e[5]);
            b[2][1] = v2;
            b[0][0] = v2;
            let v3 = avg3(e[4], e[5], e[6]);
            b[3][2] = v3;
            b[1][1] = v3;
            let v4 = avg2(e[5], e[6]);
            b[2][2] = v4;
            b[0][1] = v4;
            let v5 = avg3(e[5], e[6], e[7]);
            b[3][3] = v5;
            b[1][2] = v5;
            let v6 = avg2(e[6], e[7]);
            b[2][3] = v6;
            b[0][2] = v6;
            b[1][3] = avg3(e[6], e[7], e[8]);
            b[0][3] = avg2(e[7], e[8]);
        }
        B_VL_PRED => {
            b[0][0] = avg2(a[0], a[1]);
            b[1][0] = avg3(a[0], a[1], a[2]);
            let v1 = avg2(a[1], a[2]);
            b[2][0] = v1;
            b[0][1] = v1;
            let v2 = avg3(a[1], a[2], a[3]);
            b[1][1] = v2;
            b[3][0] = v2;
            let v3 = avg2(a[2], a[3]);
            b[2][1] = v3;
            b[0][2] = v3;
            let v4 = avg3(a[2], a[3], a[4]);
            b[3][1] = v4;
            b[1][2] = v4;
            let v5 = avg2(a[3], a[4]);
            b[2][2] = v5;
            b[0][3] = v5;
            let v6 = avg3(a[3], a[4], a[5]);
            b[3][2] = v6;
            b[1][3] = v6;
            b[2][3] = avg3(a[4], a[5], a[6]);
            b[3][3] = avg3(a[5], a[6], a[7]);
        }
        B_HD_PRED => {
            b[3][0] = avg2(e[0], e[1]);
            b[3][1] = avg3(e[0], e[1], e[2]);
            let v1 = avg2(e[1], e[2]);
            b[2][0] = v1;
            b[3][2] = v1;
            let v2 = avg3(e[1], e[2], e[3]);
            b[2][1] = v2;
            b[3][3] = v2;
            let v3 = avg2(e[2], e[3]);
            b[2][2] = v3;
            b[1][0] = v3;
            let v4 = avg3(e[2], e[3], e[4]);
            b[2][3] = v4;
            b[1][1] = v4;
            let v5 = avg2(e[3], e[4]);
            b[1][2] = v5;
            b[0][0] = v5;
            let v6 = avg3(e[3], e[4], e[5]);
            b[1][3] = v6;
            b[0][1] = v6;
            b[0][2] = avg3(e[4], e[5], e[6]);
            b[0][3] = avg3(e[5], e[6], e[7]);
        }
        B_HU_PRED => {
            b[0][0] = avg2(l[0], l[1]);
            b[0][1] = avg3(l[0], l[1], l[2]);
            let v1 = avg2(l[1], l[2]);
            b[0][2] = v1;
            b[1][0] = v1;
            let v2 = avg3(l[1], l[2], l[3]);
            b[0][3] = v2;
            b[1][1] = v2;
            let v3 = avg2(l[2], l[3]);
            b[1][2] = v3;
            b[2][0] = v3;
            let v4 = avg3(l[2], l[3], l[3]);
            b[1][3] = v4;
            b[2][1] = v4;
            let fill = l[3];
            b[2][2] = fill;
            b[2][3] = fill;
            b[3] = [fill; 4];
        }
        _ => {}
    }

    for (r, row) in b.iter().enumerate() {
        let off = (y + r) * stride + x;
        y_plane[off..off + 4].copy_from_slice(row);
    }
}

// ---- In-Loop Deblocking Filter (RFC 6386 Section 15) ----

#[inline]
fn c_i8(v: i32) -> i32 {
    v.clamp(-128, 127)
}

#[inline]
fn u2s(v: u8) -> i32 {
    i32::from(v) - 128
}

#[inline]
fn s2u(v: i32) -> u8 {
    (c_i8(v) + 128) as u8
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn filter_yes(
    interior_limit: i32,
    edge_limit: i32,
    p3: i32,
    p2: i32,
    p1: i32,
    p0: i32,
    q0: i32,
    q1: i32,
    q2: i32,
    q3: i32,
) -> bool {
    (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 <= edge_limit
        && (p3 - p2).abs() <= interior_limit
        && (p2 - p1).abs() <= interior_limit
        && (p1 - p0).abs() <= interior_limit
        && (q3 - q2).abs() <= interior_limit
        && (q2 - q1).abs() <= interior_limit
        && (q1 - q0).abs() <= interior_limit
}

#[inline]
fn is_hev(hev_thresh: i32, p1: i32, p0: i32, q0: i32, q1: i32) -> bool {
    (p1 - p0).abs() > hev_thresh || (q1 - q0).abs() > hev_thresh
}

#[inline]
fn common_adjust(use_outer_taps: bool, p1: i32, p0: &mut i32, q0: &mut i32, q1: i32) -> i32 {
    let outer = if use_outer_taps { c_i8(p1 - q1) } else { 0 };
    let a = c_i8(outer + 3 * (*q0 - *p0));
    let b = c_i8(a + 3) >> 3;
    let adj = c_i8(a + 4) >> 3;
    *q0 -= adj;
    *p0 += b;
    adj
}

#[inline]
fn filter_edge_normal_mb(
    plane: &mut [u8],
    base: usize,
    step: usize,
    edge_limit: i32,
    interior_limit: i32,
    hev_thresh: i32,
) {
    let Some(min_base) = step.checked_mul(4) else {
        return;
    };
    let Some(max_idx) = step.checked_mul(3).and_then(|s| base.checked_add(s)) else {
        return;
    };
    if base < min_base || max_idx >= plane.len() {
        return;
    }
    let is = step as isize;
    let bi = base as isize;
    let p3 = u2s(plane[(bi - 4 * is) as usize]);
    let mut p2 = u2s(plane[(bi - 3 * is) as usize]);
    let mut p1 = u2s(plane[(bi - 2 * is) as usize]);
    let mut p0 = u2s(plane[(bi - is) as usize]);
    let mut q0 = u2s(plane[base]);
    let mut q1 = u2s(plane[base + step]);
    let mut q2 = u2s(plane[base + 2 * step]);
    let q3 = u2s(plane[base + 3 * step]);

    if !filter_yes(interior_limit, edge_limit, p3, p2, p1, p0, q0, q1, q2, q3) {
        return;
    }

    if !is_hev(hev_thresh, p1, p0, q0, q1) {
        let w = c_i8(c_i8(p1 - q1) + 3 * (q0 - p0));
        let a0 = c_i8((27 * w + 63) >> 7);
        q0 -= a0;
        p0 += a0;
        let a1 = c_i8((18 * w + 63) >> 7);
        q1 -= a1;
        p1 += a1;
        let a2 = c_i8((9 * w + 63) >> 7);
        q2 -= a2;
        p2 += a2;
        plane[(bi - 3 * is) as usize] = s2u(p2);
        plane[(bi - 2 * is) as usize] = s2u(p1);
        plane[(bi - is) as usize] = s2u(p0);
        plane[base] = s2u(q0);
        plane[base + step] = s2u(q1);
        plane[base + 2 * step] = s2u(q2);
    } else {
        common_adjust(true, p1, &mut p0, &mut q0, q1);
        plane[(bi - is) as usize] = s2u(p0);
        plane[base] = s2u(q0);
    }
}

#[inline]
fn filter_edge_normal_sub(
    plane: &mut [u8],
    base: usize,
    step: usize,
    edge_limit: i32,
    interior_limit: i32,
    hev_thresh: i32,
) {
    let Some(min_base) = step.checked_mul(4) else {
        return;
    };
    let Some(max_idx) = step.checked_mul(3).and_then(|s| base.checked_add(s)) else {
        return;
    };
    if base < min_base || max_idx >= plane.len() {
        return;
    }
    let is = step as isize;
    let bi = base as isize;
    let p3 = u2s(plane[(bi - 4 * is) as usize]);
    let p2 = u2s(plane[(bi - 3 * is) as usize]);
    let mut p1 = u2s(plane[(bi - 2 * is) as usize]);
    let mut p0 = u2s(plane[(bi - is) as usize]);
    let mut q0 = u2s(plane[base]);
    let mut q1 = u2s(plane[base + step]);
    let q2 = u2s(plane[base + 2 * step]);
    let q3 = u2s(plane[base + 3 * step]);

    if !filter_yes(interior_limit, edge_limit, p3, p2, p1, p0, q0, q1, q2, q3) {
        return;
    }

    let hv = is_hev(hev_thresh, p1, p0, q0, q1);
    let a = (common_adjust(hv, p1, &mut p0, &mut q0, q1) + 1) >> 1;
    if !hv {
        q1 -= a;
        p1 += a;
        plane[(bi - 2 * is) as usize] = s2u(p1);
        plane[base + step] = s2u(q1);
    }
    plane[(bi - is) as usize] = s2u(p0);
    plane[base] = s2u(q0);
}

#[inline]
fn filter_edge_simple(plane: &mut [u8], base: usize, step: usize, edge_limit: i32) {
    let Some(min_base) = step.checked_mul(2) else {
        return;
    };
    let Some(max_idx) = base.checked_add(step) else {
        return;
    };
    if base < min_base || max_idx >= plane.len() {
        return;
    }
    let is = step as isize;
    let bi = base as isize;
    let p1 = u2s(plane[(bi - 2 * is) as usize]);
    let mut p0 = u2s(plane[(bi - is) as usize]);
    let mut q0 = u2s(plane[base]);
    let q1 = u2s(plane[base + step]);
    if (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 <= edge_limit {
        common_adjust(true, p1, &mut p0, &mut q0, q1);
        plane[(bi - is) as usize] = s2u(p0);
        plane[base] = s2u(q0);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_loop_filter(
    y_plane: &mut [u8],
    u_plane: &mut [u8],
    v_plane: &mut [u8],
    y_stride: usize,
    uv_stride: usize,
    mb_cols: usize,
    mb_rows: usize,
    lf: &LoopFilterState,
    seg: &SegmentState,
    mb_infos: &[MacroblockInfo],
) {
    if lf.level == 0 && !seg.enabled && !lf.delta_enabled {
        return;
    }

    for mb_y in 0..mb_rows {
        for mb_x in 0..mb_cols {
            let info = mb_infos[mb_y * mb_cols + mb_x];
            let mut level = lf.level;
            if seg.enabled {
                let s_upd = seg.lf_update[usize::from(info.segment_id)];
                if seg.abs_mode {
                    level = s_upd;
                } else {
                    level += s_upd;
                }
            }
            level = level.clamp(0, 63);
            if lf.delta_enabled {
                level += lf.ref_deltas[0];
                if info.y_mode == B_PRED {
                    level += lf.mode_deltas[0];
                }
                level = level.clamp(0, 63);
            }
            if level == 0 {
                continue;
            }

            let mut interior_limit = level;
            if lf.sharpness > 0 {
                interior_limit >>= if lf.sharpness > 4 { 2 } else { 1 };
                let cap = 9 - lf.sharpness;
                if interior_limit > cap {
                    interior_limit = cap;
                }
            }
            if interior_limit == 0 {
                interior_limit = 1;
            }
            let mb_edge_limit = (level + 2) * 2 + interior_limit;
            let sub_edge_limit = level * 2 + interior_limit;
            let hev_thresh = if level >= 40 {
                2
            } else if level >= 15 {
                1
            } else {
                0
            };

            let filter_subblocks = info.has_nz_coeff || info.y_mode == B_PRED;
            let yx = mb_x * 16;
            let yy = mb_y * 16;
            let ux = mb_x * 8;
            let uy = mb_y * 8;

            if lf.simple {
                if mb_x > 0 {
                    for r in 0..16 {
                        filter_edge_simple(y_plane, (yy + r) * y_stride + yx, 1, mb_edge_limit);
                    }
                }
                if filter_subblocks {
                    for sub in [4usize, 8, 12] {
                        for r in 0..16 {
                            filter_edge_simple(
                                y_plane,
                                (yy + r) * y_stride + yx + sub,
                                1,
                                sub_edge_limit,
                            );
                        }
                    }
                }
                if mb_y > 0 {
                    for c in 0..16 {
                        filter_edge_simple(
                            y_plane,
                            yy * y_stride + yx + c,
                            y_stride,
                            mb_edge_limit,
                        );
                    }
                }
                if filter_subblocks {
                    for sub in [4usize, 8, 12] {
                        for c in 0..16 {
                            filter_edge_simple(
                                y_plane,
                                (yy + sub) * y_stride + yx + c,
                                y_stride,
                                sub_edge_limit,
                            );
                        }
                    }
                }
            } else {
                if mb_x > 0 {
                    for r in 0..16 {
                        filter_edge_normal_mb(
                            y_plane,
                            (yy + r) * y_stride + yx,
                            1,
                            mb_edge_limit,
                            interior_limit,
                            hev_thresh,
                        );
                    }
                    for r in 0..8 {
                        let base = (uy + r) * uv_stride + ux;
                        filter_edge_normal_mb(
                            u_plane,
                            base,
                            1,
                            mb_edge_limit,
                            interior_limit,
                            hev_thresh,
                        );
                        filter_edge_normal_mb(
                            v_plane,
                            base,
                            1,
                            mb_edge_limit,
                            interior_limit,
                            hev_thresh,
                        );
                    }
                }
                if filter_subblocks {
                    for sub in [4usize, 8, 12] {
                        for r in 0..16 {
                            filter_edge_normal_sub(
                                y_plane,
                                (yy + r) * y_stride + yx + sub,
                                1,
                                sub_edge_limit,
                                interior_limit,
                                hev_thresh,
                            );
                        }
                    }
                    for r in 0..8 {
                        let base = (uy + r) * uv_stride + ux + 4;
                        filter_edge_normal_sub(
                            u_plane,
                            base,
                            1,
                            sub_edge_limit,
                            interior_limit,
                            hev_thresh,
                        );
                        filter_edge_normal_sub(
                            v_plane,
                            base,
                            1,
                            sub_edge_limit,
                            interior_limit,
                            hev_thresh,
                        );
                    }
                }
                if mb_y > 0 {
                    for c in 0..16 {
                        filter_edge_normal_mb(
                            y_plane,
                            yy * y_stride + yx + c,
                            y_stride,
                            mb_edge_limit,
                            interior_limit,
                            hev_thresh,
                        );
                    }
                    for c in 0..8 {
                        let base = uy * uv_stride + ux + c;
                        filter_edge_normal_mb(
                            u_plane,
                            base,
                            uv_stride,
                            mb_edge_limit,
                            interior_limit,
                            hev_thresh,
                        );
                        filter_edge_normal_mb(
                            v_plane,
                            base,
                            uv_stride,
                            mb_edge_limit,
                            interior_limit,
                            hev_thresh,
                        );
                    }
                }
                if filter_subblocks {
                    for sub in [4usize, 8, 12] {
                        for c in 0..16 {
                            filter_edge_normal_sub(
                                y_plane,
                                (yy + sub) * y_stride + yx + c,
                                y_stride,
                                sub_edge_limit,
                                interior_limit,
                                hev_thresh,
                            );
                        }
                    }
                    for c in 0..8 {
                        let base = (uy + 4) * uv_stride + ux + c;
                        filter_edge_normal_sub(
                            u_plane,
                            base,
                            uv_stride,
                            sub_edge_limit,
                            interior_limit,
                            hev_thresh,
                        );
                        filter_edge_normal_sub(
                            v_plane,
                            base,
                            uv_stride,
                            sub_edge_limit,
                            interior_limit,
                            hev_thresh,
                        );
                    }
                }
            }
        }
    }
}

// ---- YUV420p -> BGRA32 Conversion (BT.601 Limited Range, Fancy Chroma Upsample) ----

#[inline]
fn yuv_to_bgr(y: u8, u: u8, v: u8) -> [u8; 3] {
    let yy = 19077 * (i32::from(y) - 16);
    let uu = i32::from(u) - 128;
    let vv = i32::from(v) - 128;
    let r = ((yy + 26149 * vv + 8192) >> 14).clamp(0, 255) as u8;
    let g = ((yy - 6419 * uu - 13320 * vv + 8192) >> 14).clamp(0, 255) as u8;
    let b = ((yy + 33050 * uu + 8192) >> 14).clamp(0, 255) as u8;
    [b, g, r]
}

#[allow(clippy::too_many_arguments)]
fn yuv420_to_bgra(
    y_plane: &[u8],
    u_plane: &[u8],
    v_plane: &[u8],
    y_stride: usize,
    uv_stride: usize,
    width: usize,
    height: usize,
    out_bytes: usize,
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let cw = (width + 1) >> 1;
    let ch = (height + 1) >> 1;
    if y_plane.len()
        < height
            .saturating_sub(1)
            .saturating_mul(y_stride)
            .saturating_add(width)
        || u_plane.len()
            < ch.saturating_sub(1)
                .saturating_mul(uv_stride)
                .saturating_add(cw)
        || v_plane.len()
            < ch.saturating_sub(1)
                .saturating_mul(uv_stride)
                .saturating_add(cw)
    {
        return Vec::new();
    }
    let mut bgra = Vec::with_capacity(out_bytes);

    // Bilinear (fancy) 4:2:0 -> 4:4:4 chroma upsampling matching standard WebP output.
    // Chroma sample i sits at center (2*i + 0.5), so even x blends (3*i + 1*(i-1))/4
    // and odd x blends (3*i + 1*(i+1))/4 (clamped at frame boundaries).
    let sample_chroma = |plane: &[u8], x: usize, y: usize| -> u8 {
        let cx0 = x >> 1;
        let cx1 = if (x & 1) == 0 {
            cx0.saturating_sub(1)
        } else {
            (cx0 + 1).min(cw - 1)
        };
        let cy0 = y >> 1;
        let cy1 = if (y & 1) == 0 {
            cy0.saturating_sub(1)
        } else {
            (cy0 + 1).min(ch - 1)
        };
        let a = u32::from(plane[cy0 * uv_stride + cx0]);
        let b = u32::from(plane[cy0 * uv_stride + cx1]);
        let c = u32::from(plane[cy1 * uv_stride + cx0]);
        let d = u32::from(plane[cy1 * uv_stride + cx1]);
        ((9 * a + 3 * b + 3 * c + d + 8) >> 4) as u8
    };

    for y in 0..height {
        let y_row = y * y_stride;
        for x in 0..width {
            let yv = y_plane[y_row + x];
            let uv = sample_chroma(u_plane, x, y);
            let vv = sample_chroma(v_plane, x, y);
            let [b, g, r] = yuv_to_bgr(yv, uv, vv);
            bgra.push(b);
            bgra.push(g);
            bgra.push(r);
            bgra.push(255);
        }
    }
    bgra
}

/// Decodes a raw `VP8 ` keyframe payload into `(width, height, bgra_pixels)`.
pub(crate) fn decode_vp8_chunk(payload: &[u8]) -> Result<(u32, u32, Vec<u8>), i32> {
    let yuv = decode_vp8_yuv_internal(payload)?;
    let out_bytes = validate_image_dims(yuv.width, yuv.height, 4)?;
    let bgra = yuv420_to_bgra(
        &yuv.y,
        &yuv.u,
        &yuv.v,
        yuv.y_stride,
        yuv.uv_stride,
        yuv.width as usize,
        yuv.height as usize,
        out_bytes,
    );
    Ok((yuv.width, yuv.height, bgra))
}

struct Vp8YuvInternal {
    width: u32,
    height: u32,
    y_stride: usize,
    uv_stride: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

fn read_le_u24(data: &[u8], off: usize) -> Result<usize, i32> {
    let end = off.checked_add(3).ok_or(WINCODEC_ERR_BADHEADER)?;
    let b = data.get(off..end).ok_or(WINCODEC_ERR_BADHEADER)?;
    Ok(usize::from(b[0]) | (usize::from(b[1]) << 8) | (usize::from(b[2]) << 16))
}

fn decode_vp8_yuv_internal(payload: &[u8]) -> Result<Vp8YuvInternal, i32> {
    if payload.len() > WIC_MAX_INPUT_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    if payload.len() < 10 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let tag = read_le_u24(payload, 0)?;
    let frame_type = tag & 1;
    if frame_type != 0 {
        // WebP VP8 streams are intra-only keyframes.
        return Err(WINCODEC_ERR_UNSUPPORTEDOPERATION);
    }
    let version = (tag >> 1) & 0x7;
    if version > 3 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let first_part_size = tag >> 5;
    if payload[3..6] != VP8_START_CODE {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let w_raw = u16::from_le_bytes([payload[6], payload[7]]);
    let h_raw = u16::from_le_bytes([payload[8], payload[9]]);
    let width = u32::from(w_raw & 0x3FFF);
    let height = u32::from(h_raw & 0x3FFF);
    let _h_scale = w_raw >> 14;
    let _v_scale = h_raw >> 14;
    let _ = validate_image_dims(width, height, 4)?;

    if first_part_size == 0 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let first_part_end = 10usize
        .checked_add(first_part_size)
        .ok_or(WINCODEC_ERR_BADHEADER)?;
    if first_part_end > payload.len() {
        return Err(WINCODEC_ERR_BADIMAGE);
    }

    let mut hdr = BoolDecoder::new(&payload[10..first_part_end]);
    let _color_space = hdr.read_flag();
    let _clamping_type = hdr.read_flag();

    // Segmentation header (RFC 6386 Section 9.3).
    let mut seg = SegmentState {
        enabled: hdr.read_flag(),
        ..Default::default()
    };
    if seg.enabled {
        seg.update_map = hdr.read_flag();
        seg.update_data = hdr.read_flag();
        if seg.update_data {
            seg.abs_mode = hdr.read_flag();
            for q in &mut seg.quant_update {
                if hdr.read_flag() {
                    *q = hdr.read_signed(7);
                }
            }
            for f in &mut seg.lf_update {
                if hdr.read_flag() {
                    *f = hdr.read_signed(6);
                }
            }
        }
        if seg.update_map {
            for p in &mut seg.probs {
                *p = if hdr.read_flag() {
                    hdr.read_literal(8) as u8
                } else {
                    255
                };
            }
        }
    }

    // Loop filter header (RFC 6386 Section 9.4).
    let mut lf = LoopFilterState {
        simple: hdr.read_flag(),
        level: hdr.read_literal(6) as i32,
        sharpness: hdr.read_literal(3) as i32,
        delta_enabled: hdr.read_flag(),
        ..Default::default()
    };
    if lf.delta_enabled && hdr.read_flag() {
        for d in &mut lf.ref_deltas {
            if hdr.read_flag() {
                *d = hdr.read_signed(6);
            }
        }
        for d in &mut lf.mode_deltas {
            if hdr.read_flag() {
                *d = hdr.read_signed(6);
            }
        }
    }
    if version == 3 {
        lf.level = 0;
    }

    // Token partition offsets (RFC 6386 Section 9.5).
    let log2_partitions = hdr.read_literal(2);
    let num_partitions = 1usize << log2_partitions;
    let offset_table_bytes = (num_partitions - 1) * 3;
    let part_data_start = first_part_end
        .checked_add(offset_table_bytes)
        .ok_or(WINCODEC_ERR_BADIMAGE)?;
    if part_data_start > payload.len() {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let mut token_decoders: Vec<BoolDecoder<'_>> = Vec::with_capacity(num_partitions);
    let mut part_cursor = part_data_start;
    for i in 0..num_partitions - 1 {
        let sz = read_le_u24(payload, first_part_end + i * 3)?;
        let end = part_cursor.checked_add(sz).ok_or(WINCODEC_ERR_BADIMAGE)?;
        if end > payload.len() {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        token_decoders.push(BoolDecoder::new(&payload[part_cursor..end]));
        part_cursor = end;
    }
    token_decoders.push(BoolDecoder::new(&payload[part_cursor..]));

    // Quantizer indices (RFC 6386 Section 9.6).
    let y_ac_qi = hdr.read_literal(7) as i32;
    let y_dc_delta = if hdr.read_flag() {
        hdr.read_signed(4)
    } else {
        0
    };
    let y2_dc_delta = if hdr.read_flag() {
        hdr.read_signed(4)
    } else {
        0
    };
    let y2_ac_delta = if hdr.read_flag() {
        hdr.read_signed(4)
    } else {
        0
    };
    let uv_dc_delta = if hdr.read_flag() {
        hdr.read_signed(4)
    } else {
        0
    };
    let uv_ac_delta = if hdr.read_flag() {
        hdr.read_signed(4)
    } else {
        0
    };

    let mut seg_dequant = [DequantFactors::default(); 4];
    for (s, dq) in seg_dequant.iter_mut().enumerate() {
        let base_q = if seg.enabled {
            let u = seg.quant_update[s];
            if seg.abs_mode {
                u
            } else {
                y_ac_qi + u
            }
        } else {
            y_ac_qi
        };
        *dq = build_dequant(
            base_q,
            y_dc_delta,
            y2_dc_delta,
            y2_ac_delta,
            uv_dc_delta,
            uv_ac_delta,
        );
    }

    // Refresh entropy probs (no effect on single keyframe).
    let _refresh_entropy_probs = hdr.read_flag();

    // Token probability updates (RFC 6386 Section 9.9).
    let mut coeff_probs = DEFAULT_COEFF_PROBS;
    for t in 0..4 {
        for b in 0..8 {
            for c in 0..3 {
                for p in 0..11 {
                    if hdr.read_bool(COEFF_UPDATE_PROBS[t][b][c][p]) != 0 {
                        coeff_probs[t][b][c][p] = hdr.read_literal(8) as u8;
                    }
                }
            }
        }
    }

    let mb_no_skip_coeff = hdr.read_flag();
    let prob_skip_false = if mb_no_skip_coeff {
        hdr.read_literal(8) as u8
    } else {
        0
    };

    if hdr.is_overread(4) {
        return Err(WINCODEC_ERR_BADIMAGE);
    }

    // Allocate padded macroblock-aligned Y, U, V planes.
    let mb_cols = (width as usize).div_ceil(16);
    let mb_rows = (height as usize).div_ceil(16);
    let y_stride = mb_cols.checked_mul(16).ok_or(WINCODEC_ERR_BADIMAGE)?;
    let y_height = mb_rows.checked_mul(16).ok_or(WINCODEC_ERR_BADIMAGE)?;
    let uv_stride = mb_cols.checked_mul(8).ok_or(WINCODEC_ERR_BADIMAGE)?;
    let uv_height = mb_rows.checked_mul(8).ok_or(WINCODEC_ERR_BADIMAGE)?;
    let y_len = y_stride
        .checked_mul(y_height)
        .ok_or(WINCODEC_ERR_BADIMAGE)?;
    let uv_len = uv_stride
        .checked_mul(uv_height)
        .ok_or(WINCODEC_ERR_BADIMAGE)?;
    let mb_total = mb_cols.checked_mul(mb_rows).ok_or(WINCODEC_ERR_BADIMAGE)?;

    let mut y_plane = vec![128u8; y_len];
    let mut u_plane = vec![128u8; uv_len];
    let mut v_plane = vec![128u8; uv_len];

    // Context arrays for B_PRED modes and nonzero coefficient flags.
    let mut above_b_modes = vec![B_DC_PRED; mb_cols * 4];
    let mut above_nz_y = vec![0u8; mb_cols * 4];
    let mut above_nz_y2 = vec![0u8; mb_cols];
    let mut above_nz_u = vec![0u8; mb_cols * 2];
    let mut above_nz_v = vec![0u8; mb_cols * 2];
    let mut mb_infos = vec![
        MacroblockInfo {
            y_mode: DC_PRED,
            segment_id: 0,
            has_nz_coeff: false,
        };
        mb_total
    ];

    for mb_y in 0..mb_rows {
        let mut left_b_modes = [B_DC_PRED; 4];
        let mut left_nz_y = [0u8; 4];
        let mut left_nz_y2 = 0u8;
        let mut left_nz_u = [0u8; 2];
        let mut left_nz_v = [0u8; 2];
        let part_idx = mb_y & (num_partitions - 1);
        if hdr.is_overread(8) || token_decoders[part_idx].is_overread(8) {
            return Err(WINCODEC_ERR_BADIMAGE);
        }

        for mb_x in 0..mb_cols {
            if (mb_x & 15) == 0 && (hdr.is_overread(8) || token_decoders[part_idx].is_overread(8)) {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            let segment_id = if seg.enabled && seg.update_map {
                hdr.read_segment_id(seg.probs)
            } else {
                0
            };
            let mb_skip_coeff = if mb_no_skip_coeff {
                hdr.read_bool(prob_skip_false) != 0
            } else {
                false
            };

            let y_mode = hdr.read_ymode();
            let mut sub_modes = [B_DC_PRED; 16];
            if y_mode == B_PRED {
                for r in 0..4 {
                    for c in 0..4 {
                        let above_m = if r == 0 {
                            above_b_modes[mb_x * 4 + c]
                        } else {
                            sub_modes[(r - 1) * 4 + c]
                        };
                        let left_m = if c == 0 {
                            left_b_modes[r]
                        } else {
                            sub_modes[r * 4 + c - 1]
                        };
                        sub_modes[r * 4 + c] = hdr.read_bmode(above_m, left_m);
                    }
                }
                for c in 0..4 {
                    above_b_modes[mb_x * 4 + c] = sub_modes[12 + c];
                }
                for r in 0..4 {
                    left_b_modes[r] = sub_modes[r * 4 + 3];
                }
            } else {
                let derived = match y_mode {
                    DC_PRED => B_DC_PRED,
                    V_PRED => B_VE_PRED,
                    H_PRED => B_HE_PRED,
                    TM_PRED => B_TM_PRED,
                    _ => B_DC_PRED,
                };
                for c in 0..4 {
                    above_b_modes[mb_x * 4 + c] = derived;
                }
                left_b_modes = [derived; 4];
            }
            let uv_mode = hdr.read_uv_mode();

            let dq = seg_dequant[usize::from(segment_id)];
            let mut y2_dc_out = [0i32; 16];
            let mut has_nz_coeff = false;
            let tr = &mut token_decoders[part_idx];

            if y_mode != B_PRED {
                predict_mb(&mut y_plane, y_stride, mb_x * 16, mb_y * 16, 16, 4, y_mode);
                if mb_skip_coeff {
                    above_nz_y2[mb_x] = 0;
                    left_nz_y2 = 0;
                    for c in 0..4 {
                        above_nz_y[mb_x * 4 + c] = 0;
                    }
                    left_nz_y = [0; 4];
                } else {
                    let mut y2_raw = [0i32; 16];
                    let ctx2 = usize::from(above_nz_y2[mb_x] + left_nz_y2);
                    let nz2 = decode_coeff_block(
                        tr,
                        &coeff_probs,
                        1,
                        0,
                        dq.y2_dc,
                        dq.y2_ac,
                        ctx2,
                        &mut y2_raw,
                    );
                    let nz2_b = u8::from(nz2);
                    above_nz_y2[mb_x] = nz2_b;
                    left_nz_y2 = nz2_b;
                    has_nz_coeff |= nz2;
                    inv_walsh4x4(&y2_raw, &mut y2_dc_out);

                    for (by, left_nz) in left_nz_y.iter_mut().enumerate() {
                        for bx in 0..4 {
                            let idx = by * 4 + bx;
                            let mut blk = [0i32; 16];
                            blk[0] = y2_dc_out[idx];
                            let ctx = usize::from(above_nz_y[mb_x * 4 + bx] + *left_nz);
                            let nz = decode_coeff_block(
                                tr,
                                &coeff_probs,
                                0,
                                1,
                                dq.y1_dc,
                                dq.y1_ac,
                                ctx,
                                &mut blk,
                            );
                            let nz_b = u8::from(nz);
                            above_nz_y[mb_x * 4 + bx] = nz_b;
                            *left_nz = nz_b;
                            has_nz_coeff |= nz;
                            if nz || blk[0] != 0 {
                                idct4x4_add(
                                    &blk,
                                    &mut y_plane,
                                    y_stride,
                                    mb_x * 16 + bx * 4,
                                    mb_y * 16 + by * 4,
                                );
                            }
                        }
                    }
                }
            } else {
                // B_PRED: 16 independent 4x4 intra-predicted & transformed luma blocks.
                for (by, left_nz) in left_nz_y.iter_mut().enumerate() {
                    for bx in 0..4 {
                        let idx = by * 4 + bx;
                        predict_4x4(&mut y_plane, y_stride, mb_x, mb_y, bx, by, sub_modes[idx]);
                        if mb_skip_coeff {
                            above_nz_y[mb_x * 4 + bx] = 0;
                            *left_nz = 0;
                        } else {
                            let mut blk = [0i32; 16];
                            let ctx = usize::from(above_nz_y[mb_x * 4 + bx] + *left_nz);
                            let nz = decode_coeff_block(
                                tr,
                                &coeff_probs,
                                3,
                                0,
                                dq.y1_dc,
                                dq.y1_ac,
                                ctx,
                                &mut blk,
                            );
                            let nz_b = u8::from(nz);
                            above_nz_y[mb_x * 4 + bx] = nz_b;
                            *left_nz = nz_b;
                            has_nz_coeff |= nz;
                            if nz {
                                idct4x4_add(
                                    &blk,
                                    &mut y_plane,
                                    y_stride,
                                    mb_x * 16 + bx * 4,
                                    mb_y * 16 + by * 4,
                                );
                            }
                        }
                    }
                }
            }

            // Chroma U and V (8x8 prediction + 4x 4x4 IDCT blocks each).
            predict_mb(&mut u_plane, uv_stride, mb_x * 8, mb_y * 8, 8, 3, uv_mode);
            predict_mb(&mut v_plane, uv_stride, mb_x * 8, mb_y * 8, 8, 3, uv_mode);
            if mb_skip_coeff {
                above_nz_u[mb_x * 2] = 0;
                above_nz_u[mb_x * 2 + 1] = 0;
                left_nz_u = [0; 2];
                above_nz_v[mb_x * 2] = 0;
                above_nz_v[mb_x * 2 + 1] = 0;
                left_nz_v = [0; 2];
            } else {
                for (by, left_nz) in left_nz_u.iter_mut().enumerate() {
                    for bx in 0..2 {
                        let mut blk = [0i32; 16];
                        let ctx = usize::from(above_nz_u[mb_x * 2 + bx] + *left_nz);
                        let nz = decode_coeff_block(
                            tr,
                            &coeff_probs,
                            2,
                            0,
                            dq.uv_dc,
                            dq.uv_ac,
                            ctx,
                            &mut blk,
                        );
                        let nz_b = u8::from(nz);
                        above_nz_u[mb_x * 2 + bx] = nz_b;
                        *left_nz = nz_b;
                        has_nz_coeff |= nz;
                        if nz {
                            idct4x4_add(
                                &blk,
                                &mut u_plane,
                                uv_stride,
                                mb_x * 8 + bx * 4,
                                mb_y * 8 + by * 4,
                            );
                        }
                    }
                }
                for (by, left_nz) in left_nz_v.iter_mut().enumerate() {
                    for bx in 0..2 {
                        let mut blk = [0i32; 16];
                        let ctx = usize::from(above_nz_v[mb_x * 2 + bx] + *left_nz);
                        let nz = decode_coeff_block(
                            tr,
                            &coeff_probs,
                            2,
                            0,
                            dq.uv_dc,
                            dq.uv_ac,
                            ctx,
                            &mut blk,
                        );
                        let nz_b = u8::from(nz);
                        above_nz_v[mb_x * 2 + bx] = nz_b;
                        *left_nz = nz_b;
                        has_nz_coeff |= nz;
                        if nz {
                            idct4x4_add(
                                &blk,
                                &mut v_plane,
                                uv_stride,
                                mb_x * 8 + bx * 4,
                                mb_y * 8 + by * 4,
                            );
                        }
                    }
                }
            }

            mb_infos[mb_y * mb_cols + mb_x] = MacroblockInfo {
                y_mode,
                segment_id,
                has_nz_coeff,
            };
        }
    }

    if hdr.is_overread(8) || token_decoders.iter().any(|td| td.is_overread(8)) {
        return Err(WINCODEC_ERR_BADIMAGE);
    }

    apply_loop_filter(
        &mut y_plane,
        &mut u_plane,
        &mut v_plane,
        y_stride,
        uv_stride,
        mb_cols,
        mb_rows,
        &lf,
        &seg,
        &mb_infos,
    );

    Ok(Vp8YuvInternal {
        width,
        height,
        y_stride,
        uv_stride,
        y: y_plane,
        u: u_plane,
        v: v_plane,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_loop_filter_and_common_adjust_rounding() {
        // Test halfway rounding where a/8 has fractional part 1/2 (p0 gets b, q0 gets adj).
        let mut p0 = u2s(100);
        let mut q0 = u2s(104);
        let adj = common_adjust(false, u2s(100), &mut p0, &mut q0, u2s(104));
        // a = 3 * 4 = 12; b = (12 + 3) >> 3 = 1; adj = (12 + 4) >> 3 = 2.
        assert_eq!(adj, 2);
        assert_eq!(s2u(p0), 101);
        assert_eq!(s2u(q0), 102);

        // Simple edge filter smooths moderate step and ignores strong natural edge.
        let mut edge = [100u8, 100, 108, 108];
        filter_edge_simple(&mut edge, 2, 1, 20);
        assert!(edge[1] > 100 && edge[2] < 108);

        let mut hard = [10u8, 10, 200, 200];
        filter_edge_simple(&mut hard, 2, 1, 20);
        assert_eq!(hard, [10, 10, 200, 200]);
    }
}
