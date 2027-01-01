//! Normative ITU-T H.264 / ISO/IEC 14496-10 Section 9.3 CABAC arithmetic
//! decoder and syntax element binarizations for progressive frame Main Profile.
//!
//! Written strictly from the public ITU-T H.264 specification using Rust `std`
//! only (zero external crates). Normative constant tables (Tables 9-12..9-23,
//! 9-44, and 9-45) cross-checked against BSD-2-Clause OpenH264.

use super::tables::{ZIGZAG_4X4, ZIGZAG_8X8};
use crate::mfplat_com::MF_E_UNSUPPORTED_BYTESTREAM_TYPE;

// Generated normative ITU-T H.264 CABAC constant tables (Tables 9-12..9-23, 9-44, 9-45).
// Cross-checked against BSD-2-Clause OpenH264 common_tables.cpp.

/// Number of context models used for progressive frame Main Profile CABAC (`ctxIdx` 0..=275).
pub const NUM_CABAC_CTX: usize = 276;

/// Normative `rangeTabLPS[pStateIdx][qCodIRangeIdx]` (ITU-T H.264 Table 9-44).
pub const RANGE_TAB_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240],
    [128, 167, 197, 227],
    [128, 158, 187, 216],
    [123, 150, 178, 205],
    [116, 142, 169, 195],
    [111, 135, 160, 185],
    [105, 128, 152, 175],
    [100, 122, 144, 166],
    [95, 116, 137, 158],
    [90, 110, 130, 150],
    [85, 104, 123, 142],
    [81, 99, 117, 135],
    [77, 94, 111, 128],
    [73, 89, 105, 122],
    [69, 85, 100, 116],
    [66, 80, 95, 110],
    [62, 76, 90, 104],
    [59, 72, 86, 99],
    [56, 69, 81, 94],
    [53, 65, 77, 89],
    [51, 62, 73, 85],
    [48, 59, 69, 80],
    [46, 56, 66, 76],
    [43, 53, 63, 72],
    [41, 50, 59, 69],
    [39, 48, 56, 65],
    [37, 45, 54, 62],
    [35, 43, 51, 59],
    [33, 41, 48, 56],
    [32, 39, 46, 53],
    [30, 37, 43, 50],
    [29, 35, 41, 48],
    [27, 33, 39, 45],
    [26, 31, 37, 43],
    [24, 30, 35, 41],
    [23, 28, 33, 39],
    [22, 27, 32, 37],
    [21, 26, 30, 35],
    [20, 24, 29, 33],
    [19, 23, 27, 31],
    [18, 22, 26, 30],
    [17, 21, 25, 28],
    [16, 20, 23, 27],
    [15, 19, 22, 25],
    [14, 18, 21, 24],
    [14, 17, 20, 23],
    [13, 16, 19, 22],
    [12, 15, 18, 21],
    [12, 14, 17, 20],
    [11, 14, 16, 19],
    [11, 13, 15, 18],
    [10, 12, 15, 17],
    [10, 12, 14, 16],
    [9, 11, 13, 15],
    [9, 11, 12, 14],
    [8, 10, 12, 14],
    [8, 9, 11, 13],
    [7, 9, 11, 12],
    [7, 9, 10, 12],
    [7, 8, 10, 11],
    [6, 8, 9, 11],
    [6, 7, 9, 10],
    [6, 7, 8, 9],
    [2, 2, 2, 2],
];

/// Normative `transIdxLPS[pStateIdx]` (ITU-T H.264 Table 9-45).
pub const TRANS_IDX_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21,
    21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34,
    34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// Normative `transIdxMPS[pStateIdx]` (ITU-T H.264 Table 9-45).
pub const TRANS_IDX_MPS: [u8; 64] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

/// Normative `(m, n)` context initialization pairs for `ctxIdx` 0..=275.
/// Model index: `0` = I-slice, `1` = `cabac_init_idc 0`, `2` = `cabac_init_idc 1`, `3` = `cabac_init_idc 2`.
/// ITU-T H.264 Tables 9-12..9-23.
pub const CTX_INIT_MN: [[(i8, i8); 4]; NUM_CABAC_CTX] = [
    [(20, -15), (20, -15), (20, -15), (20, -15)],     // 0
    [(2, 54), (2, 54), (2, 54), (2, 54)],             // 1
    [(3, 74), (3, 74), (3, 74), (3, 74)],             // 2
    [(20, -15), (20, -15), (20, -15), (20, -15)],     // 3
    [(2, 54), (2, 54), (2, 54), (2, 54)],             // 4
    [(3, 74), (3, 74), (3, 74), (3, 74)],             // 5
    [(-28, 127), (-28, 127), (-28, 127), (-28, 127)], // 6
    [(-23, 104), (-23, 104), (-23, 104), (-23, 104)], // 7
    [(-6, 53), (-6, 53), (-6, 53), (-6, 53)],         // 8
    [(-1, 54), (-1, 54), (-1, 54), (-1, 54)],         // 9
    [(7, 51), (7, 51), (7, 51), (7, 51)],             // 10
    [(0, 0), (23, 33), (22, 25), (29, 16)],           // 11
    [(0, 0), (23, 2), (34, 0), (25, 0)],              // 12
    [(0, 0), (21, 0), (16, 0), (14, 0)],              // 13
    [(0, 0), (1, 9), (-2, 9), (-10, 51)],             // 14
    [(0, 0), (0, 49), (4, 41), (-3, 62)],             // 15
    [(0, 0), (-37, 118), (-29, 118), (-27, 99)],      // 16
    [(0, 0), (5, 57), (2, 65), (26, 16)],             // 17
    [(0, 0), (-13, 78), (-6, 71), (-4, 85)],          // 18
    [(0, 0), (-11, 65), (-13, 79), (-24, 102)],       // 19
    [(0, 0), (1, 62), (5, 52), (5, 57)],              // 20
    [(0, 0), (12, 49), (9, 50), (6, 57)],             // 21
    [(0, 0), (-4, 73), (-3, 70), (-17, 73)],          // 22
    [(0, 0), (17, 50), (10, 54), (14, 57)],           // 23
    [(0, 0), (18, 64), (26, 34), (20, 40)],           // 24
    [(0, 0), (9, 43), (19, 22), (20, 10)],            // 25
    [(0, 0), (29, 0), (40, 0), (29, 0)],              // 26
    [(0, 0), (26, 67), (57, 2), (54, 0)],             // 27
    [(0, 0), (16, 90), (41, 36), (37, 42)],           // 28
    [(0, 0), (9, 104), (26, 69), (12, 97)],           // 29
    [(0, 0), (-46, 127), (-45, 127), (-32, 127)],     // 30
    [(0, 0), (-20, 104), (-15, 101), (-22, 117)],     // 31
    [(0, 0), (1, 67), (-4, 76), (-2, 74)],            // 32
    [(0, 0), (-13, 78), (-6, 71), (-4, 85)],          // 33
    [(0, 0), (-11, 65), (-13, 79), (-24, 102)],       // 34
    [(0, 0), (1, 62), (5, 52), (5, 57)],              // 35
    [(0, 0), (-6, 86), (6, 69), (-6, 93)],            // 36
    [(0, 0), (-17, 95), (-13, 90), (-14, 88)],        // 37
    [(0, 0), (-6, 61), (0, 52), (-6, 44)],            // 38
    [(0, 0), (9, 45), (8, 43), (4, 55)],              // 39
    [(0, 0), (-3, 69), (-2, 69), (-11, 89)],          // 40
    [(0, 0), (-6, 81), (-5, 82), (-15, 103)],         // 41
    [(0, 0), (-11, 96), (-10, 96), (-21, 116)],       // 42
    [(0, 0), (6, 55), (2, 59), (19, 57)],             // 43
    [(0, 0), (7, 67), (2, 75), (20, 58)],             // 44
    [(0, 0), (-5, 86), (-3, 87), (4, 84)],            // 45
    [(0, 0), (2, 88), (-3, 100), (6, 96)],            // 46
    [(0, 0), (0, 58), (1, 56), (1, 63)],              // 47
    [(0, 0), (-3, 76), (-3, 74), (-5, 85)],           // 48
    [(0, 0), (-10, 94), (-6, 85), (-13, 106)],        // 49
    [(0, 0), (5, 54), (0, 59), (5, 63)],              // 50
    [(0, 0), (4, 69), (-3, 81), (6, 75)],             // 51
    [(0, 0), (-3, 81), (-7, 86), (-3, 90)],           // 52
    [(0, 0), (0, 88), (-5, 95), (-1, 101)],           // 53
    [(0, 0), (-7, 67), (-1, 66), (3, 55)],            // 54
    [(0, 0), (-5, 74), (-1, 77), (-4, 79)],           // 55
    [(0, 0), (-4, 74), (1, 70), (-2, 75)],            // 56
    [(0, 0), (-5, 80), (-2, 86), (-12, 97)],          // 57
    [(0, 0), (-7, 72), (-5, 72), (-7, 50)],           // 58
    [(0, 0), (1, 58), (0, 61), (1, 60)],              // 59
    [(0, 41), (0, 41), (0, 41), (0, 41)],             // 60
    [(0, 63), (0, 63), (0, 63), (0, 63)],             // 61
    [(0, 63), (0, 63), (0, 63), (0, 63)],             // 62
    [(0, 63), (0, 63), (0, 63), (0, 63)],             // 63
    [(-9, 83), (-9, 83), (-9, 83), (-9, 83)],         // 64
    [(4, 86), (4, 86), (4, 86), (4, 86)],             // 65
    [(0, 97), (0, 97), (0, 97), (0, 97)],             // 66
    [(-7, 72), (-7, 72), (-7, 72), (-7, 72)],         // 67
    [(13, 41), (13, 41), (13, 41), (13, 41)],         // 68
    [(3, 62), (3, 62), (3, 62), (3, 62)],             // 69
    [(0, 11), (0, 45), (13, 15), (7, 34)],            // 70
    [(1, 55), (-4, 78), (7, 51), (-9, 88)],           // 71
    [(0, 69), (-3, 96), (2, 80), (-20, 127)],         // 72
    [(-17, 127), (-27, 126), (-39, 127), (-36, 127)], // 73
    [(-13, 102), (-28, 98), (-18, 91), (-17, 91)],    // 74
    [(0, 82), (-25, 101), (-17, 96), (-14, 95)],      // 75
    [(-7, 74), (-23, 67), (-26, 81), (-25, 84)],      // 76
    [(-21, 107), (-28, 82), (-35, 98), (-25, 86)],    // 77
    [(-27, 127), (-20, 94), (-24, 102), (-12, 89)],   // 78
    [(-31, 127), (-16, 83), (-23, 97), (-17, 91)],    // 79
    [(-24, 127), (-22, 110), (-27, 119), (-31, 127)], // 80
    [(-18, 95), (-21, 91), (-24, 99), (-14, 76)],     // 81
    [(-27, 127), (-18, 102), (-21, 110), (-18, 103)], // 82
    [(-21, 114), (-13, 93), (-18, 102), (-13, 90)],   // 83
    [(-30, 127), (-29, 127), (-36, 127), (-37, 127)], // 84
    [(-17, 123), (-7, 92), (0, 80), (11, 80)],        // 85
    [(-12, 115), (-5, 89), (-5, 89), (5, 76)],        // 86
    [(-16, 122), (-7, 96), (-7, 94), (2, 84)],        // 87
    [(-11, 115), (-13, 108), (-4, 92), (5, 78)],      // 88
    [(-12, 63), (-3, 46), (0, 39), (-6, 55)],         // 89
    [(-2, 68), (-1, 65), (0, 65), (4, 61)],           // 90
    [(-15, 84), (-1, 57), (-15, 84), (-14, 83)],      // 91
    [(-13, 104), (-9, 93), (-35, 127), (-37, 127)],   // 92
    [(-3, 70), (-3, 74), (-2, 73), (-5, 79)],         // 93
    [(-8, 93), (-9, 92), (-12, 104), (-11, 104)],     // 94
    [(-10, 90), (-8, 87), (-9, 91), (-11, 91)],       // 95
    [(-30, 127), (-23, 126), (-31, 127), (-30, 127)], // 96
    [(-1, 74), (5, 54), (3, 55), (0, 65)],            // 97
    [(-6, 97), (6, 60), (7, 56), (-2, 79)],           // 98
    [(-7, 91), (6, 59), (7, 55), (0, 72)],            // 99
    [(-20, 127), (6, 69), (8, 61), (-4, 92)],         // 100
    [(-4, 56), (-1, 48), (-3, 53), (-6, 56)],         // 101
    [(-5, 82), (0, 68), (0, 68), (3, 68)],            // 102
    [(-7, 76), (-4, 69), (-7, 74), (-8, 71)],         // 103
    [(-22, 125), (-8, 88), (-9, 88), (-13, 98)],      // 104
    [(-7, 93), (-2, 85), (-13, 103), (-4, 86)],       // 105
    [(-11, 87), (-6, 78), (-13, 91), (-12, 88)],      // 106
    [(-3, 77), (-1, 75), (-9, 89), (-5, 82)],         // 107
    [(-5, 71), (-7, 77), (-14, 92), (-3, 72)],        // 108
    [(-4, 63), (2, 54), (-8, 76), (-4, 67)],          // 109
    [(-4, 68), (5, 50), (-12, 87), (-8, 72)],         // 110
    [(-12, 84), (-3, 68), (-23, 110), (-16, 89)],     // 111
    [(-7, 62), (1, 50), (-24, 105), (-9, 69)],        // 112
    [(-7, 65), (6, 42), (-10, 78), (-1, 59)],         // 113
    [(8, 61), (-4, 81), (-20, 112), (5, 66)],         // 114
    [(5, 56), (1, 63), (-17, 99), (4, 57)],           // 115
    [(-2, 66), (-4, 70), (-78, 127), (-4, 71)],       // 116
    [(1, 64), (0, 67), (-70, 127), (-2, 71)],         // 117
    [(0, 61), (2, 57), (-50, 127), (2, 58)],          // 118
    [(-2, 78), (-2, 76), (-46, 127), (-1, 74)],       // 119
    [(1, 50), (11, 35), (-4, 66), (-4, 44)],          // 120
    [(7, 52), (4, 64), (-5, 78), (-1, 69)],           // 121
    [(10, 35), (1, 61), (-4, 71), (0, 62)],           // 122
    [(0, 44), (11, 35), (-8, 72), (-7, 51)],          // 123
    [(11, 38), (18, 25), (2, 59), (-4, 47)],          // 124
    [(1, 45), (12, 24), (-1, 55), (-6, 42)],          // 125
    [(0, 46), (13, 29), (-7, 70), (-3, 41)],          // 126
    [(5, 44), (13, 36), (-6, 75), (-6, 53)],          // 127
    [(31, 17), (-10, 93), (-8, 89), (8, 76)],         // 128
    [(1, 51), (-7, 73), (-34, 119), (-9, 78)],        // 129
    [(7, 50), (-2, 73), (-3, 75), (-11, 83)],         // 130
    [(28, 19), (13, 46), (32, 20), (9, 52)],          // 131
    [(16, 33), (9, 49), (30, 22), (0, 67)],           // 132
    [(14, 62), (-7, 100), (-44, 127), (-5, 90)],      // 133
    [(-13, 108), (9, 53), (0, 54), (1, 67)],          // 134
    [(-15, 100), (2, 53), (-5, 61), (-15, 72)],       // 135
    [(-13, 101), (5, 53), (0, 58), (-5, 75)],         // 136
    [(-13, 91), (-2, 61), (-1, 60), (-8, 80)],        // 137
    [(-12, 94), (0, 56), (-3, 61), (-21, 83)],        // 138
    [(-10, 88), (0, 56), (-8, 67), (-21, 64)],        // 139
    [(-16, 84), (-13, 63), (-25, 84), (-13, 31)],     // 140
    [(-10, 86), (-5, 60), (-14, 74), (-25, 64)],      // 141
    [(-7, 83), (-1, 62), (-5, 65), (-29, 94)],        // 142
    [(-13, 87), (4, 57), (5, 52), (9, 75)],           // 143
    [(-19, 94), (-6, 69), (2, 57), (17, 63)],         // 144
    [(1, 70), (4, 57), (0, 61), (-8, 74)],            // 145
    [(0, 72), (14, 39), (-9, 69), (-5, 35)],          // 146
    [(-5, 74), (4, 51), (-11, 70), (-2, 27)],         // 147
    [(18, 59), (13, 68), (18, 55), (13, 91)],         // 148
    [(-8, 102), (3, 64), (-4, 71), (3, 65)],          // 149
    [(-15, 100), (1, 61), (0, 58), (-7, 69)],         // 150
    [(0, 95), (9, 63), (7, 61), (8, 77)],             // 151
    [(-4, 75), (7, 50), (9, 41), (-10, 66)],          // 152
    [(2, 72), (16, 39), (18, 25), (3, 62)],           // 153
    [(-11, 75), (5, 44), (9, 32), (-3, 68)],          // 154
    [(-3, 71), (4, 52), (5, 43), (-20, 81)],          // 155
    [(15, 46), (11, 48), (9, 47), (0, 30)],           // 156
    [(-13, 69), (-5, 60), (0, 44), (1, 7)],           // 157
    [(0, 62), (-1, 59), (0, 51), (-3, 23)],           // 158
    [(0, 65), (0, 59), (2, 46), (-21, 74)],           // 159
    [(21, 37), (22, 33), (19, 38), (16, 66)],         // 160
    [(-15, 72), (5, 44), (-4, 66), (-23, 124)],       // 161
    [(9, 57), (14, 43), (15, 38), (17, 37)],          // 162
    [(16, 54), (-1, 78), (12, 42), (44, -18)],        // 163
    [(0, 62), (0, 60), (9, 34), (50, -34)],           // 164
    [(12, 72), (9, 69), (0, 89), (-22, 127)],         // 165
    [(24, 0), (11, 28), (4, 45), (4, 39)],            // 166
    [(15, 9), (2, 40), (10, 28), (0, 42)],            // 167
    [(8, 25), (3, 44), (10, 31), (7, 34)],            // 168
    [(13, 18), (0, 49), (33, -11), (11, 29)],         // 169
    [(15, 9), (0, 46), (52, -43), (8, 31)],           // 170
    [(13, 19), (2, 44), (18, 15), (6, 37)],           // 171
    [(10, 37), (2, 51), (28, 0), (7, 42)],            // 172
    [(12, 18), (0, 47), (35, -22), (3, 40)],          // 173
    [(6, 29), (4, 39), (38, -25), (8, 33)],           // 174
    [(20, 33), (2, 62), (34, 0), (13, 43)],           // 175
    [(15, 30), (6, 46), (39, -18), (13, 36)],         // 176
    [(4, 45), (0, 54), (32, -12), (4, 47)],           // 177
    [(1, 58), (3, 54), (102, -94), (3, 55)],          // 178
    [(0, 62), (2, 58), (0, 0), (2, 58)],              // 179
    [(7, 61), (4, 63), (56, -15), (6, 60)],           // 180
    [(12, 38), (6, 51), (33, -4), (8, 44)],           // 181
    [(11, 45), (6, 57), (29, 10), (11, 44)],          // 182
    [(15, 39), (7, 53), (37, -5), (14, 42)],          // 183
    [(11, 42), (6, 52), (51, -29), (7, 48)],          // 184
    [(13, 44), (6, 55), (39, -9), (4, 56)],           // 185
    [(16, 45), (11, 45), (52, -34), (4, 52)],         // 186
    [(12, 41), (14, 36), (69, -58), (13, 37)],        // 187
    [(10, 49), (8, 53), (67, -63), (9, 49)],          // 188
    [(30, 34), (-1, 82), (44, -5), (19, 58)],         // 189
    [(18, 42), (7, 55), (32, 7), (10, 48)],           // 190
    [(10, 55), (-3, 78), (55, -29), (12, 45)],        // 191
    [(17, 51), (15, 46), (32, 1), (0, 69)],           // 192
    [(17, 46), (22, 31), (0, 0), (20, 33)],           // 193
    [(0, 89), (-1, 84), (27, 36), (8, 63)],           // 194
    [(26, -19), (25, 7), (33, -25), (35, -18)],       // 195
    [(22, -17), (30, -7), (34, -30), (33, -25)],      // 196
    [(26, -17), (28, 3), (36, -28), (28, -3)],        // 197
    [(30, -25), (28, 4), (38, -28), (24, 10)],        // 198
    [(28, -20), (32, 0), (38, -27), (27, 0)],         // 199
    [(33, -23), (34, -1), (34, -18), (34, -14)],      // 200
    [(37, -27), (30, 6), (35, -16), (52, -44)],       // 201
    [(33, -23), (30, 6), (34, -14), (39, -24)],       // 202
    [(40, -28), (32, 9), (32, -8), (19, 17)],         // 203
    [(38, -17), (31, 19), (37, -6), (31, 25)],        // 204
    [(33, -11), (26, 27), (35, 0), (36, 29)],         // 205
    [(40, -15), (26, 30), (30, 10), (24, 33)],        // 206
    [(41, -6), (37, 20), (28, 18), (34, 15)],         // 207
    [(38, 1), (28, 34), (26, 25), (30, 20)],          // 208
    [(41, 17), (17, 70), (29, 41), (22, 73)],         // 209
    [(30, -6), (1, 67), (0, 75), (20, 34)],           // 210
    [(27, 3), (5, 59), (2, 72), (19, 31)],            // 211
    [(26, 22), (9, 67), (8, 77), (27, 44)],           // 212
    [(37, -16), (16, 30), (14, 35), (19, 16)],        // 213
    [(35, -4), (18, 32), (18, 31), (15, 36)],         // 214
    [(38, -8), (18, 35), (17, 35), (15, 36)],         // 215
    [(38, -3), (22, 29), (21, 30), (21, 28)],         // 216
    [(37, 3), (24, 31), (17, 45), (25, 21)],          // 217
    [(38, 5), (23, 38), (20, 42), (30, 20)],          // 218
    [(42, 0), (18, 43), (18, 45), (31, 12)],          // 219
    [(35, 16), (20, 41), (27, 26), (27, 16)],         // 220
    [(39, 22), (11, 63), (16, 54), (24, 42)],         // 221
    [(14, 48), (9, 59), (7, 66), (0, 93)],            // 222
    [(27, 37), (9, 64), (16, 56), (14, 56)],          // 223
    [(21, 60), (-1, 94), (11, 73), (15, 57)],         // 224
    [(12, 68), (-2, 89), (10, 67), (26, 38)],         // 225
    [(2, 97), (-9, 108), (-10, 116), (-24, 127)],     // 226
    [(-3, 71), (-6, 76), (-23, 112), (-24, 115)],     // 227
    [(-6, 42), (-2, 44), (-15, 71), (-22, 82)],       // 228
    [(-5, 50), (0, 45), (-7, 61), (-9, 62)],          // 229
    [(-3, 54), (0, 52), (0, 53), (0, 53)],            // 230
    [(-2, 62), (-3, 64), (-5, 66), (0, 59)],          // 231
    [(0, 58), (-2, 59), (-11, 77), (-14, 85)],        // 232
    [(1, 63), (-4, 70), (-9, 80), (-13, 89)],         // 233
    [(-2, 72), (-4, 75), (-9, 84), (-13, 94)],        // 234
    [(-1, 74), (-8, 82), (-10, 87), (-11, 92)],       // 235
    [(-9, 91), (-17, 102), (-34, 127), (-29, 127)],   // 236
    [(-5, 67), (-9, 77), (-21, 101), (-21, 100)],     // 237
    [(-5, 27), (3, 24), (-3, 39), (-14, 57)],         // 238
    [(-3, 39), (0, 42), (-5, 53), (-12, 67)],         // 239
    [(-2, 44), (0, 48), (-7, 61), (-11, 71)],         // 240
    [(0, 46), (0, 55), (-11, 75), (-10, 77)],         // 241
    [(-16, 64), (-6, 59), (-15, 77), (-21, 85)],      // 242
    [(-8, 68), (-7, 71), (-17, 91), (-16, 88)],       // 243
    [(-10, 78), (-12, 83), (-25, 107), (-23, 104)],   // 244
    [(-6, 77), (-11, 87), (-25, 111), (-15, 98)],     // 245
    [(-10, 86), (-30, 119), (-28, 122), (-37, 127)],  // 246
    [(-12, 92), (1, 58), (-11, 76), (-10, 82)],       // 247
    [(-15, 55), (-3, 29), (-10, 44), (-8, 48)],       // 248
    [(-10, 60), (-1, 36), (-10, 52), (-8, 61)],       // 249
    [(-6, 62), (1, 38), (-10, 57), (-8, 66)],         // 250
    [(-4, 65), (2, 43), (-9, 58), (-7, 70)],          // 251
    [(-12, 73), (-6, 55), (-16, 72), (-14, 75)],      // 252
    [(-8, 76), (0, 58), (-7, 69), (-10, 79)],         // 253
    [(-7, 80), (0, 64), (-4, 69), (-9, 83)],          // 254
    [(-9, 88), (-3, 74), (-5, 74), (-12, 92)],        // 255
    [(-17, 110), (-10, 90), (-9, 86), (-18, 108)],    // 256
    [(-11, 97), (0, 70), (2, 66), (-4, 79)],          // 257
    [(-20, 84), (-4, 29), (-9, 34), (-22, 69)],       // 258
    [(-11, 79), (5, 31), (1, 32), (-16, 75)],         // 259
    [(-6, 73), (7, 42), (11, 31), (-2, 58)],          // 260
    [(-4, 74), (1, 59), (5, 52), (1, 58)],            // 261
    [(-13, 86), (-2, 58), (-2, 55), (-13, 78)],       // 262
    [(-13, 96), (-3, 72), (-2, 67), (-9, 83)],        // 263
    [(-11, 97), (-3, 81), (0, 73), (-4, 81)],         // 264
    [(-19, 117), (-11, 97), (-8, 89), (-13, 99)],     // 265
    [(-8, 78), (0, 58), (3, 52), (-13, 81)],          // 266
    [(-5, 33), (8, 5), (7, 4), (-6, 38)],             // 267
    [(-4, 48), (10, 14), (10, 8), (-13, 62)],         // 268
    [(-2, 53), (14, 18), (17, 8), (-6, 58)],          // 269
    [(-3, 62), (13, 27), (16, 19), (-2, 59)],         // 270
    [(-13, 71), (2, 40), (3, 37), (-16, 73)],         // 271
    [(-10, 79), (0, 58), (-1, 61), (-10, 76)],        // 272
    [(-12, 86), (-3, 70), (-5, 73), (-13, 86)],       // 273
    [(-13, 90), (-6, 79), (-1, 70), (-9, 83)],        // 274
    [(-14, 97), (-8, 85), (-4, 78), (-10, 87)],       // 275
];

/// Residual block category for progressive frame CABAC (ITU-T H.264 Table 9-42).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CabacBlockCat {
    /// `Intra_16x16` luma DC 4x4 block (`ctxBlockCat = 0`, 16 coefficients).
    LumaDc16x16 = 0,
    /// `Intra_16x16` luma AC 4x4 block (`ctxBlockCat = 1`, 15 coefficients).
    LumaAc16x16 = 1,
    /// Standard 4x4 luma block (`ctxBlockCat = 2`, 16 coefficients).
    Luma4x4 = 2,
    /// 4:2:0 chroma DC 2x2 block (`ctxBlockCat = 3`, 4 coefficients).
    ChromaDc = 3,
    /// 4:2:0 chroma AC 4x4 block (`ctxBlockCat = 4`, 15 coefficients).
    ChromaAc = 4,
}

const SIG_BASE: [usize; 5] = [105, 120, 134, 149, 152];
const LAST_BASE: [usize; 5] = [166, 181, 195, 210, 213];
const ABS_BASE: [usize; 5] = [227, 237, 247, 257, 266];

/// Base `ctxIdx` for High Profile 8x8 transform syntax elements (`399..=435`).
pub const CTX_8X8_BASE: usize = 399;
/// Number of progressive-frame High Profile 8x8 context models (`ctxIdx` `399..=435`).
pub const NUM_CABAC_CTX_8X8: usize = 37;

/// Normative `(m, n)` context initialization pairs for `ctxIdx` `399..=435`.
/// Model index: `0` = I-slice, `1` = `cabac_init_idc 0`, `2` = `cabac_init_idc 1`, `3` = `cabac_init_idc 2`.
/// Extracted directly from ITU-T Rec. H.264 (11/2007) Tables 9-16 and 9-24.
pub const CTX_INIT_MN_8X8: [[(i8, i8); 4]; NUM_CABAC_CTX_8X8] = [
    // transform_size_8x8_flag (399..=401, Table 9-16)
    [(31, 21), (12, 40), (25, 32), (21, 33)], // 399
    [(31, 31), (11, 51), (21, 49), (19, 50)], // 400
    [(25, 50), (14, 59), (21, 54), (17, 61)], // 401
    // significant_coeff_flag for 8x8 frame blocks (402..=416, Table 9-24)
    [(-17, 120), (-4, 79), (-5, 85), (-3, 78)],   // 402
    [(-20, 112), (-7, 71), (-6, 81), (-8, 74)],   // 403
    [(-18, 114), (-5, 69), (-10, 77), (-9, 72)],  // 404
    [(-11, 85), (-9, 70), (-7, 81), (-10, 72)],   // 405
    [(-15, 92), (-8, 66), (-17, 80), (-18, 75)],  // 406
    [(-14, 89), (-10, 68), (-18, 73), (-12, 71)], // 407
    [(-26, 71), (-19, 73), (-4, 74), (-11, 63)],  // 408
    [(-15, 81), (-12, 69), (-10, 83), (-5, 70)],  // 409
    [(-14, 80), (-16, 70), (-9, 71), (-17, 75)],  // 410
    [(0, 68), (-15, 67), (-9, 67), (-14, 72)],    // 411
    [(-14, 70), (-20, 62), (-1, 61), (-16, 67)],  // 412
    [(-24, 56), (-19, 70), (-8, 66), (-8, 53)],   // 413
    [(-23, 68), (-16, 66), (-14, 66), (-14, 59)], // 414
    [(-24, 50), (-22, 65), (0, 59), (-9, 52)],    // 415
    [(-11, 74), (-20, 63), (2, 59), (-11, 68)],   // 416
    // last_significant_coeff_flag for 8x8 blocks (417..=425, Table 9-24)
    [(23, -13), (9, -2), (17, -10), (9, -2)],    // 417
    [(26, -13), (26, -9), (32, -13), (30, -10)], // 418
    [(40, -15), (33, -9), (42, -9), (31, -4)],   // 419
    [(49, -14), (39, -7), (49, -5), (33, -1)],   // 420
    [(44, 3), (41, -2), (53, 0), (33, 7)],       // 421
    [(45, 6), (45, 3), (64, 3), (31, 12)],       // 422
    [(44, 34), (49, 9), (68, 10), (37, 23)],     // 423
    [(33, 54), (45, 27), (66, 27), (31, 38)],    // 424
    [(19, 82), (36, 59), (47, 57), (20, 64)],    // 425
    // coeff_abs_level_minus1 for 8x8 blocks (426..=435, Table 9-24)
    [(-3, 75), (-6, 66), (-5, 71), (-9, 71)],   // 426
    [(-1, 23), (-7, 35), (0, 24), (-7, 37)],    // 427
    [(1, 34), (-7, 42), (-1, 36), (-8, 44)],    // 428
    [(1, 43), (-8, 45), (-2, 42), (-11, 49)],   // 429
    [(0, 54), (-5, 48), (-2, 52), (-10, 56)],   // 430
    [(-2, 55), (-12, 56), (-9, 57), (-12, 59)], // 431
    [(0, 61), (-6, 60), (-6, 63), (-8, 63)],    // 432
    [(1, 64), (-5, 62), (-4, 65), (-9, 67)],    // 433
    [(0, 68), (-8, 66), (-4, 67), (-6, 68)],    // 434
    [(-9, 92), (-8, 76), (-7, 82), (-10, 79)],  // 435
];

/// Mapping of `levelListIdx` (`0..63`) to `ctxIdxInc` for `significant_coeff_flag`
/// in frame-coded 8x8 blocks (ITU-T Rec. H.264 Table 9-43, `ctxBlockCat == 5`).
pub const SIG_8X8_FRAME_CTX_INC: [u8; 63] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5, // 0..15
    4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8, 7, // 16..31
    7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11, // 32..47
    12, 13, 11, 6, 9, 14, 10, 9, 11, 12, 13, 11, 14, 10, 12, // 48..62
];

/// Mapping of `levelListIdx` (`0..63`) to `ctxIdxInc` for `last_significant_coeff_flag`
/// in 8x8 blocks (ITU-T Rec. H.264 Table 9-43, `ctxBlockCat == 5`).
pub const LAST_8X8_CTX_INC: [u8; 63] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // 0..15
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, // 16..31
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, // 32..47
    5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, // 48..62
];

/// A single adaptive CABAC probability context (`pStateIdx`, `valMPS`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CabacContext {
    pub state: u8,
    pub mps: u8,
}

/// Byte-aligned ITU-T H.264 CABAC arithmetic decoding engine (Section 9.3.3.2).
pub struct CabacDecoder<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
    cod_i_range: u32,
    cod_i_offset: u32,
    ctxs: [CabacContext; NUM_CABAC_CTX],
    ctxs_8x8: [CabacContext; NUM_CABAC_CTX_8X8],
}

impl<'a> CabacDecoder<'a> {
    /// Initializes the CABAC engine and all progressive frame context models
    /// (`0..=275` plus High Profile 8x8 contexts `399..=435`)
    /// starting immediately after byte-aligning `start_bit_pos` in the slice RBSP.
    pub fn new(
        data: &'a [u8],
        start_bit_pos: usize,
        is_intra_slice: bool,
        cabac_init_idc: u8,
        slice_qp_y: i32,
    ) -> Result<Self, i32> {
        let total_bits = data.len().saturating_mul(8);
        let aligned_bit = start_bit_pos
            .checked_add(7)
            .map(|v| v & !7)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if aligned_bit >= total_bits {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }

        let qp = slice_qp_y.clamp(0, 51);
        let model = if is_intra_slice {
            0usize
        } else {
            (usize::from(cabac_init_idc).min(2)) + 1
        };

        let init_ctx = |(m, n): (i8, i8)| -> CabacContext {
            let pre = (((i32::from(m) * qp) >> 4) + i32::from(n)).clamp(1, 126);
            if pre <= 63 {
                CabacContext {
                    state: (63 - pre) as u8,
                    mps: 0,
                }
            } else {
                CabacContext {
                    state: (pre - 64) as u8,
                    mps: 1,
                }
            }
        };

        let mut ctxs = [CabacContext::default(); NUM_CABAC_CTX];
        for (idx, ctx) in ctxs.iter_mut().enumerate() {
            *ctx = init_ctx(CTX_INIT_MN[idx][model]);
        }

        let mut ctxs_8x8 = [CabacContext::default(); NUM_CABAC_CTX_8X8];
        for (idx, ctx) in ctxs_8x8.iter_mut().enumerate() {
            *ctx = init_ctx(CTX_INIT_MN_8X8[idx][model]);
        }

        let mut dec = Self {
            data,
            bit_pos: aligned_bit,
            total_bits,
            cod_i_range: 510,
            cod_i_offset: 0,
            ctxs,
            ctxs_8x8,
        };
        dec.load_initial_offset()?;
        Ok(dec)
    }

    fn load_initial_offset(&mut self) -> Result<(), i32> {
        self.cod_i_range = 510;
        let mut offset = 0u32;
        for _ in 0..9 {
            offset = (offset << 1) | self.read_bit()?;
        }
        self.cod_i_offset = offset;
        Ok(())
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32, i32> {
        if self.bit_pos < self.total_bits {
            let byte = self.data[self.bit_pos >> 3];
            let shift = 7 - (self.bit_pos & 7);
            self.bit_pos = self.bit_pos.saturating_add(1);
            Ok(u32::from((byte >> shift) & 1))
        } else if self.bit_pos < self.total_bits.saturating_add(24) {
            // Allow bounded zero-padding for the 9-bit lookahead at slice end.
            self.bit_pos = self.bit_pos.saturating_add(1);
            Ok(0)
        } else {
            Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
        }
    }

    #[inline]
    fn renorm_d(&mut self) -> Result<(), i32> {
        if self.cod_i_range == 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        while self.cod_i_range < 256 {
            self.cod_i_range <<= 1;
            self.cod_i_offset = (self.cod_i_offset << 1) | self.read_bit()?;
        }
        Ok(())
    }

    /// Reads one context-modeled regular bin (`DecodeDecision`, ITU-T H.264 9.3.3.2.1).
    #[inline]
    pub fn decode_decision(&mut self, ctx_idx: usize) -> Result<u8, i32> {
        if self.cod_i_range < 2 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let q_range_idx = ((self.cod_i_range >> 6) & 3) as usize;
        let ctx = if ctx_idx >= CTX_8X8_BASE {
            self.ctxs_8x8
                .get_mut(ctx_idx - CTX_8X8_BASE)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
        } else {
            self.ctxs
                .get_mut(ctx_idx)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
        };
        let state = (ctx.state & 63) as usize;
        let mps = ctx.mps & 1;
        let range_lps = u32::from(RANGE_TAB_LPS[state][q_range_idx]);
        if self.cod_i_range < range_lps {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        self.cod_i_range -= range_lps;

        let bin = if self.cod_i_offset >= self.cod_i_range {
            let b = 1 - mps;
            self.cod_i_offset -= self.cod_i_range;
            self.cod_i_range = range_lps;
            if state == 0 {
                ctx.mps = 1 - mps;
            }
            ctx.state = TRANS_IDX_LPS[state];
            b
        } else {
            let b = mps;
            ctx.state = TRANS_IDX_MPS[state];
            b
        };
        self.renorm_d()?;
        Ok(bin)
    }

    /// Reads one equiprobable bypass bin (`DecodeBypass`, ITU-T H.264 9.3.3.2.3).
    #[inline]
    pub fn decode_bypass(&mut self) -> Result<u8, i32> {
        if self.cod_i_range == 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        self.cod_i_offset = (self.cod_i_offset << 1) | self.read_bit()?;
        if self.cod_i_offset >= self.cod_i_range {
            self.cod_i_offset -= self.cod_i_range;
            Ok(1)
        } else {
            Ok(0)
        }
    }

    /// Reads one terminating bin (`DecodeTerminate`, ITU-T H.264 9.3.3.2.4).
    #[inline]
    pub fn decode_terminate(&mut self) -> Result<u8, i32> {
        if self.cod_i_range < 2 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        self.cod_i_range -= 2;
        if self.cod_i_offset >= self.cod_i_range {
            Ok(1)
        } else {
            self.renorm_d()?;
            Ok(0)
        }
    }

    /// Copies byte-aligned raw `I_PCM` samples and re-initializes the CABAC engine
    /// (ITU-T H.264 7.3.5 & 9.3.1.2).
    pub fn read_ipcm_and_reinit(&mut self, out: &mut [u8]) -> Result<(), i32> {
        // The arithmetic decoder has consumed 9 lookahead bits into codIOffset;
        // aligning the cursor to the next byte boundary lands on the first raw sample.
        let mut byte_pos = self
            .bit_pos
            .checked_add(7)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
            >> 3;
        let end_byte = byte_pos
            .checked_add(out.len())
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        if end_byte > self.data.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        out.copy_from_slice(&self.data[byte_pos..end_byte]);
        byte_pos = end_byte;
        self.bit_pos = byte_pos
            .checked_mul(8)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        self.load_initial_offset()?;
        Ok(())
    }

    /// Returns the raw context state for unit testing.
    #[cfg(test)]
    pub fn context_state(&self, ctx_idx: usize) -> CabacContext {
        self.ctxs[ctx_idx]
    }

    /// `end_of_slice_flag` (`ctxIdx` 276, terminating bin).
    #[inline]
    pub fn decode_end_of_slice_flag(&mut self) -> Result<bool, i32> {
        Ok(self.decode_terminate()? != 0)
    }

    /// `mb_skip_flag` for P-slices (`ctxIdxOffset = 11`) or B-slices (`ctxIdxOffset = 24`).
    #[inline]
    pub fn decode_mb_skip_flag(
        &mut self,
        cond_a: bool,
        cond_b: bool,
        is_b_slice: bool,
    ) -> Result<bool, i32> {
        let base = if is_b_slice { 24 } else { 11 };
        let inc = usize::from(cond_a) + usize::from(cond_b);
        Ok(self.decode_decision(base + inc)? != 0)
    }

    /// Shared Intra `I_16x16` / `I_PCM` suffix decoder (ITU-T H.264 Table 9-36 & 9-39).
    fn decode_i_suffix(
        &mut self,
        ctx_i16: usize,
        ctx_cbp_luma: usize,
        ctx_cbp_chroma_nz: usize,
        ctx_cbp_chroma_eq2: usize,
        ctx_mode_msb: usize,
        ctx_mode_lsb: usize,
    ) -> Result<u32, i32> {
        if self.decode_decision(ctx_i16)? == 0 {
            return Ok(0); // I_4x4
        }
        if self.decode_terminate()? != 0 {
            return Ok(25); // I_PCM
        }
        let cbp_luma = u32::from(self.decode_decision(ctx_cbp_luma)?);
        let cbp_chroma_nz = self.decode_decision(ctx_cbp_chroma_nz)?;
        let cbp_chroma = if cbp_chroma_nz == 0 {
            0u32
        } else {
            1u32 + u32::from(self.decode_decision(ctx_cbp_chroma_eq2)?)
        };
        let mode_msb = u32::from(self.decode_decision(ctx_mode_msb)?);
        let mode_lsb = u32::from(self.decode_decision(ctx_mode_lsb)?);
        Ok(1 + cbp_luma * 12 + cbp_chroma * 4 + (mode_msb << 1) + mode_lsb)
    }

    /// `mb_type` for I-slices (`ctxIdxOffset = 3`).
    pub fn decode_mb_type_i(&mut self, cond_a: bool, cond_b: bool) -> Result<u32, i32> {
        let inc = usize::from(cond_a) + usize::from(cond_b);
        if self.decode_decision(3 + inc)? == 0 {
            return Ok(0); // I_4x4
        }
        if self.decode_terminate()? != 0 {
            return Ok(25); // I_PCM
        }
        let cbp_luma = u32::from(self.decode_decision(6)?);
        let cbp_chroma_nz = self.decode_decision(7)?;
        let cbp_chroma = if cbp_chroma_nz == 0 {
            0u32
        } else {
            1u32 + u32::from(self.decode_decision(8)?)
        };
        let mode_msb = u32::from(self.decode_decision(9)?);
        let mode_lsb = u32::from(self.decode_decision(10)?);
        Ok(1 + cbp_luma * 12 + cbp_chroma * 4 + (mode_msb << 1) + mode_lsb)
    }

    /// `mb_type` for P-slices (`ctxIdxOffset = 14`, Intra suffix `17..=20`).
    pub fn decode_mb_type_p(&mut self) -> Result<u32, i32> {
        if self.decode_decision(14)? == 0 {
            if self.decode_decision(15)? == 0 {
                if self.decode_decision(16)? == 0 {
                    Ok(0) // P_L0_16x16
                } else {
                    Ok(3) // P_8x8
                }
            } else if self.decode_decision(17)? == 0 {
                Ok(2) // P_L0_L0_8x16
            } else {
                Ok(1) // P_L0_L0_16x8
            }
        } else {
            Ok(5 + self.decode_i_suffix(17, 18, 19, 19, 20, 20)?)
        }
    }

    /// `mb_type` for B-slices (`ctxIdxOffset = 27`, Intra suffix `32..=35`).
    pub fn decode_mb_type_b(&mut self, cond_a: bool, cond_b: bool) -> Result<u32, i32> {
        let inc = usize::from(cond_a) + usize::from(cond_b);
        if self.decode_decision(27 + inc)? == 0 {
            return Ok(0); // B_Direct_16x16
        }
        if self.decode_decision(30)? == 0 {
            // 1 0 0 -> B_L0_16x16 (1), 1 0 1 -> B_L1_16x16 (2)
            return Ok(1 + u32::from(self.decode_decision(32)?));
        }
        if self.decode_decision(31)? == 0 {
            // 1 1 0 + 3 bits -> 3..=10
            let b3 = u32::from(self.decode_decision(32)?);
            let b4 = u32::from(self.decode_decision(32)?);
            let b5 = u32::from(self.decode_decision(32)?);
            return Ok(3 + ((b3 << 2) | (b4 << 1) | b5));
        }
        // 1 1 1 ...
        let b3 = self.decode_decision(32)?;
        let b4 = self.decode_decision(32)?;
        let b5 = self.decode_decision(32)?;
        let bits = (b3 << 2) | (b4 << 1) | b5;
        match bits {
            0..=3 => {
                // 1 1 1 0 + 3 bits -> 12..=19
                let b6 = u32::from(self.decode_decision(32)?);
                Ok(12 + (u32::from(bits) << 1) + b6)
            }
            4 => {
                // 1 1 1 1 0 0 0 -> 20, 1 1 1 1 0 0 1 -> 21
                let b6 = u32::from(self.decode_decision(32)?);
                Ok(20 + b6)
            }
            5 => {
                // 1 1 1 1 0 1 -> Intra prefix (23..=48)
                Ok(23 + self.decode_i_suffix(32, 33, 34, 34, 35, 35)?)
            }
            6 => Ok(11), // 1 1 1 1 1 0 -> B_L1_L0_8x16
            _ => Ok(22), // 1 1 1 1 1 1 -> B_8x8
        }
    }

    /// `sub_mb_type` for P-slices (`ctxIdxOffset = 21`).
    pub fn decode_sub_mb_type_p(&mut self) -> Result<u32, i32> {
        if self.decode_decision(21)? != 0 {
            return Ok(0); // P_L0_8x8
        }
        if self.decode_decision(22)? == 0 {
            return Ok(1); // P_L0_8x4
        }
        if self.decode_decision(23)? != 0 {
            Ok(2) // P_L0_4x8
        } else {
            Ok(3) // P_L0_4x4
        }
    }

    /// `sub_mb_type` for B-slices (`ctxIdxOffset = 36`).
    pub fn decode_sub_mb_type_b(&mut self) -> Result<u32, i32> {
        if self.decode_decision(36)? == 0 {
            return Ok(0); // B_Direct_8x8
        }
        if self.decode_decision(37)? == 0 {
            // 1 0 0 -> B_L0_8x8 (1), 1 0 1 -> B_L1_8x8 (2)
            return Ok(1 + u32::from(self.decode_decision(39)?));
        }
        if self.decode_decision(38)? == 0 {
            // 1 1 0 + 2 bits -> 3..=6
            let b3 = u32::from(self.decode_decision(39)?);
            let b4 = u32::from(self.decode_decision(39)?);
            return Ok(3 + ((b3 << 1) | b4));
        }
        // 1 1 1 ...
        let b3 = self.decode_decision(39)?;
        let b4 = u32::from(self.decode_decision(39)?);
        if b3 == 0 {
            // 1 1 1 0 0 -> 7, 1 1 1 0 1 -> 8
            Ok(7 + b4)
        } else {
            // 1 1 1 1 + 2 bits -> 9..=12
            let b5 = u32::from(self.decode_decision(39)?);
            Ok(9 + ((b4 << 1) | b5))
        }
    }

    /// `mvd_l0` / `mvd_l1` single component (`is_y = false` -> 40, `is_y = true` -> 47).
    /// UEG3 binarization (ITU-T H.264 9.3.2.3 & 9.3.3.1.1.7).
    pub fn decode_mvd(&mut self, is_y: bool, abs_mvd_sum: u32) -> Result<i32, i32> {
        let base = if is_y { 47 } else { 40 };
        let inc0 = if abs_mvd_sum < 3 {
            0
        } else if abs_mvd_sum <= 32 {
            1
        } else {
            2
        };
        if self.decode_decision(base + inc0)? == 0 {
            return Ok(0);
        }
        let mut val = 1u32;
        while val < 9 {
            let inc = match val {
                1 => 3,
                2 => 4,
                3 => 5,
                _ => 6,
            };
            if self.decode_decision(base + inc)? == 0 {
                break;
            }
            val += 1;
        }
        if val == 9 {
            // EG3 Exp-Golomb bypass suffix (k = 3).
            let mut k = 3u32;
            while self.decode_bypass()? != 0 {
                val = val
                    .checked_add(1u32 << k)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                k += 1;
                if k > 20 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
            }
            let mut suffix = 0u32;
            for _ in 0..k {
                suffix = (suffix << 1) | u32::from(self.decode_bypass()?);
            }
            val = val
                .checked_add(suffix)
                .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        }
        let sign = self.decode_bypass()?;
        let mag = i32::try_from(val).map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        Ok(if sign != 0 { -mag } else { mag })
    }

    /// `ref_idx_l0` / `ref_idx_l1` (`ctxIdxOffset = 54`, unary binarization).
    pub fn decode_ref_idx(&mut self, cond_a: bool, cond_b: bool) -> Result<u32, i32> {
        let inc0 = usize::from(cond_a) + 2 * usize::from(cond_b);
        if self.decode_decision(54 + inc0)? == 0 {
            return Ok(0);
        }
        if self.decode_decision(58)? == 0 {
            return Ok(1);
        }
        let mut val = 2u32;
        while self.decode_decision(59)? != 0 {
            val += 1;
            if val > 31 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
        }
        Ok(val)
    }

    /// `mb_qp_delta` (`ctxIdxOffset = 60`, unary mapped like `se(v)`).
    pub fn decode_mb_qp_delta(&mut self, prev_qp_delta_nz: bool) -> Result<i32, i32> {
        let inc0 = usize::from(prev_qp_delta_nz);
        if self.decode_decision(60 + inc0)? == 0 {
            return Ok(0);
        }
        let mut code = 1u32;
        if self.decode_decision(62)? != 0 {
            code += 1;
            while self.decode_decision(63)? != 0 {
                code += 1;
                if code > 104 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
            }
        }
        let mag = ((code + 1) >> 1) as i32;
        Ok(if (code & 1) == 1 { mag } else { -mag })
    }

    /// `intra_chroma_pred_mode` (`ctxIdxOffset = 64`, TU `cMax = 3`).
    pub fn decode_intra_chroma_pred_mode(&mut self, cond_a: bool, cond_b: bool) -> Result<u8, i32> {
        let inc0 = usize::from(cond_a) + usize::from(cond_b);
        if self.decode_decision(64 + inc0)? == 0 {
            return Ok(0);
        }
        if self.decode_decision(67)? == 0 {
            return Ok(1);
        }
        if self.decode_decision(67)? == 0 {
            return Ok(2);
        }
        Ok(3)
    }

    /// `prev_intra4x4_pred_mode_flag` (`ctxIdx = 68`).
    #[inline]
    pub fn decode_prev_intra4x4_pred_mode_flag(&mut self) -> Result<bool, i32> {
        Ok(self.decode_decision(68)? != 0)
    }

    /// `rem_intra4x4_pred_mode` (`ctxIdx = 69`, 3 fixed-length bins LSB-first).
    #[inline]
    pub fn decode_rem_intra4x4_pred_mode(&mut self) -> Result<u8, i32> {
        let b0 = self.decode_decision(69)?;
        let b1 = self.decode_decision(69)?;
        let b2 = self.decode_decision(69)?;
        Ok(b0 | (b1 << 1) | (b2 << 2))
    }

    /// Single luma 8x8 `coded_block_pattern` bit (`ctxIdxOffset = 73`).
    #[inline]
    pub fn decode_cbp_luma_bit(&mut self, cond_a: bool, cond_b: bool) -> Result<u8, i32> {
        let inc = usize::from(cond_a) + 2 * usize::from(cond_b);
        self.decode_decision(73 + inc)
    }

    /// Chroma `coded_block_pattern` (`0..=2`, `ctxIdxOffset = 77`).
    #[inline]
    pub fn decode_cbp_chroma(
        &mut self,
        cond_a_nz: bool,
        cond_b_nz: bool,
        cond_a_eq2: bool,
        cond_b_eq2: bool,
    ) -> Result<u8, i32> {
        let inc0 = usize::from(cond_a_nz) + 2 * usize::from(cond_b_nz);
        if self.decode_decision(77 + inc0)? == 0 {
            return Ok(0);
        }
        let inc1 = usize::from(cond_a_eq2) + 2 * usize::from(cond_b_eq2);
        Ok(1 + self.decode_decision(81 + inc1)?)
    }

    /// `transform_size_8x8_flag` (`ctxIdxOffset = 399`, ITU-T H.264 9.3.3.1.1.10).
    #[inline]
    pub fn decode_transform_size_8x8_flag(
        &mut self,
        cond_a: bool,
        cond_b: bool,
    ) -> Result<bool, i32> {
        let inc = usize::from(cond_a) + usize::from(cond_b);
        Ok(self.decode_decision(CTX_8X8_BASE + inc)? != 0)
    }

    /// Decodes a single progressive-frame 8x8 luma residual block (`ctxBlockCat = 5`,
    /// ITU-T H.264 7.3.5.3.3 & 9.3.3.1.3 & Table 9-43).
    /// Note: 8x8 blocks have no `coded_block_flag`; presence is signaled by `cbp_luma`.
    /// Returns `total_coeff` (`1..=64`).
    pub fn decode_residual_block_8x8(&mut self, coeffs: &mut [i32; 64]) -> Result<u8, i32> {
        let mut sig_indices = [0u8; 64];
        let mut sig_count = 0usize;
        let mut found_last = false;
        for i in 0..63usize {
            let sig_ctx = 402 + usize::from(SIG_8X8_FRAME_CTX_INC[i]);
            if self.decode_decision(sig_ctx)? != 0 {
                sig_indices[sig_count] = i as u8;
                sig_count += 1;
                let last_ctx = 417 + usize::from(LAST_8X8_CTX_INC[i]);
                if self.decode_decision(last_ctx)? != 0 {
                    found_last = true;
                    break;
                }
            }
        }
        if !found_last {
            sig_indices[sig_count] = 63;
            sig_count += 1;
        }

        let abs_base = 426usize;
        let mut num_eq1 = 0usize;
        let mut num_gt1 = 0usize;
        for k in (0..sig_count).rev() {
            let scan_pos = usize::from(sig_indices[k]);
            let inc0 = if num_gt1 != 0 {
                0
            } else {
                (1 + num_eq1).min(4)
            };
            let abs_minus1 = if self.decode_decision(abs_base + inc0)? == 0 {
                0u32
            } else {
                let inc_gt1 = 5 + num_gt1.min(4);
                let mut prefix = 1u32;
                while prefix < 14 {
                    if self.decode_decision(abs_base + inc_gt1)? == 0 {
                        break;
                    }
                    prefix += 1;
                }
                if prefix == 14 {
                    let mut exp = 0u32;
                    while self.decode_bypass()? != 0 {
                        prefix = prefix
                            .checked_add(1u32 << exp)
                            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                        exp += 1;
                        if exp > 20 {
                            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                        }
                    }
                    let mut suffix = 0u32;
                    for _ in 0..exp {
                        suffix = (suffix << 1) | u32::from(self.decode_bypass()?);
                    }
                    prefix
                        .checked_add(suffix)
                        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
                } else {
                    prefix
                }
            };
            let sign = self.decode_bypass()?;
            let mag = i32::try_from(
                abs_minus1
                    .checked_add(1)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?,
            )
            .map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let level = if sign != 0 { -mag } else { mag };

            if abs_minus1 == 0 {
                num_eq1 += 1;
            } else {
                num_gt1 += 1;
            }

            coeffs[ZIGZAG_8X8[scan_pos]] = level;
        }

        Ok(sig_count as u8)
    }

    /// Decodes a single progressive-frame residual block (`residual_block_cabac`,
    /// ITU-T H.264 7.3.5.3.3 & 9.3.3.1.1.9).
    /// Returns `(total_coeff, coded_block_flag)`.
    pub fn decode_residual_block(
        &mut self,
        cat: CabacBlockCat,
        cond_a: bool,
        cond_b: bool,
        coeffs: &mut [i32; 16],
        start_idx: usize,
        max_num_coeff: usize,
    ) -> Result<(u8, bool), i32> {
        let cat_max = match cat {
            CabacBlockCat::ChromaDc => 4,
            CabacBlockCat::LumaAc16x16 | CabacBlockCat::ChromaAc => 15,
            CabacBlockCat::LumaDc16x16 | CabacBlockCat::Luma4x4 => 16,
        };
        if max_num_coeff == 0
            || max_num_coeff > cat_max
            || (cat != CabacBlockCat::ChromaDc
                && !start_idx
                    .checked_add(max_num_coeff)
                    .is_some_and(|end| end <= 16))
        {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let ci = cat as usize;
        let cbf_ctx = 85 + ci * 4 + usize::from(cond_a) + 2 * usize::from(cond_b);
        if self.decode_decision(cbf_ctx)? == 0 {
            return Ok((0, false));
        }

        // Significance map (significant_coeff_flag + last_significant_coeff_flag).
        let sig_base = SIG_BASE[ci];
        let last_base = LAST_BASE[ci];
        let mut sig_indices = [0u8; 16];
        let mut sig_count = 0usize;
        let mut found_last = false;
        for i in 0..(max_num_coeff - 1) {
            if self.decode_decision(sig_base + i)? != 0 {
                sig_indices[sig_count] = i as u8;
                sig_count += 1;
                if self.decode_decision(last_base + i)? != 0 {
                    found_last = true;
                    break;
                }
            }
        }
        if !found_last {
            sig_indices[sig_count] = (max_num_coeff - 1) as u8;
            sig_count += 1;
        }

        // Coefficient levels in reverse scan order.
        let abs_base = ABS_BASE[ci];
        let max_gt1_ctx = if cat == CabacBlockCat::ChromaDc { 3 } else { 4 };
        let mut num_eq1 = 0usize;
        let mut num_gt1 = 0usize;
        for k in (0..sig_count).rev() {
            let scan_pos = usize::from(sig_indices[k]);
            let inc0 = if num_gt1 != 0 {
                0
            } else {
                (1 + num_eq1).min(4)
            };
            let abs_minus1 = if self.decode_decision(abs_base + inc0)? == 0 {
                0u32
            } else {
                let inc_gt1 = 5 + num_gt1.min(max_gt1_ctx);
                let mut prefix = 1u32;
                while prefix < 14 {
                    if self.decode_decision(abs_base + inc_gt1)? == 0 {
                        break;
                    }
                    prefix += 1;
                }
                if prefix == 14 {
                    // EG0 Exp-Golomb bypass suffix (k = 0).
                    let mut exp = 0u32;
                    while self.decode_bypass()? != 0 {
                        prefix = prefix
                            .checked_add(1u32 << exp)
                            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                        exp += 1;
                        if exp > 20 {
                            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                        }
                    }
                    let mut suffix = 0u32;
                    for _ in 0..exp {
                        suffix = (suffix << 1) | u32::from(self.decode_bypass()?);
                    }
                    prefix
                        .checked_add(suffix)
                        .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?
                } else {
                    prefix
                }
            };
            let sign = self.decode_bypass()?;
            let mag = i32::try_from(
                abs_minus1
                    .checked_add(1)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?,
            )
            .map_err(|_| MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
            let level = if sign != 0 { -mag } else { mag };

            if abs_minus1 == 0 {
                num_eq1 += 1;
            } else {
                num_gt1 += 1;
            }

            if cat == CabacBlockCat::ChromaDc {
                if scan_pos < 4 {
                    coeffs[scan_pos] = level;
                }
            } else {
                let z_idx = start_idx
                    .checked_add(scan_pos)
                    .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
                if z_idx >= 16 {
                    return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
                }
                coeffs[ZIGZAG_4X4[z_idx]] = level;
            }
        }

        Ok((sig_count as u8, true))
    }
}

#[cfg(test)]
mod hardening_tests {
    use super::*;

    #[test]
    fn entry848_h264_cabac_bounds_overflow_and_terminate_hardening() {
        let data = [0xFFu8; 32];
        assert!(CabacDecoder::new(&data, usize::MAX, true, 0, 26).is_err());

        let mut dec = CabacDecoder::new(&data, 0, true, 0, 26).expect("init");
        // Out-of-range ctx_idx in the gap [276..399) and >= 436 must return Err, never panic.
        assert!(dec.decode_decision(276).is_err());
        assert!(dec.decode_decision(398).is_err());
        assert!(dec.decode_decision(436).is_err());
        assert!(dec.decode_decision(usize::MAX).is_err());

        // Invalid max_num_coeff and start_idx overflow must return Err, never panic.
        let mut coeffs = [0i32; 16];
        assert!(dec
            .decode_residual_block(CabacBlockCat::Luma4x4, false, false, &mut coeffs, 0, 0)
            .is_err());
        assert!(dec
            .decode_residual_block(CabacBlockCat::ChromaDc, false, false, &mut coeffs, 0, 5)
            .is_err());
        assert!(dec
            .decode_residual_block(CabacBlockCat::Luma4x4, false, false, &mut coeffs, 0, 17)
            .is_err());
        assert!(dec
            .decode_residual_block(
                CabacBlockCat::Luma4x4,
                false,
                false,
                &mut coeffs,
                usize::MAX,
                16,
            )
            .is_err());

        // Repeated decode_terminate draining cod_i_range to < 2 must error cleanly without hanging.
        let mut term_dec = CabacDecoder::new(&[0xFFu8; 64], 0, true, 0, 26).expect("init");
        let mut saw_err = false;
        for _ in 0..300 {
            if term_dec.decode_terminate().is_err() {
                saw_err = true;
                break;
            }
        }
        assert!(saw_err);
        assert!(term_dec.decode_decision(0).is_err());
    }
}
