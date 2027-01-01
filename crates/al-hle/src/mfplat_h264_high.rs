//! Normative ITU-T H.264 / ISO/IEC 14496-10 High Profile (4:2:0 8-bit)
//! helpers: scaling list delta decoding & Table 7-2 fallback resolution,
//! 8x8 integer inverse transform and dequantization (Section 8.5.12),
//! and `Intra_8x8` prediction with reference sample filtering (Section 8.3.2.2).
//!
//! Written strictly from the public ITU-T H.264 specification using Rust `std`
//! only (zero external crates).

use super::tables::{
    DEFAULT_4X4_INTER, DEFAULT_4X4_INTRA, DEFAULT_8X8_INTER, DEFAULT_8X8_INTRA, NORM_ADJUST_4X4,
    NORM_ADJUST_8X8, ZIGZAG_4X4, ZIGZAG_8X8,
};
use super::H264BitReader;
use crate::mfplat_com::MF_E_UNSUPPORTED_BYTESTREAM_TYPE;

/// Raw parsed scaling list entry from an SPS or PPS (in zig-zag scan order).
#[derive(Debug, Clone)]
pub enum RawScalingList {
    /// `scaling_list_present_flag == 0` (fall back per Table 7-2).
    Absent,
    /// `scaling_list_present_flag == 1` with `useDefaultScalingMatrixFlag == 1`.
    UseDefault,
    /// Explicit 4x4 scaling list (16 elements in zig-zag scan order).
    Custom4x4([u8; 16]),
    /// Explicit 8x8 scaling list (64 elements in zig-zag scan order).
    Custom8x8([u8; 64]),
}

/// Parses a single `scaling_list` per ITU-T H.264 Section 7.3.2.1.1.1.
pub fn parse_scaling_list(br: &mut H264BitReader<'_>, is_8x8: bool) -> Result<RawScalingList, i32> {
    let size = if is_8x8 { 64usize } else { 16usize };
    let mut last_scale = 8i32;
    let mut next_scale = 8i32;
    let mut buf = [0u8; 64];
    for (j, slot) in buf.iter_mut().take(size).enumerate() {
        if next_scale != 0 {
            let delta_scale = br.read_se()?;
            if !(-128..=127).contains(&delta_scale) {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            next_scale = (last_scale + delta_scale + 256) % 256;
            if j == 0 && next_scale == 0 {
                return Ok(RawScalingList::UseDefault);
            }
        }
        let val = if next_scale == 0 {
            last_scale
        } else {
            next_scale
        };
        *slot = val as u8;
        last_scale = val;
    }
    if is_8x8 {
        Ok(RawScalingList::Custom8x8(buf))
    } else {
        let mut out = [0u8; 16];
        out.copy_from_slice(&buf[..16]);
        Ok(RawScalingList::Custom4x4(out))
    }
}

/// Precomputed `LevelScale4x4` and `LevelScale8x8` tables for the active SPS+PPS pair.
#[derive(Debug, Clone)]
pub struct ResolvedScalingMatrices {
    /// Indexed by `[list_idx][qp_mod6][row * 4 + col]`.
    /// `list_idx`: `0`=IntraY, `1`=IntraCb, `2`=IntraCr, `3`=InterY, `4`=InterCb, `5`=InterCr.
    pub level_scale_4x4: [[[i32; 16]; 6]; 6],
    /// Indexed by `[is_inter][qp_mod6][row * 8 + col]`.
    /// `is_inter`: `0`=IntraY, `1`=InterY.
    pub level_scale_8x8: [[[i32; 64]; 6]; 2],
}

impl ResolvedScalingMatrices {
    /// Resolves effective 4x4 and 8x8 scaling lists following ITU-T H.264 Table 7-2
    /// fallback rule sets A and B, and builds `LevelScale4x4` / `LevelScale8x8`.
    pub fn resolve(
        seq_present: bool,
        seq_lists: &[RawScalingList; 8],
        pic_present: bool,
        pic_lists: &[RawScalingList; 8],
    ) -> Self {
        let mut sps_4x4 = [[16u8; 16]; 6];
        let mut sps_8x8 = [[16u8; 64]; 2];
        if seq_present {
            for i in 0..6usize {
                sps_4x4[i] = match &seq_lists[i] {
                    RawScalingList::Custom4x4(arr) => *arr,
                    RawScalingList::UseDefault => {
                        if i < 3 {
                            DEFAULT_4X4_INTRA
                        } else {
                            DEFAULT_4X4_INTER
                        }
                    }
                    RawScalingList::Absent => match i {
                        0 => DEFAULT_4X4_INTRA,
                        3 => DEFAULT_4X4_INTER,
                        _ => sps_4x4[i - 1],
                    },
                    RawScalingList::Custom8x8(_) => {
                        if i < 3 {
                            DEFAULT_4X4_INTRA
                        } else {
                            DEFAULT_4X4_INTER
                        }
                    }
                };
            }
            for i in 0..2usize {
                sps_8x8[i] = match &seq_lists[6 + i] {
                    RawScalingList::Custom8x8(arr) => *arr,
                    RawScalingList::UseDefault
                    | RawScalingList::Absent
                    | RawScalingList::Custom4x4(_) => {
                        if i == 0 {
                            DEFAULT_8X8_INTRA
                        } else {
                            DEFAULT_8X8_INTER
                        }
                    }
                };
            }
        }

        let mut eff_4x4 = sps_4x4;
        let mut eff_8x8 = sps_8x8;
        if pic_present {
            // Table 7-2: when seq_scaling_matrix_present_flag == 0, fallback is rule set A;
            // otherwise fallback is rule set B (sequence-level list for i = 0, 3, 6, 7).
            for i in 0..6usize {
                eff_4x4[i] = match &pic_lists[i] {
                    RawScalingList::Custom4x4(arr) => *arr,
                    RawScalingList::UseDefault => {
                        if i < 3 {
                            DEFAULT_4X4_INTRA
                        } else {
                            DEFAULT_4X4_INTER
                        }
                    }
                    RawScalingList::Absent => match i {
                        0 => {
                            if seq_present {
                                sps_4x4[0]
                            } else {
                                DEFAULT_4X4_INTRA
                            }
                        }
                        3 => {
                            if seq_present {
                                sps_4x4[3]
                            } else {
                                DEFAULT_4X4_INTER
                            }
                        }
                        _ => eff_4x4[i - 1],
                    },
                    RawScalingList::Custom8x8(_) => {
                        if i < 3 {
                            DEFAULT_4X4_INTRA
                        } else {
                            DEFAULT_4X4_INTER
                        }
                    }
                };
            }
            for i in 0..2usize {
                eff_8x8[i] = match &pic_lists[6 + i] {
                    RawScalingList::Custom8x8(arr) => *arr,
                    RawScalingList::UseDefault | RawScalingList::Custom4x4(_) => {
                        if i == 0 {
                            DEFAULT_8X8_INTRA
                        } else {
                            DEFAULT_8X8_INTER
                        }
                    }
                    RawScalingList::Absent => {
                        if seq_present {
                            sps_8x8[i]
                        } else if i == 0 {
                            DEFAULT_8X8_INTRA
                        } else {
                            DEFAULT_8X8_INTER
                        }
                    }
                };
            }
        }

        let mut level_scale_4x4 = [[[0i32; 16]; 6]; 6];
        for list_idx in 0..6usize {
            let mut weight = [0i32; 16];
            for (z, &w) in eff_4x4[list_idx].iter().enumerate() {
                weight[ZIGZAG_4X4[z]] = i32::from(w);
            }
            for qp_mod6 in 0..6usize {
                for r in 0..4usize {
                    for c in 0..4usize {
                        let class = match (r & 1, c & 1) {
                            (0, 0) => 0,
                            (1, 1) => 2,
                            _ => 1,
                        };
                        let idx = r * 4 + c;
                        level_scale_4x4[list_idx][qp_mod6][idx] =
                            weight[idx] * NORM_ADJUST_4X4[qp_mod6][class];
                    }
                }
            }
        }

        let mut level_scale_8x8 = [[[0i32; 64]; 6]; 2];
        for is_inter in 0..2usize {
            let mut weight = [0i32; 64];
            for (z, &w) in eff_8x8[is_inter].iter().enumerate() {
                weight[ZIGZAG_8X8[z]] = i32::from(w);
            }
            for qp_mod6 in 0..6usize {
                for r in 0..8usize {
                    for c in 0..8usize {
                        let class = norm_adjust_8x8_class(r, c);
                        let idx = r * 8 + c;
                        level_scale_8x8[is_inter][qp_mod6][idx] =
                            weight[idx] * NORM_ADJUST_8X8[qp_mod6][class];
                    }
                }
            }
        }

        Self {
            level_scale_4x4,
            level_scale_8x8,
        }
    }
}

/// Maps `(i, j)` inside an 8x8 block to the `NORM_ADJUST_8X8` class index (eq. 8-323).
#[inline]
fn norm_adjust_8x8_class(i: usize, j: usize) -> usize {
    let im = i & 3;
    let jm = j & 3;
    if im == 0 && jm == 0 {
        0
    } else if (i & 1) == 1 && (j & 1) == 1 {
        1
    } else if im == 2 && jm == 2 {
        2
    } else if (im == 0 && (j & 1) == 1) || ((i & 1) == 1 && jm == 0) {
        3
    } else if (im == 0 && jm == 2) || (im == 2 && jm == 0) {
        4
    } else {
        5
    }
}

/// Scales and runs the 8x8 inverse integer transform (ITU-T H.264 8.5.12.1 & 8.5.12.2),
/// adding the residual onto a `stride`-spaced destination plane containing the predicted 8x8 block.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub fn dequant_idct8x8_add(
    coeffs: &[i32; 64],
    qp: i32,
    level_scale: &[i32; 64],
    plane: &mut [u8],
    stride: usize,
    px: usize,
    py: usize,
) {
    let valid_dst = stride > 0
        && py
            .checked_add(7)
            .and_then(|last_row| last_row.checked_mul(stride))
            .and_then(|row_off| row_off.checked_add(px))
            .and_then(|end| end.checked_add(8))
            .is_some_and(|end| end <= plane.len());
    if !valid_dst {
        return;
    }

    let qp_clamped = qp.clamp(0, 51);
    let qp_div6 = qp_clamped / 6;
    let mut d = [0i64; 64];
    for idx in 0..64usize {
        let val = i64::from(coeffs[idx]);
        if val == 0 {
            continue;
        }
        let ls = i64::from(level_scale[idx]);
        let prod = val.wrapping_mul(ls);
        d[idx] = if qp_clamped >= 36 {
            prod.wrapping_shl((qp_div6 - 6) as u32)
        } else {
            prod.wrapping_add(1i64 << (5 - qp_div6)) >> (6 - qp_div6)
        };
    }

    // Horizontal 1D inverse transform (eq. 8-364..8-387).
    let mut g = [0i64; 64];
    for i in 0..8usize {
        let base = i * 8;
        let d0 = d[base];
        let d1 = d[base + 1];
        let d2 = d[base + 2];
        let d3 = d[base + 3];
        let d4 = d[base + 4];
        let d5 = d[base + 5];
        let d6 = d[base + 6];
        let d7 = d[base + 7];

        let e0 = d0.wrapping_add(d4);
        let e1 = d5.wrapping_sub(d3).wrapping_sub(d7).wrapping_sub(d7 >> 1);
        let e2 = d0.wrapping_sub(d4);
        let e3 = d1.wrapping_add(d7).wrapping_sub(d3).wrapping_sub(d3 >> 1);
        let e4 = (d2 >> 1).wrapping_sub(d6);
        let e5 = d7.wrapping_sub(d1).wrapping_add(d5).wrapping_add(d5 >> 1);
        let e6 = d2.wrapping_add(d6 >> 1);
        let e7 = d3.wrapping_add(d5).wrapping_add(d1).wrapping_add(d1 >> 1);

        let f0 = e0.wrapping_add(e6);
        let f1 = e1.wrapping_add(e7 >> 2);
        let f2 = e2.wrapping_add(e4);
        let f3 = e3.wrapping_add(e5 >> 2);
        let f4 = e2.wrapping_sub(e4);
        let f5 = (e3 >> 2).wrapping_sub(e5);
        let f6 = e0.wrapping_sub(e6);
        let f7 = e7.wrapping_sub(e1 >> 2);

        g[base] = f0.wrapping_add(f7);
        g[base + 1] = f2.wrapping_add(f5);
        g[base + 2] = f4.wrapping_add(f3);
        g[base + 3] = f6.wrapping_add(f1);
        g[base + 4] = f6.wrapping_sub(f1);
        g[base + 5] = f4.wrapping_sub(f3);
        g[base + 6] = f2.wrapping_sub(f5);
        g[base + 7] = f0.wrapping_sub(f7);
    }

    // Vertical 1D inverse transform + round + add to prediction (eq. 8-388..8-412).
    for j in 0..8usize {
        let g0 = g[j];
        let g1 = g[8 + j];
        let g2 = g[16 + j];
        let g3 = g[24 + j];
        let g4 = g[32 + j];
        let g5 = g[40 + j];
        let g6 = g[48 + j];
        let g7 = g[56 + j];

        let h0 = g0.wrapping_add(g4);
        let h1 = g5.wrapping_sub(g3).wrapping_sub(g7).wrapping_sub(g7 >> 1);
        let h2 = g0.wrapping_sub(g4);
        let h3 = g1.wrapping_add(g7).wrapping_sub(g3).wrapping_sub(g3 >> 1);
        let h4 = (g2 >> 1).wrapping_sub(g6);
        let h5 = g7.wrapping_sub(g1).wrapping_add(g5).wrapping_add(g5 >> 1);
        let h6 = g2.wrapping_add(g6 >> 1);
        let h7 = g3.wrapping_add(g5).wrapping_add(g1).wrapping_add(g1 >> 1);

        let k0 = h0.wrapping_add(h6);
        let k1 = h1.wrapping_add(h7 >> 2);
        let k2 = h2.wrapping_add(h4);
        let k3 = h3.wrapping_add(h5 >> 2);
        let k4 = h2.wrapping_sub(h4);
        let k5 = (h3 >> 2).wrapping_sub(h5);
        let k6 = h0.wrapping_sub(h6);
        let k7 = h7.wrapping_sub(h1 >> 2);

        let m = [
            k0.wrapping_add(k7),
            k2.wrapping_add(k5),
            k4.wrapping_add(k3),
            k6.wrapping_add(k1),
            k6.wrapping_sub(k1),
            k4.wrapping_sub(k3),
            k2.wrapping_sub(k5),
            k0.wrapping_sub(k7),
        ];
        for (i, &mi) in m.iter().enumerate() {
            let res = mi.wrapping_add(32) >> 6;
            let off = (py + i) * stride + (px + j);
            plane[off] = i64::from(plane[off]).saturating_add(res).clamp(0, 255) as u8;
        }
    }
}

/// Predicts an 8x8 luma block using one of the 9 `Intra_8x8` modes with
/// normative reference sample low-pass filtering (ITU-T H.264 8.3.2.2 & 8.3.2.2.1).
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub fn predict_intra_8x8(
    plane: &mut [u8],
    stride: usize,
    px: usize,
    py: usize,
    mode: u8,
    avail_left: bool,
    avail_top: bool,
    avail_tl: bool,
    avail_tr: bool,
) {
    let valid_dst = stride > 0
        && py
            .checked_add(7)
            .and_then(|last_row| last_row.checked_mul(stride))
            .and_then(|row_off| row_off.checked_add(px))
            .and_then(|end| end.checked_add(8))
            .is_some_and(|end| end <= plane.len());
    if !valid_dst {
        return;
    }

    let avail_left = avail_left && px > 0;
    let avail_top = avail_top && py > 0;
    let avail_tl = avail_tl && px > 0 && py > 0;

    let mut raw_t = [128i32; 16];
    let mut raw_l = [128i32; 8];
    let raw_tl = if avail_tl {
        plane
            .get((py - 1) * stride + (px - 1))
            .copied()
            .map(i32::from)
            .unwrap_or(128)
    } else {
        128
    };
    if avail_top {
        let top_row = (py - 1) * stride;
        for x in 0..8usize {
            raw_t[x] = plane
                .get(top_row + px + x)
                .copied()
                .map(i32::from)
                .unwrap_or(128);
        }
        if avail_tr {
            for x in 8..16usize {
                raw_t[x] = plane
                    .get(top_row + px + x)
                    .copied()
                    .map(i32::from)
                    .unwrap_or(raw_t[7]);
            }
        } else {
            for x in 8..16usize {
                raw_t[x] = raw_t[7];
            }
        }
    }
    if avail_left {
        for y in 0..8usize {
            raw_l[y] = plane
                .get((py + y) * stride + (px - 1))
                .copied()
                .map(i32::from)
                .unwrap_or(128);
        }
    }

    // Reference sample low-pass filtering (ITU-T H.264 8.3.2.2.1, eq. 8-79..8-90).
    let mut t = [128i32; 16];
    let mut l = [128i32; 8];
    let tl = if avail_tl {
        if avail_top && !avail_left {
            (3 * raw_tl + raw_t[0] + 2) >> 2
        } else if avail_left && !avail_top {
            (3 * raw_tl + raw_l[0] + 2) >> 2
        } else if avail_top && avail_left {
            (raw_t[0] + 2 * raw_tl + raw_l[0] + 2) >> 2
        } else {
            raw_tl
        }
    } else {
        128
    };
    if avail_top {
        t[0] = if avail_tl {
            (raw_tl + 2 * raw_t[0] + raw_t[1] + 2) >> 2
        } else {
            (3 * raw_t[0] + raw_t[1] + 2) >> 2
        };
        for x in 1..15usize {
            t[x] = (raw_t[x - 1] + 2 * raw_t[x] + raw_t[x + 1] + 2) >> 2;
        }
        t[15] = (raw_t[14] + 3 * raw_t[15] + 2) >> 2;
    }
    if avail_left {
        l[0] = if avail_tl {
            (raw_tl + 2 * raw_l[0] + raw_l[1] + 2) >> 2
        } else {
            (3 * raw_l[0] + raw_l[1] + 2) >> 2
        };
        for y in 1..7usize {
            l[y] = (raw_l[y - 1] + 2 * raw_l[y] + raw_l[y + 1] + 2) >> 2;
        }
        l[7] = (raw_l[6] + 3 * raw_l[7] + 2) >> 2;
    }

    let p = |ix: isize, iy: isize| -> i32 {
        if iy == -1 {
            if ix == -1 {
                tl
            } else {
                t[ix as usize]
            }
        } else {
            l[iy as usize]
        }
    };

    let mut pred = [[0u8; 8]; 8];
    match mode {
        // Mode 0: Vertical (8.3.2.2.2)
        0 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    pred[y][x] = t[x] as u8;
                }
            }
        }
        // Mode 1: Horizontal (8.3.2.2.3)
        1 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    pred[y][x] = l[y] as u8;
                }
            }
        }
        // Mode 2: DC (8.3.2.2.4)
        2 => {
            let dc = match (avail_left, avail_top) {
                (true, true) => {
                    let s: i32 = t[..8].iter().sum::<i32>() + l.iter().sum::<i32>();
                    (s + 8) >> 4
                }
                (false, true) => {
                    let s: i32 = t[..8].iter().sum();
                    (s + 4) >> 3
                }
                (true, false) => {
                    let s: i32 = l.iter().sum();
                    (s + 4) >> 3
                }
                (false, false) => 128,
            };
            for row in &mut pred {
                row.fill(dc as u8);
            }
        }
        // Mode 3: Diagonal Down-Left (8.3.2.2.5)
        3 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    let v = if x == 7 && y == 7 {
                        (t[14] + 3 * t[15] + 2) >> 2
                    } else {
                        let k = x + y;
                        (t[k] + 2 * t[k + 1] + t[k + 2] + 2) >> 2
                    };
                    pred[y][x] = v as u8;
                }
            }
        }
        // Mode 4: Diagonal Down-Right (8.3.2.2.6)
        4 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    let v = if x > y {
                        let k = (x - y) as isize;
                        (p(k - 2, -1) + 2 * p(k - 1, -1) + p(k, -1) + 2) >> 2
                    } else if x < y {
                        let k = (y - x) as isize;
                        (p(-1, k - 2) + 2 * p(-1, k - 1) + p(-1, k) + 2) >> 2
                    } else {
                        (t[0] + 2 * tl + l[0] + 2) >> 2
                    };
                    pred[y][x] = v as u8;
                }
            }
        }
        // Mode 5: Vertical-Right (8.3.2.2.7)
        5 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    let z_vr = 2 * x as isize - y as isize;
                    let v = if z_vr >= 0 && (z_vr & 1) == 0 {
                        let i = x as isize - (y as isize >> 1);
                        (p(i - 1, -1) + p(i, -1) + 1) >> 1
                    } else if z_vr > 0 {
                        let i = x as isize - (y as isize >> 1);
                        (p(i - 2, -1) + 2 * p(i - 1, -1) + p(i, -1) + 2) >> 2
                    } else if z_vr == -1 {
                        (l[0] + 2 * tl + t[0] + 2) >> 2
                    } else {
                        let i = y as isize - 2 * x as isize;
                        (p(-1, i - 1) + 2 * p(-1, i - 2) + p(-1, i - 3) + 2) >> 2
                    };
                    pred[y][x] = v as u8;
                }
            }
        }
        // Mode 6: Horizontal-Down (8.3.2.2.8)
        6 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    let z_hd = 2 * y as isize - x as isize;
                    let v = if z_hd >= 0 && (z_hd & 1) == 0 {
                        let i = y as isize - (x as isize >> 1);
                        (p(-1, i - 1) + p(-1, i) + 1) >> 1
                    } else if z_hd > 0 {
                        let i = y as isize - (x as isize >> 1);
                        (p(-1, i - 2) + 2 * p(-1, i - 1) + p(-1, i) + 2) >> 2
                    } else if z_hd == -1 {
                        (l[0] + 2 * tl + t[0] + 2) >> 2
                    } else {
                        let i = x as isize - 2 * y as isize;
                        (p(i - 1, -1) + 2 * p(i - 2, -1) + p(i - 3, -1) + 2) >> 2
                    };
                    pred[y][x] = v as u8;
                }
            }
        }
        // Mode 7: Vertical-Left (8.3.2.2.9)
        7 => {
            for y in 0..8usize {
                for x in 0..8usize {
                    let k = x + (y >> 1);
                    let v = if (y & 1) == 0 {
                        (t[k] + t[k + 1] + 1) >> 1
                    } else {
                        (t[k] + 2 * t[k + 1] + t[k + 2] + 2) >> 2
                    };
                    pred[y][x] = v as u8;
                }
            }
        }
        // Mode 8: Horizontal-Up (8.3.2.2.10)
        _ => {
            for y in 0..8usize {
                for x in 0..8usize {
                    let z_hu = x + 2 * y;
                    let v = if z_hu > 13 {
                        l[7]
                    } else if z_hu == 13 {
                        (l[6] + 3 * l[7] + 2) >> 2
                    } else if (z_hu & 1) == 0 {
                        let k = y + (x >> 1);
                        (l[k] + l[k + 1] + 1) >> 1
                    } else {
                        let k = y + (x >> 1);
                        (l[k] + 2 * l[k + 1] + l[k + 2] + 2) >> 2
                    };
                    pred[y][x] = v as u8;
                }
            }
        }
    }

    for y in 0..8usize {
        let row_off = (py + y) * stride + px;
        plane[row_off..row_off + 8].copy_from_slice(&pred[y]);
    }
}

#[cfg(test)]
mod hardening_tests {
    use super::*;

    #[test]
    fn entry848_h264_high_scaling_idct_and_intra8x8_hardening() {
        // Mismatched scaling list variants must fall back cleanly instead of unreachable!().
        let mismatched = [
            RawScalingList::Custom8x8([16; 64]),
            RawScalingList::Custom8x8([16; 64]),
            RawScalingList::Custom8x8([16; 64]),
            RawScalingList::Custom8x8([16; 64]),
            RawScalingList::Custom8x8([16; 64]),
            RawScalingList::Custom8x8([16; 64]),
            RawScalingList::Custom4x4([16; 16]),
            RawScalingList::Custom4x4([16; 16]),
        ];
        let resolved = ResolvedScalingMatrices::resolve(true, &mismatched, true, &mismatched);
        assert!(resolved.level_scale_4x4[0][0][0] > 0);
        assert!(resolved.level_scale_8x8[0][0][0] > 0);

        // Extreme qp, extreme coefficients, and out-of-bounds plane coords must never panic.
        let mut plane = vec![128u8; 64];
        let extreme_coeffs = [i32::MIN; 64];
        let max_coeffs = [i32::MAX; 64];
        let scale = [i32::MAX; 64];
        for qp in [i32::MIN, -100, 0, 35, 36, 51, 200, i32::MAX] {
            dequant_idct8x8_add(&extreme_coeffs, qp, &scale, &mut plane, 8, 0, 0);
            dequant_idct8x8_add(&max_coeffs, qp, &scale, &mut plane, 8, 0, 0);
        }
        dequant_idct8x8_add(&max_coeffs, 26, &scale, &mut plane, 0, 0, 0);
        dequant_idct8x8_add(&max_coeffs, 26, &scale, &mut plane, 8, usize::MAX, 0);
        dequant_idct8x8_add(&max_coeffs, 26, &scale, &mut plane, 8, 0, usize::MAX);

        // predict_intra_8x8 with bogus availability flags at (0, 0) and OOB coords.
        for mode in 0..=9u8 {
            predict_intra_8x8(&mut plane, 8, 0, 0, mode, true, true, true, true);
            predict_intra_8x8(&mut plane, 0, 0, 0, mode, true, true, true, true);
            predict_intra_8x8(&mut plane, 8, 100, 100, mode, true, true, true, true);
        }
    }
}
