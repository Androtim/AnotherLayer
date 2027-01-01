//! Built-from-scratch AOMedia AV1 Main Profile (8-bit 4:2:0) Inter decoding
//! support: reference frame storage, global motion, temporal motion field
//! projection (Section 7.9), MV stack construction (Section 7.10), MV syntax
//! (Sections 5.11.27-5.11.29), warped motion estimation (Section 7.10.4 /
//! 7.11.3.5-7.11.3.7), 8-tap subpel & warped interpolation, OBMC, compound
//! distance-weighted / wedge / diff-weighted / interintra blending (Section
//! 7.11.3).
//!
//! Written strictly from the public AOMedia AV1 Bitstream & Decoding Process
//! Specification v1.0.0 with Errata 1 using Rust `std` only.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use super::ec::{floor_log2, Av1BitReader, Av1SymbolDecoder};
use super::tables::*;
use super::{
    clip1, clip3, round2, round2_i64, round2_signed, Av1Cdfs, Av1FrameHeader, Av1SequenceHeader,
    FrameState, TileCtx, BLOCK_SIZES, NUM_4X4_H, NUM_4X4_W, SEG_LVL_ALT_LF_U, SEG_LVL_ALT_LF_V,
    SEG_LVL_ALT_LF_Y_H, SEG_LVL_ALT_LF_Y_V, SEG_LVL_GLOBALMV, SEG_LVL_MAX, SEG_LVL_REF_FRAME,
    SEG_LVL_SKIP, TOTAL_REFS_PER_FRAME,
};
use crate::mfplat_com::MF_E_UNSUPPORTED_BYTESTREAM_TYPE;

// ---- Reference frame indices (Section 9.1) ----
pub(crate) const REF_NONE: i8 = -1;
pub(crate) const INTRA_FRAME: i8 = 0;
pub(crate) const LAST_FRAME: i8 = 1;
pub(crate) const LAST2_FRAME: i8 = 2;
pub(crate) const LAST3_FRAME: i8 = 3;
pub(crate) const GOLDEN_FRAME: i8 = 4;
pub(crate) const BWDREF_FRAME: i8 = 5;
pub(crate) const ALTREF2_FRAME: i8 = 6;
pub(crate) const ALTREF_FRAME: i8 = 7;

pub(crate) const REFS_PER_FRAME: usize = 7;
pub(crate) const NUM_REF_FRAMES: usize = 8;

// ---- Inter prediction modes (Section 9.1) ----
pub(crate) const NEARESTMV: u8 = 14;
pub(crate) const NEARMV: u8 = 15;
pub(crate) const GLOBALMV: u8 = 16;
pub(crate) const NEWMV: u8 = 17;
pub(crate) const NEAREST_NEARESTMV: u8 = 18;
pub(crate) const NEAR_NEARMV: u8 = 19;
pub(crate) const NEAREST_NEWMV: u8 = 20;
pub(crate) const NEW_NEARESTMV: u8 = 21;
pub(crate) const NEAR_NEWMV: u8 = 22;
pub(crate) const NEW_NEARMV: u8 = 23;
pub(crate) const GLOBAL_GLOBALMV: u8 = 24;
pub(crate) const NEW_NEWMV: u8 = 25;

// ---- Reference mode ----
pub(crate) const SINGLE_REFERENCE: u8 = 0;
pub(crate) const COMPOUND_REFERENCE: u8 = 1;
pub(crate) const REFERENCE_MODE_SELECT: u8 = 2;

// ---- Interp filter types ----
pub(crate) const EIGHTTAP: u8 = 0;
pub(crate) const EIGHTTAP_SMOOTH: u8 = 1;
pub(crate) const EIGHTTAP_SHARP: u8 = 2;
pub(crate) const BILINEAR: u8 = 3;
pub(crate) const SWITCHABLE: u8 = 4;

// ---- Motion modes ----
pub(crate) const SIMPLE: u8 = 0;
pub(crate) const OBMC: u8 = 1;
pub(crate) const LOCALWARP: u8 = 2;

// ---- Compound types ----
pub(crate) const COMPOUND_AVERAGE: u8 = 0;
pub(crate) const COMPOUND_INTRA: u8 = 1;
pub(crate) const COMPOUND_DISTANCE: u8 = 2;
pub(crate) const COMPOUND_WEDGE: u8 = 3;
pub(crate) const COMPOUND_DIFFWTD: u8 = 4;

// ---- InterIntra modes ----
pub(crate) const II_DC_PRED: u8 = 0;
pub(crate) const II_V_PRED: u8 = 1;
pub(crate) const II_H_PRED: u8 = 2;
pub(crate) const II_SMOOTH_PRED: u8 = 3;

// ---- Global motion types ----
pub(crate) const GM_IDENTITY: u8 = 0;
pub(crate) const GM_TRANSLATION: u8 = 1;
pub(crate) const GM_ROTZOOM: u8 = 2;
pub(crate) const GM_AFFINE: u8 = 3;

pub(crate) const WARPEDMODEL_PREC_BITS: u32 = 16;
pub(crate) const WARPEDMODEL_TRANS_CLAMP: i32 = 1 << 23;
pub(crate) const WARPEDMODEL_NONDIAGAFFINE_CLAMP: i32 = 1 << 13;
pub(crate) const WARPEDPIXEL_PREC_BITS: u32 = 6;
pub(crate) const WARPEDPIXEL_PREC_SHIFTS: i32 = 1 << 6;
pub(crate) const WARPEDDIFF_PREC_BITS: u32 = 10;
pub(crate) const GM_ALPHA_PREC_BITS: u32 = 15;
pub(crate) const GM_ABS_ALPHA_BITS: u32 = 12;
pub(crate) const GM_TRANS_PREC_BITS: u32 = 6;
pub(crate) const GM_ABS_TRANS_BITS: u32 = 12;
pub(crate) const GM_TRANS_ONLY_PREC_BITS: u32 = 3;
pub(crate) const GM_ABS_TRANS_ONLY_BITS: u32 = 9;
pub(crate) const DIV_LUT_PREC_BITS: u32 = 14;
pub(crate) const DIV_LUT_BITS: u32 = 8;
pub(crate) const DIV_LUT_NUM: i32 = 257;
pub(crate) const MV_BORDER: i32 = 128;
pub(crate) const MAX_MV_STACK: usize = 8;
pub(crate) const MAX_FRAME_DISTANCE: i32 = 31;
pub(crate) const SUBPEL_BITS: i32 = 4;
pub(crate) const SUBPEL_MASK: i32 = 15;
pub(crate) const SCALE_SUBPEL_BITS: u32 = 10;
pub(crate) const REF_SCALE_SHIFT: u32 = 14;
pub(crate) const MFMV_STACK_SIZE: usize = 3;

pub(crate) const MV_JOINT_ZERO: usize = 0;
pub(crate) const MV_JOINT_HNZVZ: usize = 1;
pub(crate) const MV_JOINT_HZVNZ: usize = 2;
pub(crate) const MV_JOINT_HNZVNZ: usize = 3;

pub(crate) const MV_CLASS_0: usize = 0;
pub(crate) const MV_CLASS_1: usize = 1;

pub(crate) const DIFF_UPDATE_PROB: usize = 252;
pub(crate) const WARP_PARAM_REDUCE_BITS: u32 = 6;

const COMPOUND_MODE_CTX_MAP: [[usize; 5]; 3] = [[0, 1, 1, 1, 1], [1, 2, 3, 4, 4], [4, 4, 5, 6, 7]];

const NEWMV_CTX_MASK: u8 = 0x07;
const GLOBALMV_CTX_OFFSET: usize = 3;
const REFMV_CTX_OFFSET: usize = 4;

const INTERINTRA_SIZE_GROUP: [usize; BLOCK_SIZES] = [
    0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

const MV_MAX_SAMPLES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct MotionVector {
    pub(crate) row: i32,
    pub(crate) col: i32,
}

impl MotionVector {
    pub(crate) const ZERO: Self = Self { row: 0, col: 0 };

    #[inline]
    pub(crate) fn is_zero(self) -> bool {
        self.row == 0 && self.col == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GlobalMotionParams {
    pub(crate) gm_type: u8,
    pub(crate) params: [i32; 6],
    pub(crate) invalid: bool,
    pub(crate) alpha: i16,
    pub(crate) beta: i16,
    pub(crate) gamma: i16,
    pub(crate) delta: i16,
}

impl Default for GlobalMotionParams {
    fn default() -> Self {
        Self::identity()
    }
}

impl GlobalMotionParams {
    pub(crate) fn identity() -> Self {
        let one = 1i32 << WARPEDMODEL_PREC_BITS;
        Self {
            gm_type: GM_IDENTITY,
            params: [0, 0, one, 0, 0, one],
            invalid: false,
            alpha: 0,
            beta: 0,
            gamma: 0,
            delta: 0,
        }
    }
}

#[derive(Clone)]
pub(crate) struct RefFrameSlot {
    pub(crate) valid: bool,
    pub(crate) frame_type: u8,
    pub(crate) frame_id: u32,
    pub(crate) frame_width: u32,
    pub(crate) frame_height: u32,
    pub(crate) upscaled_width: u32,
    pub(crate) render_width: u32,
    pub(crate) render_height: u32,
    pub(crate) mi_cols: usize,
    pub(crate) mi_rows: usize,
    pub(crate) y_stride: usize,
    pub(crate) y_h: usize,
    pub(crate) uv_stride: usize,
    pub(crate) uv_h: usize,
    pub(crate) planes: [Vec<u16>; 3],
    pub(crate) bit_depth: u8,
    pub(crate) order_hint: u32,
    pub(crate) ref_order_hints: [u32; NUM_REF_FRAMES],
    pub(crate) saved_cdfs: Av1Cdfs,
    pub(crate) saved_gm_params: [GlobalMotionParams; NUM_REF_FRAMES],
    pub(crate) saved_lf_ref_deltas: [i32; TOTAL_REFS_PER_FRAME],
    pub(crate) saved_lf_mode_deltas: [i32; 2],
    pub(crate) saved_segment_ids: Vec<u8>,
    pub(crate) saved_seg_feature_enabled: [[bool; SEG_LVL_MAX]; 8],
    pub(crate) saved_seg_feature_data: [[i32; SEG_LVL_MAX]; 8],
    pub(crate) saved_ref_frames: Vec<i8>,
    pub(crate) saved_mvs: Vec<MotionVector>,
    pub(crate) color_range: bool,
    pub(crate) matrix_coefficients: u8,
}

#[derive(Clone)]
pub(crate) struct RefFrameStore {
    pub(crate) slots: [Option<Box<RefFrameSlot>>; NUM_REF_FRAMES],
}

impl Default for RefFrameStore {
    fn default() -> Self {
        Self::new()
    }
}

impl RefFrameStore {
    pub(crate) fn new() -> Self {
        Self {
            slots: [const { None }; NUM_REF_FRAMES],
        }
    }

    pub(crate) fn clear(&mut self) {
        self.slots = [const { None }; NUM_REF_FRAMES];
    }
}

impl std::fmt::Debug for RefFrameStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let valid_count = self.slots.iter().filter(|s| s.is_some()).count();
        f.debug_struct("RefFrameStore")
            .field("valid_slots", &valid_count)
            .finish()
    }
}

// ---- Order hint & distance math (Section 7.8 / 5.9.2) ----

#[inline]
pub(crate) fn get_relative_dist(seq: &Av1SequenceHeader, a: u32, b: u32) -> i32 {
    if !seq.enable_order_hint {
        return 0;
    }
    let mut diff = a.wrapping_sub(b) as i32;
    let m = 1i32 << (seq.order_hint_bits - 1);
    diff = (diff & (m - 1)) - (diff & m);
    diff
}

#[inline]
pub(crate) fn is_inter_mode(mode: u8) -> bool {
    mode >= NEARESTMV
}

#[inline]
pub(crate) fn is_compound_mode(mode: u8) -> bool {
    mode >= NEAREST_NEARESTMV
}

#[inline]
pub(crate) fn has_nearmv(mode: u8) -> bool {
    matches!(mode, NEARMV | NEAR_NEARMV | NEAR_NEWMV | NEW_NEARMV)
}

#[inline]
pub(crate) fn has_newmv(mode: u8) -> bool {
    matches!(
        mode,
        NEWMV | NEAREST_NEWMV | NEW_NEARESTMV | NEAR_NEWMV | NEW_NEARMV | NEW_NEWMV
    )
}

#[inline]
pub(crate) fn compound_ref0_mode(mode: u8) -> u8 {
    match mode {
        NEAREST_NEARESTMV | NEAREST_NEWMV => NEARESTMV,
        NEAR_NEARMV | NEAR_NEWMV => NEARMV,
        NEW_NEARESTMV | NEW_NEARMV | NEW_NEWMV => NEWMV,
        _ => GLOBALMV,
    }
}

#[inline]
pub(crate) fn compound_ref1_mode(mode: u8) -> u8 {
    match mode {
        NEAREST_NEARESTMV | NEW_NEARESTMV => NEARESTMV,
        NEAR_NEARMV | NEW_NEARMV => NEARMV,
        NEAREST_NEWMV | NEAR_NEWMV | NEW_NEWMV => NEWMV,
        _ => GLOBALMV,
    }
}

#[inline]
pub(crate) fn mode_to_lf_delta_idx(mode: u8) -> usize {
    if mode >= NEARESTMV {
        1
    } else {
        0
    }
}

// ---- Global motion parameter parsing (Section 5.9.24) ----

pub(crate) fn parse_global_motion_params(
    br: &mut Av1BitReader<'_>,
    hdr: &Av1FrameHeader,
    prev_gm: &[GlobalMotionParams; NUM_REF_FRAMES],
) -> Result<[GlobalMotionParams; NUM_REF_FRAMES], i32> {
    let mut gm = [GlobalMotionParams::identity(); NUM_REF_FRAMES];
    if hdr.frame_type == super::KEY_FRAME || hdr.frame_type == super::INTRA_ONLY_FRAME {
        return Ok(gm);
    }
    for ref_idx in (LAST_FRAME as usize)..=(ALTREF_FRAME as usize) {
        let is_global = br.read_bit()? != 0;
        let gm_type = if is_global {
            let is_rot_zoom = br.read_bit()? != 0;
            if is_rot_zoom {
                GM_ROTZOOM
            } else {
                let is_trans = br.read_bit()? != 0;
                if is_trans {
                    GM_TRANSLATION
                } else {
                    GM_AFFINE
                }
            }
        } else {
            GM_IDENTITY
        };
        let mut p = GlobalMotionParams::identity();
        p.gm_type = gm_type;
        if gm_type >= GM_ROTZOOM {
            p.params[2] = read_global_param(br, hdr, prev_gm, gm_type, ref_idx, 2)?;
            p.params[3] = read_global_param(br, hdr, prev_gm, gm_type, ref_idx, 3)?;
            if gm_type == GM_AFFINE {
                p.params[4] = read_global_param(br, hdr, prev_gm, gm_type, ref_idx, 4)?;
                p.params[5] = read_global_param(br, hdr, prev_gm, gm_type, ref_idx, 5)?;
            } else {
                p.params[4] = -p.params[3];
                p.params[5] = p.params[2];
            }
        }
        if gm_type >= GM_TRANSLATION {
            p.params[0] = read_global_param(br, hdr, prev_gm, gm_type, ref_idx, 0)?;
            p.params[1] = read_global_param(br, hdr, prev_gm, gm_type, ref_idx, 1)?;
        }
        if gm_type == GM_ROTZOOM || gm_type == GM_AFFINE {
            let (valid, alpha, beta, gamma, delta) = setup_shear(&p.params);
            p.invalid = !valid;
            p.alpha = alpha;
            p.beta = beta;
            p.gamma = gamma;
            p.delta = delta;
        }
        gm[ref_idx] = p;
    }
    Ok(gm)
}

fn read_global_param(
    br: &mut Av1BitReader<'_>,
    hdr: &Av1FrameHeader,
    prev_gm: &[GlobalMotionParams; NUM_REF_FRAMES],
    gm_type: u8,
    ref_idx: usize,
    idx: usize,
) -> Result<i32, i32> {
    let mut abs_bits = GM_ABS_ALPHA_BITS;
    let mut prec_bits = GM_ALPHA_PREC_BITS;
    if idx < 2 {
        if gm_type == GM_TRANSLATION {
            let hp = if hdr.allow_high_precision_mv { 0 } else { 1 };
            abs_bits = GM_ABS_TRANS_ONLY_BITS - hp;
            prec_bits = GM_TRANS_ONLY_PREC_BITS - hp;
        } else {
            abs_bits = GM_ABS_TRANS_BITS;
            prec_bits = GM_TRANS_PREC_BITS;
        }
    }
    let prec_diff = WARPEDMODEL_PREC_BITS - prec_bits;
    let round = if idx % 3 == 2 {
        1i32 << WARPEDMODEL_PREC_BITS
    } else {
        0
    };
    let sub = if idx % 3 == 2 { 1i32 << prec_bits } else { 0 };
    let mx = 1i32 << abs_bits;
    let r = (prev_gm[ref_idx].params[idx] >> prec_diff) - sub;
    let v = br.decode_signed_subexp_with_ref(-mx, mx + 1, r)?;
    Ok((v << prec_diff) + round)
}

// ---- Section 7.11.3.6 setup_shear & resolve_divisor ----

#[inline]
fn round2_signed_i64(x: i64, n: u32) -> i64 {
    if n == 0 {
        x
    } else if n >= 63 {
        0
    } else if x >= 0 {
        x.saturating_add(1i64 << (n - 1)) >> n
    } else {
        let neg = x.saturating_neg();
        -(neg.saturating_add(1i64 << (n - 1)) >> n)
    }
}

#[inline]
fn round2_signed_i128(x: i128, n: u32) -> i64 {
    if n == 0 {
        x.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    } else if n >= 126 {
        0
    } else if x >= 0 {
        let v = x.saturating_add(1i128 << (n - 1)) >> n;
        v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    } else {
        let neg = x.saturating_neg();
        let v = -(neg.saturating_add(1i128 << (n - 1)) >> n);
        v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }
}

#[inline]
pub(crate) fn resolve_divisor_64(d: i64) -> (i64, i32) {
    let abs_d = d.unsigned_abs().max(1);
    let n = (63 - abs_d.leading_zeros()) as i32;
    let e = abs_d as i64 - (1i64 << n);
    let f = if n > DIV_LUT_BITS as i32 {
        round2_i64(e, (n - DIV_LUT_BITS as i32) as u32)
    } else {
        (e << (DIV_LUT_BITS as i32 - n)) as i32
    };
    let div_shift = n + DIV_LUT_PREC_BITS as i32;
    let idx = f.clamp(0, DIV_LUT_NUM - 1) as usize;
    let div_factor = if d < 0 {
        -i64::from(DIV_LUT[idx])
    } else {
        i64::from(DIV_LUT[idx])
    };
    (div_factor, div_shift)
}

#[inline]
pub(crate) fn resolve_divisor_32(d: i32) -> (i32, i32) {
    let (f, s) = resolve_divisor_64(i64::from(d));
    (f as i32, s)
}

pub(crate) fn setup_shear(warp_params: &[i32; 6]) -> (bool, i16, i16, i16, i16) {
    if (warp_params[2] & !0x3F) == 0 {
        return (false, 0, 0, 0, 0);
    }
    let alpha0 = (i64::from(warp_params[2]) - (1i64 << WARPEDMODEL_PREC_BITS))
        .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i32;
    let beta0 = clip3(i16::MIN as i32, i16::MAX as i32, warp_params[3]);
    let (div_factor, div_shift) = resolve_divisor_32(warp_params[2]);
    let v = i128::from(warp_params[4]) << WARPEDMODEL_PREC_BITS;
    let gamma0 = round2_signed_i128(v * i128::from(div_factor), div_shift as u32)
        .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i32;
    let w = i128::from(warp_params[3]) * i128::from(warp_params[4]);
    let w_term = round2_signed_i128(w * i128::from(div_factor), div_shift as u32);
    let delta0 = i64::from(warp_params[5])
        .saturating_sub(w_term)
        .saturating_sub(1i64 << WARPEDMODEL_PREC_BITS)
        .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i32;

    let alpha = round2_signed(alpha0, WARP_PARAM_REDUCE_BITS) << WARP_PARAM_REDUCE_BITS;
    let beta = round2_signed(beta0, WARP_PARAM_REDUCE_BITS) << WARP_PARAM_REDUCE_BITS;
    let gamma = round2_signed(gamma0, WARP_PARAM_REDUCE_BITS) << WARP_PARAM_REDUCE_BITS;
    let delta = round2_signed(delta0, WARP_PARAM_REDUCE_BITS) << WARP_PARAM_REDUCE_BITS;

    if (4 * alpha.abs() + 7 * beta.abs()) >= (1 << WARPEDMODEL_PREC_BITS) {
        return (false, 0, 0, 0, 0);
    }
    if (4 * gamma.abs() + 4 * delta.abs()) >= (1 << WARPEDMODEL_PREC_BITS) {
        return (false, 0, 0, 0, 0);
    }
    (true, alpha as i16, beta as i16, gamma as i16, delta as i16)
}

// ---- Section 7.9 Motion field estimation (MFMV) ----

pub(crate) const INVALID_MV: i32 = -1 << 15;
const REFMVS_LIMIT: i32 = (1 << 12) - 1;
const MAX_OFFSET_WIDTH: i32 = 8;
const MAX_OFFSET_HEIGHT: i32 = 0;

/// AV1 Spec Section 7.19: Motion field motion vector storage process.
pub(crate) fn compute_saved_mf_mvs(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    ref_frames: &[[i8; 2]],
    mvs: &[[MotionVector; 2]],
) -> (Vec<i8>, Vec<MotionVector>) {
    let n = ref_frames.len();
    let mut mf_ref = vec![REF_NONE; n];
    let mut mf_mv = vec![MotionVector::ZERO; n];
    for idx in 0..n {
        for list in 0..2 {
            let r = ref_frames[idx][list];
            if r > INTRA_FRAME {
                let ref_idx = hdr.ref_frame_idx[(r - LAST_FRAME) as usize] as usize;
                let dist = get_relative_dist(seq, hdr.ref_order_hints[r as usize], hdr.order_hint);
                let _ = ref_idx;
                if dist < 0 {
                    let mv = mvs[idx][list];
                    if mv.row.abs() <= REFMVS_LIMIT && mv.col.abs() <= REFMVS_LIMIT {
                        mf_ref[idx] = r;
                        mf_mv[idx] = mv;
                    }
                }
            }
        }
    }
    (mf_ref, mf_mv)
}

pub(crate) fn setup_motion_field(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    refs: &RefFrameStore,
    st: &mut FrameState,
) {
    let w8 = hdr.mi_cols >> 1;
    let h8 = hdr.mi_rows >> 1;
    let invalid = MotionVector {
        row: INVALID_MV,
        col: INVALID_MV,
    };
    for dst in 0..NUM_REF_FRAMES {
        st.mf_mvs[dst].fill(invalid);
    }
    if !hdr.use_ref_frame_mvs || !seq.enable_order_hint || w8 == 0 || h8 == 0 {
        return;
    }

    let last_slot_idx = hdr.ref_frame_idx[0] as usize;
    if let Some(last_slot) = refs.slots[last_slot_idx].as_ref() {
        let last_alt_order_hint = last_slot.ref_order_hints[ALTREF_FRAME as usize];
        if last_alt_order_hint != hdr.ref_order_hints[GOLDEN_FRAME as usize] {
            let _ = project(seq, hdr, refs, st, LAST_FRAME, -1, w8, h8);
        }
    }

    let mut ref_stamp = (MFMV_STACK_SIZE as i32) - 2;
    if get_relative_dist(
        seq,
        hdr.ref_order_hints[BWDREF_FRAME as usize],
        hdr.order_hint,
    ) > 0
        && project(seq, hdr, refs, st, BWDREF_FRAME, 1, w8, h8)
    {
        ref_stamp -= 1;
    }

    if get_relative_dist(
        seq,
        hdr.ref_order_hints[ALTREF2_FRAME as usize],
        hdr.order_hint,
    ) > 0
        && project(seq, hdr, refs, st, ALTREF2_FRAME, 1, w8, h8)
    {
        ref_stamp -= 1;
    }

    if get_relative_dist(
        seq,
        hdr.ref_order_hints[ALTREF_FRAME as usize],
        hdr.order_hint,
    ) > 0
        && ref_stamp >= 0
        && project(seq, hdr, refs, st, ALTREF_FRAME, 1, w8, h8)
    {
        ref_stamp -= 1;
    }

    if ref_stamp >= 0 {
        let _ = project(seq, hdr, refs, st, LAST2_FRAME, -1, w8, h8);
    }
}

fn project(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    refs: &RefFrameStore,
    st: &mut FrameState,
    src_ref: i8,
    dst_sign: i32,
    w8: usize,
    h8: usize,
) -> bool {
    let slot_idx = hdr.ref_frame_idx[(src_ref - LAST_FRAME) as usize] as usize;
    let Some(slot) = refs.slots[slot_idx].as_ref() else {
        return false;
    };
    if slot.mi_rows != hdr.mi_rows || slot.mi_cols != hdr.mi_cols {
        return false;
    }
    if slot.frame_type == super::KEY_FRAME || slot.frame_type == super::INTRA_ONLY_FRAME {
        return false;
    }
    let src_oh = hdr.ref_order_hints[src_ref as usize];
    let ref_to_cur = get_relative_dist(seq, src_oh, hdr.order_hint);

    for y8 in 0..h8 {
        for x8 in 0..w8 {
            let row = 2 * y8 + 1;
            let col = 2 * x8 + 1;
            let sidx = row * slot.mi_cols + col;
            if sidx >= slot.saved_ref_frames.len() || sidx >= slot.saved_mvs.len() {
                continue;
            }
            let sref = slot.saved_ref_frames[sidx];
            if sref <= INTRA_FRAME || (sref as usize) >= NUM_REF_FRAMES {
                continue;
            }
            let ref_offset = get_relative_dist(seq, src_oh, slot.ref_order_hints[sref as usize]);
            let pos_valid = ref_to_cur.abs() <= MAX_FRAME_DISTANCE
                && ref_offset.abs() <= MAX_FRAME_DISTANCE
                && ref_offset > 0;
            if !pos_valid {
                continue;
            }
            let mv = slot.saved_mvs[sidx];
            let proj_mv = get_mv_projection(mv, ref_to_cur * dst_sign, ref_offset);
            let Some((pos_y8, pos_x8)) = get_block_position(
                x8 as i32, y8 as i32, dst_sign, proj_mv, w8 as i32, h8 as i32,
            ) else {
                continue;
            };
            let pidx = (pos_y8 as usize) * w8 + (pos_x8 as usize);
            for dst in (LAST_FRAME as usize)..=(ALTREF_FRAME as usize) {
                let ref_to_dst = get_relative_dist(seq, hdr.order_hint, hdr.ref_order_hints[dst]);
                st.mf_mvs[dst][pidx] = get_mv_projection(mv, ref_to_dst, ref_offset);
            }
        }
    }
    true
}

#[inline]
pub(crate) fn get_mv_projection(
    mv: MotionVector,
    numerator: i32,
    denominator: i32,
) -> MotionVector {
    let clipped_den = denominator.abs().clamp(1, MAX_FRAME_DISTANCE) as usize;
    let clipped_num = clip3(-MAX_FRAME_DISTANCE, MAX_FRAME_DISTANCE, numerator);
    let scaled = i32::from(div_mult(clipped_den)) * clipped_num;
    let row = clip3(-16383, 16383, round2_signed(mv.row * scaled, 14));
    let col = clip3(-16383, 16383, round2_signed(mv.col * scaled, 14));
    MotionVector { row, col }
}

#[inline]
fn div_mult(d: usize) -> i16 {
    const DIV_MULT: [i16; 32] = [
        0, 16384, 8192, 5461, 4096, 3276, 2730, 2340, 2048, 1820, 1638, 1489, 1365, 1260, 1170,
        1092, 1024, 963, 910, 862, 819, 780, 744, 712, 682, 655, 630, 606, 585, 564, 546, 528,
    ];
    DIV_MULT[d.min(31)]
}

#[inline]
fn get_block_position(
    x8: i32,
    y8: i32,
    dst_sign: i32,
    proj_mv: MotionVector,
    w8: i32,
    h8: i32,
) -> Option<(i32, i32)> {
    let project_axis = |mut v8: i32, delta: i32, max8: i32, max_off8: i32| -> Option<i32> {
        let base8 = (v8 >> 3) << 3;
        let offset8 = if delta >= 0 {
            delta >> 6
        } else {
            -((-delta) >> 6)
        };
        v8 += dst_sign * offset8;
        if v8 < 0 || v8 >= max8 || v8 < base8 - max_off8 || v8 >= base8 + 8 + max_off8 {
            None
        } else {
            Some(v8)
        }
    };
    let pos_y8 = project_axis(y8, proj_mv.row, h8, MAX_OFFSET_HEIGHT)?;
    let pos_x8 = project_axis(x8, proj_mv.col, w8, MAX_OFFSET_WIDTH)?;
    Some((pos_y8, pos_x8))
}

// ---- Section 7.10.2 find_mv_stack ----

#[derive(Clone, Default)]
pub(crate) struct MvStack {
    pub(crate) found_match: bool,
    pub(crate) num_mv_found: usize,
    pub(crate) ref_mv_stack: [[MotionVector; 2]; MAX_MV_STACK],
    pub(crate) weight_stack: [i32; MAX_MV_STACK],
    pub(crate) ref_mv_context: usize,
    pub(crate) new_mv_context: usize,
    pub(crate) zero_mv_context: usize,
    pub(crate) drl_ctx_stack: [usize; MAX_MV_STACK],
    pub(crate) global_mvs: [MotionVector; 2],
    pub(crate) num_new_mv: usize,
    pub(crate) num_same_ref_mv: usize,
    pub(crate) found_new_mv: bool,
    pub(crate) found_ref_match: bool,
}

fn setup_global_mv(
    hdr: &Av1FrameHeader,
    mi_row: usize,
    mi_col: usize,
    mi_size: usize,
    ref_frame: i8,
) -> MotionVector {
    if ref_frame <= INTRA_FRAME {
        return MotionVector::ZERO;
    }
    let gm = &hdr.gm_params[ref_frame as usize];
    if gm.gm_type == GM_IDENTITY {
        return MotionVector::ZERO;
    }
    let bw = NUM_4X4_W[mi_size] as i32 * 4;
    let bh = NUM_4X4_H[mi_size] as i32 * 4;
    let (r, c) = if gm.gm_type == GM_TRANSLATION {
        (
            gm.params[1] >> (WARPEDMODEL_PREC_BITS - 3),
            gm.params[0] >> (WARPEDMODEL_PREC_BITS - 3),
        )
    } else {
        let x = mi_col as i32 * 4 + bw / 2 - 1;
        let y = mi_row as i32 * 4 + bh / 2 - 1;
        let xc = (i64::from(gm.params[2]) - (1i64 << WARPEDMODEL_PREC_BITS)) * i64::from(x)
            + i64::from(gm.params[3]) * i64::from(y)
            + i64::from(gm.params[0]);
        let yc = i64::from(gm.params[4]) * i64::from(x)
            + (i64::from(gm.params[5]) - (1i64 << WARPEDMODEL_PREC_BITS)) * i64::from(y)
            + i64::from(gm.params[1]);
        if hdr.allow_high_precision_mv {
            (
                round2_signed_i64(yc, WARPEDMODEL_PREC_BITS - 3) as i32,
                round2_signed_i64(xc, WARPEDMODEL_PREC_BITS - 3) as i32,
            )
        } else {
            (
                (round2_signed_i64(yc, WARPEDMODEL_PREC_BITS - 2) as i32) * 2,
                (round2_signed_i64(xc, WARPEDMODEL_PREC_BITS - 2) as i32) * 2,
            )
        }
    };
    let mut mv = MotionVector { row: r, col: c };
    lower_mv_precision(&mut mv, hdr.allow_high_precision_mv, hdr.force_integer_mv);
    mv
}

#[inline]
pub(crate) fn lower_mv_precision(mv: &mut MotionVector, allow_hp: bool, force_int: bool) {
    if force_int {
        for comp in [&mut mv.row, &mut mv.col] {
            let a = (comp.abs() + 3) & !7;
            *comp = if *comp < 0 { -a } else { a };
        }
    } else if !allow_hp {
        for comp in [&mut mv.row, &mut mv.col] {
            if (*comp & 1) != 0 {
                if *comp > 0 {
                    *comp -= 1;
                } else {
                    *comp += 1;
                }
            }
        }
    }
}

#[inline]
pub(crate) fn clamp_mv_row(hdr: &Av1FrameHeader, mi_row: usize, bh4: usize, mv_row: i32) -> i32 {
    let bh = (bh4 * 4) as i32;
    let mb_to_top = -((mi_row * 4) as i32 + MV_BORDER + bh) * 8;
    let mb_to_bot = ((hdr.mi_rows * 4) as i32 - (mi_row * 4) as i32 + MV_BORDER) * 8;
    clip3(mb_to_top, mb_to_bot, mv_row)
}

#[inline]
pub(crate) fn clamp_mv_col(hdr: &Av1FrameHeader, mi_col: usize, bw4: usize, mv_col: i32) -> i32 {
    let bw = (bw4 * 4) as i32;
    let mb_to_left = -((mi_col * 4) as i32 + MV_BORDER + bw) * 8;
    let mb_to_right = ((hdr.mi_cols * 4) as i32 - (mi_col * 4) as i32 + MV_BORDER) * 8;
    clip3(mb_to_left, mb_to_right, mv_col)
}

fn check_sb_border(mi_row: usize, mi_col: usize, row_offset: isize, col_offset: isize) -> bool {
    let r = mi_row as isize & 15;
    let c = mi_col as isize & 15;
    let nr = r + row_offset;
    let nc = c + col_offset;
    (0..16).contains(&nr) && (0..16).contains(&nc)
}

pub(crate) fn find_mv_stack(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &TileCtx,
    is_compound: bool,
) -> MvStack {
    let mut stack = MvStack::default();
    let ref0 = tctx.ref_frame[0];
    let ref1 = if is_compound {
        tctx.ref_frame[1]
    } else {
        REF_NONE
    };
    stack.global_mvs[0] = setup_global_mv(hdr, tctx.mi_row, tctx.mi_col, tctx.mi_size, ref0);
    stack.global_mvs[1] = if is_compound {
        setup_global_mv(hdr, tctx.mi_row, tctx.mi_col, tctx.mi_size, ref1)
    } else {
        MotionVector::ZERO
    };

    let bw4 = NUM_4X4_W[tctx.mi_size];
    let bh4 = NUM_4X4_H[tctx.mi_size];
    let bs = bw4.max(bh4);
    let has_tr = has_top_right(seq, hdr, tctx, tctx.mi_row, tctx.mi_col, bw4, bh4);

    let mut found_match_new = false;

    // 1. Scan nearest row & col (deltaRow = -1, deltaCol = -1) per Section 7.10.2
    let mut above_total = 0usize;
    let mut left_total = 0usize;
    let mut dummy_close = 0usize;
    stack.found_match = false;
    scan_row(
        seq,
        hdr,
        st,
        tctx,
        ref0,
        ref1,
        is_compound,
        -1,
        1,
        &mut stack,
        &mut found_match_new,
        &mut dummy_close,
        &mut above_total,
    );
    let mut found_above_match = usize::from(stack.found_match);
    stack.found_match = false;
    scan_col(
        seq,
        hdr,
        st,
        tctx,
        ref0,
        ref1,
        is_compound,
        -1,
        1,
        &mut stack,
        &mut found_match_new,
        &mut dummy_close,
        &mut left_total,
    );
    let mut found_left_match = usize::from(stack.found_match);
    let above_count = stack.num_mv_found;
    let _ = (above_total, left_total);

    if bs <= 16 && has_tr {
        stack.found_match = false;
        let mut tr_total = 0usize;
        scan_point(
            seq,
            hdr,
            st,
            tctx,
            ref0,
            ref1,
            is_compound,
            -1,
            bw4 as isize,
            4,
            &mut stack,
            &mut found_match_new,
            &mut dummy_close,
            &mut tr_total,
        );
        if stack.found_match {
            found_above_match = 1;
        }
    }
    let close_matches = found_above_match + found_left_match;
    let num_nearest = stack.num_mv_found;
    let num_new = usize::from(found_match_new);

    // AV1 Spec Section 7.10.2: sort nearest candidates & add REF_CAT_LEVEL (640) bonus!
    for i in 0..num_nearest {
        stack.weight_stack[i] += 640;
    }

    // 2. Temporal scan (Section 7.10.2.6)
    let mut found_temporal = false;
    stack.zero_mv_context = 0;
    if hdr.use_ref_frame_mvs {
        let pre_temp = stack.num_mv_found;
        temporal_scan(seq, hdr, st, tctx, ref0, ref1, is_compound, &mut stack);
        found_temporal = stack.num_mv_found > pre_temp;
    }

    // 3. Outer row/col scans (Section 7.10.2.1: (-1,-1), row -3, col -3, row -5 if bh4>1, col -5 if bw4>1)
    let mut dummy_new = false;
    let mut dummy_t = 0usize;
    stack.found_match = false;
    scan_point(
        seq,
        hdr,
        st,
        tctx,
        ref0,
        ref1,
        is_compound,
        -1,
        -1,
        4,
        &mut stack,
        &mut dummy_new,
        &mut dummy_close,
        &mut dummy_t,
    );
    if stack.found_match {
        found_above_match = 1;
    }
    stack.found_match = false;
    scan_row(
        seq,
        hdr,
        st,
        tctx,
        ref0,
        ref1,
        is_compound,
        -3,
        0,
        &mut stack,
        &mut dummy_new,
        &mut dummy_close,
        &mut dummy_t,
    );
    if stack.found_match {
        found_above_match = 1;
    }
    stack.found_match = false;
    scan_col(
        seq,
        hdr,
        st,
        tctx,
        ref0,
        ref1,
        is_compound,
        -3,
        0,
        &mut stack,
        &mut dummy_new,
        &mut dummy_close,
        &mut dummy_t,
    );
    if stack.found_match {
        found_left_match = 1;
    }
    if bh4 > 1 {
        stack.found_match = false;
        scan_row(
            seq,
            hdr,
            st,
            tctx,
            ref0,
            ref1,
            is_compound,
            -5,
            0,
            &mut stack,
            &mut dummy_new,
            &mut dummy_close,
            &mut dummy_t,
        );
        if stack.found_match {
            found_above_match = 1;
        }
    }
    if bw4 > 1 {
        stack.found_match = false;
        scan_col(
            seq,
            hdr,
            st,
            tctx,
            ref0,
            ref1,
            is_compound,
            -5,
            0,
            &mut stack,
            &mut dummy_new,
            &mut dummy_close,
            &mut dummy_t,
        );
        if stack.found_match {
            found_left_match = 1;
        }
    }
    let total_matches = found_above_match + found_left_match;
    let _ = (found_temporal, above_count);

    // 4. Stable sort nearest [0..num_nearest] and non-nearest [num_nearest..n] (Section 7.10.2.11)
    let sort_stack_stable = |stck: &mut MvStack, start: usize, mut end: usize| {
        while end > start {
            let mut new_end = start;
            for idx in (start + 1)..end {
                if stck.weight_stack[idx - 1] < stck.weight_stack[idx] {
                    stck.weight_stack.swap(idx - 1, idx);
                    stck.ref_mv_stack.swap(idx - 1, idx);
                    new_end = idx;
                }
            }
            end = new_end;
        }
    };
    sort_stack_stable(&mut stack, 0, num_nearest);
    let n = stack.num_mv_found;
    sort_stack_stable(&mut stack, num_nearest, n);

    // 5. Extra search (Section 7.10.2.13)
    if stack.num_mv_found < 2 {
        extra_search(seq, hdr, st, tctx, ref0, ref1, is_compound, &mut stack);
    }

    // 6. Compute contexts (Section 7.10.2.14)
    let cm = close_matches.min(2);
    let tm = total_matches.min(2);
    let (new_mv_ctx, ref_mv_ctx_base) = if cm == 0 {
        (tm.min(1), tm)
    } else if cm == 1 {
        (3 - num_new, 2 + tm)
    } else {
        (5 - num_new, 5)
    };
    let zero_mv_ctx = stack.zero_mv_context;

    // 7. Clamp & lower precision on stack entries, build DRL context
    for i in 0..stack.num_mv_found {
        let w0 = stack.weight_stack[i];
        let mut z = 0usize;
        if i + 1 < stack.num_mv_found {
            let w1 = stack.weight_stack[i + 1];
            if w0 >= 640 {
                if w1 < 640 {
                    z = 1;
                }
            } else {
                z = 2;
            }
        }
        stack.drl_ctx_stack[i] = z;
    }
    for i in 0..stack.num_mv_found {
        lower_mv_precision(
            &mut stack.ref_mv_stack[i][0],
            hdr.allow_high_precision_mv,
            hdr.force_integer_mv,
        );
        stack.ref_mv_stack[i][0].row =
            clamp_mv_row(hdr, tctx.mi_row, bh4, stack.ref_mv_stack[i][0].row);
        stack.ref_mv_stack[i][0].col =
            clamp_mv_col(hdr, tctx.mi_col, bw4, stack.ref_mv_stack[i][0].col);
        if is_compound {
            lower_mv_precision(
                &mut stack.ref_mv_stack[i][1],
                hdr.allow_high_precision_mv,
                hdr.force_integer_mv,
            );
            stack.ref_mv_stack[i][1].row =
                clamp_mv_row(hdr, tctx.mi_row, bh4, stack.ref_mv_stack[i][1].row);
            stack.ref_mv_stack[i][1].col =
                clamp_mv_col(hdr, tctx.mi_col, bw4, stack.ref_mv_stack[i][1].col);
        }
    }

    stack.ref_mv_context = ref_mv_ctx_base;
    stack.new_mv_context = new_mv_ctx;
    stack.zero_mv_context = zero_mv_ctx;
    stack.found_new_mv = found_match_new;
    stack.found_ref_match = total_matches > 0;
    stack
}

fn has_top_right(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    tctx: &TileCtx,
    mi_row: usize,
    mi_col: usize,
    bw4: usize,
    bh4: usize,
) -> bool {
    let sb_size = if seq.use_128x128_superblock { 32 } else { 16 };
    let sb_mask = sb_size - 1;
    let in_col = mi_col + bw4 < tctx.mi_col_end && mi_col + bw4 < hdr.mi_cols;
    if !in_col || mi_row <= tctx.mi_row_start {
        return false;
    }
    let part_horz_ok = ((mi_row & sb_mask) == 0) || ((mi_col + bw4) & sb_mask != 0);
    let _ = bh4;
    part_horz_ok
}

fn is_inside_tile(tctx: &TileCtx, hdr: &Av1FrameHeader, r: isize, c: isize) -> bool {
    r >= tctx.mi_row_start as isize
        && r < tctx.mi_row_end as isize
        && r < hdr.mi_rows as isize
        && c >= tctx.mi_col_start as isize
        && c < tctx.mi_col_end as isize
        && c < hdr.mi_cols as isize
}

fn scan_row(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &TileCtx,
    ref0: i8,
    ref1: i8,
    is_compound: bool,
    delta_row: isize,
    is_nearest: i32,
    stack: &mut MvStack,
    found_new_mv: &mut bool,
    close_matches: &mut usize,
    total_matches: &mut usize,
) {
    let bw4 = NUM_4X4_W[tctx.mi_size];
    let end4 = bw4.min(hdr.mi_cols.saturating_sub(tctx.mi_col)).min(16);
    let mut delta_col = 0isize;
    let use_step16 = bw4 >= 16;
    let mut adj_dr = delta_row;
    if delta_row.abs() > 1 {
        adj_dr += (tctx.mi_row & 1) as isize;
        delta_col = 1 - (tctx.mi_col & 1) as isize;
    }
    let r = tctx.mi_row as isize + adj_dr;
    let mut i = 0usize;
    while i < end4 {
        let cc = tctx.mi_col as isize + delta_col + i as isize;
        if !is_inside_tile(tctx, hdr, r, cc) {
            break;
        }
        let idx = st.mi_idx(r as usize, cc as usize);
        let mut len = bw4.min(NUM_4X4_W[st.mi_sizes[idx] as usize]);
        if adj_dr.abs() > 1 {
            len = len.max(2);
        }
        if use_step16 {
            len = len.max(4);
        }
        let weight = len as i32 * 2;
        add_ref_mv_candidate(
            seq,
            hdr,
            st,
            idx,
            ref0,
            ref1,
            is_compound,
            weight,
            is_nearest != 0,
            stack,
            found_new_mv,
            close_matches,
            total_matches,
        );
        i += len;
    }
}

fn scan_col(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &TileCtx,
    ref0: i8,
    ref1: i8,
    is_compound: bool,
    delta_col: isize,
    is_nearest: i32,
    stack: &mut MvStack,
    found_new_mv: &mut bool,
    close_matches: &mut usize,
    total_matches: &mut usize,
) {
    let bh4 = NUM_4X4_H[tctx.mi_size];
    let end4 = bh4.min(hdr.mi_rows.saturating_sub(tctx.mi_row)).min(16);
    let mut delta_row = 0isize;
    let use_step16 = bh4 >= 16;
    let mut adj_dc = delta_col;
    if delta_col.abs() > 1 {
        delta_row = 1 - (tctx.mi_row & 1) as isize;
        adj_dc += (tctx.mi_col & 1) as isize;
    }
    let c = tctx.mi_col as isize + adj_dc;
    let mut i = 0usize;
    while i < end4 {
        let rr = tctx.mi_row as isize + delta_row + i as isize;
        if !is_inside_tile(tctx, hdr, rr, c) {
            break;
        }
        let idx = st.mi_idx(rr as usize, c as usize);
        let mut len = bh4.min(NUM_4X4_H[st.mi_sizes[idx] as usize]);
        if adj_dc.abs() > 1 {
            len = len.max(2);
        }
        if use_step16 {
            len = len.max(4);
        }
        let weight = len as i32 * 2;
        add_ref_mv_candidate(
            seq,
            hdr,
            st,
            idx,
            ref0,
            ref1,
            is_compound,
            weight,
            is_nearest != 0,
            stack,
            found_new_mv,
            close_matches,
            total_matches,
        );
        i += len;
    }
}

fn scan_point(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &TileCtx,
    ref0: i8,
    ref1: i8,
    is_compound: bool,
    delta_row: isize,
    delta_col: isize,
    weight: i32,
    stack: &mut MvStack,
    found_new_mv: &mut bool,
    close_matches: &mut usize,
    total_matches: &mut usize,
) {
    let r = tctx.mi_row as isize + delta_row;
    let c = tctx.mi_col as isize + delta_col;
    if !is_inside_tile(tctx, hdr, r, c) {
        return;
    }
    let idx = st.mi_idx(r as usize, c as usize);
    add_ref_mv_candidate(
        seq,
        hdr,
        st,
        idx,
        ref0,
        ref1,
        is_compound,
        weight,
        false,
        stack,
        found_new_mv,
        close_matches,
        total_matches,
    );
}

fn temporal_scan(
    _seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &TileCtx,
    ref0: i8,
    ref1: i8,
    is_compound: bool,
    stack: &mut MvStack,
) {
    let bw4 = NUM_4X4_W[tctx.mi_size];
    let bh4 = NUM_4X4_H[tctx.mi_size];
    let step_w4 = if bw4 >= 16 { 4 } else { 2 };
    let step_h4 = if bh4 >= 16 { 4 } else { 2 };
    let mut delta_row = 0usize;
    while delta_row < bh4.min(16) {
        let mut delta_col = 0usize;
        while delta_col < bw4.min(16) {
            add_tpl_ref_mv(
                hdr,
                st,
                tctx,
                delta_row as isize,
                delta_col as isize,
                ref0,
                ref1,
                is_compound,
                stack,
            );
            delta_col += step_w4;
        }
        delta_row += step_h4;
    }
    let allow_extension = (2..16).contains(&bh4) && (2..16).contains(&bw4);
    if allow_extension {
        let tpl_sample_pos: [(isize, isize); 3] = [
            (bh4 as isize, -2),
            (bh4 as isize, bw4 as isize),
            (bh4 as isize - 2, bw4 as isize),
        ];
        for (dr, dc) in tpl_sample_pos {
            let row = (tctx.mi_row & 15) as isize + dr;
            let col = (tctx.mi_col & 15) as isize + dc;
            if (0..16).contains(&row) && (0..16).contains(&col) {
                add_tpl_ref_mv(hdr, st, tctx, dr, dc, ref0, ref1, is_compound, stack);
            }
        }
    }
}

fn add_tpl_ref_mv(
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &TileCtx,
    delta_row: isize,
    delta_col: isize,
    ref0: i8,
    ref1: i8,
    is_compound: bool,
    stack: &mut MvStack,
) {
    let mv_row = (tctx.mi_row as isize + delta_row) | 1;
    let mv_col = (tctx.mi_col as isize + delta_col) | 1;
    if !is_inside_tile(tctx, hdr, mv_row, mv_col) {
        return;
    }
    let x8 = (mv_col as usize) >> 1;
    let y8 = (mv_row as usize) >> 1;
    let w8 = hdr.mi_cols >> 1;
    let h8 = hdr.mi_rows >> 1;
    if y8 >= h8 || x8 >= w8 {
        return;
    }
    let idx = y8 * w8 + x8;
    if delta_row == 0 && delta_col == 0 {
        stack.zero_mv_context = 1;
    }
    if !is_compound {
        let mut cand_mv = st.mf_mvs[ref0 as usize][idx];
        if cand_mv.row == INVALID_MV {
            return;
        }
        lower_mv_precision(
            &mut cand_mv,
            hdr.allow_high_precision_mv,
            hdr.force_integer_mv,
        );
        if delta_row == 0 && delta_col == 0 {
            if (cand_mv.row - stack.global_mvs[0].row).abs() >= 16
                || (cand_mv.col - stack.global_mvs[0].col).abs() >= 16
            {
                stack.zero_mv_context = 1;
            } else {
                stack.zero_mv_context = 0;
            }
        }
        search_stack_single(cand_mv, 2, stack);
    } else {
        let mut cand_mv0 = st.mf_mvs[ref0 as usize][idx];
        if cand_mv0.row == INVALID_MV {
            return;
        }
        let mut cand_mv1 = st.mf_mvs[ref1 as usize][idx];
        if cand_mv1.row == INVALID_MV {
            return;
        }
        lower_mv_precision(
            &mut cand_mv0,
            hdr.allow_high_precision_mv,
            hdr.force_integer_mv,
        );
        lower_mv_precision(
            &mut cand_mv1,
            hdr.allow_high_precision_mv,
            hdr.force_integer_mv,
        );
        if delta_row == 0 && delta_col == 0 {
            if (cand_mv0.row - stack.global_mvs[0].row).abs() >= 16
                || (cand_mv0.col - stack.global_mvs[0].col).abs() >= 16
                || (cand_mv1.row - stack.global_mvs[1].row).abs() >= 16
                || (cand_mv1.col - stack.global_mvs[1].col).abs() >= 16
            {
                stack.zero_mv_context = 1;
            } else {
                stack.zero_mv_context = 0;
            }
        }
        search_stack_compound(cand_mv0, cand_mv1, 2, stack);
    }
}

fn add_ref_mv_candidate(
    _seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &FrameState,
    idx: usize,
    ref0: i8,
    ref1: i8,
    is_compound: bool,
    weight: i32,
    is_nearest: bool,
    stack: &mut MvStack,
    found_new_mv: &mut bool,
    close_matches: &mut usize,
    total_matches: &mut usize,
) {
    if !st.is_inters[idx] {
        return;
    }
    let nb_ref0 = st.ref_frames[idx][0];
    let nb_ref1 = st.ref_frames[idx][1];
    let nb_mode = st.y_modes[idx];
    let nb_size = st.mi_sizes[idx] as usize;
    let large = NUM_4X4_W[nb_size].min(NUM_4X4_H[nb_size]) >= 2;
    if is_compound {
        if nb_ref0 == ref0 && nb_ref1 == ref1 {
            stack.found_match = true;
            *total_matches += 1;
            if has_newmv(nb_mode) {
                *found_new_mv = true;
            }
            if is_nearest {
                *close_matches += 1;
            }
            let mut mv0 = st.mvs[idx][0];
            let mut mv1 = st.mvs[idx][1];
            if nb_mode == GLOBAL_GLOBALMV {
                if hdr.gm_params[ref0 as usize].gm_type > GM_TRANSLATION {
                    mv0 = stack.global_mvs[0];
                }
                if hdr.gm_params[ref1 as usize].gm_type > GM_TRANSLATION {
                    mv1 = stack.global_mvs[1];
                }
            }
            lower_mv_precision(&mut mv0, hdr.allow_high_precision_mv, hdr.force_integer_mv);
            lower_mv_precision(&mut mv1, hdr.allow_high_precision_mv, hdr.force_integer_mv);
            search_stack_compound(mv0, mv1, weight, stack);
        }
    } else {
        for slot in 0..2 {
            let nr = st.ref_frames[idx][slot];
            if nr == ref0 {
                stack.found_match = true;
                *total_matches += 1;
                if has_newmv(nb_mode) {
                    *found_new_mv = true;
                }
                if is_nearest {
                    *close_matches += 1;
                }
                let mut mv0 = if (nb_mode == GLOBALMV || nb_mode == GLOBAL_GLOBALMV)
                    && hdr.gm_params[ref0 as usize].gm_type > GM_TRANSLATION
                    && large
                {
                    stack.global_mvs[0]
                } else {
                    st.mvs[idx][slot]
                };
                lower_mv_precision(&mut mv0, hdr.allow_high_precision_mv, hdr.force_integer_mv);
                search_stack_single(mv0, weight, stack);
            }
        }
    }
}

fn search_stack_single(mv: MotionVector, weight: i32, stack: &mut MvStack) {
    for i in 0..stack.num_mv_found {
        if stack.ref_mv_stack[i][0] == mv {
            stack.weight_stack[i] += weight;
            return;
        }
    }
    if stack.num_mv_found < MAX_MV_STACK {
        let i = stack.num_mv_found;
        stack.ref_mv_stack[i][0] = mv;
        stack.weight_stack[i] = weight;
        stack.num_mv_found += 1;
    }
}

fn search_stack_compound(mv0: MotionVector, mv1: MotionVector, weight: i32, stack: &mut MvStack) {
    for i in 0..stack.num_mv_found {
        if stack.ref_mv_stack[i][0] == mv0 && stack.ref_mv_stack[i][1] == mv1 {
            stack.weight_stack[i] += weight;
            return;
        }
    }
    if stack.num_mv_found < MAX_MV_STACK {
        let i = stack.num_mv_found;
        stack.ref_mv_stack[i][0] = mv0;
        stack.ref_mv_stack[i][1] = mv1;
        stack.weight_stack[i] = weight;
        stack.num_mv_found += 1;
    }
}

fn extra_search(
    _seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &TileCtx,
    ref0: i8,
    ref1: i8,
    is_compound: bool,
    stack: &mut MvStack,
) {
    let w4 = NUM_4X4_W[tctx.mi_size]
        .min(16)
        .min(hdr.mi_cols.saturating_sub(tctx.mi_col));
    let h4 = NUM_4X4_H[tctx.mi_size]
        .min(16)
        .min(hdr.mi_rows.saturating_sub(tctx.mi_row));
    let num4x4 = w4.min(h4);

    let mut ref_id_mvs = [[MotionVector::ZERO; 2]; 2];
    let mut ref_diff_mvs = [[MotionVector::ZERO; 2]; 2];
    let mut ref_id_count = [0usize; 2];
    let mut ref_diff_count = [0usize; 2];
    let target_refs = [ref0, ref1];

    for pass in 0..2 {
        let mut idx = 0usize;
        while idx < num4x4 && stack.num_mv_found < 2 {
            let (mv_row, mv_col) = if pass == 0 {
                (
                    tctx.mi_row as isize - 1,
                    tctx.mi_col as isize + idx as isize,
                )
            } else {
                (
                    tctx.mi_row as isize + idx as isize,
                    tctx.mi_col as isize - 1,
                )
            };
            if !is_inside_tile(tctx, hdr, mv_row, mv_col) {
                break;
            }
            let r = mv_row as usize;
            let c = mv_col as usize;
            let mi_idx = st.mi_idx(r, c);
            if is_compound {
                for cand_list in 0..2 {
                    let cand_ref = st.ref_frames[mi_idx][cand_list];
                    if cand_ref > INTRA_FRAME {
                        for list in 0..2 {
                            let mut cand_mv = st.mvs[mi_idx][cand_list];
                            if cand_ref == target_refs[list] && ref_id_count[list] < 2 {
                                ref_id_mvs[list][ref_id_count[list]] = cand_mv;
                                ref_id_count[list] += 1;
                            } else if ref_diff_count[list] < 2 {
                                if hdr.ref_frame_sign_bias[cand_ref as usize]
                                    != hdr.ref_frame_sign_bias[target_refs[list] as usize]
                                {
                                    cand_mv.row = -cand_mv.row;
                                    cand_mv.col = -cand_mv.col;
                                }
                                ref_diff_mvs[list][ref_diff_count[list]] = cand_mv;
                                ref_diff_count[list] += 1;
                            }
                        }
                    }
                }
            } else {
                for cand_list in 0..2 {
                    if stack.num_mv_found >= 2 {
                        break;
                    }
                    let cand_ref = st.ref_frames[mi_idx][cand_list];
                    if cand_ref > INTRA_FRAME {
                        let mut cand_mv = st.mvs[mi_idx][cand_list];
                        if hdr.ref_frame_sign_bias[cand_ref as usize]
                            != hdr.ref_frame_sign_bias[ref0 as usize]
                        {
                            cand_mv.row = -cand_mv.row;
                            cand_mv.col = -cand_mv.col;
                        }
                        let mut found = false;
                        for k in 0..stack.num_mv_found {
                            if stack.ref_mv_stack[k][0] == cand_mv {
                                found = true;
                                break;
                            }
                        }
                        if !found {
                            let pos = stack.num_mv_found;
                            stack.ref_mv_stack[pos][0] = cand_mv;
                            stack.weight_stack[pos] = 2;
                            stack.num_mv_found += 1;
                        }
                    }
                }
            }
            let nb_sz = st.mi_sizes[mi_idx] as usize;
            idx += if pass == 0 {
                NUM_4X4_W[nb_sz].max(1)
            } else {
                NUM_4X4_H[nb_sz].max(1)
            };
        }
    }

    if is_compound {
        let mut combined_mvs = [[MotionVector::ZERO; 2]; 2];
        for list in 0..2 {
            let mut comp_count = 0usize;
            for i in 0..ref_id_count[list] {
                if comp_count < 2 {
                    combined_mvs[comp_count][list] = ref_id_mvs[list][i];
                    comp_count += 1;
                }
            }
            for i in 0..ref_diff_count[list] {
                if comp_count < 2 {
                    combined_mvs[comp_count][list] = ref_diff_mvs[list][i];
                    comp_count += 1;
                }
            }
            while comp_count < 2 {
                combined_mvs[comp_count][list] = stack.global_mvs[list];
                comp_count += 1;
            }
        }
        if stack.num_mv_found == 1 {
            let pick = if combined_mvs[0][0] == stack.ref_mv_stack[0][0]
                && combined_mvs[0][1] == stack.ref_mv_stack[0][1]
            {
                1
            } else {
                0
            };
            stack.ref_mv_stack[1] = combined_mvs[pick];
            stack.weight_stack[1] = 2;
            stack.num_mv_found = 2;
        } else {
            for i in 0..2 {
                let pos = stack.num_mv_found;
                if pos < MAX_MV_STACK {
                    stack.ref_mv_stack[pos] = combined_mvs[i];
                    stack.weight_stack[pos] = 2;
                    stack.num_mv_found += 1;
                }
            }
        }
    } else {
        // AV1 Spec Section 7.10.2.12: for single prediction, do NOT increment num_mv_found!
        for i in stack.num_mv_found..2 {
            stack.ref_mv_stack[i][0] = stack.global_mvs[0];
        }
    }
}

// ---- Sections 5.11.10-5.11.29 Inter mode info syntax ----

pub(crate) fn read_inter_segment_id(
    hdr: &Av1FrameHeader,
    st: &mut FrameState,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    pre_skip: bool,
) {
    if !hdr.seg_enabled {
        tctx.segment_id = 0;
        return;
    }
    let predicted = get_predicted_segment_id(hdr, st, tctx);
    if !hdr.seg_update_map {
        tctx.segment_id = predicted;
        return;
    }
    if pre_skip && !hdr.seg_id_pre_skip {
        tctx.segment_id = 0;
        return;
    }
    if !pre_skip && tctx.skip {
        let bw4 = NUM_4X4_W[tctx.mi_size];
        let bh4 = NUM_4X4_H[tctx.mi_size];
        for i in 0..bw4 {
            if tctx.mi_col + i < st.above_seg_pred_ctx.len() {
                st.above_seg_pred_ctx[tctx.mi_col + i] = false;
            }
        }
        for i in 0..bh4 {
            if tctx.mi_row + i < st.left_seg_pred_ctx.len() {
                st.left_seg_pred_ctx[tctx.mi_row + i] = false;
            }
        }
        tctx.seg_id_predicted = false;
        tctx.segment_id = predicted;
        return;
    }
    if hdr.seg_temporal_update {
        let ctx = get_seg_pred_ctx(st, tctx);
        let pred_flag = sym.read_symbol(&mut cdfs.segment_id_predicted[ctx]) != 0;
        tctx.seg_id_predicted = pred_flag;
        if pred_flag {
            tctx.segment_id = predicted;
        } else {
            tctx.segment_id = read_inter_seg_id_sym(hdr, st, tctx, sym, cdfs);
        }
    } else {
        tctx.segment_id = read_inter_seg_id_sym(hdr, st, tctx, sym, cdfs);
    }
}

fn get_predicted_segment_id(hdr: &Av1FrameHeader, st: &FrameState, tctx: &TileCtx) -> usize {
    if !hdr.seg_enabled || st.prev_segment_ids.is_empty() {
        return 0;
    }
    let bw4 = NUM_4X4_W[tctx.mi_size];
    let bh4 = NUM_4X4_H[tctx.mi_size];
    let mut min_id = 7usize;
    for r in tctx.mi_row..(tctx.mi_row + bh4).min(hdr.mi_rows) {
        for c in tctx.mi_col..(tctx.mi_col + bw4).min(hdr.mi_cols) {
            min_id = min_id.min(st.prev_segment_ids[st.mi_idx(r, c)] as usize);
        }
    }
    min_id
}

fn get_seg_pred_ctx(st: &FrameState, tctx: &TileCtx) -> usize {
    let a = if tctx.avail_u {
        usize::from(st.above_seg_pred_ctx[tctx.mi_col])
    } else {
        0
    };
    let l = if tctx.avail_l {
        usize::from(st.left_seg_pred_ctx[tctx.mi_row])
    } else {
        0
    };
    a + l
}

fn read_inter_seg_id_sym(
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
) -> usize {
    let prev_ul = if tctx.avail_u && tctx.avail_l {
        st.segment_ids[st.mi_idx(tctx.mi_row - 1, tctx.mi_col - 1)] as usize
    } else {
        0
    };
    let prev_u = if tctx.avail_u {
        st.segment_ids[st.mi_idx(tctx.mi_row - 1, tctx.mi_col)] as usize
    } else {
        0
    };
    let prev_l = if tctx.avail_l {
        st.segment_ids[st.mi_idx(tctx.mi_row, tctx.mi_col - 1)] as usize
    } else {
        0
    };
    let ctx = if tctx.avail_u && tctx.avail_l {
        if prev_ul == prev_u && prev_ul == prev_l {
            2
        } else if prev_ul == prev_u || prev_ul == prev_l || prev_u == prev_l {
            1
        } else {
            0
        }
    } else {
        0
    };
    let id = sym.read_symbol(&mut cdfs.segment_id[ctx]);
    if id > hdr.last_active_seg_id {
        0
    } else {
        id
    }
}

pub(crate) fn read_skip_mode(
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
) -> bool {
    let seg_id = tctx.segment_id;
    let seg_ref = hdr.seg_enabled && hdr.seg_feature_enabled[seg_id][SEG_LVL_REF_FRAME];
    let seg_skip = hdr.seg_enabled && hdr.seg_feature_enabled[seg_id][SEG_LVL_SKIP];
    let seg_gm = hdr.seg_enabled && hdr.seg_feature_enabled[seg_id][SEG_LVL_GLOBALMV];
    let bw = NUM_4X4_W[tctx.mi_size] * 4;
    let bh = NUM_4X4_H[tctx.mi_size] * 4;
    if seg_ref || seg_skip || seg_gm || !hdr.skip_mode_present || bw < 8 || bh < 8 {
        return false;
    }
    let mut ctx = 0usize;
    if tctx.avail_u && st.skip_modes[st.mi_idx(tctx.mi_row - 1, tctx.mi_col)] {
        ctx += 1;
    }
    if tctx.avail_l && st.skip_modes[st.mi_idx(tctx.mi_row, tctx.mi_col - 1)] {
        ctx += 1;
    }
    sym.read_symbol(&mut cdfs.skip_mode[ctx]) != 0
}

pub(crate) fn read_is_inter(
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
) -> bool {
    if tctx.skip_mode {
        return true;
    }
    let seg_id = tctx.segment_id;
    if hdr.seg_enabled && hdr.seg_feature_enabled[seg_id][SEG_LVL_REF_FRAME] {
        return hdr.seg_feature_data[seg_id][SEG_LVL_REF_FRAME] != i32::from(INTRA_FRAME);
    }
    if hdr.seg_enabled && hdr.seg_feature_enabled[seg_id][SEG_LVL_GLOBALMV] {
        return true;
    }
    let left_intra = !tctx.avail_l || !st.is_inters[st.mi_idx(tctx.mi_row, tctx.mi_col - 1)];
    let above_intra = !tctx.avail_u || !st.is_inters[st.mi_idx(tctx.mi_row - 1, tctx.mi_col)];
    let ctx = if tctx.avail_u && tctx.avail_l {
        if left_intra && above_intra {
            3
        } else {
            usize::from(left_intra || above_intra)
        }
    } else if tctx.avail_u || tctx.avail_l {
        2 * usize::from(if tctx.avail_u {
            above_intra
        } else {
            left_intra
        })
    } else {
        0
    };
    sym.read_symbol(&mut cdfs.is_inter[ctx]) != 0
}

pub(crate) fn read_inter_block_mode_info(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
) -> MvStack {
    tctx.palette_size_y = 0;
    tctx.palette_size_uv = 0;
    tctx.use_filter_intra = false;
    tctx.interintra = false;
    tctx.wedge_interintra = false;
    tctx.motion_mode = SIMPLE;
    tctx.compound_type = COMPOUND_AVERAGE;
    tctx.mask_type = 0;
    tctx.wedge_index = 0;
    tctx.wedge_sign = 0;

    // 1. read_ref_frames()
    read_ref_frames(hdr, st, tctx, sym, cdfs);
    let is_compound = tctx.ref_frame[1] > INTRA_FRAME;

    // 2. find_mv_stack()
    let stack = find_mv_stack(seq, hdr, st, tctx, is_compound);

    // 3. YMode
    let seg_id = tctx.segment_id;
    let seg_skip = hdr.seg_enabled && hdr.seg_feature_enabled[seg_id][SEG_LVL_SKIP];
    let seg_gm = hdr.seg_enabled && hdr.seg_feature_enabled[seg_id][SEG_LVL_GLOBALMV];
    tctx.y_mode = if tctx.skip_mode {
        NEAREST_NEARESTMV
    } else if seg_skip || seg_gm {
        GLOBALMV
    } else if is_compound {
        let ctx =
            COMPOUND_MODE_CTX_MAP[(stack.ref_mv_context >> 1).min(2)][stack.new_mv_context.min(4)];
        NEAREST_NEARESTMV + sym.read_symbol(&mut cdfs.compound_mode[ctx]) as u8
    } else {
        let new_mv_ctx = stack.new_mv_context.min(5);
        if sym.read_symbol(&mut cdfs.new_mv[new_mv_ctx]) == 0 {
            NEWMV
        } else {
            let zero_ctx = stack.zero_mv_context.min(1);
            if sym.read_symbol(&mut cdfs.zero_mv[zero_ctx]) == 0 {
                GLOBALMV
            } else {
                let ref_ctx = stack.ref_mv_context.min(5);
                if sym.read_symbol(&mut cdfs.ref_mv[ref_ctx]) == 0 {
                    NEARESTMV
                } else {
                    NEARMV
                }
            }
        }
    };

    // 4. DRL mode
    let mut ref_mv_idx = 0usize;
    if tctx.y_mode == NEWMV || tctx.y_mode == NEW_NEWMV {
        for idx in 0..2 {
            if stack.num_mv_found > idx + 1 {
                let ctx = stack.drl_ctx_stack[idx];
                if sym.read_symbol(&mut cdfs.drl_mode[ctx]) == 0 {
                    ref_mv_idx = idx;
                    break;
                }
                ref_mv_idx = idx + 1;
            }
        }
    } else if has_nearmv(tctx.y_mode) {
        ref_mv_idx = 1;
        for idx in 1..3 {
            if stack.num_mv_found > idx + 1 {
                let ctx = stack.drl_ctx_stack[idx];
                if sym.read_symbol(&mut cdfs.drl_mode[ctx]) == 0 {
                    ref_mv_idx = idx;
                    break;
                }
                ref_mv_idx = idx + 1;
            }
        }
    }
    tctx.ref_mv_idx = ref_mv_idx;

    // 5. assign_mv()
    assign_mv(hdr, tctx, sym, cdfs, &stack, is_compound);

    // 6. read_interintra_mode()
    read_interintra_mode(seq, hdr, tctx, sym, cdfs, is_compound);

    // 7. read_motion_mode()
    read_motion_mode(seq, hdr, st, tctx, sym, cdfs, is_compound);

    // 8. read_compound_type()
    read_compound_type(seq, hdr, st, tctx, sym, cdfs, is_compound);

    // 9. interp_filter
    if hdr.interpolation_filter == SWITCHABLE {
        let num_dirs = if seq.enable_dual_filter { 2 } else { 1 };
        for dir in 0..num_dirs {
            if needs_interp_filter(hdr, tctx) {
                let ctx = get_interp_filter_ctx(st, tctx, dir);
                tctx.interp_filter[dir] = sym.read_symbol(&mut cdfs.interp_filter[ctx]) as u8;
            } else {
                tctx.interp_filter[dir] = EIGHTTAP;
            }
        }
        if !seq.enable_dual_filter {
            tctx.interp_filter[1] = tctx.interp_filter[0];
        }
    } else {
        tctx.interp_filter = [hdr.interpolation_filter; 2];
    }

    stack
}

fn read_ref_frames(
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
) {
    if tctx.skip_mode {
        tctx.ref_frame[0] = hdr.skip_mode_frame[0];
        tctx.ref_frame[1] = hdr.skip_mode_frame[1];
        return;
    }
    let seg_id = tctx.segment_id;
    if hdr.seg_enabled && hdr.seg_feature_enabled[seg_id][SEG_LVL_REF_FRAME] {
        tctx.ref_frame[0] = hdr.seg_feature_data[seg_id][SEG_LVL_REF_FRAME] as i8;
        tctx.ref_frame[1] = REF_NONE;
        return;
    }
    if hdr.seg_enabled && hdr.seg_feature_enabled[seg_id][SEG_LVL_SKIP] {
        tctx.ref_frame[0] = LAST_FRAME;
        tctx.ref_frame[1] = REF_NONE;
        return;
    }
    if hdr.seg_enabled && hdr.seg_feature_enabled[seg_id][SEG_LVL_GLOBALMV] {
        tctx.ref_frame[0] = LAST_FRAME;
        tctx.ref_frame[1] = REF_NONE;
        return;
    }

    let bw = NUM_4X4_W[tctx.mi_size] * 4;
    let bh = NUM_4X4_H[tctx.mi_size] * 4;
    let allow_comp = hdr.reference_select && bw.min(bh) >= 8;
    let is_comp = if allow_comp {
        let ctx = get_comp_mode_ctx(st, tctx);
        sym.read_symbol(&mut cdfs.comp_mode[ctx]) != 0
    } else {
        false
    };

    if is_comp {
        let comp_ref_type_ctx = get_comp_ref_type_ctx(st, tctx);
        let comp_ref_type = sym.read_symbol(&mut cdfs.comp_ref_type[comp_ref_type_ctx]);
        if comp_ref_type == 0 {
            let ctx = get_uni_comp_ref_ctx(st, tctx, 0);
            let uni = sym.read_symbol(&mut cdfs.uni_comp_ref[ctx][0]);
            if uni != 0 {
                tctx.ref_frame[0] = BWDREF_FRAME;
                tctx.ref_frame[1] = ALTREF_FRAME;
            } else {
                let ctx1 = get_uni_comp_ref_ctx(st, tctx, 1);
                let uni1 = sym.read_symbol(&mut cdfs.uni_comp_ref[ctx1][1]);
                if uni1 != 0 {
                    let ctx2 = get_uni_comp_ref_ctx(st, tctx, 2);
                    let uni2 = sym.read_symbol(&mut cdfs.uni_comp_ref[ctx2][2]);
                    if uni2 != 0 {
                        tctx.ref_frame[0] = LAST_FRAME;
                        tctx.ref_frame[1] = GOLDEN_FRAME;
                    } else {
                        tctx.ref_frame[0] = LAST_FRAME;
                        tctx.ref_frame[1] = LAST3_FRAME;
                    }
                } else {
                    tctx.ref_frame[0] = LAST_FRAME;
                    tctx.ref_frame[1] = LAST2_FRAME;
                }
            }
        } else {
            let c0 = get_comp_ref_ctx(st, tctx, 0);
            if sym.read_symbol(&mut cdfs.comp_ref[c0][0]) == 0 {
                let c1 = get_comp_ref_ctx(st, tctx, 1);
                if sym.read_symbol(&mut cdfs.comp_ref[c1][1]) == 0 {
                    tctx.ref_frame[0] = LAST_FRAME;
                } else {
                    tctx.ref_frame[0] = LAST2_FRAME;
                }
            } else {
                let c2 = get_comp_ref_ctx(st, tctx, 2);
                if sym.read_symbol(&mut cdfs.comp_ref[c2][2]) == 0 {
                    tctx.ref_frame[0] = LAST3_FRAME;
                } else {
                    tctx.ref_frame[0] = GOLDEN_FRAME;
                }
            }
            let b0 = get_comp_bwd_ref_ctx(st, tctx, 0);
            if sym.read_symbol(&mut cdfs.comp_bwd_ref[b0][0]) == 0 {
                let b1 = get_comp_bwd_ref_ctx(st, tctx, 1);
                if sym.read_symbol(&mut cdfs.comp_bwd_ref[b1][1]) == 0 {
                    tctx.ref_frame[1] = BWDREF_FRAME;
                } else {
                    tctx.ref_frame[1] = ALTREF2_FRAME;
                }
            } else {
                tctx.ref_frame[1] = ALTREF_FRAME;
            }
        }
    } else {
        tctx.ref_frame[1] = REF_NONE;
        let c0 = get_single_ref_ctx(st, tctx, 0);
        let p1 = sym.read_symbol(&mut cdfs.single_ref[c0][0]);
        if p1 != 0 {
            let c1 = get_single_ref_ctx(st, tctx, 1);
            if sym.read_symbol(&mut cdfs.single_ref[c1][1]) != 0 {
                tctx.ref_frame[0] = ALTREF_FRAME;
            } else {
                let c5 = get_single_ref_ctx(st, tctx, 5);
                if sym.read_symbol(&mut cdfs.single_ref[c5][5]) != 0 {
                    tctx.ref_frame[0] = ALTREF2_FRAME;
                } else {
                    tctx.ref_frame[0] = BWDREF_FRAME;
                }
            }
        } else {
            let c2 = get_single_ref_ctx(st, tctx, 2);
            if sym.read_symbol(&mut cdfs.single_ref[c2][2]) != 0 {
                let c4 = get_single_ref_ctx(st, tctx, 4);
                if sym.read_symbol(&mut cdfs.single_ref[c4][4]) != 0 {
                    tctx.ref_frame[0] = GOLDEN_FRAME;
                } else {
                    tctx.ref_frame[0] = LAST3_FRAME;
                }
            } else {
                let c3 = get_single_ref_ctx(st, tctx, 3);
                if sym.read_symbol(&mut cdfs.single_ref[c3][3]) != 0 {
                    tctx.ref_frame[0] = LAST2_FRAME;
                } else {
                    tctx.ref_frame[0] = LAST_FRAME;
                }
            }
        }
    }
}

fn neighbor_refs(st: &FrameState, tctx: &TileCtx) -> ([i8; 2], [i8; 2], bool, bool, bool, bool) {
    let left0 = if tctx.avail_l {
        st.ref_frames[st.mi_idx(tctx.mi_row, tctx.mi_col - 1)][0]
    } else {
        INTRA_FRAME
    };
    let left1 = if tctx.avail_l {
        st.ref_frames[st.mi_idx(tctx.mi_row, tctx.mi_col - 1)][1]
    } else {
        REF_NONE
    };
    let above0 = if tctx.avail_u {
        st.ref_frames[st.mi_idx(tctx.mi_row - 1, tctx.mi_col)][0]
    } else {
        INTRA_FRAME
    };
    let above1 = if tctx.avail_u {
        st.ref_frames[st.mi_idx(tctx.mi_row - 1, tctx.mi_col)][1]
    } else {
        REF_NONE
    };
    let li = left0 <= INTRA_FRAME;
    let ai = above0 <= INTRA_FRAME;
    let ls = left1 <= INTRA_FRAME;
    let as_ = above1 <= INTRA_FRAME;
    ([left0, left1], [above0, above1], li, ai, ls, as_)
}

fn get_comp_mode_ctx(st: &FrameState, tctx: &TileCtx) -> usize {
    let (lr, ar, li, ai, ls, as_) = neighbor_refs(st, tctx);
    let left_bwd = lr[0] >= BWDREF_FRAME;
    let above_bwd = ar[0] >= BWDREF_FRAME;
    if tctx.avail_u && tctx.avail_l {
        if as_ && ls {
            usize::from(above_bwd ^ left_bwd)
        } else if as_ {
            2 + usize::from(above_bwd || ai)
        } else if ls {
            2 + usize::from(left_bwd || li)
        } else {
            4
        }
    } else if tctx.avail_u {
        if as_ {
            usize::from(above_bwd)
        } else {
            3
        }
    } else if tctx.avail_l {
        if ls {
            usize::from(left_bwd)
        } else {
            3
        }
    } else {
        1
    }
}

fn get_comp_ref_type_ctx(st: &FrameState, tctx: &TileCtx) -> usize {
    let (lr, ar, li, ai, ls, as_) = neighbor_refs(st, tctx);
    let is_samedir = |r0: i8, r1: i8| (r0 >= BWDREF_FRAME) == (r1 >= BWDREF_FRAME);
    let above_comp_inter = tctx.avail_u && !ai && !as_;
    let left_comp_inter = tctx.avail_l && !li && !ls;
    let above_uni = above_comp_inter && is_samedir(ar[0], ar[1]);
    let left_uni = left_comp_inter && is_samedir(lr[0], lr[1]);
    if tctx.avail_u && !ai && tctx.avail_l && !li {
        let samedir = usize::from(is_samedir(ar[0], lr[0]));
        if !above_comp_inter && !left_comp_inter {
            1 + 2 * samedir
        } else if !above_comp_inter {
            if !left_uni {
                1
            } else {
                3 + samedir
            }
        } else if !left_comp_inter {
            if !above_uni {
                1
            } else {
                3 + samedir
            }
        } else if !above_uni && !left_uni {
            0
        } else if !above_uni || !left_uni {
            2
        } else {
            3 + usize::from((ar[0] == BWDREF_FRAME) == (lr[0] == BWDREF_FRAME))
        }
    } else if tctx.avail_u && tctx.avail_l {
        if above_comp_inter {
            1 + 2 * usize::from(above_uni)
        } else if left_comp_inter {
            1 + 2 * usize::from(left_uni)
        } else {
            2
        }
    } else if above_comp_inter {
        4 * usize::from(above_uni)
    } else if left_comp_inter {
        4 * usize::from(left_uni)
    } else {
        2
    }
}

fn count_refs_nb(st: &FrameState, tctx: &TileCtx, target: i8) -> usize {
    let mut c = 0usize;
    if tctx.avail_u {
        let r = st.ref_frames[st.mi_idx(tctx.mi_row - 1, tctx.mi_col)];
        c += usize::from(r[0] == target) + usize::from(r[1] == target);
    }
    if tctx.avail_l {
        let r = st.ref_frames[st.mi_idx(tctx.mi_row, tctx.mi_col - 1)];
        c += usize::from(r[0] == target) + usize::from(r[1] == target);
    }
    c
}

#[inline]
fn ref_count_ctx(c0: usize, c1: usize) -> usize {
    if c0 < c1 {
        0
    } else if c0 == c1 {
        1
    } else {
        2
    }
}

fn get_single_ref_ctx(st: &FrameState, tctx: &TileCtx, idx: usize) -> usize {
    match idx {
        0 => {
            let fwd = count_refs_nb(st, tctx, LAST_FRAME)
                + count_refs_nb(st, tctx, LAST2_FRAME)
                + count_refs_nb(st, tctx, LAST3_FRAME)
                + count_refs_nb(st, tctx, GOLDEN_FRAME);
            let bwd = count_refs_nb(st, tctx, BWDREF_FRAME)
                + count_refs_nb(st, tctx, ALTREF2_FRAME)
                + count_refs_nb(st, tctx, ALTREF_FRAME);
            ref_count_ctx(fwd, bwd)
        }
        1 => get_comp_bwd_ref_ctx(st, tctx, 0),
        2 => get_comp_ref_ctx(st, tctx, 0),
        3 => get_comp_ref_ctx(st, tctx, 1),
        4 => get_comp_ref_ctx(st, tctx, 2),
        _ => get_comp_bwd_ref_ctx(st, tctx, 1),
    }
}

fn get_comp_ref_ctx(st: &FrameState, tctx: &TileCtx, idx: usize) -> usize {
    match idx {
        0 => ref_count_ctx(
            count_refs_nb(st, tctx, LAST_FRAME) + count_refs_nb(st, tctx, LAST2_FRAME),
            count_refs_nb(st, tctx, LAST3_FRAME) + count_refs_nb(st, tctx, GOLDEN_FRAME),
        ),
        1 => ref_count_ctx(
            count_refs_nb(st, tctx, LAST_FRAME),
            count_refs_nb(st, tctx, LAST2_FRAME),
        ),
        _ => ref_count_ctx(
            count_refs_nb(st, tctx, LAST3_FRAME),
            count_refs_nb(st, tctx, GOLDEN_FRAME),
        ),
    }
}

fn get_comp_bwd_ref_ctx(st: &FrameState, tctx: &TileCtx, idx: usize) -> usize {
    if idx == 0 {
        ref_count_ctx(
            count_refs_nb(st, tctx, BWDREF_FRAME) + count_refs_nb(st, tctx, ALTREF2_FRAME),
            count_refs_nb(st, tctx, ALTREF_FRAME),
        )
    } else {
        ref_count_ctx(
            count_refs_nb(st, tctx, BWDREF_FRAME),
            count_refs_nb(st, tctx, ALTREF2_FRAME),
        )
    }
}

fn get_uni_comp_ref_ctx(st: &FrameState, tctx: &TileCtx, idx: usize) -> usize {
    match idx {
        0 => get_single_ref_ctx(st, tctx, 0),
        1 => ref_count_ctx(
            count_refs_nb(st, tctx, LAST2_FRAME),
            count_refs_nb(st, tctx, LAST3_FRAME) + count_refs_nb(st, tctx, GOLDEN_FRAME),
        ),
        _ => get_comp_ref_ctx(st, tctx, 2),
    }
}

fn assign_mv(
    hdr: &Av1FrameHeader,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    stack: &MvStack,
    is_compound: bool,
) {
    let n = if is_compound { 2 } else { 1 };
    let ridx = tctx.ref_mv_idx.min(MAX_MV_STACK - 1);
    let bw4 = NUM_4X4_W[tctx.mi_size];
    let bh4 = NUM_4X4_H[tctx.mi_size];
    for i in 0..n {
        let comp_mode = if is_compound {
            if i == 0 {
                compound_ref0_mode(tctx.y_mode)
            } else {
                compound_ref1_mode(tctx.y_mode)
            }
        } else {
            tctx.y_mode
        };
        let mut mv = match comp_mode {
            GLOBALMV => stack.global_mvs[i],
            NEARESTMV | NEARMV => {
                if ridx < stack.num_mv_found {
                    stack.ref_mv_stack[ridx][i]
                } else {
                    stack.global_mvs[i]
                }
            }
            NEWMV => {
                let pred = if ridx < stack.num_mv_found {
                    stack.ref_mv_stack[ridx][i]
                } else {
                    stack.global_mvs[i]
                };
                read_mv(hdr, pred, sym, cdfs)
            }
            _ => MotionVector::ZERO,
        };
        if i == 0 || is_compound {
            mv.row = clamp_mv_row(hdr, tctx.mi_row, bh4, mv.row);
            mv.col = clamp_mv_col(hdr, tctx.mi_col, bw4, mv.col);
        }
        tctx.mv[i] = mv;
    }
    if !is_compound {
        tctx.mv[1] = MotionVector::ZERO;
    }
}

fn read_mv(
    hdr: &Av1FrameHeader,
    pred: MotionVector,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
) -> MotionVector {
    let mv_joint = sym.read_symbol(&mut cdfs.mv_joint);
    let mut diff = MotionVector::ZERO;
    let use_hp = hdr.allow_high_precision_mv && !hdr.force_integer_mv;
    if mv_joint == MV_JOINT_HZVNZ || mv_joint == MV_JOINT_HNZVNZ {
        diff.row = read_mv_component(sym, cdfs, 0, use_hp, hdr.force_integer_mv);
    }
    if mv_joint == MV_JOINT_HNZVZ || mv_joint == MV_JOINT_HNZVNZ {
        diff.col = read_mv_component(sym, cdfs, 1, use_hp, hdr.force_integer_mv);
    }
    MotionVector {
        row: pred.row + diff.row,
        col: pred.col + diff.col,
    }
}

fn read_mv_component(
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    comp: usize,
    use_hp: bool,
    force_int: bool,
) -> i32 {
    let mv_sign = sym.read_symbol(&mut cdfs.mv_sign[comp]) != 0;
    let mv_class = sym.read_symbol(&mut cdfs.mv_class[comp]);
    let mag = if mv_class == MV_CLASS_0 {
        let bit0 = sym.read_symbol(&mut cdfs.mv_class0_bit[comp]);
        let fr = if force_int {
            3
        } else {
            sym.read_symbol(&mut cdfs.mv_class0_fr[comp][bit0])
        };
        let hp = if use_hp {
            sym.read_symbol(&mut cdfs.mv_class0_hp[comp])
        } else {
            1
        };
        (((bit0 as i32) << 3) | ((fr as i32) << 1) | (hp as i32)) + 1
    } else {
        let mut d = 0i32;
        for i in 0..mv_class {
            let b = sym.read_symbol(&mut cdfs.mv_bit[comp][i]);
            d |= (b as i32) << i;
        }
        let base = 2i32 << (mv_class + 2);
        let fr = if force_int {
            3
        } else {
            sym.read_symbol(&mut cdfs.mv_fr[comp])
        };
        let hp = if use_hp {
            sym.read_symbol(&mut cdfs.mv_hp[comp])
        } else {
            1
        };
        base + ((d << 3) | ((fr as i32) << 1) | (hp as i32)) + 1
    };
    if mv_sign {
        -mag
    } else {
        mag
    }
}

fn read_interintra_mode(
    seq: &Av1SequenceHeader,
    _hdr: &Av1FrameHeader,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    is_compound: bool,
) {
    let bw = NUM_4X4_W[tctx.mi_size] * 4;
    let bh = NUM_4X4_H[tctx.mi_size] * 4;
    let allowed = !tctx.skip_mode
        && seq.enable_interintra_compound
        && !is_compound
        && bw >= 8
        && bh >= 8
        && bw <= 32
        && bh <= 32;
    if !allowed {
        return;
    }
    let sg = INTERINTRA_SIZE_GROUP[tctx.mi_size];
    tctx.interintra = sym.read_symbol(&mut cdfs.inter_intra[sg]) != 0;
    if tctx.interintra {
        tctx.interintra_mode = sym.read_symbol(&mut cdfs.inter_intra_mode[sg]) as u8;
        tctx.ref_frame[1] = INTRA_FRAME;
        if Wedge_Bits_nonzero(tctx.mi_size) {
            tctx.wedge_interintra = sym.read_symbol(&mut cdfs.wedge_inter_intra[tctx.mi_size]) != 0;
            if tctx.wedge_interintra {
                tctx.wedge_index = sym.read_symbol(&mut cdfs.wedge_index[tctx.mi_size]) as u8;
                tctx.wedge_sign = 0;
            }
        }
    }
}

#[allow(non_snake_case)]
#[inline]
fn Wedge_Bits_nonzero(mi_size: usize) -> bool {
    WEDGE_BITS[mi_size] > 0
}

fn read_motion_mode(
    _seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    is_compound: bool,
) {
    tctx.motion_mode = SIMPLE;
    if tctx.skip_mode || !hdr.is_motion_mode_switchable || tctx.interintra {
        return;
    }
    let bw = NUM_4X4_W[tctx.mi_size] * 4;
    let bh = NUM_4X4_H[tctx.mi_size] * 4;
    if bw.min(bh) < 8 {
        return;
    }
    if !hdr.force_integer_mv
        && (tctx.y_mode == GLOBALMV || tctx.y_mode == GLOBAL_GLOBALMV)
        && hdr.gm_params[tctx.ref_frame[0] as usize].gm_type > GM_TRANSLATION
    {
        return;
    }
    if is_compound
        || tctx.ref_frame[1] == INTRA_FRAME
        || !has_overlappable_candidates(hdr, st, tctx)
    {
        return;
    }
    let mut pts = [[0i32; 4]; MV_MAX_SAMPLES];
    let num_samples = find_warp_samples(hdr, st, tctx, &mut pts);
    if hdr.force_integer_mv || num_samples == 0 || !hdr.allow_warped_motion {
        tctx.motion_mode = if sym.read_symbol(&mut cdfs.use_obmc[tctx.mi_size]) != 0 {
            OBMC
        } else {
            SIMPLE
        };
    } else {
        tctx.motion_mode = sym.read_symbol(&mut cdfs.motion_mode[tctx.mi_size]) as u8;
    }
}

fn has_overlappable_candidates(hdr: &Av1FrameHeader, st: &FrameState, tctx: &TileCtx) -> bool {
    if tctx.avail_u {
        let bw4 = NUM_4X4_W[tctx.mi_size];
        let end_c = (tctx.mi_col + bw4).min(hdr.mi_cols);
        let mut c = tctx.mi_col;
        while c < end_c {
            let cc = (c | 1).min(hdr.mi_cols - 1);
            if st.ref_frames[st.mi_idx(tctx.mi_row - 1, cc)][0] > INTRA_FRAME {
                return true;
            }
            c += 2;
        }
    }
    if tctx.avail_l {
        let bh4 = NUM_4X4_H[tctx.mi_size];
        let end_r = (tctx.mi_row + bh4).min(hdr.mi_rows);
        let mut r = tctx.mi_row;
        while r < end_r {
            let rr = (r | 1).min(hdr.mi_rows - 1);
            if st.ref_frames[st.mi_idx(rr, tctx.mi_col - 1)][0] > INTRA_FRAME {
                return true;
            }
            r += 2;
        }
    }
    false
}

fn read_compound_type(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &mut TileCtx,
    sym: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut Av1Cdfs,
    is_compound: bool,
) {
    tctx.comp_group_idx = 0;
    tctx.compound_idx = 1;
    if tctx.interintra {
        tctx.compound_type = COMPOUND_INTRA;
        return;
    }
    if tctx.skip_mode {
        tctx.compound_type = COMPOUND_AVERAGE;
        return;
    }
    if is_compound {
        let n = WEDGE_BITS[tctx.mi_size];
        let group_idx = if seq.enable_masked_compound {
            let ctx = get_comp_group_idx_ctx(st, tctx);
            sym.read_symbol(&mut cdfs.comp_group_idx[ctx])
        } else {
            0
        };
        tctx.comp_group_idx = group_idx as u8;
        if group_idx == 0 {
            if seq.enable_jnt_comp {
                let cidx = get_compound_idx_ctx(seq, hdr, st, tctx);
                let ci = sym.read_symbol(&mut cdfs.compound_idx[cidx]);
                tctx.compound_idx = ci as u8;
                tctx.compound_type = if ci != 0 {
                    COMPOUND_AVERAGE
                } else {
                    COMPOUND_DISTANCE
                };
            } else {
                tctx.compound_type = COMPOUND_AVERAGE;
            }
        } else if n == 0 {
            tctx.compound_type = COMPOUND_DIFFWTD;
        } else {
            let ct = sym.read_symbol(&mut cdfs.compound_type[tctx.mi_size]);
            tctx.compound_type = if ct == 0 {
                COMPOUND_WEDGE
            } else {
                COMPOUND_DIFFWTD
            };
        }
        if tctx.compound_type == COMPOUND_WEDGE {
            tctx.wedge_index = sym.read_symbol(&mut cdfs.wedge_index[tctx.mi_size]) as u8;
            tctx.wedge_sign = sym.read_bool() as u8;
        } else if tctx.compound_type == COMPOUND_DIFFWTD {
            tctx.mask_type = sym.read_bool() as u8;
        }
    } else {
        tctx.compound_type = COMPOUND_AVERAGE;
    }
}

fn get_comp_group_idx_ctx(st: &FrameState, tctx: &TileCtx) -> usize {
    let mut ctx = 0usize;
    if tctx.avail_u {
        let u_idx = st.mi_idx(tctx.mi_row - 1, tctx.mi_col);
        if st.ref_frames[u_idx][1] > INTRA_FRAME {
            ctx += st.comp_group_idxs[u_idx] as usize;
        } else if st.ref_frames[u_idx][0] == ALTREF_FRAME {
            ctx += 3;
        }
    }
    if tctx.avail_l {
        let l_idx = st.mi_idx(tctx.mi_row, tctx.mi_col - 1);
        if st.ref_frames[l_idx][1] > INTRA_FRAME {
            ctx += st.comp_group_idxs[l_idx] as usize;
        } else if st.ref_frames[l_idx][0] == ALTREF_FRAME {
            ctx += 3;
        }
    }
    ctx.min(5)
}

fn get_compound_idx_ctx(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &TileCtx,
) -> usize {
    let fwd = get_relative_dist(
        seq,
        hdr.ref_order_hints[tctx.ref_frame[0] as usize],
        hdr.order_hint,
    )
    .abs();
    let bwd = get_relative_dist(
        seq,
        hdr.ref_order_hints[tctx.ref_frame[1] as usize],
        hdr.order_hint,
    )
    .abs();
    let mut ctx = if fwd == bwd { 3usize } else { 0usize };
    if tctx.avail_u {
        let u_idx = st.mi_idx(tctx.mi_row - 1, tctx.mi_col);
        if st.ref_frames[u_idx][1] > INTRA_FRAME {
            ctx += st.compound_idxs[u_idx] as usize;
        } else if st.ref_frames[u_idx][0] == ALTREF_FRAME {
            ctx += 1;
        }
    }
    if tctx.avail_l {
        let l_idx = st.mi_idx(tctx.mi_row, tctx.mi_col - 1);
        if st.ref_frames[l_idx][1] > INTRA_FRAME {
            ctx += st.compound_idxs[l_idx] as usize;
        } else if st.ref_frames[l_idx][0] == ALTREF_FRAME {
            ctx += 1;
        }
    }
    ctx.min(5)
}

fn get_relative_dist_abs(seq: &Av1SequenceHeader, hdr: &Av1FrameHeader, rf: i8) -> i32 {
    if rf <= INTRA_FRAME {
        0
    } else {
        get_relative_dist(seq, hdr.order_hint, hdr.ref_order_hints[rf as usize]).abs()
    }
}

fn needs_interp_filter(hdr: &Av1FrameHeader, tctx: &TileCtx) -> bool {
    let bw = NUM_4X4_W[tctx.mi_size] * 4;
    let bh = NUM_4X4_H[tctx.mi_size] * 4;
    let large = bw.min(bh) >= 8;
    if tctx.skip_mode || tctx.motion_mode == LOCALWARP {
        false
    } else if large && tctx.y_mode == GLOBALMV {
        hdr.gm_params[tctx.ref_frame[0] as usize].gm_type == GM_TRANSLATION
    } else {
        true
    }
}

fn get_interp_filter_ctx(st: &FrameState, tctx: &TileCtx, dir: usize) -> usize {
    let mut ctx = ((dir & 1) * 2 + usize::from(tctx.ref_frame[1] > INTRA_FRAME)) * 4;
    let rf0 = tctx.ref_frame[0];
    let left_type = if tctx.avail_l {
        let idx = st.mi_idx(tctx.mi_row, tctx.mi_col - 1);
        if st.ref_frames[idx][0] == rf0 || st.ref_frames[idx][1] == rf0 {
            st.interp_filters[idx][dir] as usize
        } else {
            3
        }
    } else {
        3
    };
    let above_type = if tctx.avail_u {
        let idx = st.mi_idx(tctx.mi_row - 1, tctx.mi_col);
        if st.ref_frames[idx][0] == rf0 || st.ref_frames[idx][1] == rf0 {
            st.interp_filters[idx][dir] as usize
        } else {
            3
        }
    } else {
        3
    };
    if left_type == above_type || left_type == 3 {
        ctx += above_type.min(3);
    } else if above_type == 3 {
        ctx += left_type.min(3);
    } else {
        ctx += 3;
    }
    ctx.min(15)
}

// ---- Section 7.10.4 find_warp_samples ----

pub(crate) fn find_warp_samples(
    hdr: &Av1FrameHeader,
    st: &FrameState,
    tctx: &TileCtx,
    pts: &mut [[i32; 4]; MV_MAX_SAMPLES],
) -> usize {
    let bw4 = NUM_4X4_W[tctx.mi_size];
    let bh4 = NUM_4X4_H[tctx.mi_size];
    let ref0 = tctx.ref_frame[0];
    let mut num_samples = 0usize;
    let mut num_samples_scanned = 0usize;
    let mut add_sample = |dr: isize, dc: isize| {
        if num_samples_scanned >= MV_MAX_SAMPLES {
            return;
        }
        let r = tctx.mi_row as isize + dr;
        let c = tctx.mi_col as isize + dc;
        if !is_inside_tile(tctx, hdr, r, c) {
            return;
        }
        let (ru, cu) = (r as usize, c as usize);
        let idx = st.mi_idx(ru, cu);
        if !st.is_inters[idx] || st.ref_frames[idx][0] != ref0 || st.ref_frames[idx][1] != REF_NONE
        {
            return;
        }
        let cand_sz = st.mi_sizes[idx] as usize;
        let cand_w4 = NUM_4X4_W[cand_sz];
        let cand_h4 = NUM_4X4_H[cand_sz];
        let cand_row = ru & !(cand_h4 - 1);
        let cand_col = cu & !(cand_w4 - 1);
        let cidx = st.mi_idx(cand_row, cand_col);
        let mid_y = cand_row as i32 * 4 + cand_h4 as i32 * 2 - 1;
        let mid_x = cand_col as i32 * 4 + cand_w4 as i32 * 2 - 1;
        let blk_w = bw4 as i32 * 4;
        let blk_h = bh4 as i32 * 4;
        let threshold = clip3(16, 112, blk_w.max(blk_h));
        let cmv = st.mvs[cidx][0];
        let mv_diff = (cmv.row - tctx.mv[0].row).abs() + (cmv.col - tctx.mv[0].col).abs();
        let valid = mv_diff <= threshold;
        let cand = [
            mid_y * 8,
            mid_x * 8,
            mid_y * 8 + cmv.row,
            mid_x * 8 + cmv.col,
        ];
        num_samples_scanned += 1;
        if !valid && num_samples_scanned > 1 {
            return;
        }
        pts[num_samples] = cand;
        if valid {
            num_samples += 1;
        }
    };

    let mut do_top_left = true;
    let mut do_top_right = true;
    if tctx.avail_u {
        let src_sz = st.mi_sizes[st.mi_idx(tctx.mi_row - 1, tctx.mi_col)] as usize;
        let src_w = NUM_4X4_W[src_sz];
        if bw4 <= src_w {
            let col_off = -((tctx.mi_col & (src_w - 1)) as isize);
            if col_off < 0 {
                do_top_left = false;
            }
            if col_off + src_w as isize > bw4 as isize {
                do_top_right = false;
            }
            add_sample(-1, 0);
        } else {
            let end_c = bw4.min(hdr.mi_cols.saturating_sub(tctx.mi_col));
            let mut i = 0usize;
            while i < end_c {
                let s = st.mi_sizes[st.mi_idx(tctx.mi_row - 1, tctx.mi_col + i)] as usize;
                let sw = NUM_4X4_W[s];
                let step = bw4.min(sw).max(1);
                add_sample(-1, i as isize);
                i += step;
            }
        }
    }
    if tctx.avail_l {
        let src_sz = st.mi_sizes[st.mi_idx(tctx.mi_row, tctx.mi_col - 1)] as usize;
        let src_h = NUM_4X4_H[src_sz];
        if bh4 <= src_h {
            let row_off = -((tctx.mi_row & (src_h - 1)) as isize);
            if row_off < 0 {
                do_top_left = false;
            }
            add_sample(0, -1);
        } else {
            let end_r = bh4.min(hdr.mi_rows.saturating_sub(tctx.mi_row));
            let mut i = 0usize;
            while i < end_r {
                let s = st.mi_sizes[st.mi_idx(tctx.mi_row + i, tctx.mi_col - 1)] as usize;
                let sh = NUM_4X4_H[s];
                let step = bh4.min(sh).max(1);
                add_sample(i as isize, -1);
                i += step;
            }
        }
    }
    if do_top_left {
        add_sample(-1, -1);
    }
    if do_top_right && bw4.max(bh4) <= 16 {
        add_sample(-1, bw4 as isize);
    }
    if num_samples == 0 && num_samples_scanned > 0 {
        num_samples = 1;
    }
    num_samples
}

// ---- Section 7.11.3.5-7.11.3.7 Local warp estimation ----

pub(crate) fn estimate_local_warp(
    pts: &[[i32; 4]; MV_MAX_SAMPLES],
    n: usize,
    mv: MotionVector,
    mi_row: usize,
    mi_col: usize,
    mi_size: usize,
) -> Option<GlobalMotionParams> {
    if n == 0 {
        return None;
    }
    const LS_MV_MAX: i64 = 256;
    let ls_product = |a: i64, b: i64| -> i64 { ((a * b) >> 2) + (a + b) };
    let w4 = NUM_4X4_W[mi_size] as i32;
    let h4 = NUM_4X4_H[mi_size] as i32;
    let mid_y = mi_row as i32 * 4 + h4 * 2 - 1;
    let mid_x = mi_col as i32 * 4 + w4 * 2 - 1;
    let suy = mid_y * 8;
    let sux = mid_x * 8;
    let duy = suy + mv.row;
    let dux = sux + mv.col;
    let (mut a00, mut a01, mut a11) = (0i64, 0i64, 0i64);
    let (mut bx0, mut bx1, mut by0, mut by1) = (0i64, 0i64, 0i64, 0i64);
    for p in pts[..n].iter() {
        let sy = i64::from(p[0] - suy);
        let sx = i64::from(p[1] - sux);
        let dy = i64::from(p[2] - duy);
        let dx = i64::from(p[3] - dux);
        if (sx - dx).abs() < LS_MV_MAX && (sy - dy).abs() < LS_MV_MAX {
            a00 += ls_product(sx, sx) + 8;
            a01 += ls_product(sx, sy) + 4;
            a11 += ls_product(sy, sy) + 8;
            bx0 += ls_product(sx, dx) + 8;
            bx1 += ls_product(sy, dx) + 4;
            by0 += ls_product(sx, dy) + 4;
            by1 += ls_product(sy, dy) + 8;
        }
    }
    let det = a00 * a11 - a01 * a01;
    if det == 0 {
        return None;
    }
    let (mut div_factor, mut div_shift) = resolve_divisor_64(det);
    div_shift -= WARPEDMODEL_PREC_BITS as i32;
    if div_shift < 0 {
        let neg = (-div_shift) as u32;
        if neg >= 63 {
            return None;
        }
        div_factor = div_factor.saturating_mul(1i64 << neg);
        div_shift = 0;
    }
    let sh = div_shift as u32;
    let nondiag = |v: i128| -> i32 {
        let scaled = round2_signed_i128(v.saturating_mul(i128::from(div_factor)), sh);
        clip3(
            -WARPEDMODEL_NONDIAGAFFINE_CLAMP + 1,
            WARPEDMODEL_NONDIAGAFFINE_CLAMP - 1,
            scaled.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        )
    };
    let diag = |v: i128| -> i32 {
        let scaled = round2_signed_i128(v.saturating_mul(i128::from(div_factor)), sh);
        clip3(
            (1 << WARPEDMODEL_PREC_BITS) - WARPEDMODEL_NONDIAGAFFINE_CLAMP + 1,
            (1 << WARPEDMODEL_PREC_BITS) + WARPEDMODEL_NONDIAGAFFINE_CLAMP - 1,
            scaled.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        )
    };
    let p2 = diag(i128::from(a11) * i128::from(bx0) - i128::from(a01) * i128::from(bx1));
    let p3 = nondiag(-i128::from(a01) * i128::from(bx0) + i128::from(a00) * i128::from(bx1));
    let p4 = nondiag(i128::from(a11) * i128::from(by0) - i128::from(a01) * i128::from(by1));
    let p5 = diag(-i128::from(a01) * i128::from(by0) + i128::from(a00) * i128::from(by1));
    let vx64 = i64::from(mv.col) * (1i64 << (WARPEDMODEL_PREC_BITS - 3))
        - (i64::from(mid_x) * i64::from(p2 - (1 << WARPEDMODEL_PREC_BITS))
            + i64::from(mid_y) * i64::from(p3));
    let vy64 = i64::from(mv.row) * (1i64 << (WARPEDMODEL_PREC_BITS - 3))
        - (i64::from(mid_x) * i64::from(p4)
            + i64::from(mid_y) * i64::from(p5 - (1 << WARPEDMODEL_PREC_BITS)));
    let vx = vx64.clamp(
        i64::from(-WARPEDMODEL_TRANS_CLAMP),
        i64::from(WARPEDMODEL_TRANS_CLAMP - 1),
    ) as i32;
    let vy = vy64.clamp(
        i64::from(-WARPEDMODEL_TRANS_CLAMP),
        i64::from(WARPEDMODEL_TRANS_CLAMP - 1),
    ) as i32;
    let params = [vx, vy, p2, p3, p4, p5];
    let (valid, alpha, beta, gamma, delta) = setup_shear(&params);
    if !valid {
        return None;
    }
    Some(GlobalMotionParams {
        gm_type: GM_AFFINE,
        params,
        invalid: false,
        alpha,
        beta,
        gamma,
        delta,
    })
}

// ---- Section 7.11.3 Inter prediction & blending ----

pub(crate) fn predict_inter_block(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    refs: &RefFrameStore,
    st: &mut FrameState,
    tctx: &TileCtx,
    plane: usize,
    px: usize,
    py: usize,
    w: usize,
    h: usize,
) {
    let is_compound = tctx.ref_frame[1] > INTRA_FRAME;
    let is_interintra = tctx.interintra;
    let inter_round0 = 3u32;
    let inter_round1 = if is_compound { 7u32 } else { 11u32 };
    let inter_post_round = 14u32 - (inter_round0 + inter_round1);

    let mut preds = [vec![0i32; w * h], vec![0i32; w * h]];
    let num_refs = if is_compound { 2 } else { 1 };

    for ref_list in 0..num_refs {
        let rf = tctx.ref_frame[ref_list];
        if !(LAST_FRAME..=ALTREF_FRAME).contains(&rf) {
            let mid = 1i32 << (seq.bit_depth - 1);
            preds[ref_list].fill(mid << inter_post_round);
            continue;
        }
        let slot_idx = hdr.ref_frame_idx[(rf - 1) as usize] as usize;
        let Some(ref_slot) = refs.slots[slot_idx].as_ref() else {
            let mid = 1i32 << (seq.bit_depth - 1);
            preds[ref_list].fill(mid << inter_post_round);
            continue;
        };
        // Enforce AV1 Spec Section 5.9.8 reference scaling bounds: [1/16, 2].
        let ref_w = u64::from(ref_slot.frame_width);
        let ref_h = u64::from(ref_slot.frame_height);
        let cur_w = u64::from(hdr.frame_width.max(1));
        let cur_h = u64::from(hdr.frame_height.max(1));
        if ref_w == 0
            || ref_h == 0
            || ref_w > cur_w.saturating_mul(2)
            || cur_w > ref_w.saturating_mul(16)
            || ref_h > cur_h.saturating_mul(2)
            || cur_h > ref_h.saturating_mul(16)
        {
            let mid = 1i32 << (seq.bit_depth - 1);
            preds[ref_list].fill(mid << inter_post_round);
            continue;
        }
        let mv = tctx.mv[ref_list];
        let mode = if is_compound {
            if ref_list == 0 {
                compound_ref0_mode(tctx.y_mode)
            } else {
                compound_ref1_mode(tctx.y_mode)
            }
        } else {
            tctx.y_mode
        };
        let use_gm = mode == GLOBALMV
            && hdr.gm_params[rf as usize].gm_type >= GM_ROTZOOM
            && !hdr.gm_params[rf as usize].invalid;
        let use_lw = tctx.motion_mode == LOCALWARP && ref_list == 0 && !is_compound;
        let allow_warp = w >= 8 && h >= 8 && !hdr.force_integer_mv;

        let warp_gm = if !allow_warp {
            None
        } else if use_gm {
            Some(hdr.gm_params[rf as usize])
        } else if use_lw {
            let mut pts = [[0i32; 4]; MV_MAX_SAMPLES];
            let n = find_warp_samples(hdr, st, tctx, &mut pts);
            estimate_local_warp(&pts, n, mv, tctx.mi_row, tctx.mi_col, tctx.mi_size)
        } else {
            None
        };

        let sub = if plane == 0 { 0 } else { 1 };
        let rw = if plane == 0 {
            ref_slot.frame_width as i32
        } else {
            ((ref_slot.frame_width + 1) >> 1) as i32
        };
        let rh = if plane == 0 {
            ref_slot.frame_height as i32
        } else {
            ((ref_slot.frame_height + 1) >> 1) as i32
        };
        let rstride = if plane == 0 {
            ref_slot.y_stride
        } else {
            ref_slot.uv_stride
        };

        if let Some(gm) = warp_gm {
            warp_plane(
                &ref_slot.planes[plane],
                rstride,
                rw,
                rh,
                &gm,
                sub,
                px as i32,
                py as i32,
                w,
                h,
                inter_round0,
                inter_round1,
                &mut preds[ref_list],
            );
        } else {
            // Exact Section 7.11.3.4 8-tap separable subpel interpolation
            let scale_x = ((ref_slot.frame_width as u64) << REF_SCALE_SHIFT)
                / (hdr.frame_width.max(1) as u64);
            let scale_y = ((ref_slot.frame_height as u64) << REF_SCALE_SHIFT)
                / (hdr.frame_height.max(1) as u64);
            let step_x = (scale_x >> (REF_SCALE_SHIFT - SCALE_SUBPEL_BITS)) as i32;
            let step_y = (scale_y >> (REF_SCALE_SHIFT - SCALE_SUBPEL_BITS)) as i32;
            let mv_x_q4 = if plane == 0 {
                mv.col.saturating_mul(2)
            } else {
                mv.col
            };
            let mv_y_q4 = if plane == 0 {
                mv.row.saturating_mul(2)
            } else {
                mv.row
            };
            let base_x = (i64::from(px as i32) * 16 + i64::from(mv_x_q4))
                .saturating_mul(1i64 << (SCALE_SUBPEL_BITS - SUBPEL_BITS as u32))
                .clamp(i64::from(i32::MIN + 16384), i64::from(i32::MAX - 16384))
                as i32;
            let base_y = (i64::from(py as i32) * 16 + i64::from(mv_y_q4))
                .saturating_mul(1i64 << (SCALE_SUBPEL_BITS - SUBPEL_BITS as u32))
                .clamp(i64::from(i32::MIN + 16384), i64::from(i32::MAX - 16384))
                as i32;
            let fx = tctx.interp_filter[1] as usize;
            let fy = tctx.interp_filter[0] as usize;
            inter_convolve_2d(
                &ref_slot.planes[plane],
                rstride,
                rw,
                rh,
                base_x,
                base_y,
                step_x,
                step_y,
                w,
                h,
                fx,
                fy,
                inter_round0,
                inter_round1,
                &mut preds[ref_list],
            );
        }
    }

    let bd = seq.bit_depth;
    let stride = st.plane_stride(plane);
    if !is_compound && !is_interintra {
        for r in 0..h {
            if py + r >= st.plane_height(plane) {
                break;
            }
            for c in 0..w {
                if px + c >= stride {
                    break;
                }
                st.planes[plane][(py + r) * stride + (px + c)] = clip1(preds[0][r * w + c], bd);
            }
        }
        if tctx.motion_mode == OBMC && plane <= 2 {
            apply_obmc(hdr, refs, st, tctx, plane, px, py, w, h);
        }
        return;
    }

    if is_interintra {
        // Blend intra prediction already in st.planes with preds[0]
        let mask = compute_interintra_mask(tctx, plane, w, h);
        for r in 0..h {
            if py + r >= st.plane_height(plane) {
                break;
            }
            for c in 0..w {
                if px + c >= stride {
                    break;
                }
                let p0 = i32::from(clip1(round2(preds[0][r * w + c], inter_post_round), bd));
                let p1 = i32::from(st.planes[plane][(py + r) * stride + (px + c)]);
                let m = i32::from(mask[r * w + c]);
                st.planes[plane][(py + r) * stride + (px + c)] =
                    clip1(round2(m * p1 + (64 - m) * p0, 6), bd);
            }
        }
        return;
    }

    // Compound modes
    match tctx.compound_type {
        COMPOUND_AVERAGE => {
            for r in 0..h {
                if py + r >= st.plane_height(plane) {
                    break;
                }
                for c in 0..w {
                    if px + c >= stride {
                        break;
                    }
                    let v = round2(
                        preds[0][r * w + c] + preds[1][r * w + c],
                        1 + inter_post_round,
                    );
                    st.planes[plane][(py + r) * stride + (px + c)] = clip1(v, bd);
                }
            }
        }
        COMPOUND_DISTANCE => {
            let (fwd_w, bck_w) =
                compute_distance_weights(seq, hdr, tctx.ref_frame[0], tctx.ref_frame[1]);
            for r in 0..h {
                if py + r >= st.plane_height(plane) {
                    break;
                }
                for c in 0..w {
                    if px + c >= stride {
                        break;
                    }
                    let v = round2(
                        fwd_w * preds[0][r * w + c] + bck_w * preds[1][r * w + c],
                        4 + inter_post_round,
                    );
                    st.planes[plane][(py + r) * stride + (px + c)] = clip1(v, bd);
                }
            }
        }
        COMPOUND_WEDGE => {
            let mask_y =
                compute_wedge_mask(tctx.mi_size, tctx.wedge_index as usize, tctx.wedge_sign);
            let sub = if plane == 0 { 0 } else { 1 };
            let mw = w << sub;
            for r in 0..h {
                if py + r >= st.plane_height(plane) {
                    break;
                }
                for c in 0..w {
                    if px + c >= stride {
                        break;
                    }
                    let m = if sub == 0 {
                        i32::from(mask_y[r * mw + c])
                    } else {
                        round2(
                            i32::from(mask_y[(2 * r) * mw + 2 * c])
                                + i32::from(mask_y[(2 * r) * mw + 2 * c + 1])
                                + i32::from(mask_y[(2 * r + 1) * mw + 2 * c])
                                + i32::from(mask_y[(2 * r + 1) * mw + 2 * c + 1]),
                            2,
                        )
                    };
                    let v = round2(
                        m * preds[0][r * w + c] + (64 - m) * preds[1][r * w + c],
                        6 + inter_post_round,
                    );
                    st.planes[plane][(py + r) * stride + (px + c)] = clip1(v, bd);
                }
            }
        }
        COMPOUND_DIFFWTD => {
            if plane == 0 {
                st.last_diffwtd_mask.resize(w * h, 0);
                let diff_shift = inter_post_round + u32::from(bd.saturating_sub(8));
                for i in 0..(w * h) {
                    let diff = (preds[0][i] - preds[1][i]).abs();
                    let diff = round2(diff, diff_shift);
                    let m = clip3(0, 64, 38 + diff / 16);
                    st.last_diffwtd_mask[i] = if tctx.mask_type != 0 {
                        (64 - m) as u8
                    } else {
                        m as u8
                    };
                }
            }
            let sub = if plane == 0 { 0 } else { 1 };
            let mw = w << sub;
            for r in 0..h {
                if py + r >= st.plane_height(plane) {
                    break;
                }
                for c in 0..w {
                    if px + c >= stride {
                        break;
                    }
                    let m = if sub == 0 {
                        i32::from(st.last_diffwtd_mask[r * mw + c])
                    } else {
                        round2(
                            i32::from(st.last_diffwtd_mask[(2 * r) * mw + 2 * c])
                                + i32::from(st.last_diffwtd_mask[(2 * r) * mw + 2 * c + 1])
                                + i32::from(st.last_diffwtd_mask[(2 * r + 1) * mw + 2 * c])
                                + i32::from(st.last_diffwtd_mask[(2 * r + 1) * mw + 2 * c + 1]),
                            2,
                        )
                    };
                    let v = round2(
                        m * preds[0][r * w + c] + (64 - m) * preds[1][r * w + c],
                        6 + inter_post_round,
                    );
                    st.planes[plane][(py + r) * stride + (px + c)] = clip1(v, bd);
                }
            }
        }
        _ => {}
    }
}

fn inter_convolve_2d(
    src: &[u16],
    stride: usize,
    rw: i32,
    rh: i32,
    base_x: i32,
    base_y: i32,
    step_x: i32,
    step_y: i32,
    w: usize,
    h: usize,
    fx: usize,
    fy: usize,
    round0: u32,
    round1: u32,
    out: &mut [i32],
) {
    let mut filter_x = fx.min(5);
    if w <= 4 {
        if filter_x == EIGHTTAP as usize || filter_x == EIGHTTAP_SHARP as usize {
            filter_x = 4;
        } else if filter_x == EIGHTTAP_SMOOTH as usize {
            filter_x = 5;
        }
    }
    let mut filter_y = fy.min(5);
    if h <= 4 {
        if filter_y == EIGHTTAP as usize || filter_y == EIGHTTAP_SHARP as usize {
            filter_y = 4;
        } else if filter_y == EIGHTTAP_SMOOTH as usize {
            filter_y = 5;
        }
    }
    if w == 0 || h == 0 || rw <= 0 || rh <= 0 || stride == 0 {
        return;
    }
    if src.len() < (rh as usize).saturating_mul(stride) || stride < rw as usize {
        return;
    }
    let inter_h_i64 = ((i64::from(h as i32 - 1) * i64::from(step_y.max(0))
        + ((1i64 << SCALE_SUBPEL_BITS) - 1))
        >> SCALE_SUBPEL_BITS)
        + 8;
    if !(8..=2048).contains(&inter_h_i64) {
        return;
    }
    let inter_h = inter_h_i64 as usize;
    let mut inter_buf = vec![0i32; w * inter_h];
    let y_base_int = base_y >> SCALE_SUBPEL_BITS;
    for r in 0..inter_h {
        let sy = clip3(
            0,
            rh - 1,
            y_base_int.saturating_add(r as i32).saturating_sub(3),
        ) as usize;
        let row_ptr = &src[sy * stride..];
        let mut x_q10 = i64::from(base_x);
        for c in 0..w {
            let sx = (x_q10 >> SCALE_SUBPEL_BITS)
                .clamp(i64::from(i32::MIN + 16), i64::from(i32::MAX - 16))
                as i32;
            let phase = ((x_q10 >> (SCALE_SUBPEL_BITS - SUBPEL_BITS as u32))
                & i64::from(SUBPEL_MASK)) as usize;
            let taps = &SUBPEL_FILTERS[filter_x][phase];
            let mut sum = 0i32;
            for k in 0..8 {
                let cx = clip3(0, rw - 1, sx.saturating_add(k as i32).saturating_sub(3)) as usize;
                sum += i32::from(row_ptr[cx]) * i32::from(taps[k]);
            }
            inter_buf[r * w + c] = round2(sum, round0);
            x_q10 = x_q10.saturating_add(i64::from(step_x));
        }
    }

    let mut vy = i64::from(base_y & ((1 << SCALE_SUBPEL_BITS) - 1));
    for r in 0..h {
        let phase =
            ((vy >> (SCALE_SUBPEL_BITS - SUBPEL_BITS as u32)) & i64::from(SUBPEL_MASK)) as usize;
        let row_off = ((vy >> SCALE_SUBPEL_BITS).max(0) as usize).min(inter_h.saturating_sub(8));
        let taps = &SUBPEL_FILTERS[filter_y][phase];
        for c in 0..w {
            let mut sum = 0i32;
            for k in 0..8 {
                sum += inter_buf[(row_off + k) * w + c] * i32::from(taps[k]);
            }
            out[r * w + c] = round2(sum, round1);
        }
        vy = vy.saturating_add(i64::from(step_y.max(0)));
    }
}

fn warp_plane(
    src: &[u16],
    stride: usize,
    rw: i32,
    rh: i32,
    gm: &GlobalMotionParams,
    sub: usize,
    px: i32,
    py: i32,
    w: usize,
    h: usize,
    round0: u32,
    round1: u32,
    out: &mut [i32],
) {
    if w == 0 || h == 0 || rw <= 0 || rh <= 0 || stride == 0 {
        return;
    }
    if src.len() < (rh as usize).saturating_mul(stride) || stride < rw as usize {
        return;
    }
    let shift_sub = if sub == 0 { 0 } else { 1 };
    let mut inter_buf = [0i32; 8 * 15];
    let mut by = 0usize;
    while by < h {
        let mut bx = 0usize;
        while bx < w {
            let bh = (h - by).min(8);
            let bw = (w - bx).min(8);
            let src_x = (px + bx as i32 + 4) << shift_sub;
            let src_y = (py + by as i32 + 4) << shift_sub;
            let dst_x = i64::from(gm.params[2]) * i64::from(src_x)
                + i64::from(gm.params[3]) * i64::from(src_y)
                + i64::from(gm.params[0]);
            let dst_y = i64::from(gm.params[4]) * i64::from(src_x)
                + i64::from(gm.params[5]) * i64::from(src_y)
                + i64::from(gm.params[1]);
            let x4 = dst_x >> shift_sub;
            let y4 = dst_y >> shift_sub;
            let ix4 = (x4 >> WARPEDMODEL_PREC_BITS) as i32;
            let sx4 = x4 & ((1i64 << WARPEDMODEL_PREC_BITS) - 1);
            let iy4 = (y4 >> WARPEDMODEL_PREC_BITS) as i32;
            let sy4 = y4 & ((1i64 << WARPEDMODEL_PREC_BITS) - 1);
            let alpha = i64::from(gm.alpha);
            let beta = i64::from(gm.beta);
            let gamma = i64::from(gm.gamma);
            let delta = i64::from(gm.delta);

            for i1 in -7i32..8 {
                let iy = clip3(0, rh - 1, iy4.saturating_add(i1)) as usize;
                let row_ptr = &src[iy * stride..];
                for i2 in -4i32..4 {
                    let sx = sx4 + alpha * i64::from(i2) + beta * i64::from(i1);
                    let offs = (round2_i64(sx, WARPEDDIFF_PREC_BITS) + WARPEDPIXEL_PREC_SHIFTS)
                        .clamp(0, WARPEDPIXEL_PREC_SHIFTS * 3)
                        as usize;
                    let taps = &WARPED_FILTERS[offs];
                    let mut sum = 0i32;
                    for i3 in 0..8 {
                        let cx = clip3(
                            0,
                            rw - 1,
                            ix4.saturating_add(i2)
                                .saturating_sub(3)
                                .saturating_add(i3 as i32),
                        ) as usize;
                        sum += i32::from(row_ptr[cx]) * i32::from(taps[i3]);
                    }
                    inter_buf[((i1 + 7) as usize) * 8 + (i2 + 4) as usize] = round2(sum, round0);
                }
            }
            for i1 in -4i32..(bh as i32 - 4) {
                for i2 in -4i32..(bw as i32 - 4) {
                    let sy = sy4 + gamma * i64::from(i2) + delta * i64::from(i1);
                    let offs = (round2_i64(sy, WARPEDDIFF_PREC_BITS) + WARPEDPIXEL_PREC_SHIFTS)
                        .clamp(0, WARPEDPIXEL_PREC_SHIFTS * 3)
                        as usize;
                    let taps = &WARPED_FILTERS[offs];
                    let mut sum = 0i32;
                    for i3 in 0..8 {
                        sum += inter_buf[((i1 + i3 as i32 + 4) as usize) * 8 + (i2 + 4) as usize]
                            * i32::from(taps[i3]);
                    }
                    out[(by + (i1 + 4) as usize) * w + (bx + (i2 + 4) as usize)] =
                        round2(sum, round1);
                }
            }
            bx += 8;
        }
        by += 8;
    }
}

fn compute_distance_weights(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
    ref0: i8,
    ref1: i8,
) -> (i32, i32) {
    let d1 = get_relative_dist_abs(seq, hdr, ref0).clamp(0, MAX_FRAME_DISTANCE);
    let d0 = get_relative_dist_abs(seq, hdr, ref1).clamp(0, MAX_FRAME_DISTANCE);
    let order = usize::from(d0 <= d1);
    if d0 == 0 || d1 == 0 {
        return (QUANT_DIST_LOOKUP[3][order], QUANT_DIST_LOOKUP[3][1 - order]);
    }
    let mut i = 0usize;
    while i < 3 {
        let c0 = QUANT_DIST_WEIGHT[i][order];
        let c1 = QUANT_DIST_WEIGHT[i][1 - order];
        if order != 0 {
            if d0 * c0 > d1 * c1 {
                break;
            }
        } else if d0 * c0 < d1 * c1 {
            break;
        }
        i += 1;
    }
    (QUANT_DIST_LOOKUP[i][order], QUANT_DIST_LOOKUP[i][1 - order])
}

fn compute_wedge_mask(mi_size: usize, wedge_index: usize, wedge_sign: u8) -> Vec<u8> {
    const MASK_MASTER_SIZE: usize = 64;
    let bw = NUM_4X4_W[mi_size] * 4;
    let bh = NUM_4X4_H[mi_size] * 4;
    let shape = if bh > bw {
        0
    } else if bh < bw {
        1
    } else {
        2
    };
    let params = WEDGE_CODEBOOK[shape][wedge_index.min(15)];
    let (dir, x_off_u, y_off_u) = (params[0], params[1] as usize, params[2] as usize);
    let xoff = MASK_MASTER_SIZE / 2 - ((x_off_u * bw) >> 3);
    let yoff = MASK_MASTER_SIZE / 2 - ((y_off_u * bh) >> 3);

    // Compute MasterMask[dir][r][c] per AV1 Spec Section 7.11.3.11
    let master_at = |d: u8, r: usize, c: usize| -> u8 {
        match d {
            0 => WEDGE_MASTER_VERTICAL[r], // WEDGE_HORIZONTAL
            1 => WEDGE_MASTER_VERTICAL[c], // WEDGE_VERTICAL
            2 => {
                // WEDGE_OBLIQUE27: MasterMask[OBLIQUE63][c][r]
                let shift = (MASK_MASTER_SIZE / 4) as isize - (c as isize / 2);
                if c % 2 == 0 {
                    WEDGE_MASTER_OBLIQUE_EVEN[(r as isize - shift).clamp(0, 63) as usize]
                } else {
                    WEDGE_MASTER_OBLIQUE_ODD[(r as isize - (shift - 1)).clamp(0, 63) as usize]
                }
            }
            3 => {
                // WEDGE_OBLIQUE63
                let shift = (MASK_MASTER_SIZE / 4) as isize - (r as isize / 2);
                if r % 2 == 0 {
                    WEDGE_MASTER_OBLIQUE_EVEN[(c as isize - shift).clamp(0, 63) as usize]
                } else {
                    WEDGE_MASTER_OBLIQUE_ODD[(c as isize - (shift - 1)).clamp(0, 63) as usize]
                }
            }
            4 => {
                // WEDGE_OBLIQUE117: 64 - MasterMask[OBLIQUE63][r][63 - c]
                let cc = 63 - c;
                let shift = (MASK_MASTER_SIZE / 4) as isize - (r as isize / 2);
                let m = if r % 2 == 0 {
                    WEDGE_MASTER_OBLIQUE_EVEN[(cc as isize - shift).clamp(0, 63) as usize]
                } else {
                    WEDGE_MASTER_OBLIQUE_ODD[(cc as isize - (shift - 1)).clamp(0, 63) as usize]
                };
                64 - m
            }
            _ => {
                // WEDGE_OBLIQUE153: 64 - MasterMask[OBLIQUE63][c][63 - r]
                let rr = 63 - r;
                let shift = (MASK_MASTER_SIZE / 4) as isize - (c as isize / 2);
                let m = if c % 2 == 0 {
                    WEDGE_MASTER_OBLIQUE_EVEN[(rr as isize - shift).clamp(0, 63) as usize]
                } else {
                    WEDGE_MASTER_OBLIQUE_ODD[(rr as isize - (shift - 1)).clamp(0, 63) as usize]
                };
                64 - m
            }
        }
    };

    let mut sum = 0u32;
    for i in 0..bw {
        sum += u32::from(master_at(dir, yoff, xoff + i));
    }
    for i in 1..bh {
        sum += u32::from(master_at(dir, yoff + i, xoff));
    }
    let denom = (bw + bh - 1) as u32;
    let avg = (sum + denom / 2) / denom;
    let flip_sign = avg < 32;
    let invert = (wedge_sign != 0) != flip_sign;

    let mut mask = vec![32u8; bw * bh];
    for r in 0..bh {
        for c in 0..bw {
            let m = master_at(dir, yoff + r, xoff + c);
            mask[r * bw + c] = if invert { 64 - m } else { m };
        }
    }
    mask
}

fn compute_interintra_mask(tctx: &TileCtx, plane: usize, w: usize, h: usize) -> Vec<u8> {
    if tctx.wedge_interintra {
        let mask_y = compute_wedge_mask(tctx.mi_size, tctx.wedge_index as usize, tctx.wedge_sign);
        if plane == 0 {
            return mask_y;
        }
        let mw = w * 2;
        let mut out = vec![0u8; w * h];
        for r in 0..h {
            for c in 0..w {
                out[r * w + c] = round2(
                    i32::from(mask_y[(2 * r) * mw + 2 * c])
                        + i32::from(mask_y[(2 * r) * mw + 2 * c + 1])
                        + i32::from(mask_y[(2 * r + 1) * mw + 2 * c])
                        + i32::from(mask_y[(2 * r + 1) * mw + 2 * c + 1]),
                    2,
                ) as u8;
            }
        }
        return out;
    }
    let mut out = vec![32u8; w * h];
    let size_scale = (64usize / w.max(h)).max(1);
    match tctx.interintra_mode {
        II_V_PRED => {
            for r in 0..h {
                let wt = II_WEIGHTS_1D[(r * size_scale).min(127)];
                for c in 0..w {
                    out[r * w + c] = wt;
                }
            }
        }
        II_H_PRED => {
            for r in 0..h {
                for c in 0..w {
                    out[r * w + c] = II_WEIGHTS_1D[(c * size_scale).min(127)];
                }
            }
        }
        II_SMOOTH_PRED => {
            for r in 0..h {
                for c in 0..w {
                    let wt = if r < c {
                        II_WEIGHTS_1D[(r * size_scale).min(127)]
                    } else {
                        II_WEIGHTS_1D[(c * size_scale).min(127)]
                    };
                    out[r * w + c] = wt;
                }
            }
        }
        _ => {}
    }
    out
}

fn obmc_mask(n: usize) -> &'static [u8] {
    match n {
        0..=2 => &OBMC_MASK_2,
        3..=4 => &OBMC_MASK_4,
        5..=8 => &OBMC_MASK_8,
        9..=16 => &OBMC_MASK_16,
        _ => &OBMC_MASK_32,
    }
}

fn apply_obmc(
    hdr: &Av1FrameHeader,
    refs: &RefFrameStore,
    st: &mut FrameState,
    tctx: &TileCtx,
    plane: usize,
    px: usize,
    py: usize,
    w: usize,
    h: usize,
) {
    let sub = if plane == 0 { 0 } else { 1 };
    let stride = st.plane_stride(plane);
    let max_h = st.plane_height(plane);
    let bw4 = NUM_4X4_W[tctx.mi_size];
    let bh4 = NUM_4X4_H[tctx.mi_size];

    // Above edge overlap (AV1 Spec Section 7.11.3.9: only when plane residual size >= BLOCK_8X8)
    if tctx.avail_u && w >= 8 && h >= 8 {
        let ov_h = (h / 2).min(32 >> sub);
        let mask = obmc_mask(ov_h);
        let n_limit = 4usize.min(floor_log2(bw4 as u32) as usize);
        let mut n_count = 0usize;
        let mut c4 = 0usize;
        while n_count < n_limit && c4 < bw4 && tctx.mi_col + c4 < hdr.mi_cols {
            let cand_col = (tctx.mi_col + c4) | 1;
            let cand_col = cand_col.min(hdr.mi_cols - 1);
            let idx = st.mi_idx(tctx.mi_row - 1, cand_col);
            let step = (NUM_4X4_W[st.mi_sizes[idx] as usize])
                .clamp(2, 16)
                .min(bw4 - c4);
            if st.is_inters[idx] && st.ref_frames[idx][0] > INTRA_FRAME {
                n_count += 1;
                let rf = st.ref_frames[idx][0];
                let slot_idx = hdr.ref_frame_idx[(rf - 1) as usize] as usize;
                if let Some(ref_slot) = refs.slots[slot_idx].as_ref() {
                    let mv = st.mvs[idx][0];
                    let x0 = px + ((c4 * 4) >> sub);
                    let seg_w = ((step * 4) >> sub).max(1).min(w - ((c4 * 4) >> sub));
                    let mut nb_pred = vec![0i32; seg_w * ov_h];
                    let rw = if plane == 0 {
                        ref_slot.frame_width as i32
                    } else {
                        ((ref_slot.frame_width + 1) >> 1) as i32
                    };
                    let rh = if plane == 0 {
                        ref_slot.frame_height as i32
                    } else {
                        ((ref_slot.frame_height + 1) >> 1) as i32
                    };
                    let rstride = if plane == 0 {
                        ref_slot.y_stride
                    } else {
                        ref_slot.uv_stride
                    };
                    let mv_x = if plane == 0 { mv.col * 2 } else { mv.col };
                    let mv_y = if plane == 0 { mv.row * 2 } else { mv.row };
                    let fx = st.interp_filters[idx][1] as usize;
                    let fy = st.interp_filters[idx][0] as usize;
                    inter_convolve_2d(
                        &ref_slot.planes[plane],
                        rstride,
                        rw,
                        rh,
                        (x0 as i32 * 16 + mv_x) << (SCALE_SUBPEL_BITS - SUBPEL_BITS as u32),
                        (py as i32 * 16 + mv_y) << (SCALE_SUBPEL_BITS - SUBPEL_BITS as u32),
                        1 << SCALE_SUBPEL_BITS,
                        1 << SCALE_SUBPEL_BITS,
                        seg_w,
                        ov_h,
                        fx,
                        fy,
                        3,
                        11,
                        &mut nb_pred,
                    );
                    for r in 0..ov_h {
                        if py + r >= max_h {
                            break;
                        }
                        let m = i32::from(mask[r.min(mask.len() - 1)]);
                        for c in 0..seg_w {
                            if x0 + c >= stride {
                                break;
                            }
                            let dst = &mut st.planes[plane][(py + r) * stride + (x0 + c)];
                            let np = i32::from(clip1(nb_pred[r * seg_w + c], st.bit_depth));
                            *dst =
                                clip1(round2(m * i32::from(*dst) + (64 - m) * np, 6), st.bit_depth);
                        }
                    }
                }
            }
            c4 += step;
        }
    }

    // Left edge overlap
    if tctx.avail_l {
        let ov_w = (w / 2).min(32 >> sub);
        let mask = obmc_mask(ov_w);
        let n_limit = 4usize.min(floor_log2(bh4 as u32) as usize);
        let mut n_count = 0usize;
        let mut r4 = 0usize;
        while n_count < n_limit && r4 < bh4 && tctx.mi_row + r4 < hdr.mi_rows {
            let cand_row = (tctx.mi_row + r4) | 1;
            let cand_row = cand_row.min(hdr.mi_rows - 1);
            let idx = st.mi_idx(cand_row, tctx.mi_col - 1);
            let step = (NUM_4X4_H[st.mi_sizes[idx] as usize])
                .clamp(2, 16)
                .min(bh4 - r4);
            if st.is_inters[idx] && st.ref_frames[idx][0] > INTRA_FRAME {
                n_count += 1;
                let rf = st.ref_frames[idx][0];
                let slot_idx = hdr.ref_frame_idx[(rf - 1) as usize] as usize;
                if let Some(ref_slot) = refs.slots[slot_idx].as_ref() {
                    let mv = st.mvs[idx][0];
                    let y0 = py + ((r4 * 4) >> sub);
                    let seg_h = ((step * 4) >> sub).max(1).min(h - ((r4 * 4) >> sub));
                    let mut nb_pred = vec![0i32; ov_w * seg_h];
                    let rw = if plane == 0 {
                        ref_slot.frame_width as i32
                    } else {
                        ((ref_slot.frame_width + 1) >> 1) as i32
                    };
                    let rh = if plane == 0 {
                        ref_slot.frame_height as i32
                    } else {
                        ((ref_slot.frame_height + 1) >> 1) as i32
                    };
                    let rstride = if plane == 0 {
                        ref_slot.y_stride
                    } else {
                        ref_slot.uv_stride
                    };
                    let mv_x = if plane == 0 { mv.col * 2 } else { mv.col };
                    let mv_y = if plane == 0 { mv.row * 2 } else { mv.row };
                    let fx = st.interp_filters[idx][1] as usize;
                    let fy = st.interp_filters[idx][0] as usize;
                    inter_convolve_2d(
                        &ref_slot.planes[plane],
                        rstride,
                        rw,
                        rh,
                        (px as i32 * 16 + mv_x) << (SCALE_SUBPEL_BITS - SUBPEL_BITS as u32),
                        (y0 as i32 * 16 + mv_y) << (SCALE_SUBPEL_BITS - SUBPEL_BITS as u32),
                        1 << SCALE_SUBPEL_BITS,
                        1 << SCALE_SUBPEL_BITS,
                        ov_w,
                        seg_h,
                        fx,
                        fy,
                        3,
                        11,
                        &mut nb_pred,
                    );
                    for r in 0..seg_h {
                        if y0 + r >= max_h {
                            break;
                        }
                        for c in 0..ov_w {
                            if px + c >= stride {
                                break;
                            }
                            let m = i32::from(mask[c.min(mask.len() - 1)]);
                            let dst = &mut st.planes[plane][(y0 + r) * stride + (px + c)];
                            let np = i32::from(clip1(nb_pred[r * ov_w + c], st.bit_depth));
                            *dst =
                                clip1(round2(m * i32::from(*dst) + (64 - m) * np, 6), st.bit_depth);
                        }
                    }
                }
            }
            r4 += step;
        }
    }
}

// ---- Section 5.9.25 skip_mode_params ----

pub(crate) fn compute_skip_mode_frames(
    seq: &Av1SequenceHeader,
    hdr: &Av1FrameHeader,
) -> (bool, [i8; 2]) {
    if hdr.frame_type == super::KEY_FRAME
        || hdr.frame_type == super::INTRA_ONLY_FRAME
        || !hdr.reference_select
        || !seq.enable_order_hint
    {
        return (false, [REF_NONE; 2]);
    }
    let mut forward_idx: i8 = -1;
    let mut backward_idx: i8 = -1;
    let mut forward_hint = 0i32;
    let mut backward_hint = 0i32;
    for i in 0..REFS_PER_FRAME {
        let rf = (LAST_FRAME as usize) + i;
        let ref_hint = hdr.ref_order_hints[rf];
        let d = get_relative_dist(seq, ref_hint, hdr.order_hint);
        if d < 0 {
            if forward_idx < 0 || get_relative_dist(seq, ref_hint, forward_hint as u32) > 0 {
                forward_idx = i as i8;
                forward_hint = ref_hint as i32;
            }
        } else if d > 0
            && (backward_idx < 0 || get_relative_dist(seq, ref_hint, backward_hint as u32) < 0)
        {
            backward_idx = i as i8;
            backward_hint = ref_hint as i32;
        }
    }
    if forward_idx < 0 {
        return (false, [REF_NONE; 2]);
    }
    if backward_idx >= 0 {
        let f0 = LAST_FRAME + forward_idx;
        let f1 = LAST_FRAME + backward_idx;
        return (true, [f0.min(f1), f0.max(f1)]);
    }
    // Second forward frame fallback
    let mut second_idx: i8 = -1;
    let mut second_hint = 0i32;
    for i in 0..REFS_PER_FRAME {
        let rf = (LAST_FRAME as usize) + i;
        let ref_hint = hdr.ref_order_hints[rf];
        let d = get_relative_dist(seq, ref_hint, forward_hint as u32);
        if d < 0 && (second_idx < 0 || get_relative_dist(seq, ref_hint, second_hint as u32) > 0) {
            second_idx = i as i8;
            second_hint = ref_hint as i32;
        }
    }
    if second_idx < 0 {
        return (false, [REF_NONE; 2]);
    }
    let f0 = LAST_FRAME + forward_idx;
    let f1 = LAST_FRAME + second_idx;
    (true, [f0.min(f1), f0.max(f1)])
}

// ---- Section 5.9.2 frame_refs_short_signaling helpers ----

pub(crate) fn find_short_signaling_refs(
    seq: &Av1SequenceHeader,
    refs: &RefFrameStore,
    order_hint: u32,
    last_frame_idx: usize,
    gold_frame_idx: usize,
) -> [u8; REFS_PER_FRAME] {
    let mut out = [0u8; REFS_PER_FRAME];
    let mut used = [false; NUM_REF_FRAMES];
    let mut shifted = [0i32; NUM_REF_FRAMES];
    let cur = 1i32 << (seq.order_hint_bits.max(1) - 1);
    for i in 0..NUM_REF_FRAMES {
        if let Some(s) = refs.slots[i].as_ref() {
            shifted[i] = cur + get_relative_dist(seq, s.order_hint, order_hint);
        }
    }
    let set_ref =
        |out: &mut [u8; REFS_PER_FRAME], used: &mut [bool; NUM_REF_FRAMES], rf: i8, slot: usize| {
            out[(rf - 1) as usize] = slot as u8;
            used[slot] = true;
        };
    set_ref(&mut out, &mut used, LAST_FRAME, last_frame_idx.min(7));
    set_ref(&mut out, &mut used, GOLDEN_FRAME, gold_frame_idx.min(7));

    let find_latest_backward = |used: &[bool; NUM_REF_FRAMES]| -> Option<usize> {
        let mut best = None;
        let mut best_h = -1i32;
        for i in 0..NUM_REF_FRAMES {
            if !used[i] && refs.slots[i].is_some() && shifted[i] > cur && shifted[i] > best_h {
                best = Some(i);
                best_h = shifted[i];
            }
        }
        best
    };
    let find_earliest_backward = |used: &[bool; NUM_REF_FRAMES]| -> Option<usize> {
        let mut best = None;
        let mut best_h = i32::MAX;
        for i in 0..NUM_REF_FRAMES {
            if !used[i] && refs.slots[i].is_some() && shifted[i] > cur && shifted[i] < best_h {
                best = Some(i);
                best_h = shifted[i];
            }
        }
        best
    };
    let find_latest_forward = |used: &[bool; NUM_REF_FRAMES]| -> Option<usize> {
        let mut best = None;
        let mut best_h = -1i32;
        for i in 0..NUM_REF_FRAMES {
            if !used[i] && refs.slots[i].is_some() && shifted[i] <= cur && shifted[i] > best_h {
                best = Some(i);
                best_h = shifted[i];
            }
        }
        best
    };

    if let Some(i) = find_latest_backward(&used) {
        set_ref(&mut out, &mut used, ALTREF_FRAME, i);
    }
    if let Some(i) = find_earliest_backward(&used) {
        set_ref(&mut out, &mut used, BWDREF_FRAME, i);
    }
    if let Some(i) = find_earliest_backward(&used) {
        set_ref(&mut out, &mut used, ALTREF2_FRAME, i);
    }
    for rf in [
        LAST2_FRAME,
        LAST3_FRAME,
        BWDREF_FRAME,
        ALTREF2_FRAME,
        ALTREF_FRAME,
    ] {
        if out[(rf - 1) as usize] == 0 && !used[0] {
            if let Some(i) = find_latest_forward(&used) {
                set_ref(&mut out, &mut used, rf, i);
            }
        }
    }
    out
}

// Keep block loop-filter helper here for inter ref/mode deltas
#[inline]
pub(crate) fn compute_block_lf_levels_full(
    hdr: &Av1FrameHeader,
    seg_id: usize,
    delta_lf: &[i32; 4],
    ref_frame0: i8,
    y_mode: u8,
) -> [i32; 4] {
    let mut out = [0i32; 4];
    let r_idx = (ref_frame0.max(0) as usize).min(TOTAL_REFS_PER_FRAME - 1);
    let m_idx = mode_to_lf_delta_idx(y_mode);
    for dir in 0..4 {
        let mut lvl = hdr.loop_filter_level[dir];
        if hdr.delta_lf_present {
            lvl = clip3(0, 63, lvl + delta_lf[dir]);
        }
        let feat = match dir {
            0 => SEG_LVL_ALT_LF_Y_V,
            1 => SEG_LVL_ALT_LF_Y_H,
            2 => SEG_LVL_ALT_LF_U,
            _ => SEG_LVL_ALT_LF_V,
        };
        if hdr.seg_enabled && hdr.seg_feature_enabled[seg_id][feat] {
            lvl = clip3(0, 63, lvl + hdr.seg_feature_data[seg_id][feat]);
        }
        if hdr.loop_filter_delta_enabled {
            lvl = clip3(
                0,
                63,
                lvl + hdr.loop_filter_ref_deltas[r_idx] + hdr.loop_filter_mode_deltas[m_idx],
            );
        }
        out[dir] = lvl;
    }
    out
}

// Unused helper kept minimal
pub(crate) fn _unused_keep() {
    let _ = (MF_E_UNSUPPORTED_BYTESTREAM_TYPE,);
}

#[cfg(test)]
mod entry953_tests {
    use super::*;

    #[test]
    fn entry953_setup_shear_extreme_warp_params_no_overflow() {
        let extreme_cases = [
            [0, 0, i32::MIN, i32::MAX, i32::MAX, i32::MIN],
            [0, 0, i32::MAX, i32::MIN, i32::MIN, i32::MAX],
            [0, 0, 1 << 16, i32::MAX, i32::MAX, i32::MIN],
            [0, 0, -(1 << 16), i32::MAX, i32::MIN, i32::MAX],
            [i32::MIN, i32::MAX, 0x40, i32::MAX, i32::MAX, 0],
        ];
        for params in &extreme_cases {
            let _ = setup_shear(params);
        }
    }
}
