//! Pure-Rust ITU-T Rec. H.265 Section 9.3 CABAC binary arithmetic decoder
//! and I/P/B-slice context initialization.
//!
//! Written strictly from the public ITU-T Rec. H.265 specification.

use super::tables::{
    CTX_IDX_MAP_4X4, INIT_ABS_MVD_GREATER0, INIT_ABS_MVD_GREATER1, INIT_CBF_CB_CR, INIT_CBF_LUMA,
    INIT_CODED_SUB_BLOCK_FLAG, INIT_COEFF_ABS_GREATER1, INIT_COEFF_ABS_GREATER2,
    INIT_CU_QP_DELTA_ABS, INIT_CU_SKIP_FLAG, INIT_CU_TRANSQUANT_BYPASS_FLAG, INIT_INTER_PRED_IDC,
    INIT_INTRA_CHROMA_PRED_MODE, INIT_LAST_SIG_COEFF_PREFIX, INIT_MERGE_FLAG, INIT_MERGE_IDX,
    INIT_MVP_FLAG, INIT_PART_MODE, INIT_PRED_MODE_FLAG, INIT_PREV_INTRA_LUMA_PRED_FLAG,
    INIT_REF_IDX, INIT_RQT_ROOT_CBF, INIT_SAO_MERGE_FLAG, INIT_SAO_TYPE_IDX, INIT_SIG_COEFF_FLAG,
    INIT_SPLIT_CU_FLAG, INIT_SPLIT_TRANSFORM_FLAG, INIT_TRANSFORM_SKIP_FLAG, RANGE_TAB_LPS,
    TRANS_IDX_LPS, TRANS_IDX_MPS,
};

/// Single CABAC adaptive probability state (`pStateIdx` in `0..=63`, `valMps` in `0..=1`).
#[derive(Debug, Clone, Copy)]
pub struct CabacState {
    pub p_state_idx: u8,
    pub val_mps: u8,
}

impl CabacState {
    /// Initializes a context variable from `initValue` and `SliceQpY`
    /// (ITU-T H.265 Section 9.3.2.2, Eq. 9-5).
    #[inline]
    pub fn from_init(init_value: u8, slice_qp_y: i32) -> Self {
        let qp = slice_qp_y.clamp(0, 51);
        let slope_idx = i32::from(init_value >> 4);
        let offset_idx = i32::from(init_value & 15);
        let m = slope_idx * 5 - 45;
        let n = (offset_idx << 3) - 16;
        let pre_ctx_state = (((m * qp) >> 4) + n).clamp(1, 126);
        if pre_ctx_state <= 63 {
            Self {
                p_state_idx: (63 - pre_ctx_state) as u8,
                val_mps: 0,
            }
        } else {
            Self {
                p_state_idx: (pre_ctx_state - 64) as u8,
                val_mps: 1,
            }
        }
    }
}

/// All CABAC context models used for I/P/B-slice decoding (ITU-T H.265 Tables 9-6..9-35).
#[derive(Debug, Clone)]
pub struct CabacContexts {
    pub sao_merge_flag: [CabacState; 1],
    pub sao_type_idx: [CabacState; 1],
    pub split_cu_flag: [CabacState; 3],
    pub cu_transquant_bypass_flag: [CabacState; 1],
    pub cu_skip_flag: [CabacState; 3],
    pub pred_mode_flag: [CabacState; 1],
    pub part_mode: [CabacState; 4],
    pub prev_intra_luma_pred_flag: [CabacState; 1],
    pub intra_chroma_pred_mode: [CabacState; 1],
    pub rqt_root_cbf: [CabacState; 1],
    pub merge_flag: [CabacState; 1],
    pub merge_idx: [CabacState; 1],
    pub inter_pred_idc: [CabacState; 5],
    pub ref_idx: [CabacState; 2],
    pub mvp_flag: [CabacState; 1],
    pub cbf_luma: [CabacState; 2],
    pub cbf_cb_cr: [CabacState; 4],
    pub split_transform_flag: [CabacState; 3],
    pub abs_mvd_greater0: [CabacState; 1],
    pub abs_mvd_greater1: [CabacState; 1],
    pub cu_qp_delta_abs: [CabacState; 2],
    pub transform_skip_flag: [CabacState; 2],
    pub last_sig_coeff_x_prefix: [CabacState; 18],
    pub last_sig_coeff_y_prefix: [CabacState; 18],
    pub coded_sub_block_flag: [CabacState; 4],
    pub sig_coeff_flag: [CabacState; 42],
    pub coeff_abs_greater1: [CabacState; 24],
    pub coeff_abs_greater2: [CabacState; 6],
}

impl CabacContexts {
    /// Initializes all context variables for `init_type` (`0 = I`, `1 = P`, `2 = B`)
    /// and `slice_qp_y` (ITU-T H.265 Table 9-5 and Section 9.3.2.2).
    pub fn init_slice(init_type: usize, slice_qp_y: i32) -> Self {
        fn init_arr<const N: usize>(vals: &[u8; N], qp: i32) -> [CabacState; N] {
            let mut out = [CabacState {
                p_state_idx: 0,
                val_mps: 0,
            }; N];
            for i in 0..N {
                out[i] = CabacState::from_init(vals[i], qp);
            }
            out
        }
        let it = init_type.min(2);
        let inter_it = if it == 0 { 0 } else { it - 1 };
        Self {
            sao_merge_flag: init_arr(&INIT_SAO_MERGE_FLAG[it], slice_qp_y),
            sao_type_idx: init_arr(&INIT_SAO_TYPE_IDX[it], slice_qp_y),
            split_cu_flag: init_arr(&INIT_SPLIT_CU_FLAG[it], slice_qp_y),
            cu_transquant_bypass_flag: init_arr(&INIT_CU_TRANSQUANT_BYPASS_FLAG[it], slice_qp_y),
            cu_skip_flag: init_arr(&INIT_CU_SKIP_FLAG[inter_it], slice_qp_y),
            pred_mode_flag: init_arr(&INIT_PRED_MODE_FLAG[inter_it], slice_qp_y),
            part_mode: init_arr(&INIT_PART_MODE[it], slice_qp_y),
            prev_intra_luma_pred_flag: init_arr(&INIT_PREV_INTRA_LUMA_PRED_FLAG[it], slice_qp_y),
            intra_chroma_pred_mode: init_arr(&INIT_INTRA_CHROMA_PRED_MODE[it], slice_qp_y),
            rqt_root_cbf: init_arr(&INIT_RQT_ROOT_CBF[inter_it], slice_qp_y),
            merge_flag: init_arr(&INIT_MERGE_FLAG[inter_it], slice_qp_y),
            merge_idx: init_arr(&INIT_MERGE_IDX[inter_it], slice_qp_y),
            inter_pred_idc: init_arr(&INIT_INTER_PRED_IDC[inter_it], slice_qp_y),
            ref_idx: init_arr(&INIT_REF_IDX[inter_it], slice_qp_y),
            mvp_flag: init_arr(&INIT_MVP_FLAG[inter_it], slice_qp_y),
            cbf_luma: init_arr(&INIT_CBF_LUMA[it], slice_qp_y),
            cbf_cb_cr: init_arr(&INIT_CBF_CB_CR[it], slice_qp_y),
            split_transform_flag: init_arr(&INIT_SPLIT_TRANSFORM_FLAG[it], slice_qp_y),
            abs_mvd_greater0: init_arr(&INIT_ABS_MVD_GREATER0[inter_it], slice_qp_y),
            abs_mvd_greater1: init_arr(&INIT_ABS_MVD_GREATER1[inter_it], slice_qp_y),
            cu_qp_delta_abs: init_arr(&INIT_CU_QP_DELTA_ABS[it], slice_qp_y),
            transform_skip_flag: init_arr(&INIT_TRANSFORM_SKIP_FLAG[it], slice_qp_y),
            last_sig_coeff_x_prefix: init_arr(&INIT_LAST_SIG_COEFF_PREFIX[it], slice_qp_y),
            last_sig_coeff_y_prefix: init_arr(&INIT_LAST_SIG_COEFF_PREFIX[it], slice_qp_y),
            coded_sub_block_flag: init_arr(&INIT_CODED_SUB_BLOCK_FLAG[it], slice_qp_y),
            sig_coeff_flag: init_arr(&INIT_SIG_COEFF_FLAG[it], slice_qp_y),
            coeff_abs_greater1: init_arr(&INIT_COEFF_ABS_GREATER1[it], slice_qp_y),
            coeff_abs_greater2: init_arr(&INIT_COEFF_ABS_GREATER2[it], slice_qp_y),
        }
    }
}

/// HEVC CABAC arithmetic decoding engine (ITU-T H.265 Section 9.3.4.3).
pub struct HevcCabacDecoder<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
    ivl_curr_range: u32,
    ivl_offset: u32,
    pub ctx: CabacContexts,
}

impl<'a> HevcCabacDecoder<'a> {
    /// Initializes the arithmetic decoder at byte-aligned `byte_pos` for `init_type` (`0 = I`, `1 = P`, `2 = B`).
    pub fn new(data: &'a [u8], byte_pos: usize, init_type: usize, slice_qp_y: i32) -> Self {
        Self::new_with_ctx(
            data,
            byte_pos,
            CabacContexts::init_slice(init_type, slice_qp_y),
        )
    }

    /// Initializes the arithmetic decoder at byte-aligned `byte_pos` with a saved context state
    /// (used for WPP wavefront row sync and tile boundaries).
    pub fn new_with_ctx(data: &'a [u8], byte_pos: usize, ctx: CabacContexts) -> Self {
        let mut dec = Self {
            data,
            byte_pos,
            bit_pos: 0,
            ivl_curr_range: 510,
            ivl_offset: 0,
            ctx,
        };
        let mut init_offset = 0u32;
        for _ in 0..9 {
            init_offset = (init_offset << 1) | u32::from(dec.read_bit());
        }
        dec.ivl_offset = init_offset;
        dec
    }

    /// Re-initializes the arithmetic engine at byte-aligned `byte_pos` while keeping `self.ctx`.
    pub fn reinit_with_ctx(&mut self, byte_pos: usize, ctx: CabacContexts) {
        self.byte_pos = byte_pos;
        self.bit_pos = 0;
        self.ivl_curr_range = 510;
        self.ctx = ctx;
        let mut init_offset = 0u32;
        for _ in 0..9 {
            init_offset = (init_offset << 1) | u32::from(self.read_bit());
        }
        self.ivl_offset = init_offset;
    }

    /// Current byte position rounded up to the next byte boundary (for WPP subset sync).
    #[inline]
    pub fn next_aligned_byte(&self) -> usize {
        if self.bit_pos == 0 {
            self.byte_pos
        } else {
            self.byte_pos.saturating_add(1)
        }
    }

    #[inline]
    fn read_bit(&mut self) -> u8 {
        if self.byte_pos >= self.data.len() {
            return 0;
        }
        let bit = (self.data[self.byte_pos] >> (7 - self.bit_pos)) & 1;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        bit
    }

    #[inline]
    fn renorm_d(&mut self) {
        if self.ivl_curr_range == 0 {
            self.ivl_curr_range = 256;
            return;
        }
        while self.ivl_curr_range < 256 {
            self.ivl_curr_range <<= 1;
            self.ivl_offset = (self.ivl_offset << 1) | u32::from(self.read_bit());
        }
    }

    /// Decodes a single context-modeled bin (`DecodeDecision`, Section 9.3.4.3.2).
    #[inline]
    pub fn decode_decision(
        state: &mut CabacState,
        range: &mut u32,
        offset: &mut u32,
        data: &[u8],
        byte_pos: &mut usize,
        bit_pos: &mut u8,
    ) -> u8 {
        let p_state = (state.p_state_idx & 63) as usize;
        let mps = state.val_mps & 1;
        *bit_pos &= 7;
        let q_range_idx = ((*range >> 6) & 3) as usize;
        let ivl_lps_range = u32::from(RANGE_TAB_LPS[p_state][q_range_idx]);
        *range = (*range).saturating_sub(ivl_lps_range);
        let bin_val;
        if *offset >= *range {
            bin_val = 1 - mps;
            *offset -= *range;
            *range = ivl_lps_range;
            if p_state == 0 {
                state.val_mps = 1 - mps;
            }
            state.p_state_idx = TRANS_IDX_LPS[p_state];
        } else {
            bin_val = mps;
            state.p_state_idx = TRANS_IDX_MPS[p_state];
        }
        while *range < 256 {
            if *range == 0 {
                *range = 256;
                break;
            }
            *range <<= 1;
            let bit = if *byte_pos < data.len() {
                let b = (data[*byte_pos] >> (7 - *bit_pos)) & 1;
                *bit_pos += 1;
                if *bit_pos == 8 {
                    *bit_pos = 0;
                    *byte_pos += 1;
                }
                b
            } else {
                0
            };
            *offset = (*offset << 1) | u32::from(bit);
        }
        bin_val
    }

    /// Helper to decode a context bin by selector closure (keeps borrow checker clean).
    #[inline]
    pub fn decode_bin<F>(&mut self, pick: F) -> u8
    where
        F: FnOnce(&mut CabacContexts) -> &mut CabacState,
    {
        let state = pick(&mut self.ctx);
        Self::decode_decision(
            state,
            &mut self.ivl_curr_range,
            &mut self.ivl_offset,
            self.data,
            &mut self.byte_pos,
            &mut self.bit_pos,
        )
    }

    /// Decodes a single equiprobable bypass bin (`DecodeBypass`, Section 9.3.4.3.4).
    #[inline]
    pub fn decode_bypass(&mut self) -> u8 {
        let bit = self.read_bit();
        self.ivl_offset = (self.ivl_offset << 1) | u32::from(bit);
        if self.ivl_offset >= self.ivl_curr_range {
            self.ivl_offset -= self.ivl_curr_range;
            1
        } else {
            0
        }
    }

    /// Decodes `n` equiprobable bypass bins MSB-first into a `u32`.
    #[inline]
    pub fn decode_bypass_bins(&mut self, n: u32) -> u32 {
        let mut val = 0u32;
        for _ in 0..n.min(32) {
            val = (val << 1) | u32::from(self.decode_bypass());
        }
        val
    }

    /// Decodes a terminate bin (`DecodeTerminate`, Section 9.3.4.3.5).
    #[inline]
    pub fn decode_terminate(&mut self) -> u8 {
        if self.ivl_curr_range <= 2 {
            return 1;
        }
        self.ivl_curr_range -= 2;
        if self.ivl_offset >= self.ivl_curr_range {
            1
        } else {
            self.renorm_d();
            0
        }
    }

    /// Current byte position (for diagnostics / entry points).
    #[inline]
    #[allow(dead_code)]
    pub fn byte_pos(&self) -> usize {
        self.byte_pos
    }

    /// Decodes `sao_type_idx_luma` / `sao_type_idx_chroma` (0 = OFF, 1 = BO, 2 = EO).
    pub fn decode_sao_type_idx(&mut self) -> u8 {
        let b0 = self.decode_bin(|c| &mut c.sao_type_idx[0]);
        if b0 == 0 {
            return 0;
        }
        let b1 = self.decode_bypass();
        if b1 == 0 {
            1
        } else {
            2
        }
    }

    /// Decodes `sao_offset_abs` (truncated unary with `cMax = (1 << (min(bd, 10) - 5)) - 1`).
    pub fn decode_sao_offset_abs(&mut self, bit_depth: u8) -> i32 {
        let c_max = (1i32 << (bit_depth.min(10).saturating_sub(5))) - 1;
        let mut val = 0i32;
        while val < c_max && self.decode_bypass() == 1 {
            val += 1;
        }
        val
    }

    /// Decodes `cu_qp_delta_abs` + optional `cu_qp_delta_sign_flag` (Section 9.3.3).
    pub fn decode_cu_qp_delta(&mut self) -> i32 {
        let mut prefix = 0i32;
        while prefix < 5 {
            let ctx_idx = if prefix == 0 { 0 } else { 1 };
            if self.decode_bin(|c| &mut c.cu_qp_delta_abs[ctx_idx]) == 0 {
                break;
            }
            prefix += 1;
        }
        let abs_val = if prefix < 5 {
            prefix
        } else {
            let mut k = 0u32;
            while k < 16 && self.decode_bypass() == 1 {
                k += 1;
            }
            let rem = self.decode_bypass_bins(k) as i32;
            5 + ((1 << k) - 1) + rem
        };
        if abs_val == 0 {
            0
        } else {
            let sign = self.decode_bypass();
            if sign != 0 {
                -abs_val
            } else {
                abs_val
            }
        }
    }

    /// Decodes `intra_chroma_pred_mode` and resolves to final chroma mode (`0, 1, 10, 26, 34`).
    pub fn decode_intra_chroma_pred_mode(&mut self, luma_pred_mode: u8) -> u8 {
        if self.decode_bin(|c| &mut c.intra_chroma_pred_mode[0]) == 0 {
            return luma_pred_mode;
        }
        let idx = self.decode_bypass_bins(2) as usize;
        const CHROMA_CANDS: [u8; 4] = [0, 26, 10, 1];
        let mode = CHROMA_CANDS[idx];
        if mode == luma_pred_mode {
            34
        } else {
            mode
        }
    }

    /// Decodes `last_sig_coeff_x_prefix` / `last_sig_coeff_y_prefix` (Section 9.3.4.2.3).
    pub fn decode_last_sig_coeff_prefix(
        &mut self,
        is_x: bool,
        log2_trafo_size: u8,
        c_idx: usize,
    ) -> u32 {
        let log2_s = log2_trafo_size.clamp(2, 5);
        let c_max = (u32::from(log2_s) << 1) - 1;
        let (ctx_offset, ctx_shift) = if c_idx == 0 {
            let l = usize::from(log2_s);
            (3 * (l - 2) + ((l - 1) >> 2), (l + 1) >> 2)
        } else {
            (15, usize::from(log2_s) - 2)
        };
        let mut bin_idx = 0u32;
        while bin_idx < c_max {
            let ctx_idx = (ctx_offset + ((bin_idx as usize) >> ctx_shift)).min(17);
            let b = if is_x {
                self.decode_bin(|c| &mut c.last_sig_coeff_x_prefix[ctx_idx])
            } else {
                self.decode_bin(|c| &mut c.last_sig_coeff_y_prefix[ctx_idx])
            };
            if b == 0 {
                break;
            }
            bin_idx += 1;
        }
        bin_idx
    }

    /// Completes `last_sig_coeff` coordinate from prefix + optional bypass suffix.
    pub fn decode_last_sig_coeff_suffix(&mut self, prefix: u32) -> u32 {
        if prefix <= 3 {
            prefix
        } else {
            let count = ((prefix >> 1) - 1).min(29);
            let suffix = self.decode_bypass_bins(count);
            ((2 + (prefix & 1)).wrapping_shl(count)).wrapping_add(suffix)
        }
    }

    /// Decodes `merge_idx` using truncated unary (`cMax = max_num_merge_cand - 1`).
    /// Bin 0 uses `merge_idx[0]`; subsequent bins are bypass (ITU-T H.265 Section 9.3.4.2).
    pub fn decode_merge_idx(&mut self, max_num_merge_cand: usize) -> usize {
        if max_num_merge_cand <= 1 {
            return 0;
        }
        let c_max = max_num_merge_cand.min(64) - 1;
        if self.decode_bin(|c| &mut c.merge_idx[0]) == 0 {
            return 0;
        }
        let mut idx = 1usize;
        while idx < c_max {
            if self.decode_bypass() == 0 {
                break;
            }
            idx += 1;
        }
        idx
    }

    /// Decodes `ref_idx_l0` / `ref_idx_l1` using truncated unary (`cMax = num_ref_active - 1`).
    /// Bins 0 and 1 use context models `ref_idx[0]` and `ref_idx[1]`; remaining bins are bypass.
    pub fn decode_ref_idx(&mut self, num_ref_active: usize) -> usize {
        if num_ref_active <= 1 {
            return 0;
        }
        let c_max = num_ref_active.min(64) - 1;
        let mut idx = 0usize;
        while idx < c_max {
            let b = if idx == 0 {
                self.decode_bin(|c| &mut c.ref_idx[0])
            } else if idx == 1 {
                self.decode_bin(|c| &mut c.ref_idx[1])
            } else {
                self.decode_bypass()
            };
            if b == 0 {
                break;
            }
            idx += 1;
        }
        idx
    }

    /// Decodes `EG1` unsigned bypass integer (used for `abs_mvd_minus2`, Section 9.3.3.4).
    fn decode_eg1(&mut self) -> i32 {
        let mut k = 1u32;
        let mut base = 0u32;
        while k < 20 && self.decode_bypass() == 1 {
            base += 1u32 << k;
            k += 1;
        }
        let rem = self.decode_bypass_bins(k);
        (base + rem) as i32
    }

    /// Decodes `mvd_coding` (ITU-T H.265 Section 7.3.8.7), returning `(mvd_x, mvd_y)`.
    pub fn decode_mvd_coding(&mut self) -> (i32, i32) {
        let g0_x = self.decode_bin(|c| &mut c.abs_mvd_greater0[0]) != 0;
        let g0_y = self.decode_bin(|c| &mut c.abs_mvd_greater0[0]) != 0;
        let g1_x = if g0_x {
            self.decode_bin(|c| &mut c.abs_mvd_greater1[0]) != 0
        } else {
            false
        };
        let g1_y = if g0_y {
            self.decode_bin(|c| &mut c.abs_mvd_greater1[0]) != 0
        } else {
            false
        };
        let mvd_x = if g0_x {
            let abs_val = if g1_x { self.decode_eg1() + 2 } else { 1 };
            if self.decode_bypass() != 0 {
                -abs_val
            } else {
                abs_val
            }
        } else {
            0
        };
        let mvd_y = if g0_y {
            let abs_val = if g1_y { self.decode_eg1() + 2 } else { 1 };
            if self.decode_bypass() != 0 {
                -abs_val
            } else {
                abs_val
            }
        } else {
            0
        };
        (mvd_x, mvd_y)
    }

    /// Decodes `coeff_abs_level_remaining` using truncated Rice + EG(k) (Section 9.3.3.11).
    pub fn decode_coeff_abs_level_remaining(&mut self, c_rice_param: u32) -> i32 {
        let c_rice_param = c_rice_param.min(4);
        let mut prefix = 0u32;
        while prefix < 32 && self.decode_bypass() == 1 {
            prefix += 1;
        }
        if prefix < 4 {
            let rem = self.decode_bypass_bins(c_rice_param);
            ((prefix << c_rice_param).wrapping_add(rem)) as i32
        } else {
            let eg_m = prefix - 4;
            let eg_k = c_rice_param + 1;
            let suffix_bits = eg_m.saturating_add(eg_k).min(30);
            let suffix = self.decode_bypass_bins(suffix_bits);
            let eg_val = (((1u32 << eg_m.min(20)) - 1) << eg_k).wrapping_add(suffix);
            ((4u32 << c_rice_param).wrapping_add(eg_val)) as i32
        }
    }
}

/// Computes `sig_coeff_flag` `ctxIdxInc` (`0..=41`) per ITU-T H.265 Section 9.3.4.2.5.
#[inline]
pub fn sig_coeff_ctx_idx(
    x_c: usize,
    y_c: usize,
    log2_trafo_size: u8,
    c_idx: usize,
    scan_idx: u8,
    prev_csbf: u8,
) -> usize {
    if x_c == 0 && y_c == 0 {
        return if c_idx == 0 { 0 } else { 27 };
    }
    if log2_trafo_size == 2 {
        let base = usize::from(CTX_IDX_MAP_4X4[((y_c & 3) << 2) + (x_c & 3)]);
        return if c_idx == 0 { base } else { 27 + base };
    }
    let x_s = x_c >> 2;
    let y_s = y_c >> 2;
    let x_p = x_c & 3;
    let y_p = y_c & 3;
    let mut sig_ctx = match prev_csbf {
        0 => {
            if x_p + y_p == 0 {
                2
            } else if x_p + y_p < 3 {
                1
            } else {
                0
            }
        }
        1 => {
            if y_p == 0 {
                2
            } else if y_p == 1 {
                1
            } else {
                0
            }
        }
        2 => {
            if x_p == 0 {
                2
            } else if x_p == 1 {
                1
            } else {
                0
            }
        }
        _ => 2,
    };
    if c_idx == 0 {
        if x_s + y_s > 0 {
            sig_ctx += 3;
        }
        if log2_trafo_size == 3 {
            sig_ctx += if scan_idx == 0 { 9 } else { 15 };
        } else {
            sig_ctx += 21;
        }
        sig_ctx
    } else {
        if log2_trafo_size == 3 {
            sig_ctx += 9;
        } else {
            sig_ctx += 12;
        }
        27 + sig_ctx
    }
}

#[cfg(test)]
mod hardening_tests {
    use super::*;

    #[test]
    fn entry848_hevc_cabac_bounds_shift_and_terminate_hardening() {
        let data = [0xFFu8; 64];
        let mut dec = HevcCabacDecoder::new(&data, 0, 99, 999);
        // Repeated decode_terminate must never underflow ivl_curr_range or hang.
        for _ in 0..300 {
            let _ = dec.decode_terminate();
        }
        // Extreme parameters to syntax helpers must never panic or hang.
        let _ = dec.decode_bypass_bins(u32::MAX);
        for log2_s in [0u8, 1, 2, 5, 6, 255] {
            let _ = dec.decode_last_sig_coeff_prefix(true, log2_s, 0);
            let _ = dec.decode_last_sig_coeff_prefix(false, log2_s, 1);
        }
        for pfx in [0u32, 3, 4, 9, 62, 66, u32::MAX] {
            let _ = dec.decode_last_sig_coeff_suffix(pfx);
        }
        for rice in [0u32, 4, 31, 32, u32::MAX] {
            let _ = dec.decode_coeff_abs_level_remaining(rice);
        }
        let _ = dec.decode_merge_idx(usize::MAX);
        let _ = dec.decode_ref_idx(usize::MAX);

        // Corrupt CabacState & zero range in decode_decision must not panic or hang.
        let mut bad_state = CabacState {
            p_state_idx: 255,
            val_mps: 255,
        };
        let mut range = 0u32;
        let mut offset = 0u32;
        let mut bpos = 0usize;
        let mut bitp = 255u8;
        let _ = HevcCabacDecoder::decode_decision(
            &mut bad_state,
            &mut range,
            &mut offset,
            &data,
            &mut bpos,
            &mut bitp,
        );
        assert!(range >= 256);

        // OOB coordinates for 4x4 sig_coeff_ctx_idx must not panic.
        assert!(sig_coeff_ctx_idx(99, 99, 2, 0, 0, 0) < 42);
        assert!(sig_coeff_ctx_idx(99, 99, 2, 1, 0, 0) < 42);
    }
}
