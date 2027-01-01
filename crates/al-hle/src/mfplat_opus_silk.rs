//! Pure-Rust IETF RFC 6716 Section 4.2 SILK decoder and 8/12/16->48 kHz
//! polyphase FIR resampler.
//!
//! Written strictly from the public RFC 6716 specification using Rust `std`
//! only (zero external crates).
#![allow(clippy::needless_range_loop)]

use super::tables::{
    SILK_CB_LAG_NB10, SILK_CB_LAG_NB20, SILK_CB_LAG_WB10, SILK_CB_LAG_WB20,
    SILK_EXCITATION_LSB_ICDF, SILK_EXCITATION_SIGN_ICDF, SILK_GAIN_DELTA_ICDF, SILK_GAIN_LSB_ICDF,
    SILK_GAIN_MSB_ICDF, SILK_LBRR_40_ICDF, SILK_LBRR_60_ICDF, SILK_LSF_COS_Q12,
    SILK_LSF_ORDER_NB_MB, SILK_LSF_ORDER_WB, SILK_LTP_CB0_Q7, SILK_LTP_CB1_Q7, SILK_LTP_CB2_Q7,
    SILK_LTP_FILTER_ICDF, SILK_LTP_PER_INDEX_ICDF, SILK_LTP_SCALE_ICDF, SILK_NLSF_CB1_ICDF,
    SILK_NLSF_CB1_NB_MB, SILK_NLSF_CB1_WB, SILK_NLSF_CB2_IDX_NB_MB, SILK_NLSF_CB2_IDX_WB,
    SILK_NLSF_CB2_NB_MB_ICDF, SILK_NLSF_CB2_WB_ICDF, SILK_NLSF_EXT_ICDF, SILK_NLSF_INTERP_ICDF,
    SILK_NLSF_MIN_DELTA_NB_MB, SILK_NLSF_MIN_DELTA_WB, SILK_NLSF_PRED_A_NB_MB,
    SILK_NLSF_PRED_B_NB_MB, SILK_NLSF_PRED_C_WB, SILK_NLSF_PRED_D_WB, SILK_NLSF_PRED_SEL_NB_MB,
    SILK_NLSF_PRED_SEL_WB, SILK_PITCH_CONTOUR_NB10_ICDF, SILK_PITCH_CONTOUR_NB20_ICDF,
    SILK_PITCH_CONTOUR_WB10_ICDF, SILK_PITCH_CONTOUR_WB20_ICDF, SILK_PITCH_DELTA_ICDF,
    SILK_PITCH_LAG_HIGH_ICDF, SILK_PITCH_LAG_LOW_MB_ICDF, SILK_PITCH_LAG_LOW_NB_ICDF,
    SILK_PITCH_LAG_LOW_WB_ICDF, SILK_PULSES_PER_BLOCK_ICDF, SILK_QUANT_OFFSET_Q10,
    SILK_RATE_LEVEL_ICDF, SILK_SHELL16_ICDF, SILK_SHELL2_ICDF, SILK_SHELL4_ICDF, SILK_SHELL8_ICDF,
    SILK_STEREO_ONLY_CODE_MID_ICDF, SILK_STEREO_PRED_JOINT_ICDF, SILK_STEREO_PRED_QUANT_Q13,
    SILK_TYPE_OFFSET_NO_VAD_ICDF, SILK_TYPE_OFFSET_VAD_ICDF, SILK_UNIFORM3_ICDF,
    SILK_UNIFORM4_ICDF, SILK_UNIFORM5_ICDF,
};
use super::{EcDec, OpusBandwidth};
use std::f64::consts::PI;

const MAX_LPC_ORDER: usize = 16;
const MAX_NB_SUBFR: usize = 4;
const MAX_FRAME_LENGTH: usize = 320; // 20 ms at 16 kHz
const LTC_MEM_LENGTH_MAX: usize = 320;
const SHELL_BLOCK_LEN: usize = 16;
const RESAMPLER_HALF_TAPS: usize = 12;

const SILK_LTP_SCALE_Q14: [f32; 3] = [15_565.0 / 16_384.0, 12_288.0 / 16_384.0, 8_192.0 / 16_384.0];

/// Signal type inside a SILK frame (RFC 6716 Table 10).
const TYPE_NO_VOICE_ACTIVITY: usize = 0;
const TYPE_VOICED: usize = 2;

fn silk_gain_idx_to_linear(gain_idx: i32) -> f32 {
    // Exact RFC 6716 Section 4.2.7.4 silk_log2lin formula -> gain_Q16 / 65536.0.
    let log_gain = gain_idx.clamp(0, 63);
    let in_log_q7 = ((0x001D_1C71i64 * i64::from(log_gain)) >> 16) as i32 + 2090;
    let i = (in_log_q7 >> 7) as u32;
    let f = in_log_q7 & 127;
    let base = 1i64 << i.min(30);
    let frac = (((-174i64 * i64::from(f) * i64::from(128 - f)) >> 16) + i64::from(f)) * (base >> 7);
    let gain_q16 = (base + frac) as f32;
    gain_q16 / 65_536.0
}

#[derive(Debug, Clone)]
struct SilkChannelState {
    prev_signal_type: usize,
    prev_gain_idx: i32,
    prev_lag: i32,
    prev_nlsf_q15: [i16; MAX_LPC_ORDER],
    out_hist: [f32; LTC_MEM_LENGTH_MAX + MAX_FRAME_LENGTH],
    lpc_hist: [f32; LTC_MEM_LENGTH_MAX + MAX_FRAME_LENGTH],
    last_fs_khz: usize,
    first_frame_after_reset: bool,
    resamp_hist: Vec<f32>,
}

impl SilkChannelState {
    fn new() -> Self {
        Self {
            prev_signal_type: TYPE_NO_VOICE_ACTIVITY,
            prev_gain_idx: 10,
            prev_lag: 100,
            prev_nlsf_q15: [0; MAX_LPC_ORDER],
            out_hist: [0.0; LTC_MEM_LENGTH_MAX + MAX_FRAME_LENGTH],
            lpc_hist: [0.0; LTC_MEM_LENGTH_MAX + MAX_FRAME_LENGTH],
            last_fs_khz: 16,
            first_frame_after_reset: true,
            resamp_hist: vec![0.0; RESAMPLER_HALF_TAPS * 2 + 4],
        }
    }

    fn reset(&mut self) {
        self.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
        self.prev_gain_idx = 10;
        self.prev_lag = 100;
        self.prev_nlsf_q15 = [0; MAX_LPC_ORDER];
        self.out_hist = [0.0; LTC_MEM_LENGTH_MAX + MAX_FRAME_LENGTH];
        self.lpc_hist = [0.0; LTC_MEM_LENGTH_MAX + MAX_FRAME_LENGTH];
        self.first_frame_after_reset = true;
        self.resamp_hist.fill(0.0);
    }
}

#[derive(Debug, Clone)]
struct DecodedSilkIndices {
    signal_type: usize,
    quant_offset_type: usize,
    gains_idx: [i32; MAX_NB_SUBFR],
    nlsf_interp_coef_q2: usize,
    nlsf_q15: [i16; MAX_LPC_ORDER],
    pitch_lags: [i32; MAX_NB_SUBFR],
    ltp_coeffs_q7: [[i8; 5]; MAX_NB_SUBFR],
    ltp_scale_idx: usize,
    seed: u32,
    pulses: [i32; MAX_FRAME_LENGTH],
}

impl Default for DecodedSilkIndices {
    fn default() -> Self {
        Self {
            signal_type: TYPE_NO_VOICE_ACTIVITY,
            quant_offset_type: 0,
            gains_idx: [0; MAX_NB_SUBFR],
            nlsf_interp_coef_q2: 4,
            nlsf_q15: [0; MAX_LPC_ORDER],
            pitch_lags: [0; MAX_NB_SUBFR],
            ltp_coeffs_q7: [[0; 5]; MAX_NB_SUBFR],
            ltp_scale_idx: 0,
            seed: 0,
            pulses: [0; MAX_FRAME_LENGTH],
        }
    }
}

/// Stateful pure-Rust SILK decoder (RFC 6716 Section 4.2) outputting 48 kHz `f32` PCM.
#[derive(Debug, Clone)]
pub struct SilkDecoder {
    #[allow(dead_code)]
    channels: usize,
    ch: [SilkChannelState; 2],
    stereo_pred_prev_q13: [i32; 2],
    stereo_s_prev: [f32; 2],
    stereo_side_prev: f32,
    mono_prev: [f32; 2],
    stereo_mid_only: bool,
}

impl SilkDecoder {
    /// Creates a new SILK decoder for `1` or `2` output channels.
    #[must_use]
    pub fn new(channels: usize) -> Self {
        Self {
            channels: channels.clamp(1, 2),
            ch: [SilkChannelState::new(), SilkChannelState::new()],
            stereo_pred_prev_q13: [0, 0],
            stereo_s_prev: [0.0, 0.0],
            stereo_side_prev: 0.0,
            mono_prev: [0.0, 0.0],
            stereo_mid_only: false,
        }
    }

    /// Resets all SILK decoder state.
    pub fn reset(&mut self) {
        self.ch[0].reset();
        self.ch[1].reset();
        self.stereo_pred_prev_q13 = [0, 0];
        self.stereo_s_prev = [0.0, 0.0];
        self.stereo_side_prev = 0.0;
        self.mono_prev = [0.0, 0.0];
        self.stereo_mid_only = false;
    }

    /// Decodes the SILK layer of an Opus frame (`frame_samples_48k` in `{480, 960, 1920, 2880}`)
    /// and writes resampled 48 kHz interleaved `f32` PCM into `out_pcm`.
    pub fn decode_frame(
        &mut self,
        ec: &mut EcDec<'_>,
        bw: OpusBandwidth,
        frame_samples_48k: usize,
        encoded_channels: usize,
        out_channels: usize,
        out_pcm: &mut [f32],
    ) {
        let fs_khz = (bw.silk_sample_rate() / 1000) as usize;
        if fs_khz == 0 || frame_samples_48k == 0 || frame_samples_48k > 2880 {
            return;
        }
        let is_wb = fs_khz == 16;
        let n_frames_20ms = if frame_samples_48k <= 960 {
            1
        } else if frame_samples_48k == 1920 {
            2
        } else {
            3
        };
        let nb_subfr = if frame_samples_48k == 480 { 2 } else { 4 };
        let subfr_len = fs_khz * 5;
        let silk_frame_len = nb_subfr * subfr_len;
        let lpc_order = if is_wb { 16 } else { 10 };
        let enc_ch = encoded_channels.clamp(1, 2);
        let out_ch = out_channels.clamp(1, 2);
        let factor_48k = 48 / fs_khz;

        for c in &mut self.ch[..enc_ch] {
            if c.last_fs_khz != fs_khz {
                c.reset();
                c.last_fs_khz = fs_khz;
            }
        }

        // 1. Header bits: VAD flags + LBRR flag per channel (RFC 6716 Section 4.2.3)
        let mut vad_flags = [[false; 3]; 2];
        let mut lbrr_flag = [false; 2];
        for c in 0..enc_ch {
            for f in 0..n_frames_20ms {
                vad_flags[c][f] = ec.dec_bit_logp(1) != 0;
            }
            lbrr_flag[c] = ec.dec_bit_logp(1) != 0;
        }

        // 2. Per-frame LBRR flags (RFC 6716 Table 4)
        let mut lbrr_frames = [[false; 3]; 2];
        for c in 0..enc_ch {
            if lbrr_flag[c] {
                if n_frames_20ms == 1 {
                    lbrr_frames[c][0] = true;
                } else {
                    let mask = if n_frames_20ms == 2 {
                        ec.dec_icdf(SILK_LBRR_40_ICDF, 8) + 1
                    } else {
                        ec.dec_icdf(SILK_LBRR_60_ICDF, 8) + 1
                    };
                    for f in 0..n_frames_20ms {
                        lbrr_frames[c][f] = ((mask >> f) & 1) != 0;
                    }
                }
            }
        }

        // 3. Skip/parse any LBRR frames so range coder aligns on regular frames
        for f in 0..n_frames_20ms {
            for c in 0..enc_ch {
                if lbrr_frames[c][f] {
                    let mut dummy = DecodedSilkIndices::default();
                    decode_indices(
                        ec,
                        &mut self.ch[c].clone(),
                        true,
                        true,
                        c == 1,
                        is_wb,
                        fs_khz,
                        nb_subfr,
                        subfr_len,
                        lpc_order,
                        &mut dummy,
                    );
                    decode_pulses_silk(ec, &mut dummy, nb_subfr, subfr_len);
                }
            }
        }

        // 4. Decode regular SILK frames
        let mut pcm_internal = [
            vec![0.0f32; n_frames_20ms * silk_frame_len],
            vec![0.0f32; n_frames_20ms * silk_frame_len],
        ];
        for f in 0..n_frames_20ms {
            let mut pred_q13 = [0i32; 2];
            let mut decode_side = false;
            if enc_ch == 2 {
                pred_q13 = decode_stereo_pred(ec);
                let only_mid = if !vad_flags[1][f] {
                    ec.dec_icdf(SILK_STEREO_ONLY_CODE_MID_ICDF, 8) != 0
                } else {
                    false
                };
                self.stereo_mid_only = only_mid;
                decode_side = !only_mid;
            }

            let mut mid_idx = DecodedSilkIndices::default();
            let mid_cond = !self.ch[0].first_frame_after_reset && f > 0;
            let mid_was_first = self.ch[0].first_frame_after_reset;
            decode_indices(
                ec,
                &mut self.ch[0],
                vad_flags[0][f],
                mid_cond,
                false,
                is_wb,
                fs_khz,
                nb_subfr,
                subfr_len,
                lpc_order,
                &mut mid_idx,
            );
            decode_pulses_silk(ec, &mut mid_idx, nb_subfr, subfr_len);
            let mut mid_pcm = vec![0.0f32; silk_frame_len];
            reconstruct_channel(
                &mut self.ch[0],
                &mid_idx,
                nb_subfr,
                subfr_len,
                lpc_order,
                !mid_cond && !mid_was_first,
                &mut mid_pcm,
            );

            let mut side_pcm = vec![0.0f32; silk_frame_len];
            if decode_side {
                let mut side_idx = DecodedSilkIndices::default();
                let side_cond = !self.ch[1].first_frame_after_reset && f > 0;
                decode_indices(
                    ec,
                    &mut self.ch[1],
                    vad_flags[1][f],
                    side_cond,
                    true,
                    is_wb,
                    fs_khz,
                    nb_subfr,
                    subfr_len,
                    lpc_order,
                    &mut side_idx,
                );
                decode_pulses_silk(ec, &mut side_idx, nb_subfr, subfr_len);
                reconstruct_channel(
                    &mut self.ch[1],
                    &side_idx,
                    nb_subfr,
                    subfr_len,
                    lpc_order,
                    false,
                    &mut side_pcm,
                );
            }

            let dst_base = f * silk_frame_len;
            if enc_ch == 2 {
                // Stereo MS -> LR unmixing (RFC 6716 Section 4.2.8)
                let n_ramp = (fs_khz * 8).min(silk_frame_len);
                let mut w0_prev = self.stereo_pred_prev_q13[0] as f32 / 8192.0;
                let mut w1_prev = self.stereo_pred_prev_q13[1] as f32 / 8192.0;
                let w0_curr = pred_q13[0] as f32 / 8192.0;
                let w1_curr = pred_q13[1] as f32 / 8192.0;
                for i in 0..silk_frame_len {
                    let (w0, w1) = if i < n_ramp {
                        let t = (i as f32) / (n_ramp as f32);
                        (
                            w0_prev + t * (w0_curr - w0_prev),
                            w1_prev + t * (w1_curr - w1_prev),
                        )
                    } else {
                        (w0_curr, w1_curr)
                    };
                    let m_prev = if i >= 2 {
                        mid_pcm[i - 2]
                    } else {
                        self.stereo_s_prev[i]
                    };
                    let m_cur = if i >= 1 {
                        mid_pcm[i - 1]
                    } else {
                        self.stereo_s_prev[1]
                    };
                    let s_cur = if i >= 1 {
                        side_pcm[i - 1]
                    } else {
                        self.stereo_side_prev
                    };
                    let m_next = mid_pcm[i];
                    // RFC 6716 Section 4.2.8: low-pass [0.25, 0.5, 0.25] + unfiltered delayed mid/side.
                    let m_lp = (m_prev + 2.0 * m_cur + m_next) * 0.25;
                    let s = s_cur + w0 * m_lp;
                    let l_val = (1.0 + w1) * m_cur + s;
                    let r_val = (1.0 - w1) * m_cur - s;
                    pcm_internal[0][dst_base + i] = if l_val.is_finite() {
                        l_val.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    pcm_internal[1][dst_base + i] = if r_val.is_finite() {
                        r_val.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                }
                if silk_frame_len >= 2 {
                    self.stereo_s_prev = [mid_pcm[silk_frame_len - 2], mid_pcm[silk_frame_len - 1]];
                }
                if silk_frame_len >= 1 {
                    self.stereo_side_prev = side_pcm[silk_frame_len - 1];
                }
                self.stereo_pred_prev_q13 = pred_q13;
                let _ = (&mut w0_prev, &mut w1_prev);
            } else {
                // RFC 6716 Section 4.2.8: align mono internal delay with libopus stereo delay
                // (mono sits 2 internal samples delayed relative to raw synthesis, matching
                // stereo unmixing across NB/MB/WB without 1-internal-sample lag offset).
                for i in 0..silk_frame_len {
                    pcm_internal[0][dst_base + i] = if i >= 2 {
                        mid_pcm[i - 2]
                    } else {
                        self.mono_prev[i]
                    };
                }
                if silk_frame_len >= 2 {
                    self.mono_prev = [mid_pcm[silk_frame_len - 2], mid_pcm[silk_frame_len - 1]];
                } else if silk_frame_len == 1 {
                    self.mono_prev = [self.mono_prev[1], mid_pcm[0]];
                }
            }
        }

        // 5. Resample internal 8/12/16 kHz -> 48 kHz using windowed-sinc polyphase FIR
        let mut up_ch = [
            vec![0.0f32; frame_samples_48k],
            vec![0.0f32; frame_samples_48k],
        ];
        for c in 0..enc_ch {
            resample_to_48k(
                &pcm_internal[c],
                factor_48k,
                &mut self.ch[c].resamp_hist,
                &mut up_ch[c],
            );
        }

        // 6. Interleave output (bounded to out_pcm capacity)
        let write_samples = frame_samples_48k.min(out_pcm.len() / out_ch);
        for i in 0..write_samples {
            for c in 0..out_ch {
                let src_c = c.min(enc_ch - 1);
                let sample = up_ch[src_c][i];
                out_pcm[i * out_ch + c] = if sample.is_finite() { sample } else { 0.0 };
            }
        }
    }
}

/// Decodes stereo mid-side prediction weights in Q13 (RFC 6716 Tables 6 & 7).
fn decode_stereo_pred(ec: &mut EcDec<'_>) -> [i32; 2] {
    let n = ec.dec_icdf(SILK_STEREO_PRED_JOINT_ICDF, 8);
    let mut ix = [[n / 5, 0, 0], [n % 5, 0, 0]];
    for c in 0..2 {
        ix[c][1] = ec.dec_icdf(SILK_UNIFORM3_ICDF, 8);
        ix[c][2] = ec.dec_icdf(SILK_UNIFORM5_ICDF, 8);
    }
    let mut pred_q13 = [0i32; 2];
    for c in 0..2 {
        let idx = (ix[c][0] * 3 + ix[c][1]).min(14);
        let low = i32::from(SILK_STEREO_PRED_QUANT_Q13[idx]);
        let high = i32::from(SILK_STEREO_PRED_QUANT_Q13[idx + 1]);
        pred_q13[c] = low + ((high - low) * (2 * ix[c][2] as i32 + 1) + 5) / 10;
    }
    pred_q13[0] -= pred_q13[1];
    pred_q13
}

#[allow(clippy::too_many_arguments)]
fn decode_indices(
    ec: &mut EcDec<'_>,
    state: &mut SilkChannelState,
    vad_flag: bool,
    cond_coding: bool,
    _is_side: bool,
    is_wb: bool,
    fs_khz: usize,
    nb_subfr: usize,
    _subfr_len: usize,
    lpc_order: usize,
    out: &mut DecodedSilkIndices,
) {
    // Frame type & quantization offset type (RFC 6716 Tables 9 & 10)
    let type_offset = if vad_flag {
        ec.dec_icdf(SILK_TYPE_OFFSET_VAD_ICDF, 8) + 2
    } else {
        ec.dec_icdf(SILK_TYPE_OFFSET_NO_VAD_ICDF, 8)
    };
    out.signal_type = type_offset >> 1;
    out.quant_offset_type = type_offset & 1;

    // Quantization gains (RFC 6716 Section 4.2.7.4, Tables 11-13)
    for k in 0..nb_subfr {
        if k == 0 && !cond_coding {
            let msb = ec.dec_icdf(SILK_GAIN_MSB_ICDF[out.signal_type.min(2)], 8) as i32;
            let lsb = ec.dec_icdf(SILK_GAIN_LSB_ICDF, 8) as i32;
            let mut g = (msb << 3) + lsb;
            g = g.max(state.prev_gain_idx - 16);
            out.gains_idx[k] = g.clamp(0, 63);
            state.prev_gain_idx = out.gains_idx[k];
        } else {
            let delta = ec.dec_icdf(SILK_GAIN_DELTA_ICDF, 8) as i32;
            let g = (2 * delta - 16).max(state.prev_gain_idx + delta - 4);
            out.gains_idx[k] = g.clamp(0, 63);
            state.prev_gain_idx = out.gains_idx[k];
        }
    }

    // Normalized LSF decoding (RFC 6716 Section 4.2.7.5, Tables 14-25)
    let cb1_idx = if is_wb { 2 } else { 0 } + usize::from(out.signal_type == TYPE_VOICED);
    let i1 = ec.dec_icdf(SILK_NLSF_CB1_ICDF[cb1_idx], 8).min(31);
    let mut res_q8 = [0i32; MAX_LPC_ORDER];
    for c in 0..lpc_order {
        let tbl_idx = if is_wb {
            SILK_NLSF_CB2_IDX_WB[i1 * 16 + c] as usize
        } else {
            SILK_NLSF_CB2_IDX_NB_MB[i1 * 10 + c] as usize
        };
        let icdf = if is_wb {
            SILK_NLSF_CB2_WB_ICDF[tbl_idx.min(7)]
        } else {
            SILK_NLSF_CB2_NB_MB_ICDF[tbl_idx.min(7)]
        };
        let mut sym = ec.dec_icdf(icdf, 8) as i32 - 4;
        if sym == -4 {
            sym -= ec.dec_icdf(SILK_NLSF_EXT_ICDF, 8) as i32;
        } else if sym == 4 {
            sym += ec.dec_icdf(SILK_NLSF_EXT_ICDF, 8) as i32;
        }
        res_q8[c] = sym;
    }

    // Undo intra-frame LSF prediction (Tables 20-22) and apply Laroia IHMW weights (RFC 6716 §4.2.7.5.2-3)
    let qstep: i64 = if is_wb { 9_830 } else { 11_796 };
    let mut res_q10 = [0i32; MAX_LPC_ORDER];
    for c in (0..lpc_order).rev() {
        let pred = if c + 1 < lpc_order {
            let w_q8 = if is_wb {
                if SILK_NLSF_PRED_SEL_WB[i1 * 15 + c] == 0 {
                    i32::from(SILK_NLSF_PRED_C_WB[c])
                } else {
                    i32::from(SILK_NLSF_PRED_D_WB[c])
                }
            } else if SILK_NLSF_PRED_SEL_NB_MB[i1 * 9 + c] == 0 {
                i32::from(SILK_NLSF_PRED_A_NB_MB[c])
            } else {
                i32::from(SILK_NLSF_PRED_B_NB_MB[c])
            };
            ((i64::from(res_q10[c + 1]) * i64::from(w_q8)) >> 8) as i32
        } else {
            0
        };
        let i2 = res_q8[c];
        let step = ((((i2 << 10) - i2.signum() * 102) as i64) * qstep) >> 16;
        res_q10[c] = pred.saturating_add(step as i32);
    }

    let mut nlsf_q15 = [0i16; MAX_LPC_ORDER];
    let cb1_base = if is_wb {
        &SILK_NLSF_CB1_WB[i1 * 16..i1 * 16 + 16]
    } else {
        &SILK_NLSF_CB1_NB_MB[i1 * 10..i1 * 10 + 10]
    };
    for c in 0..lpc_order {
        let prev_c = if c == 0 {
            0i32
        } else {
            i32::from(cb1_base[c - 1])
        };
        let curr_c = i32::from(cb1_base[c]);
        let next_c = if c + 1 == lpc_order {
            256i32
        } else {
            i32::from(cb1_base[c + 1])
        };
        let d_lo = (curr_c - prev_c).max(1);
        let d_hi = (next_c - curr_c).max(1);
        let w2_q18 = ((1024 / d_lo) + (1024 / d_hi)) as u32;
        let w_q9 = ((w2_q18 as f64).sqrt() * 256.0).max(1.0) as i32;
        let delta_q15 = ((i64::from(res_q10[c]) << 14) / i64::from(w_q9)) as i32;
        let v = (curr_c << 7) + delta_q15;
        nlsf_q15[c] = v.clamp(1, 32_766) as i16;
    }
    nlsf_stabilize(&mut nlsf_q15[..lpc_order], is_wb);
    out.nlsf_q15 = nlsf_q15;

    // LSF interpolation factor (RFC 6716 Section 4.2.7.5.5, Table 26):
    // Always decoded for 20 ms frames, even after a decoder reset (where its value is ignored and forced to 4).
    out.nlsf_interp_coef_q2 = if nb_subfr == 4 {
        let idx = ec.dec_icdf(SILK_NLSF_INTERP_ICDF, 8);
        if state.first_frame_after_reset {
            4
        } else {
            idx
        }
    } else {
        4
    };

    // Pitch lag & LTP coefficients (only for voiced frames, Tables 29-42)
    if out.signal_type == TYPE_VOICED {
        let min_lag = fs_khz as i32 * 2;
        let max_lag = fs_khz as i32 * 18;
        let use_delta = cond_coding && state.prev_signal_type == TYPE_VOICED;
        let mut primary_lag = if use_delta {
            let d = ec.dec_icdf(SILK_PITCH_DELTA_ICDF, 8) as i32;
            if d == 0 {
                decode_abs_pitch_lag(ec, fs_khz, min_lag, max_lag)
            } else {
                (state.prev_lag + d - 9).clamp(min_lag, max_lag)
            }
        } else {
            decode_abs_pitch_lag(ec, fs_khz, min_lag, max_lag)
        };
        primary_lag = primary_lag.clamp(min_lag, max_lag);

        let contour = decode_pitch_contour(ec, fs_khz, nb_subfr);
        for k in 0..nb_subfr {
            out.pitch_lags[k] = (primary_lag + contour[k]).clamp(min_lag, max_lag);
        }
        state.prev_lag = out.pitch_lags[nb_subfr - 1];

        // LTP filter periodicity & 5-tap coefficients
        let per_idx = ec.dec_icdf(SILK_LTP_PER_INDEX_ICDF, 8).min(2);
        for k in 0..nb_subfr {
            let c_idx = ec.dec_icdf(SILK_LTP_FILTER_ICDF[per_idx], 8);
            out.ltp_coeffs_q7[k] = match per_idx {
                0 => SILK_LTP_CB0_Q7[c_idx.min(7)],
                1 => SILK_LTP_CB1_Q7[c_idx.min(15)],
                _ => SILK_LTP_CB2_Q7[c_idx.min(31)],
            };
        }
        out.ltp_scale_idx = if !cond_coding {
            ec.dec_icdf(SILK_LTP_SCALE_ICDF, 8)
        } else {
            0
        };
    }

    // LCG seed (Table 43)
    out.seed = ec.dec_icdf(SILK_UNIFORM4_ICDF, 8) as u32;
    state.prev_signal_type = out.signal_type;
    state.first_frame_after_reset = false;
}

fn decode_abs_pitch_lag(ec: &mut EcDec<'_>, fs_khz: usize, min_lag: i32, max_lag: i32) -> i32 {
    let high = ec.dec_icdf(SILK_PITCH_LAG_HIGH_ICDF, 8) as i32;
    let (low, scale) = match fs_khz {
        8 => (ec.dec_icdf(SILK_PITCH_LAG_LOW_NB_ICDF, 8) as i32, 4),
        12 => (ec.dec_icdf(SILK_PITCH_LAG_LOW_MB_ICDF, 8) as i32, 6),
        _ => (ec.dec_icdf(SILK_PITCH_LAG_LOW_WB_ICDF, 8) as i32, 8),
    };
    (min_lag + high * scale + low).clamp(min_lag, max_lag)
}

fn decode_pitch_contour(ec: &mut EcDec<'_>, fs_khz: usize, nb_subfr: usize) -> [i32; 4] {
    let mut out = [0i32; 4];
    match (fs_khz == 8, nb_subfr == 2) {
        (true, true) => {
            let idx = ec.dec_icdf(SILK_PITCH_CONTOUR_NB10_ICDF, 8).min(2);
            out[0] = i32::from(SILK_CB_LAG_NB10[idx][0]);
            out[1] = i32::from(SILK_CB_LAG_NB10[idx][1]);
        }
        (true, false) => {
            let idx = ec.dec_icdf(SILK_PITCH_CONTOUR_NB20_ICDF, 8).min(10);
            for k in 0..4 {
                out[k] = i32::from(SILK_CB_LAG_NB20[idx][k]);
            }
        }
        (false, true) => {
            let idx = ec.dec_icdf(SILK_PITCH_CONTOUR_WB10_ICDF, 8).min(11);
            out[0] = i32::from(SILK_CB_LAG_WB10[idx][0]);
            out[1] = i32::from(SILK_CB_LAG_WB10[idx][1]);
        }
        (false, false) => {
            let idx = ec.dec_icdf(SILK_PITCH_CONTOUR_WB20_ICDF, 8).min(33);
            for k in 0..4 {
                out[k] = i32::from(SILK_CB_LAG_WB20[idx][k]);
            }
        }
    }
    out
}

/// Stabilizes NLSF coefficients to guarantee minimum spacing (RFC 6716 Table 25).
fn nlsf_stabilize(nlsf: &mut [i16], is_wb: bool) {
    let min_d = if is_wb {
        &SILK_NLSF_MIN_DELTA_WB[..]
    } else {
        &SILK_NLSF_MIN_DELTA_NB_MB[..]
    };
    let n = nlsf.len();
    nlsf.sort_unstable();
    for _ in 0..20 {
        let mut min_diff = i32::MAX;
        let mut idx = 0usize;
        for i in 0..=n {
            let lo = if i == 0 { 0i32 } else { i32::from(nlsf[i - 1]) };
            let hi = if i == n {
                32_768i32
            } else {
                i32::from(nlsf[i])
            };
            let diff = hi - lo - i32::from(min_d[i]);
            if diff < min_diff {
                min_diff = diff;
                idx = i;
            }
        }
        if min_diff >= 0 {
            return;
        }
        if idx == 0 {
            nlsf[0] = min_d[0];
        } else if idx == n {
            nlsf[n - 1] = (32_768i32 - i32::from(min_d[n])) as i16;
        } else {
            let lo = i32::from(nlsf[idx - 1]);
            let hi = i32::from(nlsf[idx]);
            let mid = (lo + hi) / 2;
            let md = i32::from(min_d[idx]);
            nlsf[idx - 1] = (mid - md / 2).max(0) as i16;
            nlsf[idx] = (mid + md - md / 2).min(32_767) as i16;
        }
    }
}

/// Converts normalized LSF (Q15) to LPC predictor coefficients `a[0..order]` (RFC 6716 Tables 27-28).
fn nlsf2a(nlsf_q15: &[i16], order: usize) -> [f32; MAX_LPC_ORDER] {
    let mut cos_vals = [0.0f64; MAX_LPC_ORDER];
    let tbl_order = if order == 16 {
        &SILK_LSF_ORDER_WB[..]
    } else {
        &SILK_LSF_ORDER_NB_MB[..]
    };
    for (k, &orig_idx) in tbl_order.iter().take(order).enumerate() {
        let f_q15 = i32::from(nlsf_q15[orig_idx]).clamp(0, 32_767);
        let idx = (f_q15 >> 8) as usize;
        let frac = (f_q15 & 0xFF) as f64 / 256.0;
        let c0 = f64::from(SILK_LSF_COS_Q12[idx.min(128)]);
        let c1 = f64::from(SILK_LSF_COS_Q12[(idx + 1).min(128)]);
        cos_vals[k] = (c0 + frac * (c1 - c0)) / 4096.0;
    }

    let dd = order / 2;
    let mut p = [0.0f64; MAX_LPC_ORDER / 2 + 1];
    let mut q = [0.0f64; MAX_LPC_ORDER / 2 + 1];
    p[0] = 1.0;
    q[0] = 1.0;
    p[1] = -2.0 * cos_vals[0];
    q[1] = -2.0 * cos_vals[1];
    for k in 1..dd {
        let c_even = -2.0 * cos_vals[2 * k];
        let c_odd = -2.0 * cos_vals[2 * k + 1];
        p[k + 1] = p[k - 1] * 2.0 + c_even * p[k];
        q[k + 1] = q[k - 1] * 2.0 + c_odd * q[k];
        for j in (2..=k).rev() {
            p[j] += p[j - 2] + c_even * p[j - 1];
            q[j] += q[j - 2] + c_odd * q[j - 1];
        }
        p[1] += c_even;
        q[1] += c_odd;
    }

    let mut a = [0.0f32; MAX_LPC_ORDER];
    for k in 0..dd {
        let p_pos = p[k + 1] + p[k];
        let q_neg = q[k + 1] - q[k];
        a[k] = (-(p_pos + q_neg) * 0.5) as f32;
        a[order - 1 - k] = (-(p_pos - q_neg) * 0.5) as f32;
    }
    // Apply gentle RFC 6716 Section 4.2.7.5.7-8 chirp stabilization if any coefficient exceeds Q12 range.
    if a[..order].iter().any(|&v| v.abs() > 7.99) {
        let mut chirp = 0.99f32;
        for _ in 0..10 {
            let mut c = chirp;
            for v in &mut a[..order] {
                *v *= c;
                c *= chirp;
            }
            if a[..order].iter().all(|&v| v.abs() <= 7.99) {
                break;
            }
            chirp *= 0.99;
        }
    }
    for v in &mut a[..order] {
        *v = if v.is_finite() {
            v.clamp(-7.999, 7.999)
        } else {
            0.0
        };
    }
    a
}

/// Decodes SILK excitation pulses, shell coding, LSBs, and signs (RFC 6716 Tables 44-52).
fn decode_pulses_silk(
    ec: &mut EcDec<'_>,
    idx: &mut DecodedSilkIndices,
    nb_subfr: usize,
    subfr_len: usize,
) {
    let frame_len = nb_subfr * subfr_len;
    let n_blocks = frame_len / SHELL_BLOCK_LEN;
    let rl_tbl = if idx.signal_type == TYPE_VOICED {
        SILK_RATE_LEVEL_ICDF[1]
    } else {
        SILK_RATE_LEVEL_ICDF[0]
    };
    let rate_level = ec.dec_icdf(rl_tbl, 8).min(8);

    let mut sum_pulses = [0i32; 20];
    let mut n_lshifts = [0u32; 20];
    for b in 0..n_blocks.min(20) {
        let mut p = ec.dec_icdf(SILK_PULSES_PER_BLOCK_ICDF[rate_level], 8) as i32;
        let mut lshift = 0u32;
        while p == 17 && lshift < 10 {
            lshift += 1;
            let tbl = if lshift == 10 { 10 } else { 9 };
            p = ec.dec_icdf(SILK_PULSES_PER_BLOCK_ICDF[tbl], 8) as i32;
        }
        sum_pulses[b] = p;
        n_lshifts[b] = lshift;
    }

    // Shell decoding per 16-sample block
    for b in 0..n_blocks.min(20) {
        let dst = &mut idx.pulses[b * SHELL_BLOCK_LEN..(b + 1) * SHELL_BLOCK_LEN];
        let p = sum_pulses[b];
        if p > 0 {
            let p_clamped = p.min(16) as usize;
            let s8_l = decode_shell_split(ec, p_clamped, SILK_SHELL16_ICDF);
            let s8_r = p_clamped - s8_l;
            decode_shell_8(ec, s8_l, &mut dst[0..8]);
            decode_shell_8(ec, s8_r, &mut dst[8..16]);
        } else {
            dst.fill(0);
        }
    }

    // LSBs for shifted blocks
    for b in 0..n_blocks.min(20) {
        let lshift = n_lshifts[b];
        if lshift == 0 {
            continue;
        }
        let dst = &mut idx.pulses[b * SHELL_BLOCK_LEN..(b + 1) * SHELL_BLOCK_LEN];
        for v in dst.iter_mut() {
            let mut abs_v = *v;
            for _ in 0..lshift {
                let bit = ec.dec_icdf(SILK_EXCITATION_LSB_ICDF, 8) as i32;
                abs_v = (abs_v << 1) | bit;
            }
            *v = abs_v;
        }
    }

    // Signs (RFC 6716 Table 52)
    let group = (2 * idx.signal_type + idx.quant_offset_type).min(5);
    for b in 0..n_blocks.min(20) {
        let p = sum_pulses[b].clamp(0, 6) as usize;
        let icdf = SILK_EXCITATION_SIGN_ICDF[group * 7 + p];
        let dst = &mut idx.pulses[b * SHELL_BLOCK_LEN..(b + 1) * SHELL_BLOCK_LEN];
        for v in dst.iter_mut() {
            if *v > 0 {
                let s = ec.dec_icdf(icdf, 8);
                if s == 0 {
                    *v = -*v;
                }
            }
        }
    }
}

#[inline]
fn decode_shell_split(ec: &mut EcDec<'_>, pulses: usize, table: [&[u8]; 16]) -> usize {
    if pulses == 0 {
        return 0;
    }
    ec.dec_icdf(table[(pulses - 1).min(15)], 8).min(pulses)
}

fn decode_shell_8(ec: &mut EcDec<'_>, pulses: usize, dst: &mut [i32]) {
    let s4_l = decode_shell_split(ec, pulses, SILK_SHELL8_ICDF);
    let s4_r = pulses - s4_l;
    decode_shell_4(ec, s4_l, &mut dst[0..4]);
    decode_shell_4(ec, s4_r, &mut dst[4..8]);
}

fn decode_shell_4(ec: &mut EcDec<'_>, pulses: usize, dst: &mut [i32]) {
    let s2_l = decode_shell_split(ec, pulses, SILK_SHELL4_ICDF);
    let s2_r = pulses - s2_l;
    let s1_0 = decode_shell_split(ec, s2_l, SILK_SHELL2_ICDF);
    dst[0] = s1_0 as i32;
    dst[1] = (s2_l - s1_0) as i32;
    let s1_2 = decode_shell_split(ec, s2_r, SILK_SHELL2_ICDF);
    dst[2] = s1_2 as i32;
    dst[3] = (s2_r - s1_2) as i32;
}

/// Reconstructs SILK time-domain PCM per RFC 6716 Sections 4.2.7.9.1 and 4.2.7.9.2,
/// including exact LPC rewhitening of clamped `out[]` and unclamped `lpc[]` history.
fn reconstruct_channel(
    state: &mut SilkChannelState,
    idx: &DecodedSilkIndices,
    nb_subfr: usize,
    subfr_len: usize,
    lpc_order: usize,
    _apply_ltp_scale: bool,
    out_pcm: &mut [f32],
) {
    let frame_len = nb_subfr * subfr_len;
    let mut seed = idx.seed;
    let offset_q23 = SILK_QUANT_OFFSET_Q10[idx.signal_type.min(2)][idx.quant_offset_type.min(1)];
    let a_full = nlsf2a(&idx.nlsf_q15, lpc_order);

    // Optional interpolated LPC for first 2 subframes (RFC 6716 Section 4.2.7.5.5)
    let mut interp_nlsf = [0i16; MAX_LPC_ORDER];
    let w = idx.nlsf_interp_coef_q2 as i32;
    for c in 0..lpc_order {
        let prev = i32::from(state.prev_nlsf_q15[c]);
        let curr = i32::from(idx.nlsf_q15[c]);
        interp_nlsf[c] = (prev + ((w * (curr - prev)) >> 2)) as i16;
    }
    let a_interp = if w < 4 {
        nlsf2a(&interp_nlsf, lpc_order)
    } else {
        a_full
    };

    // Shift history buffers to make room for `frame_len` new samples (Section 4.2.7.9.1).
    state
        .out_hist
        .copy_within(frame_len..(LTC_MEM_LENGTH_MAX + frame_len), 0);
    state
        .lpc_hist
        .copy_within(frame_len..(LTC_MEM_LENGTH_MAX + frame_len), 0);
    let base = LTC_MEM_LENGTH_MAX;
    let frame_ltp_scale = SILK_LTP_SCALE_Q14[idx.ltp_scale_idx.min(2)];
    let mut res = [0.0f32; LTC_MEM_LENGTH_MAX + MAX_FRAME_LENGTH];

    for sf in 0..nb_subfr {
        let sf_start = sf * subfr_len;
        let j = base + sf_start;
        let gain = silk_gain_idx_to_linear(idx.gains_idx[sf]);
        let inv_gain = if gain > 1e-12 { 1.0 / gain } else { 0.0 };
        let a = if sf < 2 { &a_interp } else { &a_full };
        let lag = idx.pitch_lags[sf].max(0) as usize;
        let ltp_q7 = &idx.ltp_coeffs_q7[sf];

        if idx.signal_type == TYPE_VOICED && lag >= 3 {
            // Rewhiten clamped out[] and unclamped lpc[] into res[] (Section 4.2.7.9.1).
            let (out_end, ltp_scale) = if nb_subfr == 4 && sf >= 2 && w < 4 {
                (j - (sf - 2) * subfr_len, 1.0f32)
            } else {
                (j - sf * subfr_len, frame_ltp_scale)
            };
            let rewhiten_start = j.saturating_sub(lag + 2);
            let out_scale = ltp_scale * inv_gain;
            for i in rewhiten_start..out_end {
                let mut pred = 0.0f32;
                for k in 0..lpc_order {
                    if i > k {
                        pred += state.out_hist[i - k - 1] * a[k];
                    }
                }
                res[i] = out_scale * (state.out_hist[i] - pred).clamp(-1.0, 1.0);
            }
            for i in out_end..j {
                let mut pred = 0.0f32;
                for k in 0..lpc_order {
                    if i > k {
                        pred += state.lpc_hist[i - k - 1] * a[k];
                    }
                }
                let rv = inv_gain * (state.lpc_hist[i] - pred);
                res[i] = if rv.is_finite() {
                    rv.clamp(-1e6, 1e6)
                } else {
                    0.0
                };
            }
        }

        for i in 0..subfr_len {
            let cur = j + i;
            let e_raw = idx.pulses[sf_start + i];
            // Exact RFC 6716 Section 4.2.7.8.6 excitation reconstruction
            let mut e_q23 = e_raw
                .wrapping_shl(8)
                .saturating_sub(e_raw.signum() * 20)
                .saturating_add(offset_q23);
            seed = seed.wrapping_mul(196_314_165).wrapping_add(907_633_515);
            if (seed & 0x8000_0000) != 0 {
                e_q23 = e_q23.wrapping_neg();
            }
            seed = seed.wrapping_add(e_raw as u32);
            let exc_raw = (e_q23 as f32) * (1.0 / 8_388_608.0);

            let mut r = exc_raw;
            if idx.signal_type == TYPE_VOICED && lag >= 3 {
                for tap in 0..5 {
                    let off = lag + tap - 2;
                    if cur >= off {
                        r += res[cur - off] * (f32::from(ltp_q7[tap]) / 128.0);
                    }
                }
            }
            res[cur] = if r.is_finite() {
                r.clamp(-1e6, 1e6)
            } else {
                0.0
            };

            // LPC all-pole synthesis filter (RFC 6716 Section 4.2.7.9.2)
            let mut lpc_pred = 0.0f32;
            for k in 0..lpc_order {
                lpc_pred += state.lpc_hist[cur - k - 1] * a[k];
            }
            let lpc_val = gain * r + lpc_pred;
            state.lpc_hist[cur] = if lpc_val.is_finite() {
                lpc_val.clamp(-16.0, 16.0)
            } else {
                0.0
            };
            let clamped = state.lpc_hist[cur].clamp(-1.0, 1.0);
            state.out_hist[cur] = clamped;
            out_pcm[sf_start + i] = clamped;
        }
    }
    state.prev_nlsf_q15 = idx.nlsf_q15;
}

/// Zeroth-order modified Bessel function of the first kind `I0(x)` for Kaiser window design.
fn bessel_i0(x: f64) -> f64 {
    let ax = x.abs();
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let half_x_sq = 0.25 * ax * ax;
    for k in 1..=25 {
        term *= half_x_sq / ((k * k) as f64);
        sum += term;
        if term < 1e-12 * sum {
            break;
        }
    }
    sum
}

/// Linear-phase Kaiser-windowed sinc polyphase FIR upsampler (`factor` in `{3, 4, 6}`).
/// Aligns group delay to exact RFC 6716 Section 4.2.9 Table 54 decoder resampler delays
/// (NB: 0.538 ms = 25.824 samp, MB: 0.692 ms = 33.216 samp, WB: 0.706 ms = 33.888 samp @ 48 kHz)
/// with seamless frame-to-frame history and unit DC gain per phase.
fn resample_to_48k(input: &[f32], factor: usize, hist: &mut Vec<f32>, output: &mut [f32]) {
    let factor = factor.clamp(1, 6);
    let taps_per_phase = RESAMPLER_HALF_TAPS * 2;
    let target_delay_48k = match factor {
        6 => 0.538 * 48.0 - 1.0, // RFC 6716 Table 54 NB aligned to 0-sample lag @ 48 kHz
        4 => 0.692 * 48.0 - 1.0, // RFC 6716 Table 54 MB aligned to 0-sample lag @ 48 kHz
        _ => 0.706 * 48.0 - 1.0, // RFC 6716 Table 54 WB aligned to 0-sample lag @ 48 kHz
    };
    // work[n + t] is input sample x[n + t - taps_per_phase], so peak at
    // t = (taps_per_phase - 1 - center) + frac gives delay (1 + center) input samples.
    let center = (target_delay_48k / (factor as f64) - 1.0).clamp(2.0, (taps_per_phase - 4) as f64);
    let half_win = (center + 1.0).min(RESAMPLER_HALF_TAPS as f64);
    if hist.len() < taps_per_phase {
        hist.resize(taps_per_phase, 0.0);
    }

    // Precompute normalized polyphase FIR coefficients for each phase `p in 0..factor`.
    let beta = 5.5f64;
    let inv_i0_beta = 1.0 / bessel_i0(beta);
    let cutoff = match factor {
        6 => 0.92f64,
        4 => 0.93f64,
        _ => 0.94f64,
    };
    let inv_factor = 1.0 / (factor as f64);
    let mut coeffs = [[0.0f64; RESAMPLER_HALF_TAPS * 2]; 6];
    for p in 0..factor.min(6) {
        let frac = (p as f64) * inv_factor;
        let mut w_sum = 0.0f64;
        for t in 0..taps_per_phase {
            let d = (t as f64) - (taps_per_phase as f64 - 1.0 - center) - frac;
            let u = d / half_win;
            if u.abs() >= 1.0 {
                continue;
            }
            let sinc = if d.abs() < 1e-9 {
                cutoff
            } else {
                (PI * cutoff * d).sin() / (PI * d)
            };
            let w = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) * inv_i0_beta;
            let c = sinc * w;
            coeffs[p][t] = c;
            w_sum += c;
        }
        if w_sum.abs() > 1e-9 {
            let inv_w = 1.0 / w_sum;
            for t in 0..taps_per_phase {
                coeffs[p][t] *= inv_w;
            }
        }
    }

    let mut work = Vec::with_capacity(taps_per_phase + input.len());
    work.extend_from_slice(&hist[..taps_per_phase]);
    work.extend_from_slice(input);

    for n in 0..input.len() {
        for p in 0..factor {
            let out_idx = n * factor + p;
            if out_idx >= output.len() {
                break;
            }
            let phase_c = &coeffs[p];
            let mut acc = 0.0f64;
            for t in 0..taps_per_phase {
                let c = phase_c[t];
                if c != 0.0 {
                    acc += f64::from(work[n + t]) * c;
                }
            }
            output[out_idx] = if acc.is_finite() { acc as f32 } else { 0.0 };
        }
    }

    let keep_start = work.len() - taps_per_phase;
    hist[..taps_per_phase].copy_from_slice(&work[keep_start..]);
}

#[cfg(test)]
mod hardening_tests {
    use super::*;

    #[test]
    fn entry848_opus_silk_bounds_resampler_and_finiteness_hardening() {
        let mut dec = SilkDecoder::new(2);
        let payload = [0xFFu8; 64];
        // Oversized or zero frame_samples_48k and undersized out_pcm must never panic or OOM.
        let mut tiny = [0.0f32; 4];
        let mut ec = EcDec::new(&payload);
        dec.decode_frame(&mut ec, OpusBandwidth::Wideband, 0, 2, 2, &mut tiny);
        let mut ec = EcDec::new(&payload);
        dec.decode_frame(
            &mut ec,
            OpusBandwidth::Wideband,
            usize::MAX,
            2,
            2,
            &mut tiny,
        );
        let mut ec = EcDec::new(&payload);
        dec.decode_frame(&mut ec, OpusBandwidth::Wideband, 960, 2, 2, &mut tiny);
        assert!(tiny.iter().all(|s| s.is_finite()));

        // resample_to_48k with factor == 0 or factor > 6 must not divide by zero or OOB panic.
        let mut hist = Vec::new();
        let mut out = [0.0f32; 32];
        resample_to_48k(
            &[0.5, f32::NAN, f32::INFINITY, -0.5],
            0,
            &mut hist,
            &mut out,
        );
        assert!(out.iter().all(|s| s.is_finite()));
        resample_to_48k(&[0.5, -0.5, 0.25, -0.25], 99, &mut hist, &mut out);
        assert!(out.iter().all(|s| s.is_finite()));
    }
}
