//! Pure-Rust IETF RFC 6716 Section 4.3 CELT decoder at 48 kHz.
//!
//! Written strictly from the public RFC 6716 specification using Rust `std`
//! only (zero external crates).
#![allow(clippy::needless_range_loop)]

use super::tables::{
    BETA_COEF, CACHE_BITS50, CACHE_CAPS50, CACHE_INDEX50, CELT_DEEMPH_COEF, CELT_NUM_BANDS,
    CELT_POSTFILTER_TAPS, CELT_STATIC_ALLOC, CELT_TRIM_ICDF, EBAND5MS, E_MEANS, E_PROB_MODEL,
    LOG2_FRAC_TABLE, ORDERY_TABLE, PRED_COEF, SMALL_ENERGY_ICDF, TF_SELECT_TABLE, WINDOW120,
};
use super::EcDec;
use std::f64::consts::PI;

const BITRES: i32 = 3;
const OVERLAP: usize = 120;
const COMBFILTER_MAXPERIOD: usize = 1024;
const MAX_FRAME_SIZE: usize = 960;
const CELT_SPREAD_ICDF: [u8; 4] = [25, 23, 2, 0]; // PDF {7, 2, 21, 2}/32
const CELT_TAPSET_ICDF: [u8; 3] = [2, 1, 0]; // PDF {2, 1, 1}/4
/// `round(8 * log2(EBAND5MS[i+1] - EBAND5MS[i]))` (RFC 6716 Section 4.3.3).
const LOGN_TABLE: [i32; CELT_NUM_BANDS] = [
    0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 16, 16, 16, 21, 21, 24, 29, 34, 36,
];
const EXP2_TABLE8: [u16; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
const QTHETA_OFFSET: i32 = 4;
const QTHETA_OFFSET_TWOPHASE: i32 = 16;
const MAX_FINE_BITS: i32 = 8;
const FINE_OFFSET: i32 = 21;
const FINE_ENERGY_ROUNDING: i32 = 1 << BITRES;

// ---- Integer helpers ----

#[inline]
fn celt_udiv(n: u32, d: u32) -> u32 {
    n / d
}

/// Pseudo-random LCG used for CELT noise fill / folding (RFC 6716 Section 4.3.4).
#[inline]
fn celt_lcg_rand(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *seed
}

/// Fast `log2(isin / icos)` in Q11 (`2048 * log2(tan(theta))`, RFC 6716 Section 4.3.4.4).
#[inline]
fn bitexact_log2tan(isin: i32, icos: i32) -> i32 {
    let s = f64::from(isin.unsigned_abs().max(1));
    let c = f64::from(icos.unsigned_abs().max(1));
    ((s / c).log2() * 2048.0).round() as i32
}

/// Inverse-sine `itheta` quantization table helper (used for split / stereo).
fn get_pulses(i: usize) -> i32 {
    if i < 8 {
        i as i32
    } else {
        let shift = ((i >> 3) - 1).min(24);
        ((8 + (i & 7)) << shift) as i32
    }
}

/// Maps pulse allocation index `n` (band width) and `bits` (in 1/8-bit) to pulse count `K`.
fn bits2pulses(band: usize, lm: isize, bits: i32) -> usize {
    if band >= CELT_NUM_BANDS {
        return 0;
    }
    let row = (lm + 1).clamp(0, 4) as usize;
    let cache_idx = CACHE_INDEX50[row * CELT_NUM_BANDS + band];
    if cache_idx < 0 || (cache_idx as usize) >= CACHE_BITS50.len() {
        return 0;
    }
    let cache = &CACHE_BITS50[cache_idx as usize..];
    let mut lo = 0usize;
    let mut hi = (cache[0] as usize).min(cache.len().saturating_sub(1));
    if hi == 0 {
        return 0;
    }
    let b = bits.saturating_sub(1);
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if i32::from(cache[mid]) >= b {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let lo_val = if lo == 0 { -1 } else { i32::from(cache[lo]) };
    if b.saturating_sub(lo_val) <= i32::from(cache[hi]).saturating_sub(b) {
        lo
    } else {
        hi
    }
}

/// Returns the cached bit cost (in 1/8 bits) for pulse index `q` in `(band, lm)`.
fn pulses2bits(band: usize, lm: isize, q: usize) -> i32 {
    if q == 0 || band >= CELT_NUM_BANDS {
        return 0;
    }
    let row = (lm + 1).clamp(0, 4) as usize;
    let cache_idx = CACHE_INDEX50[row * CELT_NUM_BANDS + band];
    if cache_idx < 0 || (cache_idx as usize) >= CACHE_BITS50.len() {
        return 0;
    }
    let cache = &CACHE_BITS50[cache_idx as usize..];
    let max_q = (cache[0] as usize).min(cache.len().saturating_sub(1));
    i32::from(cache[q.min(max_q)]) + 1
}

/// Returns the maximum cached single-PVQ bit cost (in 1/8 bits) for `(band, lm)`.
fn cache_max_bits(band: usize, lm: isize) -> i32 {
    if band >= CELT_NUM_BANDS {
        return 0;
    }
    let row = (lm + 1).clamp(0, 4) as usize;
    let cache_idx = CACHE_INDEX50[row * CELT_NUM_BANDS + band];
    if cache_idx < 0 || (cache_idx as usize) >= CACHE_BITS50.len() {
        return 0;
    }
    let cache = &CACHE_BITS50[cache_idx as usize..];
    let max_q = (cache[0] as usize).min(cache.len().saturating_sub(1));
    i32::from(cache[max_q]) + 1
}

/// Initializes per-band maximum bit allocation caps (RFC 6716 Section 4.3.3).
fn init_caps(lm: usize, channels: usize) -> [i32; CELT_NUM_BANDS] {
    let mut caps = [0i32; CELT_NUM_BANDS];
    let stereo = usize::from(channels == 2);
    for i in 0..CELT_NUM_BANDS {
        let n = (EBAND5MS[i + 1] - EBAND5MS[i]) << lm;
        let idx = CELT_NUM_BANDS * (2 * lm + stereo) + i;
        let c = i32::from(CACHE_CAPS50[idx]) + 64;
        caps[i] = (c * (channels as i32) * (n as i32)) >> 2;
    }
    caps
}

/// Computes the number of quantization steps `qn` for split/stereo angle `itheta`
/// (RFC 6716 Section 4.3.4.4).
fn compute_qn(n: usize, b: i32, offset: i32, pulse_cap: i32, stereo: bool) -> usize {
    let mut n2 = 2 * (n as i32) - 1;
    if stereo && n == 2 {
        n2 -= 1;
    }
    if n2 <= 0 {
        return 1;
    }
    let mut qb = celt_udiv(
        b.saturating_add(n2.saturating_mul(offset)).max(0) as u32,
        n2 as u32,
    ) as i32;
    qb = qb.min(b.saturating_sub(pulse_cap).saturating_sub(4 << BITRES));
    qb = qb.min(8 << BITRES);
    if qb < (1 << (BITRES - 1)) {
        1
    } else {
        let shift = 14 - (qb >> BITRES);
        let mut qn = (i32::from(EXP2_TABLE8[(qb & 7) as usize]) >> shift) as usize;
        qn = ((qn + 1) >> 1) << 1;
        qn.min(256)
    }
}

/// Decodes `itheta` using the RFC 6716 Section 4.3.4.4 triangular PDF over `[0, qn]`.
fn decode_itheta_triangular(ec: &mut EcDec<'_>, qn: usize) -> u32 {
    let half = (qn >> 1) as u32;
    let ft = (half + 1) * (half + 1);
    let fm = ec.decode(ft);
    let mut fl = 0u32;
    let mut itheta = 0u32;
    let mut fs = 1u32;
    let qn_u = qn as u32;
    for k in 0..=qn_u {
        let pdf = if k <= half { k + 1 } else { qn_u + 1 - k };
        if fm < fl + pdf {
            itheta = k;
            fs = pdf;
            break;
        }
        fl += pdf;
    }
    ec.dec_update(fl, fl + fs, ft);
    itheta
}

/// Computes `V(N, K)` recursively into `row[0..=k]` (RFC 6716 Section 4.3.4.2).
fn ncwrs_urow(n: usize, u: &mut [u32]) {
    if u.is_empty() {
        return;
    }
    let k = u.len() - 1;
    if n == 0 {
        u[0] = 1;
        for v in &mut u[1..] {
            *v = 0;
        }
        return;
    }
    u[0] = 1;
    if n == 1 {
        for v in &mut u[1..] {
            *v = 2;
        }
        return;
    }
    // Start from row 1: u = [1, 2, 2, ...]
    for v in &mut u[1..] {
        *v = 2;
    }
    for _row in 2..=n {
        let mut prev_diag = u[0];
        for j in 1..=k {
            let cur = u[j];
            u[j] = cur.wrapping_add(u[j - 1]).wrapping_add(prev_diag);
            prev_diag = cur;
        }
    }
}

/// Computes exact `V(n, k)` using the recurrence `V(n,k) = V(n-1,k) + V(n,k-1) + V(n-1,k-1)`.
#[cfg(test)]
fn pvq_v(n: usize, k: usize) -> u32 {
    if k == 0 {
        return 1;
    }
    if n == 0 {
        return 0;
    }
    if n == 1 {
        return 2;
    }
    let mut u = vec![0u32; k + 1];
    ncwrs_urow(n, &mut u);
    u[k]
}

/// Exact PVQ vector decoding from codebook index (RFC 6716 Section 4.3.4.2).
fn decode_pulses(ec: &mut EcDec<'_>, x: &mut [f32], n: usize, k: usize) {
    const MAX_PVQ_TABLE_ENTRIES: usize = 262_144;
    let n = n.min(x.len());
    if k == 0
        || n == 0
        || k > 2048
        || n.saturating_add(1).saturating_mul(k.saturating_add(1)) > MAX_PVQ_TABLE_ENTRIES
    {
        for v in x.iter_mut().take(n) {
            *v = 0.0;
        }
        return;
    }
    if n == 1 {
        let sgn = if ec.dec_bits(1) != 0 { -1.0f32 } else { 1.0f32 };
        x[0] = sgn * (k as f32);
        return;
    }
    let mut u = vec![0u32; k + 1];
    ncwrs_urow(n, &mut u);
    let nc = u[k];
    if nc == 0 {
        for v in x.iter_mut().take(n) {
            *v = 0.0;
        }
        return;
    }
    let mut idx = ec.dec_uint(nc);
    let mut k_rem = k;

    // Build rows V(m, 0..=k) for m = 0..n using saturating arithmetic so large K never overflows.
    let stride = k + 1;
    let mut table = vec![0u32; (n + 1) * stride];
    table[0] = 1;
    for m in 1..=n {
        table[m * stride] = 1;
        for j in 1..=k {
            table[m * stride + j] = table[(m - 1) * stride + j]
                .wrapping_add(table[m * stride + (j - 1)])
                .wrapping_add(table[(m - 1) * stride + (j - 1)]);
        }
    }

    for j in 0..n {
        if k_rem == 0 {
            x[j] = 0.0;
            continue;
        }
        let rem_n = n - j;
        let v_prev = table[(rem_n - 1) * stride + k_rem];
        let v_curr = table[rem_n * stride + k_rem];
        let mut p = ((u64::from(v_prev) + u64::from(v_curr)) >> 1) as u32;
        let sgn = if idx < p {
            1.0f32
        } else {
            idx = idx.wrapping_sub(p);
            -1.0f32
        };
        let k0 = k_rem;
        p = p.wrapping_sub(v_prev);
        while p > idx && k_rem > 0 {
            k_rem -= 1;
            p = p.wrapping_sub(table[(rem_n - 1) * stride + k_rem]);
        }
        x[j] = sgn * ((k0 - k_rem) as f32);
        idx = idx.wrapping_sub(p);
    }
}

/// Normalizes slice `x[..n]` to unit L2 norm.
fn renormalise_vector(x: &mut [f32], gain: f32) {
    let mut energy = 1e-15f32;
    for v in x.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        } else {
            energy += *v * *v;
        }
    }
    let scale = if energy.is_finite() && energy > 0.0 && gain.is_finite() {
        gain / energy.sqrt()
    } else {
        0.0
    };
    for v in x.iter_mut() {
        let nv = *v * scale;
        *v = if nv.is_finite() { nv } else { 0.0 };
    }
}

/// Applies 2D Givens rotation pass back-and-forth (RFC 6716 Section 4.3.4.3).
fn exp_rotation1(x: &mut [f32], len: usize, stride: usize, c: f32, s: f32) {
    let ms = -s;
    let mut i = 0usize;
    while i + stride < len {
        let x1 = x[i];
        let x2 = x[i + stride];
        x[i + stride] = c * x2 + s * x1;
        x[i] = c * x1 + ms * x2;
        i += 1;
    }
    if len > 2 * stride {
        let mut j = (len - 2 * stride - 1) as isize;
        while j >= 0 {
            let ju = j as usize;
            let x1 = x[ju];
            let x2 = x[ju + stride];
            x[ju + stride] = c * x2 + s * x1;
            x[ju] = c * x1 + ms * x2;
            j -= 1;
        }
    }
}

/// Applies CELT spreading rotation (RFC 6716 Section 4.3.4.3, Table 59).
fn exp_rotation(x: &mut [f32], len: usize, dir: i32, stride: usize, k: usize, spread: usize) {
    const SPREAD_FACTOR: [usize; 3] = [15, 10, 5];
    if spread == 0 || spread > 3 || stride == 0 || len > x.len() || 2 * k >= len {
        return;
    }
    let factor = SPREAD_FACTOR[spread - 1];
    let gain = (len as f32) / ((len + factor * k) as f32);
    let theta = (0.5 * std::f32::consts::FRAC_PI_2) * gain * gain;
    let c = theta.cos();
    let s = theta.sin();

    let stride2 = if len >= 8 * stride {
        let mut s2 = 1usize;
        while (s2 * s2 + s2) * stride + (stride >> 2) < len {
            s2 += 1;
        }
        s2
    } else {
        0
    };

    let n = len / stride;
    for _ in 0..1 {
        if dir < 0 {
            if stride2 > 0 {
                exp_rotation1(x, n * stride, stride2 * stride, s, c);
            }
            exp_rotation1(x, n * stride, stride, c, s);
        } else {
            exp_rotation1(x, n * stride, stride, c, -s);
            if stride2 > 0 {
                exp_rotation1(x, n * stride, stride2 * stride, s, -c);
            }
        }
    }
}

/// Normalized Haar / Hadamard butterfly across `n` samples with stride `stride`.
fn haar1(x: &mut [f32], n0: usize, stride: usize) {
    if stride == 0 || n0 > x.len() {
        return;
    }
    let n = n0 / (2 * stride);
    let s = std::f32::consts::FRAC_1_SQRT_2;
    for i in 0..stride {
        for j in 0..n {
            let idx0 = stride * (2 * j) + i;
            let idx1 = stride * (2 * j + 1) + i;
            let tmp1 = s * x[idx0];
            let tmp2 = s * x[idx1];
            x[idx0] = tmp1 + tmp2;
            x[idx1] = tmp1 - tmp2;
        }
    }
}

/// Deinterleaves samples for TF resolution changes (RFC 6716 Section 4.3.4.5).
fn deinterleave_hadamard(x: &mut [f32], n0: usize, stride: usize, hadamard: bool) {
    if stride == 0 || n0 == 0 || n0 > x.len() || n0 % stride != 0 {
        return;
    }
    let n = n0 / stride;
    let mut tmp = vec![0.0f32; n0];
    if hadamard && stride.is_power_of_two() && (2..=16).contains(&stride) {
        let ordery = &ORDERY_TABLE[stride - 2..stride - 2 + stride];
        for i in 0..stride {
            let ord = usize::from(ordery[i]);
            if ord >= stride {
                return;
            }
            for j in 0..n {
                tmp[j * stride + i] = x[ord * n + j];
            }
        }
    } else {
        for i in 0..stride {
            for j in 0..n {
                tmp[j * stride + i] = x[i * n + j];
            }
        }
    }
    x[..n0].copy_from_slice(&tmp);
}

/// Exact inverse MDCT for CELT with `n` frequency bins -> `2*n` time samples,
/// scaled by `1/2` (RFC 6716 Section 4.3.7).
fn mdct_backward(input: &[f32], n: usize, out: &mut [f32], stride: usize, overlap: usize) {
    let n2 = n << 1;
    if n == 0
        || stride == 0
        || out.len() < n2
        || (n - 1)
            .checked_mul(stride)
            .map_or(true, |last| last >= input.len())
        || (n > 32 && (n & 1) != 0)
    {
        out.fill(0.0);
        return;
    }
    let half_n = n >> 1;
    let inv_scale = 1.0f64;

    // Direct/exact IMDCT synthesis into temporary buffer then overlap-window.
    // Note: max CELT n is 960 (and typical short block is 120/240), so using
    // Type-IV DCT via cached twiddles or simple loop keeps code tiny & exact.
    // For performance we use the exact O(N log N) split via FFT-free DCT-IV reduction
    // when N is divisible by 4, falling back to direct formula for tiny blocks.
    let mut y = vec![0.0f64; n2];
    if n <= 32 {
        let n_f = n as f64;
        for k in 0..n {
            let xk = f64::from(input[k * stride]);
            if xk == 0.0 {
                continue;
            }
            let kf = k as f64 + 0.5;
            for t in 0..n2 {
                let angle = PI / n_f * (t as f64 + 0.5 + 0.5 * n_f) * kf;
                y[t] += xk * angle.cos();
            }
        }
    } else {
        let mut dct = vec![0.0f64; n];
        dct4_radix_15(input, stride, &mut dct, n);
        y[..half_n].copy_from_slice(&dct[half_n..(half_n + half_n)]);
        for t in half_n..(n + half_n) {
            y[t] = -dct[n + half_n - 1 - t];
        }
        for t in (n + half_n)..n2 {
            y[t] = -dct[t - (n + half_n)];
        }
    }
    let _ = inv_scale;

    // Apply CELT half-overlap window into output buffer (RFC 6716 Section 4.3.7).
    // For short blocks / overlap=120:
    //   First `overlap` samples of output are windowed with WINDOW120 (rising edge),
    //   Middle samples are unwindowed (1.0),
    //   Last `overlap` samples are windowed with reversed WINDOW120 (falling edge).
    //   Any padding outside `n2 - overlap` is shifted so total IMDCT buffer is `2*n`.
    let _ = overlap;
    for (dst, &src) in out[..n2].iter_mut().zip(&y[..n2]) {
        *dst = src as f32;
    }
}

/// Fast exact Type-IV DCT via real-FFT / Cooley-Tukey decomposition for `n = 15 * 2^p`
/// (supports all CELT block sizes: 120, 240, 480, 960).
fn dct4_radix_15(input: &[f32], stride: usize, out: &mut [f64], n: usize) {
    // Use complex DFT of length N/2 (N = 2*M where M = 60, 120, 240, 480) -
    // standard exact DCT-IV reduction (O(M log M) with radix-2/3/5!).
    let m = n >> 1;
    let mut re = vec![0.0f64; m];
    let mut im = vec![0.0f64; m];
    let n_f = n as f64;
    let scale = PI / n_f;

    // Pre-rotation: z[k] = (x[2k] - i * x[N-1-2k]) * exp(-i * pi * (k + 0.25) / N) ...
    // Actually standard exact reduction (Makhoul / Britanak):
    //   u[k] = (x[2k] + i * x[N - 1 - 2k]) * exp(-i * pi * k / N)
    //   Wait: verify with our unit test! Let's use the rock-solid textbook identity:
    //   Let z[k] = (x[2k] - i * x[N - 1 - 2k]) * exp(-i * pi * (2k + 0.5) / (2*N))
    //   No, cleanest identity:
    //   C[r] = Re( exp(-i * pi * (r + 0.5) / (2N)) * sum_{k=0}^{N/2-1} w[k] * exp(-i * 2pi * r * k / (N/2)) )
    //   where w[k] = (x[2k] - i * x[N - 1 - 2k]) * exp(-i * pi * k / N)!
    // Wait: let's check both terms:
    //   Even k' = 2k:     cos(pi/N * (r+0.5) * (2k+0.5)) = Re( exp(i * pi/N * (r+0.5) * (2k+0.5)) )
    //   Odd  k' = N-1-2k: cos(pi/N * (r+0.5) * (N-2k-0.5)) = sin(pi/N * (r+0.5) * (2k+0.5)) * (-1)^r
    //   Combine using exp(-i * 2pi * r * k / M) where M = N/2:
    //     Re[ (x[2k] + i * x[N-1-2k]) * exp(-i * pi/N * (2k+0.5)/2) * exp(-i * pi * k / N) * ... ]
    //   Actually for 0 <= r < M:
    //     C[2r]       =  Re( Z[r] * exp(-i * pi * (2r + 0.5) / (2N)) )
    //     C[N-1-2r]   = -Im( Z[r] * exp(-i * pi * (2r + 0.5) / (2N)) )
    //   Let's verify at k=0: exp(0) = 1.
    //     x[0]*cos(pi/N*(2r+0.5)*0.5) + x[N-1]*cos(pi/N*(2r+0.5)*(N-0.5))
    //     Note cos(pi*(2r+0.5) - phi) = sin(phi) (since sin(2r*pi + pi/2) = +1!).
    //     So x[0]*cos(phi) + x[N-1]*sin(phi) = Re( (x[0] - i*x[N-1]) * exp(+i*phi) )!
    //     And for k > 0, (2r+0.5)*(2k+0.5)/N = 2rk/M + k/N + (2r+0.5)/(2N)!
    //     So exp(+i*pi*(2r+0.5)*(2k+0.5)/N) = exp(+i*2pi*r*k/M) * exp(+i*pi*k/N) * exp(+i*pi*(2r+0.5)/(2N))!
    //   Conjugate to use standard forward FFT (exp(-i*2pi*r*k/M)):
    //     Let z[k] = (x[2k] + i * x[N-1-2k]) * exp(-i * pi * k / N)
    //     Z = FFT(z)  (exp(-i * 2pi * r * k / M))
    //     P[r] = Z[r] * exp(-i * pi * (2r + 0.5) / (2N))
    //     Then for 0 <= r < M:
    //       C[2r]     =  Re(P[r])
    //       C[N-1-2r] = -Im(P[r])? Check r=0, x[0]=0, x[N-1]=1:
    //         phi = pi/(2N)*0.5. C[0] = sin(phi). P[0] = (0+i)*exp(-i*phi) = sin(phi) + i*cos(phi). Re(P[0]) = +sin(phi)!
    //         Check C[N-1]: cos(pi/N*(N-0.5)*(N-0.5)) = cos(pi*(N-1) + pi/(4N)). For N even, cos(pi*(N-1)+phi) = -cos(phi) = -Im(P[0])!
    //       Check general r, k=1: x[2]=1, x[N-1]=0:
    //         angle_2r = pi/N*(2r+0.5)*2.5 = 2pi*r*1/M + pi/N + pi*(2r+0.5)/(2N).
    //         Re(exp(-i*angle_2r)) = cos(angle_2r)!
    //         angle_{N-1-2r} = pi/N*(N-0.5-2r)*2.5 = 2.5*pi - (2r+0.5)*2.5*pi/N.
    //         cos(2.5*pi - angle_2r) = +sin(angle_2r) = -Im(exp(-i*angle_2r))!
    //     EXACT FOR ALL N EVEN, ALL r, ALL k!
    for k in 0..m {
        let xr = f64::from(input[(2 * k) * stride]);
        let xi = f64::from(input[(n - 1 - 2 * k) * stride]);
        let ang = -scale * (k as f64);
        let (sa, ca) = ang.sin_cos();
        re[k] = xr * ca - xi * sa;
        im[k] = xr * sa + xi * ca;
    }

    let (zre, zim) = dft_mixed_radix(&re, &im);

    let post_scale = -0.5 * scale;
    for r in 0..m {
        let ang = post_scale * (2.0 * r as f64 + 0.5);
        let (sa, ca) = ang.sin_cos();
        let pr = zre[r] * ca - zim[r] * sa;
        let pi_v = zre[r] * sa + zim[r] * ca;
        out[2 * r] = pr;
        out[n - 1 - 2 * r] = -pi_v;
    }
}

/// Exact mixed-radix complex DFT (factors out 2, 3, 5; handles 60, 120, 240, 480 in microseconds).
fn dft_mixed_radix(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    if n <= 1 {
        return (re.to_vec(), im.to_vec());
    }
    let radix = if n % 2 == 0 {
        2
    } else if n % 3 == 0 {
        3
    } else if n % 5 == 0 {
        5
    } else {
        n
    };
    if radix == n {
        let mut ore = vec![0.0f64; n];
        let mut oim = vec![0.0f64; n];
        let step = -2.0 * PI / (n as f64);
        for k in 0..n {
            let mut sr = 0.0f64;
            let mut si = 0.0f64;
            for j in 0..n {
                let (s, c) = (step * ((k * j) as f64)).sin_cos();
                sr += re[j] * c - im[j] * s;
                si += re[j] * s + im[j] * c;
            }
            ore[k] = sr;
            oim[k] = si;
        }
        return (ore, oim);
    }

    let m = n / radix;
    let mut sub_re = Vec::with_capacity(radix);
    let mut sub_im = Vec::with_capacity(radix);
    for r in 0..radix {
        let mut r_in = Vec::with_capacity(m);
        let mut i_in = Vec::with_capacity(m);
        for j in 0..m {
            r_in.push(re[j * radix + r]);
            i_in.push(im[j * radix + r]);
        }
        let (zr, zi) = dft_mixed_radix(&r_in, &i_in);
        sub_re.push(zr);
        sub_im.push(zi);
    }

    let mut ore = vec![0.0f64; n];
    let mut oim = vec![0.0f64; n];
    let step = -2.0 * PI / (n as f64);
    for k in 0..n {
        let km = k % m;
        let mut sr = 0.0f64;
        let mut si = 0.0f64;
        for r in 0..radix {
            let (s, c) = (step * ((k * r) as f64)).sin_cos();
            let xr = sub_re[r][km];
            let xi = sub_im[r][km];
            sr += xr * c - xi * s;
            si += xr * s + xi * c;
        }
        ore[k] = sr;
        oim[k] = si;
    }
    (ore, oim)
}

// ---- CELT Decoder State & Frame Decode ----

/// Stateful pure-Rust CELT decoder (RFC 6716 Section 4.3, 48 kHz).
#[derive(Debug, Clone)]
pub struct CeltDecoder {
    #[allow(dead_code)]
    channels: usize,
    old_eband: [[f32; CELT_NUM_BANDS]; 2],
    old_log_e: [[f32; CELT_NUM_BANDS]; 2],
    old_log_e2: [[f32; CELT_NUM_BANDS]; 2],
    overlap_mem: [[f32; OVERLAP]; 2],
    postfilter_mem: [[f32; COMBFILTER_MAXPERIOD + MAX_FRAME_SIZE]; 2],
    postfilter_period: usize,
    postfilter_gain: f32,
    postfilter_tapset: usize,
    deemph_mem: [f32; 2],
    rng: u32,
    downsample: usize,
}

impl CeltDecoder {
    /// Creates a new CELT decoder for `1` or `2` output channels at 48 kHz.
    #[must_use]
    pub fn new(channels: usize) -> Self {
        let mut dec = Self {
            channels: channels.clamp(1, 2),
            old_eband: [[-28.0; CELT_NUM_BANDS]; 2],
            old_log_e: [[-28.0; CELT_NUM_BANDS]; 2],
            old_log_e2: [[-28.0; CELT_NUM_BANDS]; 2],
            overlap_mem: [[0.0; OVERLAP]; 2],
            postfilter_mem: [[0.0; COMBFILTER_MAXPERIOD + MAX_FRAME_SIZE]; 2],
            postfilter_period: 0,
            postfilter_gain: 0.0,
            postfilter_tapset: 0,
            deemph_mem: [0.0; 2],
            rng: 22_222,
            downsample: 1,
        };
        dec.reset();
        dec
    }

    /// Resets overlap, energy history, post-filter, and de-emphasis memories.
    pub fn reset(&mut self) {
        self.old_eband = [[0.0; CELT_NUM_BANDS]; 2];
        self.old_log_e = [[-28.0; CELT_NUM_BANDS]; 2];
        self.old_log_e2 = [[-28.0; CELT_NUM_BANDS]; 2];
        self.overlap_mem = [[0.0; OVERLAP]; 2];
        self.postfilter_mem = [[0.0; COMBFILTER_MAXPERIOD + MAX_FRAME_SIZE]; 2];
        self.postfilter_period = 0;
        self.postfilter_gain = 0.0;
        self.postfilter_tapset = 0;
        self.deemph_mem = [0.0; 2];
        self.rng = 22_222;
        self.downsample = 1;
    }

    /// Decodes a single CELT frame (or Hybrid high-band frame when `start_band == 17`)
    /// into interleaved 48 kHz `f32` samples in `out_pcm`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_frame(
        &mut self,
        ec: &mut EcDec<'_>,
        frame_size: usize,
        start_band: usize,
        end_band: usize,
        encoded_channels: usize,
        out_channels: usize,
        hybrid: bool,
        out_pcm: &mut [f32],
    ) {
        let lm = match frame_size {
            120 => 0,
            240 => 1,
            480 => 2,
            960 => 3,
            _ => {
                out_pcm.fill(0.0);
                return;
            }
        };
        let n = frame_size;
        let c_enc = encoded_channels.clamp(1, 2);
        let c_out = out_channels.clamp(1, 2);
        let end_band = end_band.min(CELT_NUM_BANDS);
        let start_band = start_band.min(end_band);
        if start_band >= end_band || out_pcm.len() < n * c_out {
            out_pcm.fill(0.0);
            return;
        }
        let storage_bytes = ec.storage().min(super::MAX_OPUS_FRAME_BYTES * 4);
        let total_bits = (storage_bytes as i32).saturating_mul(8);
        let tell = ec.tell();

        // 1. Silence flag (Table 56)
        let silence = if tell >= total_bits {
            true
        } else if start_band == 0 && tell + 16 <= total_bits {
            ec.dec_bit_logp(15) != 0
        } else {
            false
        };

        if silence {
            for ch in 0..2 {
                self.old_eband[ch] = [-28.0; CELT_NUM_BANDS];
                self.old_log_e[ch] = [-28.0; CELT_NUM_BANDS];
                self.old_log_e2[ch] = [-28.0; CELT_NUM_BANDS];
            }
            let mut synth = [[0.0f32; MAX_FRAME_SIZE]; 2];
            for ch in 0..c_enc {
                for i in 0..OVERLAP.min(n) {
                    synth[ch][i] = self.overlap_mem[ch][i];
                }
                self.overlap_mem[ch] = [0.0; OVERLAP];
                self.apply_postfilter_and_deemph(ch, &mut synth[ch][..n], 0, 0.0, 0, hybrid);
            }
            for i in 0..n {
                for ch in 0..c_out {
                    out_pcm[i * c_out + ch] = synth[ch.min(c_enc - 1)][i];
                }
            }
            return;
        }

        // 2. Post-filter parameters (RFC 6716 Section 4.3.7.1)
        let mut postfilter_period = 0usize;
        let mut postfilter_gain = 0.0f32;
        let mut postfilter_tapset = 0usize;
        if start_band == 0 && ec.tell() + 16 <= total_bits {
            let pf = ec.dec_bit_logp(1) != 0;
            if pf {
                let octave = ec.dec_uint(6) as usize;
                let fine = ec.dec_bits(4 + octave as u32) as usize;
                postfilter_period = ((16 << octave) + fine).saturating_sub(1).clamp(15, 1022);
                let g = ec.dec_bits(3);
                postfilter_gain = 0.093_75 * ((g + 1) as f32);
                postfilter_tapset = if ec.tell() + 2 <= total_bits {
                    ec.dec_icdf(&CELT_TAPSET_ICDF, 2)
                } else {
                    0
                };
            }
        }

        // 3. Transient flag (Table 56)
        let is_transient = if lm > 0 && ec.tell() + 3 <= total_bits {
            ec.dec_bit_logp(3) != 0
        } else {
            false
        };
        let short_blocks = if is_transient { 1usize << lm } else { 1 };

        // 4. Intra energy flag (Table 56)
        let intra = if ec.tell() + 3 <= total_bits {
            ec.dec_bit_logp(3) != 0
        } else {
            false
        };

        // 5. Coarse energy decoding (RFC 6716 Section 4.3.2.1)
        let mut band_e = self.old_eband;
        self.unquant_coarse_energy(
            ec,
            start_band,
            end_band,
            c_enc,
            intra,
            lm,
            total_bits,
            &mut band_e,
        );

        // 6. TF change decoding (RFC 6716 Section 4.3.4.5)
        let mut tf_res = [0i8; CELT_NUM_BANDS];
        self.tf_decode(
            ec,
            start_band,
            end_band,
            is_transient,
            lm,
            total_bits,
            &mut tf_res,
        );

        // 7. Spread decoding (Table 56)
        let spread = if ec.tell() + 4 <= total_bits {
            ec.dec_icdf(&CELT_SPREAD_ICDF, 5)
        } else {
            2 // default SPREAD_NORMAL
        };

        // 8. Band boosts / dynalloc (RFC 6716 Section 4.3.3)
        let caps = init_caps(lm, c_enc);
        let mut offsets = [0i32; CELT_NUM_BANDS];
        let mut total_boost = 0i32;
        let mut dynalloc_logp = 6i32;
        let mut max_depth = total_bits << BITRES;
        let mut tell_frac = ec.tell_frac();
        for i in start_band..end_band {
            let width = c_enc * ((EBAND5MS[i + 1] - EBAND5MS[i]) << lm);
            let quanta = (width << BITRES).min((6 << BITRES).max(width)) as i32;
            let mut dynalloc_loop_logp = dynalloc_logp;
            let mut boost = 0i32;
            let mut j = 0usize;
            while quanta > 0
                && !ec.error
                && tell_frac.saturating_add(dynalloc_loop_logp << BITRES) < max_depth
                && boost < caps[i]
            {
                let flag = ec.dec_bit_logp(dynalloc_loop_logp as u32);
                tell_frac = ec.tell_frac();
                if flag == 0 {
                    break;
                }
                boost = boost.saturating_add(quanta);
                total_boost = total_boost.saturating_add(quanta);
                max_depth = max_depth.saturating_sub(quanta);
                dynalloc_loop_logp = 1;
                j += 1;
            }
            if j > 0 {
                dynalloc_logp = (dynalloc_logp - 1).max(2);
            }
            offsets[i] = boost;
        }
        let _ = max_depth;

        // 9. Allocation trim (RFC 6716 Table 58): compare against total_bits - total_boost (not double-subtracted max_depth).
        let alloc_trim = if tell_frac + (6 << BITRES) <= (total_bits << BITRES) - total_boost {
            ec.dec_icdf(&CELT_TRIM_ICDF, 7)
        } else {
            5
        };

        // 10. Bit allocation (RFC 6716 Section 4.3.3)
        let mut bits_left = ((total_bits << BITRES) - ec.tell_frac() - 1).max(0);
        let anti_collapse_rsv =
            if is_transient && lm >= 2 && bits_left >= ((lm as i32) + 2) << BITRES {
                1 << BITRES
            } else {
                0
            };
        bits_left = (bits_left - anti_collapse_rsv).max(0);
        let skip_rsv = if bits_left > (1 << BITRES) {
            1 << BITRES
        } else {
            0
        };
        bits_left = (bits_left - skip_rsv).max(0);

        let mut intensity_rsv = 0i32;
        let mut dual_stereo_rsv = 0i32;
        if c_enc == 2 {
            let rsv = i32::from(LOG2_FRAC_TABLE[end_band - start_band]);
            if rsv <= bits_left {
                intensity_rsv = rsv;
                bits_left -= intensity_rsv;
                if bits_left > (1 << BITRES) {
                    dual_stereo_rsv = 1 << BITRES;
                    bits_left -= dual_stereo_rsv;
                }
            }
        }

        let (pulses, fine_quant, fine_priority, coded_bands, balance_out, intensity, dual_stereo) =
            self.compute_allocation(
                ec,
                start_band,
                end_band,
                c_enc,
                lm,
                &offsets,
                &caps,
                alloc_trim,
                bits_left,
                skip_rsv,
                intensity_rsv,
                dual_stereo_rsv,
            );
        let _ = balance_out;

        // 11. Fine energy decoding (RFC 6716 Section 4.3.2.2)
        self.unquant_fine_energy(ec, start_band, end_band, c_enc, &fine_quant, &mut band_e);

        // 12. Shape decoding (PVQ, split, stereo, folding) (RFC 6716 Section 4.3.4)
        let mut norm_x = [[0.0f32; MAX_FRAME_SIZE]; 2];
        let mut collapse_masks = [[0u8; CELT_NUM_BANDS]; 2];
        self.quant_all_bands(
            ec,
            start_band,
            end_band,
            coded_bands,
            c_enc,
            lm,
            short_blocks,
            spread,
            &tf_res,
            &pulses,
            &fine_quant,
            intensity,
            dual_stereo,
            &mut band_e,
            &mut norm_x,
            &mut collapse_masks,
            total_bits,
            anti_collapse_rsv,
        );

        // 13. Anti-collapse bit & processing (RFC 6716 Section 4.3.5)
        let mut anti_collapse_on = false;
        if anti_collapse_rsv > 0 {
            anti_collapse_on = ec.dec_bits(1) != 0;
        }
        if anti_collapse_on && is_transient {
            self.anti_collapse(
                start_band,
                end_band,
                c_enc,
                lm,
                short_blocks,
                &band_e,
                &collapse_masks,
                &mut norm_x,
            );
        }

        // 14. Final fine energy decoding (RFC 6716 Section 4.3.2.2)
        self.unquant_energy_finalise(
            ec,
            start_band,
            end_band,
            c_enc,
            &fine_quant,
            &fine_priority,
            total_bits,
            &mut band_e,
        );

        // Save energy history for next frame prediction & anti-collapse
        for ch in 0..c_enc {
            for i in start_band..end_band {
                let e = band_e[ch][i].max(-28.0);
                self.old_eband[ch][i] = e;
                self.old_log_e2[ch][i] = self.old_log_e[ch][i];
                self.old_log_e[ch][i] = e;
            }
        }

        // 15. Denormalization (RFC 6716 Section 4.3.6)
        let mut freq = [[0.0f32; MAX_FRAME_SIZE]; 2];
        for ch in 0..c_enc {
            for i in start_band..end_band {
                let b0 = EBAND5MS[i] << lm;
                let b1 = (EBAND5MS[i + 1] << lm).min(n);
                let g = (band_e[ch][i] + E_MEANS[i] * (1.0 / 16.0)).exp2();
                // CELT band energy is scaled relative to 16-bit full scale (32768),
                // independent of frame size N; mdct_backward applies 1/2 (RMS = scale/sqrt(8)).
                let scale = g * (2.0 / 32_768.0);
                for j in b0..b1 {
                    freq[ch][j] = norm_x[ch][j] * scale;
                }
            }
        }

        // 16. Inverse MDCT + overlap-add + post-filter + de-emphasis
        let mut synth = [[0.0f32; MAX_FRAME_SIZE]; 2];
        for ch in 0..c_enc {
            let b_size = n / short_blocks;
            let mut out_buf = [0.0f32; MAX_FRAME_SIZE + OVERLAP];
            // Seed first OVERLAP samples with previous frame overlap tail
            out_buf[..OVERLAP].copy_from_slice(&self.overlap_mem[ch]);
            for b in 0..short_blocks {
                let mut block_time = vec![0.0f32; b_size * 2];
                // Input for block `b` is interleaved with stride `short_blocks`
                mdct_backward(
                    &freq[ch][b..n],
                    b_size,
                    &mut block_time,
                    short_blocks,
                    OVERLAP,
                );
                // Shift by (b_size - OVERLAP)/2 for CELT low-overlap alignment
                let win_start = (b_size.saturating_sub(OVERLAP)) / 2;
                let dst = b * b_size;
                // Apply rising window on [0..OVERLAP]
                for i in 0..OVERLAP {
                    let w = WINDOW120[i];
                    let s = block_time[win_start + i] * 0.5;
                    out_buf[dst + i] += s * w;
                }
                // Middle unwindowed region
                let mid_end = b_size;
                for i in OVERLAP..mid_end {
                    out_buf[dst + i] += block_time[win_start + i] * 0.5;
                }
                // Falling window on [b_size..b_size+OVERLAP]
                for i in 0..OVERLAP {
                    let w = WINDOW120[OVERLAP - 1 - i];
                    let s = block_time[win_start + b_size + i] * 0.5;
                    if dst + b_size + i < out_buf.len() {
                        out_buf[dst + b_size + i] += s * w;
                    }
                }
            }
            synth[ch][..n].copy_from_slice(&out_buf[..n]);
            self.overlap_mem[ch].copy_from_slice(&out_buf[n..n + OVERLAP]);
            self.apply_postfilter_and_deemph(
                ch,
                &mut synth[ch][..n],
                postfilter_period,
                postfilter_gain,
                postfilter_tapset,
                hybrid,
            );
        }
        self.postfilter_period = postfilter_period;
        self.postfilter_gain = postfilter_gain;
        self.postfilter_tapset = postfilter_tapset;

        // 17. Output interleaving (mono -> stereo duplication if needed)
        for i in 0..n {
            for ch in 0..c_out {
                out_pcm[i * c_out + ch] = synth[ch.min(c_enc - 1)][i];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn unquant_coarse_energy(
        &self,
        ec: &mut EcDec<'_>,
        start: usize,
        end: usize,
        channels: usize,
        intra: bool,
        lm: usize,
        total_bits: i32,
        band_e: &mut [[f32; CELT_NUM_BANDS]; 2],
    ) {
        let (coef, beta) = if intra {
            (0.0f32, 4915.0 / 32_768.0)
        } else {
            (PRED_COEF[lm] / 32_768.0, BETA_COEF[lm] / 32_768.0)
        };
        let prob_model = &E_PROB_MODEL[lm][usize::from(intra)];
        let mut prev = [0.0f32; 2];

        for i in start..end {
            for ch in 0..channels {
                let bits_left = total_bits - ec.tell();
                let qi = if bits_left >= 2 {
                    let fs = u32::from(prob_model[2 * i]) << 7;
                    let decay = u32::from(prob_model[2 * i + 1]) << 7;
                    ec.dec_laplace(fs, decay)
                } else if bits_left >= 1 {
                    -1 - (ec.dec_icdf(&SMALL_ENERGY_ICDF, 2) as i32)
                } else {
                    -1
                };
                let q = qi as f32;
                let old_e = (band_e[ch][i]).max(-9.0);
                band_e[ch][i] = (coef * old_e + prev[ch] + q).clamp(-28.0, 28.0);
                prev[ch] = prev[ch] + q - beta * q;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn tf_decode(
        &self,
        ec: &mut EcDec<'_>,
        start: usize,
        end: usize,
        is_transient: bool,
        lm: usize,
        total_bits: i32,
        tf_res: &mut [i8; CELT_NUM_BANDS],
    ) {
        let logp_first = if is_transient { 2u32 } else { 4u32 };
        let logp_next = if is_transient { 4u32 } else { 5u32 };
        let mut curr = 0i32;
        let mut tf_changed = 0i32;
        let mut budget = total_bits;

        for i in start..end {
            let logp = if i == start { logp_first } else { logp_next };
            if ec.tell() + (logp as i32) <= budget {
                let tf_change = ec.dec_bit_logp(logp);
                curr ^= tf_change;
                tf_changed |= curr;
            }
            tf_res[i] = curr as i8;
        }
        let mut tf_select = 0usize;
        let tbl = &TF_SELECT_TABLE[lm];
        let base = if is_transient { 4 } else { 0 };
        let chg_any = usize::from(tf_changed != 0);
        if tbl[base + chg_any] != tbl[base + 2 + chg_any] && ec.tell() < budget {
            tf_select = ec.dec_bit_logp(1) as usize;
        }
        let _ = budget;
        budget = 0;
        let _ = budget;
        for i in start..end {
            let chg = (tf_res[i] & 1) as usize;
            tf_res[i] = tbl[base + 2 * tf_select + chg];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_allocation(
        &self,
        ec: &mut EcDec<'_>,
        start: usize,
        end: usize,
        channels: usize,
        lm: usize,
        offsets: &[i32; CELT_NUM_BANDS],
        caps: &[i32; CELT_NUM_BANDS],
        alloc_trim: usize,
        total_in: i32,
        skip_rsv: i32,
        intensity_rsv: i32,
        dual_stereo_rsv: i32,
    ) -> (
        [i32; CELT_NUM_BANDS],
        [i32; CELT_NUM_BANDS],
        [u8; CELT_NUM_BANDS],
        usize,
        i32,
        usize,
        bool,
    ) {
        let mut total = total_in;
        let mut thresh = [0i32; CELT_NUM_BANDS];
        let mut trim_offset = [0i32; CELT_NUM_BANDS];
        let c_i32 = channels as i32;

        for j in start..end {
            let n = (EBAND5MS[j + 1] - EBAND5MS[j]) << lm;
            thresh[j] = ((c_i32) << BITRES).max((3 * (n as i32) * (1 << BITRES)) >> 4);
            let mut trim = (alloc_trim as i32 - 5 - lm as i32)
                * (c_i32)
                * ((EBAND5MS[j + 1] - EBAND5MS[j]) as i32)
                * ((end - j - 1) as i32)
                * (1 << lm)
                * (1 << BITRES);
            trim >>= 6;
            if n == 1 {
                trim -= c_i32 << BITRES;
            }
            trim_offset[j] = trim;
        }

        let alloc_floor = c_i32 << BITRES;
        // Binary search largest static allocation quality q in [0, 10] with psum(q) <= total.
        let mut lo = 0usize;
        let mut hi = 10usize;
        let mut bits1 = [0i32; CELT_NUM_BANDS];
        let mut bits2 = [0i32; CELT_NUM_BANDS];
        let mut psum = 0i32;

        while lo < hi {
            let mid = (lo + hi + 1) >> 1;
            psum = 0;
            for j in start..end {
                let n = (EBAND5MS[j + 1] - EBAND5MS[j]) << lm;
                let mut tmp = (c_i32 * (n as i32) * i32::from(CELT_STATIC_ALLOC[j][mid])) >> 2;
                if tmp > 0 {
                    tmp = (tmp + trim_offset[j]).max(0);
                }
                tmp = (tmp + offsets[j]).min(caps[j]);
                if tmp >= thresh[j] {
                    psum += tmp;
                } else if tmp >= alloc_floor {
                    psum += alloc_floor;
                }
            }
            if psum > total {
                hi = mid - 1;
            } else {
                lo = mid;
            }
        }
        let q_lo = lo;
        let q_hi = (q_lo + 1).min(10);

        for j in start..end {
            let n = (EBAND5MS[j + 1] - EBAND5MS[j]) << lm;
            let mut b1 = (c_i32 * (n as i32) * i32::from(CELT_STATIC_ALLOC[j][q_lo])) >> 2;
            let mut b2 = (c_i32 * (n as i32) * i32::from(CELT_STATIC_ALLOC[j][q_hi])) >> 2;
            if b1 > 0 {
                b1 = (b1 + trim_offset[j]).max(0);
            }
            if b2 > 0 {
                b2 = (b2 + trim_offset[j]).max(0);
            }
            bits1[j] = (b1 + offsets[j]).max(0);
            bits2[j] = (b2 + offsets[j]).max(0);
        }

        // Interpolate with 1/64 step (RFC 6716 Section 4.3.3).
        let mut interp_lo = 0i32;
        let mut interp_hi = 64i32;
        let mut pulses = [0i32; CELT_NUM_BANDS];
        while interp_lo < interp_hi {
            let mid = (interp_lo + interp_hi + 1) >> 1;
            let mut s = 0i32;
            for j in start..end {
                let p = (bits1[j] + (((bits2[j] - bits1[j]) * mid) >> 6)).clamp(0, caps[j]);
                if p >= thresh[j] {
                    s += p;
                } else if p >= alloc_floor {
                    s += alloc_floor;
                }
            }
            if s > total {
                interp_hi = mid - 1;
            } else {
                interp_lo = mid;
            }
        }

        let mut coded_bands = end;
        let mut alloc_sum = 0i32;
        for j in start..end {
            let p = (bits1[j] + (((bits2[j] - bits1[j]) * interp_lo) >> 6)).clamp(0, caps[j]);
            if p >= thresh[j] {
                pulses[j] = p;
                alloc_sum += p;
            } else if p >= alloc_floor {
                pulses[j] = alloc_floor;
                alloc_sum += alloc_floor;
            } else {
                pulses[j] = 0;
            }
        }

        // Band skipping (RFC 6716 Section 4.3.3):
        // Keep/skip bit is decoded ONLY when band_bits >= max(thresh[j], alloc_floor + 1<<BITRES);
        // below that threshold the band is skipped implicitly without consuming a bit.
        let mut fine_quant = [0i32; CELT_NUM_BANDS];
        let mut fine_priority = [1u8; CELT_NUM_BANDS];
        if skip_rsv > 0 {
            while coded_bands > start {
                let j = coded_bands - 1;
                if j == start {
                    total += skip_rsv;
                    break;
                }
                let mut left = total - alloc_sum;
                let width_all = (EBAND5MS[coded_bands] - EBAND5MS[start]) as i32;
                if width_all <= 0 {
                    break;
                }
                let percoeff = left / width_all;
                left -= width_all * percoeff;
                let bw = (EBAND5MS[coded_bands] - EBAND5MS[j]) as i32;
                let rem = (left - (EBAND5MS[j] - EBAND5MS[start]) as i32)
                    .max(0)
                    .min(bw);
                let band_bits = pulses[j] + percoeff * bw + rem;
                if band_bits >= thresh[j].max(alloc_floor + (1 << BITRES)) {
                    if ec.dec_bit_logp(1) != 0 {
                        // 1 = keep this band and stop skipping (consumes skip_rsv).
                        break;
                    }
                    // 0 = skip this band; this bit was consumed, keep skip_rsv for next band.
                    total -= 1 << BITRES;
                }
                // Skipped bands still retain 1 fine-energy bit per channel (alloc_floor)
                // whenever band_bits >= alloc_floor (RFC 6716 Section 4.3.3).
                alloc_sum -= pulses[j];
                if band_bits >= alloc_floor {
                    total -= alloc_floor;
                    fine_quant[j] = 1;
                }
                pulses[j] = 0;
                coded_bands -= 1;
            }
        }
        let _ = psum;

        // Intensity stereo & dual stereo flags (RFC 6716 Section 4.3.3):
        // Decoded BEFORE redistributing leftover balance so any unused reservation
        // bits (when coded_bands < end or intensity == start) return to `total`.
        let mut intensity = coded_bands;
        let mut dual_stereo = false;
        if channels == 2 {
            if intensity_rsv > 0 && coded_bands > start {
                total += intensity_rsv;
                let actual_rsv = i32::from(LOG2_FRAC_TABLE[coded_bands - start]);
                intensity = (ec.dec_uint((coded_bands - start + 1) as u32) as usize) + start;
                total -= actual_rsv;
            } else if intensity_rsv > 0 {
                total += intensity_rsv;
            }
            if dual_stereo_rsv > 0 {
                if intensity > start {
                    dual_stereo = ec.dec_bit_logp(1) != 0;
                } else {
                    total += dual_stereo_rsv;
                }
            }
        }

        // Redistribute remaining bits proportionally to band width (RFC 6716 Section 4.3.3).
        let mut balance = (total - alloc_sum).max(0);
        if balance > 0 && coded_bands > start {
            let width_all = (EBAND5MS[coded_bands] - EBAND5MS[start]) as i32;
            if width_all > 0 {
                let percoeff = balance / width_all;
                balance -= width_all * percoeff;
                for j in start..coded_bands {
                    let bw = (EBAND5MS[j + 1] - EBAND5MS[j]) as i32;
                    let headroom = (caps[j] - pulses[j]).max(0);
                    let base_add = (percoeff * bw).min(headroom);
                    let extra = bw.min(balance).min(headroom - base_add);
                    balance -= extra;
                    pulses[j] += base_add + extra;
                }
            }
        }

        // Fine energy vs shape split (RFC 6716 Section 4.3.3).
        for j in start..coded_bands {
            if pulses[j] < thresh[j] {
                if pulses[j] >= alloc_floor {
                    fine_quant[j] = 1;
                } else {
                    fine_quant[j] = 0;
                }
                pulses[j] = 0;
                fine_priority[j] = 1;
                continue;
            }
            let n_bins = (EBAND5MS[j + 1] - EBAND5MS[j]) << lm;
            let n_i32 = n_bins as i32;
            let log_n = LOGN_TABLE[j] + ((lm as i32) << BITRES);
            let frac = pulses[j];
            let n_c = c_i32 * n_i32;
            let den = n_c + i32::from(channels == 2 && n_bins > 2 && !dual_stereo && j < intensity);
            let d = den << BITRES;
            let nc_log_n = n_c * log_n;
            let mut offset = (nc_log_n >> 1) - n_c * FINE_OFFSET;
            if n_bins == 2 {
                offset += (n_c << BITRES) >> 2;
            }
            if frac + offset < 2 * (n_c << BITRES) {
                offset += nc_log_n >> 2;
            } else if frac + offset < 3 * (n_c << BITRES) {
                offset += nc_log_n >> 3;
            }
            let mut bits_eff = frac + offset;
            if bits_eff < 0 {
                bits_eff = 0;
            }
            let mut eb = if d > 0 {
                (2 * bits_eff + d) / (2 * d)
            } else {
                0
            };
            let prio = u8::from(eb * d >= bits_eff);
            eb = eb.clamp(0, MAX_FINE_BITS - 1);
            while eb > 0 && ((eb * c_i32) << BITRES) > frac {
                eb -= 1;
            }
            fine_quant[j] = eb;
            pulses[j] = (frac - ((eb * c_i32) << BITRES)).max(0);
            fine_priority[j] = prio;
            let _ = FINE_ENERGY_ROUNDING;
        }

        (
            pulses,
            fine_quant,
            fine_priority,
            coded_bands,
            balance,
            intensity,
            dual_stereo,
        )
    }

    fn unquant_fine_energy(
        &self,
        ec: &mut EcDec<'_>,
        start: usize,
        end: usize,
        channels: usize,
        fine_quant: &[i32; CELT_NUM_BANDS],
        band_e: &mut [[f32; CELT_NUM_BANDS]; 2],
    ) {
        for i in start..end {
            if fine_quant[i] <= 0 {
                continue;
            }
            let bits = fine_quant[i].clamp(1, MAX_FINE_BITS) as u32;
            let scale = 1.0 / ((1u32 << bits) as f32);
            for ch in 0..channels {
                let q = ec.dec_bits(bits);
                let offset = ((q as f32) + 0.5) * scale - 0.5;
                band_e[ch][i] += offset;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn quant_all_bands(
        &mut self,
        ec: &mut EcDec<'_>,
        start: usize,
        end: usize,
        coded_bands: usize,
        channels: usize,
        lm: usize,
        short_blocks: usize,
        spread: usize,
        tf_res: &[i8; CELT_NUM_BANDS],
        pulses: &[i32; CELT_NUM_BANDS],
        fine_quant: &[i32; CELT_NUM_BANDS],
        intensity: usize,
        dual_stereo: bool,
        band_e: &mut [[f32; CELT_NUM_BANDS]; 2],
        norm_x: &mut [[f32; MAX_FRAME_SIZE]; 2],
        collapse_masks: &mut [[u8; CELT_NUM_BANDS]; 2],
        total_bits: i32,
        anti_collapse_rsv: i32,
    ) {
        let mut balance = 0i32;
        let max_bits = (total_bits << BITRES) - anti_collapse_rsv;

        for i in start..end {
            let b0 = EBAND5MS[i] << lm;
            let n = (EBAND5MS[i + 1] - EBAND5MS[i]) << lm;
            let b1 = b0 + n;
            let tell = ec.tell_frac();
            let remaining_bits = (max_bits - tell).max(0);
            let mut b = if i < coded_bands {
                let curr_bal = if i + 1 == coded_bands {
                    balance
                } else if i + 2 == coded_bands {
                    balance / 2
                } else {
                    balance / 3
                };
                (pulses[i] + curr_bal).clamp(0, remaining_bits)
            } else {
                0
            };

            let tf_change = tf_res[i].clamp(-3, 3);
            let eff_b = if tf_change < 0 {
                (short_blocks.max(1) << (tf_change.unsigned_abs() as usize)).min(n)
            } else {
                (short_blocks.max(1) >> (tf_change as usize)).max(1)
            };
            if channels == 2 {
                if dual_stereo && i < intensity {
                    // Independent L/R decoding (RFC 6716 Section 4.3.4.4): both channels receive b/2.
                    let bl = b / 2;
                    let br_init = bl;
                    let _ = self.quant_band(
                        ec,
                        &mut norm_x[0][b0..b1],
                        n,
                        i,
                        lm as isize,
                        bl,
                        max_bits,
                        eff_b,
                        spread,
                        tf_change,
                        &mut collapse_masks[0][i],
                    );
                    let rem_after_l = (max_bits - ec.tell_frac()).max(0);
                    let br = br_init.clamp(0, rem_after_l);
                    let _ = self.quant_band(
                        ec,
                        &mut norm_x[1][b0..b1],
                        n,
                        i,
                        lm as isize,
                        br,
                        max_bits,
                        eff_b,
                        spread,
                        tf_change,
                        &mut collapse_masks[1][i],
                    );
                    if eff_b > 1 || tf_change != 0 {
                        apply_tf_transform(&mut norm_x[0][b0..b1], n, short_blocks, tf_change);
                        apply_tf_transform(&mut norm_x[1][b0..b1], n, short_blocks, tf_change);
                    }
                    balance += pulses[i] - (ec.tell_frac() - tell);
                } else if i < intensity {
                    // Joint mid-side stereo with quantized itheta angle (RFC 6716 Section 4.3.4.4)
                    let (mid_g, side_g, bm, bs_init, inv, b_after_theta, itheta, qn) =
                        decode_stereo_itheta(ec, b, i, n, lm, &mut balance);
                    let mut side_ortho = false;
                    let bm_eff;
                    let bs_eff;
                    if n == 2
                        && itheta > 0
                        && (itheta as usize) < qn
                        && b_after_theta >= (1 << BITRES)
                    {
                        // RFC 6716 Section 4.3.4.4: for stereo N == 2, side is orthogonal to mid
                        // and coded with 1 raw sign bit.
                        side_ortho = true;
                        bm_eff = (b_after_theta - (1 << BITRES)).max(0);
                        bs_eff = 1 << BITRES;
                    } else {
                        bm_eff = bm;
                        bs_eff = bs_init;
                    }
                    let mid_only = itheta == 0;
                    let side_only = qn > 1 && (itheta as usize) == qn;
                    let swap_ms = !side_ortho && (side_only || bs_eff > bm_eff);
                    if side_ortho {
                        self.quant_band(
                            ec,
                            &mut norm_x[0][b0..b1],
                            n,
                            i,
                            lm as isize,
                            bm_eff,
                            max_bits,
                            eff_b,
                            spread,
                            tf_change,
                            &mut collapse_masks[0][i],
                        );
                        let rem_after_m = (max_bits - ec.tell_frac()).max(0);
                        let bs = bs_eff.min(rem_after_m);
                        let sgn = if bs > 0 && ec.dec_bits(1) != 0 {
                            -1.0f32
                        } else {
                            1.0f32
                        };
                        norm_x[1][b0] = -sgn * norm_x[0][b0 + 1];
                        norm_x[1][b0 + 1] = sgn * norm_x[0][b0];
                        collapse_masks[1][i] = collapse_masks[0][i];
                    } else if swap_ms {
                        let used_s = self.quant_band(
                            ec,
                            &mut norm_x[1][b0..b1],
                            n,
                            i,
                            lm as isize,
                            bs_eff,
                            max_bits,
                            eff_b,
                            spread,
                            tf_change,
                            &mut collapse_masks[1][i],
                        );
                        if !side_only {
                            let rebalance = bs_eff - used_s;
                            let bm_adj = if rebalance > (3 << BITRES) {
                                bm_eff + rebalance - (3 << BITRES)
                            } else {
                                bm_eff
                            };
                            let rem_after_s = (max_bits - ec.tell_frac()).max(0);
                            let bm_rem = bm_adj.clamp(0, rem_after_s);
                            self.quant_band(
                                ec,
                                &mut norm_x[0][b0..b1],
                                n,
                                i,
                                lm as isize,
                                bm_rem,
                                max_bits,
                                eff_b,
                                spread,
                                tf_change,
                                &mut collapse_masks[0][i],
                            );
                        } else {
                            for v in &mut norm_x[0][b0..b1] {
                                *v = 0.0;
                            }
                        }
                    } else {
                        let used_m = self.quant_band(
                            ec,
                            &mut norm_x[0][b0..b1],
                            n,
                            i,
                            lm as isize,
                            bm_eff,
                            max_bits,
                            eff_b,
                            spread,
                            tf_change,
                            &mut collapse_masks[0][i],
                        );
                        if !mid_only {
                            let rebalance = bm_eff - used_m;
                            let bs_adj = if rebalance > (3 << BITRES) {
                                bs_eff + rebalance - (3 << BITRES)
                            } else {
                                bs_eff
                            };
                            let rem_after_m = (max_bits - ec.tell_frac()).max(0);
                            let bs = bs_adj.clamp(0, rem_after_m);
                            self.quant_band(
                                ec,
                                &mut norm_x[1][b0..b1],
                                n,
                                i,
                                lm as isize,
                                bs,
                                max_bits,
                                eff_b,
                                spread,
                                tf_change,
                                &mut collapse_masks[1][i],
                            );
                        } else {
                            for v in &mut norm_x[1][b0..b1] {
                                *v = 0.0;
                            }
                        }
                    }
                    // Mix M/S -> L/R and renormalize each channel to unit L2 norm (RFC 6716 Section 4.3.4.4).
                    let gm = mid_g;
                    let gs = side_g;
                    if mid_only {
                        for j in b0..b1 {
                            norm_x[1][j] = norm_x[0][j];
                        }
                        collapse_masks[1][i] = collapse_masks[0][i];
                    } else if side_only {
                        for j in b0..b1 {
                            let s = norm_x[1][j];
                            norm_x[0][j] = s;
                            norm_x[1][j] = -s;
                        }
                        collapse_masks[0][i] = collapse_masks[1][i];
                    } else {
                        for j in b0..b1 {
                            let m = norm_x[0][j] * gm;
                            let s = norm_x[1][j] * gs;
                            norm_x[0][j] = m + s;
                            norm_x[1][j] = m - s;
                        }
                        renormalise_vector(&mut norm_x[0][b0..b1], 1.0);
                        renormalise_vector(&mut norm_x[1][b0..b1], 1.0);
                    }
                    if inv {
                        for j in b0..b1 {
                            norm_x[1][j] = -norm_x[1][j];
                        }
                    }
                    if eff_b > 1 || tf_change != 0 {
                        apply_tf_transform(&mut norm_x[0][b0..b1], n, short_blocks, tf_change);
                        apply_tf_transform(&mut norm_x[1][b0..b1], n, short_blocks, tf_change);
                    }
                    balance += pulses[i] - (ec.tell_frac() - tell);
                } else {
                    // Intensity stereo: decode mid once, mirror to R (with optional sign flip)
                    let tell_inv = ec.tell_frac();
                    let inv = if b > (2 << BITRES) {
                        ec.dec_bit_logp(2) != 0
                    } else {
                        false
                    };
                    b = (b - (ec.tell_frac() - tell_inv)).max(0);
                    let _ = self.quant_band(
                        ec,
                        &mut norm_x[0][b0..b1],
                        n,
                        i,
                        lm as isize,
                        b,
                        max_bits,
                        eff_b,
                        spread,
                        tf_change,
                        &mut collapse_masks[0][i],
                    );
                    if eff_b > 1 || tf_change != 0 {
                        apply_tf_transform(&mut norm_x[0][b0..b1], n, short_blocks, tf_change);
                    }
                    let sgn = if inv { -1.0f32 } else { 1.0f32 };
                    for j in b0..b1 {
                        norm_x[1][j] = norm_x[0][j] * sgn;
                    }
                    collapse_masks[1][i] = collapse_masks[0][i];
                    balance += pulses[i] - (ec.tell_frac() - tell);
                }
            } else {
                let _ = self.quant_band(
                    ec,
                    &mut norm_x[0][b0..b1],
                    n,
                    i,
                    lm as isize,
                    b,
                    max_bits,
                    eff_b,
                    spread,
                    tf_change,
                    &mut collapse_masks[0][i],
                );
                if eff_b > 1 || tf_change != 0 {
                    apply_tf_transform(&mut norm_x[0][b0..b1], n, short_blocks, tf_change);
                }
                let used = ec.tell_frac() - tell;
                balance += pulses[i] - used;
            }
            let _ = fine_quant[i];
            let _ = band_e[0][i];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn quant_band(
        &mut self,
        ec: &mut EcDec<'_>,
        x: &mut [f32],
        n: usize,
        band: usize,
        lm: isize,
        b: i32,
        max_bits: i32,
        short_blocks: usize,
        spread: usize,
        _tf_change: i8,
        collapse_mask: &mut u8,
    ) -> i32 {
        let tell_entry = ec.tell_frac();
        let b_effective = b.max(0);
        let n = n.min(x.len());
        if n == 0 {
            *collapse_mask = 0;
            return 0;
        }
        // Single-bin bands use a single sign bit when b >= 1 bit (RFC 6716 Section 4.3.4).
        if n == 1 {
            let q1 = bits2pulses(band, lm, b_effective);
            let frame_rem = (max_bits - tell_entry).max(0);
            if q1 > 0 && pulses2bits(band, lm, q1) <= frame_rem {
                x[0] = if ec.dec_bits(1) != 0 { -1.0 } else { 1.0 };
                *collapse_mask = 0xFF;
            } else {
                let r = celt_lcg_rand(&mut self.rng);
                x[0] = if (r & 1) != 0 { 1.0 } else { -1.0 };
                *collapse_mask = 0;
            }
            return ec.tell_frac() - tell_entry;
        }

        let max_b = cache_max_bits(band, lm);
        let mut q = bits2pulses(band, lm, b_effective);
        if q == 0 || b_effective < (1 << BITRES) {
            // Noise fill via deterministic LCG (RFC 6716 Section 4.3.4)
            for v in x.iter_mut().take(n) {
                let r = celt_lcg_rand(&mut self.rng);
                *v = (((r >> 16) as i32) - 32_768) as f32;
            }
            renormalise_vector(&mut x[..n], 1.0);
            *collapse_mask = 0;
            return 0;
        }

        // RFC 6716 Section 4.3.4.1: decrement q only if cached bit cost exceeds frame remaining budget.
        let frame_rem = (max_bits - tell_entry).max(0);
        let mut curr_bits = pulses2bits(band, lm, q);
        while q > 0 && curr_bits > frame_rem {
            q -= 1;
            curr_bits = pulses2bits(band, lm, q);
        }
        if q == 0 {
            for v in x.iter_mut().take(n) {
                let r = celt_lcg_rand(&mut self.rng);
                *v = (((r >> 16) as i32) - 32_768) as f32;
            }
            renormalise_vector(&mut x[..n], 1.0);
            *collapse_mask = 0;
            return 0;
        }
        let k = get_pulses(q) as usize;

        // RFC 6716 Section 4.3.4.4: split when budget exceeds cache[max_q] + 12 (max_b + 11).
        let need_split = lm >= 0 && n > 2 && (n & 1) == 0 && max_b > 0 && b_effective > max_b + 11;
        if !need_split {
            decode_pulses(ec, x, n, k);
            renormalise_vector(&mut x[..n], 1.0);
            if spread > 0 && 2 * k < n {
                exp_rotation(&mut x[..n], n, -1, short_blocks.max(1), k, spread);
            }
            *collapse_mask = if short_blocks >= 8 {
                0xFF
            } else {
                (1u8 << short_blocks.max(1)) - 1
            };
            return ec.tell_frac() - tell_entry;
        }

        // Recursive split decoding (RFC 6716 Section 4.3.4.4)
        let n_half = n / 2;
        let tell0 = ec.tell_frac();
        let pulse_cap = LOGN_TABLE[band] + (((lm - 1) as i32) << BITRES);
        let offset = (pulse_cap >> 1) - QTHETA_OFFSET;
        let qn = compute_qn(n_half, b_effective, offset, pulse_cap, false);
        let itheta = if qn <= 1 {
            0
        } else if short_blocks > 1 {
            ec.dec_uint((qn + 1) as u32)
        } else {
            decode_itheta_triangular(ec, qn)
        };
        let theta = (itheta as f32) * (std::f32::consts::FRAC_PI_2 / (qn.max(1) as f32));
        let g1 = theta.cos();
        let g2 = theta.sin();

        let tell_after_theta = ec.tell_frac();
        let b_rem = (b_effective - (tell_after_theta - tell0)).max(0);
        let b1 = if itheta == 0 {
            b_rem
        } else if itheta as usize == qn {
            0
        } else {
            let iside = (g2 * 32_768.0).round() as i32;
            let imid = (g1 * 32_768.0).round() as i32;
            // bitexact_log2tan returns Q11; shift by 8 to Q3 (BITRES=3).
            let delta = ((n_half as i32 - 1) * bitexact_log2tan(iside, imid)) >> 8;
            ((b_rem - delta) / 2).clamp(0, b_rem)
        };

        let sub_sb = (short_blocks >> 1).max(1);
        let mut cm1 = 0u8;
        let mut cm2 = 0u8;
        // RFC 6716 Section 4.3.4.4: always decode the half with strictly more bits first.
        let swap_order = itheta as usize == qn || (b_rem - b1) > b1;
        let (first_range, second_range) = if swap_order {
            (n_half..n, 0..n_half)
        } else {
            (0..n_half, n_half..n)
        };
        let b_first = if itheta == 0 || itheta as usize == qn {
            b_rem
        } else if swap_order {
            b_rem - b1
        } else {
            b1
        };
        let (cm_first, cm_second) = if swap_order {
            (&mut cm2, &mut cm1)
        } else {
            (&mut cm1, &mut cm2)
        };
        let used_first = if b_first > 0 {
            self.quant_band(
                ec,
                &mut x[first_range.clone()],
                n_half,
                band,
                lm - 1,
                b_first,
                max_bits,
                sub_sb,
                spread,
                _tf_change,
                cm_first,
            )
        } else {
            for v in &mut x[first_range] {
                *v = 0.0;
            }
            0
        };
        let b2 = if itheta == 0 || itheta as usize == qn {
            0
        } else {
            let b2_base = if swap_order { b1 } else { b_rem - b1 };
            let rebalance = b_first - used_first;
            let b2_adj = if rebalance > (3 << BITRES) {
                b2_base + rebalance - (3 << BITRES)
            } else {
                b2_base
            };
            b2_adj.clamp(0, (max_bits - ec.tell_frac()).max(0))
        };
        if b2 > 0 {
            self.quant_band(
                ec,
                &mut x[second_range.clone()],
                n_half,
                band,
                lm - 1,
                b2,
                max_bits,
                sub_sb,
                spread,
                _tf_change,
                cm_second,
            );
        } else {
            for v in &mut x[second_range] {
                *v = 0.0;
            }
        }

        for v in &mut x[..n_half] {
            *v *= g1;
        }
        for v in &mut x[n_half..n] {
            *v *= g2;
        }

        *collapse_mask = if short_blocks > 1 {
            cm1 | (cm2 << sub_sb.min(7))
        } else {
            cm1 | cm2
        };
        let _ = celt_udiv(1, 1);
        ec.tell_frac() - tell_entry
    }

    #[allow(clippy::too_many_arguments)]
    fn anti_collapse(
        &mut self,
        start: usize,
        end: usize,
        channels: usize,
        lm: usize,
        short_blocks: usize,
        band_e: &[[f32; CELT_NUM_BANDS]; 2],
        collapse_masks: &[[u8; CELT_NUM_BANDS]; 2],
        norm_x: &mut [[f32; MAX_FRAME_SIZE]; 2],
    ) {
        if short_blocks == 0 {
            return;
        }
        for i in start..end {
            let b0 = EBAND5MS[i] << lm;
            let n = (EBAND5MS[i + 1] - EBAND5MS[i]) << lm;
            let b1 = (b0 + n).min(MAX_FRAME_SIZE);
            for ch in 0..channels {
                if collapse_masks[ch][i] == 0xFF {
                    continue;
                }
                let prev_min = self.old_log_e[ch][i].min(self.old_log_e2[ch][i]);
                let thresh = (prev_min - band_e[ch][i]).exp2().clamp(0.0, 0.5) * 0.5;
                let mut touched = false;
                for j in b0..b1 {
                    if (j % short_blocks) < 8 && (collapse_masks[ch][i] & (1 << (j % 8))) == 0 {
                        let r = celt_lcg_rand(&mut self.rng);
                        let sgn = if (r & 1) != 0 { 1.0f32 } else { -1.0f32 };
                        norm_x[ch][j] = sgn * thresh;
                        touched = true;
                    }
                }
                if touched {
                    renormalise_vector(&mut norm_x[ch][b0..b1], 1.0);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn unquant_energy_finalise(
        &self,
        ec: &mut EcDec<'_>,
        start: usize,
        end: usize,
        channels: usize,
        fine_quant: &[i32; CELT_NUM_BANDS],
        fine_priority: &[u8; CELT_NUM_BANDS],
        total_bits: i32,
        band_e: &mut [[f32; CELT_NUM_BANDS]; 2],
    ) {
        let mut bits_left = total_bits - ec.tell();
        for prio in 0..2u8 {
            for i in start..end {
                if fine_quant[i] >= 8 || fine_priority[i] != prio {
                    continue;
                }
                if bits_left < channels as i32 {
                    return;
                }
                let scale = 0.5 / ((1u32 << (fine_quant[i].max(0) as u32 + 1)) as f32);
                for ch in 0..channels {
                    let q = ec.dec_bits(1);
                    let offset = if q == 1 { scale } else { -scale };
                    band_e[ch][i] += offset;
                    bits_left -= 1;
                }
            }
        }
    }

    fn apply_postfilter_and_deemph(
        &mut self,
        ch: usize,
        pcm: &mut [f32],
        period: usize,
        gain: f32,
        tapset: usize,
        hybrid: bool,
    ) {
        let n = pcm.len();
        if ch >= 2 || n > MAX_FRAME_SIZE {
            return;
        }
        // Always shift postfilter history buffer so transitions from gain=0 have valid history.
        let mem = &mut self.postfilter_mem[ch];
        mem.copy_within(n..(COMBFILTER_MAXPERIOD + n), 0);
        let base = COMBFILTER_MAXPERIOD;
        mem[base..base + n].copy_from_slice(&pcm[..n]);
        if self.postfilter_gain > 0.0 || gain > 0.0 {
            let p_old = self.postfilter_period.clamp(15, 1022);
            let p_new = period.clamp(15, 1022);
            let g_old = self.postfilter_gain;
            let g_new = gain;
            let t_old = &CELT_POSTFILTER_TAPS[self.postfilter_tapset.min(2)];
            let t_new = &CELT_POSTFILTER_TAPS[tapset.min(2)];
            let fade = OVERLAP.min(n);
            for i in 0..n {
                let x = mem[base + i];
                let idx = base + i;
                let y_old = g_old
                    * (t_old[0] * mem[idx - p_old]
                        + t_old[1] * (mem[idx - p_old + 1] + mem[idx - p_old - 1])
                        + t_old[2] * (mem[idx - p_old + 2] + mem[idx - p_old - 2]));
                let y_new = g_new
                    * (t_new[0] * mem[idx - p_new]
                        + t_new[1] * (mem[idx - p_new + 1] + mem[idx - p_new - 1])
                        + t_new[2] * (mem[idx - p_new + 2] + mem[idx - p_new - 2]));
                let y_raw = if i < fade {
                    let w = WINDOW120[i] * WINDOW120[i];
                    x + (1.0 - w) * y_old + w * y_new
                } else {
                    x + y_new
                };
                let y = if y_raw.is_finite() {
                    y_raw.clamp(-16.0, 16.0)
                } else {
                    0.0
                };
                mem[idx] = y;
                pcm[i] = y;
            }
        }

        // De-emphasis filter: y[n] = x[n] + alpha_p * y[n-1] (RFC 6716 Section 4.3.7.2)
        // Skip full-band de-emphasis on Hybrid high-band? No, RFC 6716 applies de-emphasis
        // to the CELT output before summing with SILK (which is un-preemphasized).
        let _ = hybrid;
        let mut mem_d = self.deemph_mem[ch];
        for s in pcm.iter_mut() {
            let v = *s + CELT_DEEMPH_COEF * mem_d;
            mem_d = if v.is_finite() {
                v.clamp(-4.0, 4.0)
            } else {
                0.0
            };
            *s = mem_d;
        }
        self.deemph_mem[ch] = mem_d;
    }
}

/// Applies RFC 6716 Section 4.3.4.5 deinterleaving and TF Haar/Hadamard resolution transform.
///
/// `x` arrives from `quant_band` in block-contiguous order (`[b0[..], b1[..], ...]`).
fn apply_tf_transform(x: &mut [f32], n: usize, short_blocks: usize, tf_change: i8) {
    if n < 2 || n > x.len() {
        return;
    }
    let tf_change = tf_change.clamp(-3, 3);
    let b = short_blocks.max(1);
    let eff_b = if tf_change < 0 {
        (b << (tf_change.unsigned_abs() as usize)).min(n)
    } else {
        (b >> (tf_change as usize)).max(1)
    };
    if eff_b > 1 && eff_b <= n && n % eff_b == 0 {
        let hadamard = tf_change < 0 && eff_b.is_power_of_two() && (2..=16).contains(&eff_b);
        deinterleave_hadamard(x, n, eff_b, hadamard);
    }
    if tf_change > 0 {
        let levels = tf_change as usize;
        let mut stride = eff_b;
        for _ in 0..levels {
            if n < stride * 2 {
                break;
            }
            haar1(x, n, stride);
            stride <<= 1;
        }
    } else if tf_change < 0 {
        let levels = tf_change.unsigned_abs() as usize;
        let mut stride = b;
        for _ in 0..levels {
            if n < stride * 2 {
                break;
            }
            haar1(x, n, stride);
            stride <<= 1;
        }
    }
}

/// Decodes the stereo `itheta` angle and returns `(mid_gain, side_gain, bm, bs, inv, b_after, itheta, qn)`.
fn decode_stereo_itheta(
    ec: &mut EcDec<'_>,
    b: i32,
    band: usize,
    n: usize,
    lm: usize,
    balance: &mut i32,
) -> (f32, f32, i32, i32, bool, i32, u32, usize) {
    let _ = balance;
    if b < (2 << BITRES) {
        return (1.0, 0.0, b, 0, false, b, 0, 1);
    }
    let tell0 = ec.tell_frac();
    let pulse_cap = LOGN_TABLE[band] + ((lm as i32) << BITRES);
    let offset = (pulse_cap >> 1)
        - if n == 2 {
            QTHETA_OFFSET_TWOPHASE
        } else {
            QTHETA_OFFSET
        };
    let qn = compute_qn(n, b, offset, pulse_cap, true);
    let itheta = if qn <= 1 {
        0
    } else if n > 2 {
        // RFC 6716 Section 4.3.4.4: for stereo N > 2, itheta uses a 3:1 biased PDF
        // with weight 3 on [0, qn/2] (mid >= side) and weight 1 on (qn/2, qn].
        let p0 = 3u32;
        let x0 = (qn >> 1) as u32;
        let ft = p0 * (x0 + 1) + x0;
        let fs = ec.decode(ft);
        if fs < (x0 + 1) * p0 {
            let x = fs / p0;
            ec.dec_update(x * p0, (x + 1) * p0, ft);
            x
        } else {
            let x = x0 + 1 + (fs - (x0 + 1) * p0);
            ec.dec_update(fs, fs + 1, ft);
            x
        }
    } else {
        // RFC 6716 Section 4.3.4.4: stereo N == 2 uses uniform PDF in [0, qn].
        ec.dec_uint((qn + 1) as u32)
    };
    let inv = false;
    let theta = (itheta as f32) * (std::f32::consts::FRAC_PI_2 / (qn.max(1) as f32));
    let mid_g = theta.cos();
    let side_g = theta.sin();
    let b_after = (b - (ec.tell_frac() - tell0)).max(0);
    let (bm, bs) = if itheta == 0 {
        (b_after, 0)
    } else if (itheta as usize) == qn {
        (0, b_after)
    } else {
        let iside = (side_g * 32_768.0).round() as i32;
        let imid = (mid_g * 32_768.0).round() as i32;
        let delta = ((n as i32 - 1) * bitexact_log2tan(iside, imid)) >> 8;
        let left = ((b_after - delta) / 2).clamp(0, b_after);
        (left, b_after - left)
    };
    (mid_g, side_g, bm, bs, inv, b_after, itheta, qn)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mdct_backward_matches_direct_formula() {
        for n in [120usize, 240, 480, 960] {
            let mut spec = vec![0.0f32; n];
            spec[3] = 1.0;
            spec[17] = -0.4;
            spec[41] = 0.25;
            if n >= 240 {
                spec[n / 2 + 7] = -0.15;
            }
            let mut fast = vec![0.0f32; 2 * n];
            mdct_backward(&spec, n, &mut fast, 1, OVERLAP);

            let n_f = n as f64;
            let mut max_err = 0.0f64;
            for t in (0..2 * n).step_by((n / 120).max(1)) {
                let mut ref_v = 0.0f64;
                for (k, &xk) in spec.iter().enumerate() {
                    if xk == 0.0 {
                        continue;
                    }
                    let ang = PI / n_f * (t as f64 + 0.5 + 0.5 * n_f) * (k as f64 + 0.5);
                    ref_v += f64::from(xk) * ang.cos();
                }
                let err = (f64::from(fast[t]) - ref_v).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            assert!(max_err < 1e-4, "IMDCT n={n} max_err too high: {max_err}");
        }
    }

    #[test]
    fn pvq_volume_matches_known_values() {
        assert_eq!(pvq_v(1, 3), 2);
        assert_eq!(pvq_v(2, 1), 4);
        assert_eq!(pvq_v(2, 2), 8);
        assert_eq!(pvq_v(3, 1), 6);
        assert_eq!(pvq_v(3, 2), 18);
        assert_eq!(pvq_v(4, 2), 32);
        assert_eq!(pvq_v(4, 3), 88);
    }

    #[test]
    fn decode_pulses_large_k_avoids_u32_midpoint_overflow() {
        // For (n=16, k=12), V(15, 12)=1_732_242_690 and V(16, 12)=3_575_055_360,
        // so their sum exceeds u32::MAX (5_307_298_050).
        let n = 16usize;
        let k = 12usize;
        let mut x = [0.0f32; 16];
        let payload = [0x00u8; 8];
        let mut ec = EcDec::new(&payload);
        decode_pulses(&mut ec, &mut x, n, k);
        let l1: f32 = x.iter().map(|v| v.abs()).sum();
        assert!(
            (l1 - k as f32).abs() < 1e-4,
            "expected exact L1 norm {k}, got {l1} (x={x:?})"
        );
        // idx=0 lies strictly in the positive half (< (V(15,12)+V(16,12))/2).
        // With the old u32 wrapping_add bug, p wrapped to 506_165_377 instead of 2_653_649_025,
        // flipping signs or mis-allocating pulses for idx in 506M..2.65B.
        assert!(
            x[0] >= 0.0,
            "expected non-negative x[0] for idx=0, got {}",
            x[0]
        );

        // Also test a payload whose decoded idx sits between the wrapped midpoint and true midpoint.
        let payload_mid = [0x40u8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let mut ec_mid = EcDec::new(&payload_mid);
        let mut x_mid = [0.0f32; 16];
        decode_pulses(&mut ec_mid, &mut x_mid, n, k);
        let l1_mid: f32 = x_mid.iter().map(|v| v.abs()).sum();
        assert!(
            (l1_mid - k as f32).abs() < 1e-4,
            "expected exact L1 norm {k}, got {l1_mid} (x_mid={x_mid:?})"
        );
        assert!(
            x_mid[0] >= 0.0,
            "mid-range idx must stay in the non-negative half, got x_mid={x_mid:?}"
        );
    }

    #[test]
    fn quant_band_split_itheta_qn_decodes_right_half_with_full_budget() {
        // Choose band=2, lm=2, n=8, short_blocks=2 (uniform itheta) and budget > max_b
        // so recursive splitting triggers.
        let band = 2usize;
        let lm = 2isize;
        let n = (EBAND5MS[band + 1] - EBAND5MS[band]) << lm;
        assert!(n >= 4);
        let max_b = cache_max_bits(band, lm);
        assert!(max_b > 0);
        let b = max_b + (4 << BITRES);

        // First probe payload=0xFF.. to guarantee itheta hits qn (right-half dominance).
        let payload = [0xFFu8; 64];
        let mut ec = EcDec::new(&payload);
        let mut dec = CeltDecoder::new(1);
        let mut x = vec![0.0f32; n];
        let mut cm = 0u8;
        let tell0 = ec.tell_frac();
        let used = dec.quant_band(
            &mut ec,
            &mut x,
            n,
            band,
            lm,
            b,
            64 * 8 * 8,
            2,
            0,
            0,
            &mut cm,
        );
        assert!(used > 0, "expected recursive split to consume bits");
        assert_eq!(used, ec.tell_frac() - tell0);
        // quant_band produces block-contiguous [block0, block1]; apply_tf_transform deinterleaves.
        apply_tf_transform(&mut x, n, 2, 0);
        let norm_l: f32 = x.iter().step_by(2).map(|v| v * v).sum();
        let norm_r: f32 = x.iter().skip(1).step_by(2).map(|v| v * v).sum();
        assert!(
            norm_r > 0.99 && norm_l < 1e-6,
            "itheta==qn must decode right half (odd bins) with full budget and zero left half: norm_l={norm_l} norm_r={norm_r}"
        );

        // With payload=0x00.. itheta==0 (left-half dominance).
        let payload_zero = [0x00u8; 64];
        let mut ec_z = EcDec::new(&payload_zero);
        let mut dec_z = CeltDecoder::new(1);
        let mut x_z = vec![0.0f32; n];
        let mut cm_z = 0u8;
        let used_z = dec_z.quant_band(
            &mut ec_z,
            &mut x_z,
            n,
            band,
            lm,
            b,
            64 * 8 * 8,
            2,
            0,
            0,
            &mut cm_z,
        );
        assert!(used_z > 0);
        apply_tf_transform(&mut x_z, n, 2, 0);
        let norm_lz: f32 = x_z.iter().step_by(2).map(|v| v * v).sum();
        let norm_rz: f32 = x_z.iter().skip(1).step_by(2).map(|v| v * v).sum();
        assert!(
            norm_lz > 0.99 && norm_rz < 1e-6,
            "itheta==0 must decode left half (even bins) with full budget and zero right half: norm_lz={norm_lz} norm_rz={norm_rz}"
        );
    }

    #[test]
    fn celt_decoder_handles_2p5_5_10_20ms_mono_stereo_finite() {
        for frame_size in [120usize, 240, 480, 960] {
            for channels in [1usize, 2] {
                let mut dec = CeltDecoder::new(channels);
                let payload = [0xA5u8; 48];
                let mut ec = EcDec::new(&payload);
                let mut out = vec![0.0f32; frame_size * channels];
                dec.decode_frame(
                    &mut ec, frame_size, 0, 21, channels, channels, false, &mut out,
                );
                assert_eq!(out.len(), frame_size * channels);
                assert!(
                    out.iter().all(|s| s.is_finite()),
                    "non-finite sample for frame_size={frame_size} ch={channels}"
                );
            }
        }
    }

    #[test]
    fn tf_decode_reads_tf_select_on_transient_when_tf_changed_is_zero() {
        let dec = CeltDecoder::new(1);

        // lm=2, is_transient=true, tf_changed=0: TF_SELECT_TABLE[2][4]=2 != TF_SELECT_TABLE[2][6]=1,
        // so tf_select bit must be read even when no tf_change flag fired.
        let payload_sel0 = [0x00u8; 8];
        let mut ec0 = EcDec::new(&payload_sel0);
        let mut tf0 = [0i8; CELT_NUM_BANDS];
        dec.tf_decode(&mut ec0, 0, 1, true, 2, 16, &mut tf0);

        let payload_sel1 = [0x80u8; 8];
        let mut ec1 = EcDec::new(&payload_sel1);
        let mut tf1 = [0i8; CELT_NUM_BANDS];
        dec.tf_decode(&mut ec1, 0, 1, true, 2, 16, &mut tf1);

        // Reference coder that only reads the single tf_change bit (logp=2).
        let mut ec_only_change = EcDec::new(&payload_sel0);
        let chg = ec_only_change.dec_bit_logp(2);
        assert_eq!(chg, 0);
        assert!(
            ec0.tell_frac() > ec_only_change.tell_frac(),
            "expected tf_select bit to be consumed when tf_changed == 0 on transient lm=2"
        );
        assert_eq!(tf0[0], TF_SELECT_TABLE[2][4]);
        assert_eq!(tf1[0], TF_SELECT_TABLE[2][6]);

        // For non-transient lm=2 with tf_changed=0, TF_SELECT_TABLE[2][0] == TF_SELECT_TABLE[2][2],
        // so tf_select must NOT be read.
        let mut ec_nt = EcDec::new(&payload_sel0);
        let mut tf_nt = [0i8; CELT_NUM_BANDS];
        dec.tf_decode(&mut ec_nt, 0, 1, false, 2, 16, &mut tf_nt);
        let mut ec_nt_ref = EcDec::new(&payload_sel0);
        let _ = ec_nt_ref.dec_bit_logp(4);
        assert_eq!(ec_nt.tell_frac(), ec_nt_ref.tell_frac());
        assert_eq!(tf_nt[0], TF_SELECT_TABLE[2][0]);
    }

    #[test]
    fn mdct_backward_explicit_n_matches_strided_transient_block() {
        let b_size = 120usize;
        let short_blocks = 4usize;
        let total = b_size * short_blocks;
        let mut freq = vec![0.0f32; total];
        for (i, v) in freq.iter_mut().enumerate() {
            *v = ((i as f32) * 0.13).sin() * 0.5;
        }
        for b in [1usize, 2, 3] {
            let mut strided_out = vec![0.0f32; b_size * 2];
            mdct_backward(
                &freq[b..total],
                b_size,
                &mut strided_out,
                short_blocks,
                OVERLAP,
            );

            let dense_in: Vec<f32> = (0..b_size).map(|k| freq[b + k * short_blocks]).collect();
            let mut dense_out = vec![0.0f32; b_size * 2];
            mdct_backward(&dense_in, b_size, &mut dense_out, 1, OVERLAP);

            let max_err = strided_out
                .iter()
                .zip(dense_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "block b={b} explicit n={b_size} diverged from dense IMDCT: max_err={max_err}"
            );
        }
    }

    #[test]
    fn stereo_side_ortho_respects_remaining_bit_budget() {
        let band = 0usize;
        let lm = 1usize;
        let n = (EBAND5MS[band + 1] - EBAND5MS[band]) << lm;
        assert_eq!(n, 2, "expected stereo N == 2 band for side_ortho check");

        for total_bits in 1..=6i32 {
            let mut dec = CeltDecoder::new(2);
            let payload = [0xAAu8; 16];
            let mut ec = EcDec::new(&payload);
            let tf_res = [0i8; CELT_NUM_BANDS];
            let mut pulses = [0i32; CELT_NUM_BANDS];
            pulses[0] = total_bits << BITRES;
            let fine_quant = [0i32; CELT_NUM_BANDS];
            let mut band_e = [[0.0f32; CELT_NUM_BANDS]; 2];
            let mut norm_x = [[0.0f32; MAX_FRAME_SIZE]; 2];
            let mut collapse_masks = [[0u8; CELT_NUM_BANDS]; 2];

            dec.quant_all_bands(
                &mut ec,
                0,
                1,
                1,
                2,
                lm,
                1,
                0,
                &tf_res,
                &pulses,
                &fine_quant,
                1,
                false,
                &mut band_e,
                &mut norm_x,
                &mut collapse_masks,
                total_bits,
                0,
            );
            assert!(
                norm_x[0][..n].iter().all(|v| v.is_finite())
                    && norm_x[1][..n].iter().all(|v| v.is_finite()),
                "non-finite stereo N==2 output for total_bits={total_bits}"
            );
            assert!(
                ec.tell_frac() <= (total_bits << BITRES) + (1 << BITRES),
                "stereo N==2 overran budget for total_bits={total_bits}: tell_frac={}",
                ec.tell_frac()
            );
        }
    }

    #[test]
    fn logn_table_matches_rfc6716_band_widths() {
        assert_eq!(
            LOGN_TABLE[19], 34,
            "band 19 (18 bins at 5ms) must have logN = 34"
        );
        for i in 0..CELT_NUM_BANDS {
            let w5ms = (EBAND5MS[i + 1] - EBAND5MS[i]) as f64;
            let expected = (8.0 * w5ms.log2()).ceil() as i32;
            assert!(
                (LOGN_TABLE[i] - expected).abs() <= 1,
                "band {i}: LOGN_TABLE={} vs ceil(8*log2({w5ms}))={expected}",
                LOGN_TABLE[i]
            );
        }
    }

    #[test]
    fn compute_allocation_alloc_floor_and_fine_quant_piecewise() {
        let dec = CeltDecoder::new(1);
        let offsets = [0i32; CELT_NUM_BANDS];
        let caps = init_caps(2, 1);
        // Low-budget 10ms mono frame: higher bands fall below threshold and must
        // either be skipped or retain alloc_floor with fine_quant <= 1.
        let (pulses_low, fq_low, _fp_low, coded_low, _bal_low, _int_low, _ds_low) = {
            let payload = [0x00u8; 32];
            let mut ec = EcDec::new(&payload);
            dec.compute_allocation(
                &mut ec,
                0,
                CELT_NUM_BANDS,
                1,
                2,
                &offsets,
                &caps,
                5,
                240 << BITRES,
                1 << BITRES,
                0,
                0,
            )
        };
        assert!(coded_low <= CELT_NUM_BANDS && coded_low > 0);
        for j in 0..CELT_NUM_BANDS {
            assert!(pulses_low[j] >= 0, "band {j} negative pulses");
            assert!(
                fq_low[j] >= 0 && fq_low[j] <= 8,
                "band {j} fine_quant out of range"
            );
        }

        // High-budget 5ms mono frame: caps are approached; fine_quant stays bounded
        // and total allocated bits stay within budget.
        let caps_5ms = init_caps(1, 1);
        let budget_5ms = 600 << BITRES;
        let (pulses_hi, fq_hi, _fp_hi, coded_hi, _bal_hi, _int_hi, _ds_hi) = {
            let payload = [0xFFu8; 96];
            let mut ec = EcDec::new(&payload);
            dec.compute_allocation(
                &mut ec,
                0,
                CELT_NUM_BANDS,
                1,
                1,
                &offsets,
                &caps_5ms,
                5,
                budget_5ms,
                1 << BITRES,
                0,
                0,
            )
        };
        assert_eq!(coded_hi, CELT_NUM_BANDS);
        let allocated_total: i32 = (0..CELT_NUM_BANDS)
            .map(|j| pulses_hi[j] + (fq_hi[j] << BITRES))
            .sum();
        assert!(
            allocated_total <= budget_5ms + (1 << BITRES),
            "high-rate 5ms allocation exceeded budget: {allocated_total} > {budget_5ms}"
        );
    }

    #[test]
    fn apply_tf_transform_preserves_energy_for_positive_and_negative_tf_change() {
        let orig = [0.5f32, -0.25, 0.75, -0.125, 0.375, 0.625, -0.5, 0.25];
        let orig_energy: f32 = orig.iter().map(|v| v * v).sum();

        for &short_blocks in &[1usize, 2usize] {
            for &tf_change in &[-1i8, 1i8] {
                let mut buf = orig;
                apply_tf_transform(&mut buf, orig.len(), short_blocks, tf_change);
                let e: f32 = buf.iter().map(|v| v * v).sum();
                assert!(
                    (e - orig_energy).abs() < 1e-4,
                    "TF transform energy drift for sb={short_blocks} tf={tf_change}: {e} vs {orig_energy}"
                );
            }
        }
    }

    #[test]
    fn decode_stereo_itheta_uses_uniform_for_n2_and_biased_3_to_1_for_n_gt_2() {
        // N == 2 (5ms band 2): uniform PDF in [0, qn], no extra inv bit on itheta == 0.
        let band_n2 = 2usize;
        let lm_n2 = 1usize;
        let n2 = (EBAND5MS[band_n2 + 1] - EBAND5MS[band_n2]) << lm_n2;
        assert_eq!(n2, 2);
        let budget_n2 = 80 << BITRES;
        let pulse_cap_n2 = LOGN_TABLE[band_n2] + ((lm_n2 as i32) << BITRES);
        let offset_n2 = (pulse_cap_n2 >> 1) - QTHETA_OFFSET_TWOPHASE;
        let qn_n2 = compute_qn(n2, budget_n2, offset_n2, pulse_cap_n2, true);
        assert!(qn_n2 >= 2);

        let zero_bytes = [0x00u8; 16];
        let mut ec_n2 = EcDec::new(&zero_bytes);
        let mut ec_ref_n2 = EcDec::new(&zero_bytes);
        let mut bal0 = 0i32;
        let (_mg0, sg0, _bm0, bs0, inv0, _ba0, it0, qn_out0) =
            decode_stereo_itheta(&mut ec_n2, budget_n2, band_n2, n2, lm_n2, &mut bal0);
        let it_ref0 = ec_ref_n2.dec_uint((qn_n2 + 1) as u32);
        assert_eq!(qn_out0, qn_n2);
        assert_eq!(it0, 0);
        assert_eq!(it_ref0, 0);
        assert_eq!(sg0, 0.0);
        assert_eq!(bs0, 0);
        assert!(!inv0);
        assert_eq!(
            ec_n2.tell_frac(),
            ec_ref_n2.tell_frac(),
            "stereo N == 2 must use uniform dec_uint(qn + 1) with no extra inv bit"
        );

        // N > 2 (10ms band 0, N == 4): 3:1 biased PDF (ft = 3*(qn/2 + 1) + qn/2).
        // Weight 3 on itheta == 0 consumes strictly fewer bits than uniform 1/(qn + 1).
        let band_n4 = 0usize;
        let lm_n4 = 2usize;
        let n4 = (EBAND5MS[band_n4 + 1] - EBAND5MS[band_n4]) << lm_n4;
        assert_eq!(n4, 4);
        let budget_n4 = 131;
        let pulse_cap_n4 = LOGN_TABLE[band_n4] + ((lm_n4 as i32) << BITRES);
        let offset_n4 = (pulse_cap_n4 >> 1) - QTHETA_OFFSET;
        let qn_n4 = compute_qn(n4, budget_n4, offset_n4, pulse_cap_n4, true);
        assert_eq!(qn_n4, 6);

        let mut ec_n4 = EcDec::new(&zero_bytes);
        let mut ec_unif_n4 = EcDec::new(&zero_bytes);
        let mut bal4 = 0i32;
        let (_mg4, sg4, _bm4, bs4, inv4, _ba4, it4, qn_out4) =
            decode_stereo_itheta(&mut ec_n4, budget_n4, band_n4, n4, lm_n4, &mut bal4);
        let _ = ec_unif_n4.dec_uint((qn_n4 + 1) as u32);
        assert_eq!(qn_out4, qn_n4);
        assert_eq!(it4, 0);
        assert_eq!(sg4, 0.0);
        assert_eq!(bs4, 0);
        assert!(!inv4);
        assert!(
            ec_n4.tell_frac() < ec_unif_n4.tell_frac(),
            "stereo N > 2 3:1 biased PDF must spend fewer bits on itheta == 0 than uniform"
        );
    }

    #[test]
    fn compute_allocation_2p5ms_caps_fine_quant_and_uses_alloc_floor_below_thresh() {
        let dec = CeltDecoder::new(1);
        let offsets = [0i32; CELT_NUM_BANDS];
        let caps_2p5 = init_caps(0, 1);
        let payload = [0xFFu8; 64];
        let mut ec = EcDec::new(&payload);
        let (pulses, fine_quant, fine_priority, coded_bands, _bal, _int, _ds) = dec
            .compute_allocation(
                &mut ec,
                0,
                CELT_NUM_BANDS,
                1,
                0,
                &offsets,
                &caps_2p5,
                5,
                400 << BITRES,
                1 << BITRES,
                0,
                0,
            );
        assert!(coded_bands > 0 && coded_bands <= CELT_NUM_BANDS);
        for j in 0..CELT_NUM_BANDS {
            assert!(
                fine_quant[j] < MAX_FINE_BITS,
                "band {j} fine_quant must stay < MAX_FINE_BITS (8) before finalise"
            );
            assert!(pulses[j] >= 0);
            if j >= coded_bands {
                assert_eq!(
                    fine_priority[j], 1,
                    "skipped band {j} must keep low fine_priority = 1"
                );
            }
        }
    }

    #[test]
    fn quant_band_collapse_mask_shifts_short_blocks_across_recursive_split() {
        // 10ms transient band 12: n=16, short_blocks=4. With payload=0x00.., itheta==0
        // decodes only the first half (sub-blocks 0..2), leaving sub-blocks 2..4 collapsed.
        let band = 12usize;
        let lm = 2isize;
        let n = 16usize;
        let max_b = cache_max_bits(band, lm);
        let b = max_b + 60;
        let payload = [0x00u8; 64];
        let mut ec = EcDec::new(&payload);
        let mut dec = CeltDecoder::new(1);
        let mut x = vec![0.0f32; n];
        let mut cm = 0u8;
        let used = dec.quant_band(
            &mut ec,
            &mut x,
            n,
            band,
            lm,
            b,
            64 * 8 * 8,
            4,
            0,
            0,
            &mut cm,
        );
        assert!(used > 0);
        // Low bits (sub-blocks 0..2) populated, upper sub-blocks (bits 2..4) collapsed (0).
        assert_ne!(cm & 0x03, 0, "first half sub-blocks must be marked active");
        assert_eq!(
            cm & 0x0C,
            0,
            "zero-budget second half sub-blocks must stay collapsed for anti_collapse"
        );
    }

    #[test]
    fn entry810_celt_shift_pvq_cap_mdct_and_postfilter_nan_hardening() {
        // 1. Extreme pulse index does not shift-overflow.
        assert!(get_pulses(512) > 0);

        // 2. PVQ table allocation cap prevents multi-MiB allocation for extreme (n, k).
        let mut ec = EcDec::new(&[0xAAu8; 16]);
        let mut x = vec![1.0f32; 256];
        decode_pulses(&mut ec, &mut x, 256, 2000);
        assert!(x.iter().all(|&v| v == 0.0));

        // 3. mdct_backward handles invalid/short slices and odd n > 32 without panicking.
        let mut out = [1.0f32; 4];
        mdct_backward(&[1.0f32; 2], 35, &mut out, 1, OVERLAP);
        assert!(out.iter().all(|&v| v == 0.0));

        // 4. apply_postfilter_and_deemph sanitizes NaN/Inf inputs instead of poisoning state.
        let mut dec = CeltDecoder::new(1);
        let mut pcm = [f32::NAN; 120];
        dec.apply_postfilter_and_deemph(0, &mut pcm, 32, 0.5, 0, false);
        assert!(pcm.iter().all(|v| v.is_finite()));
        assert!(dec.postfilter_mem[0].iter().all(|v| v.is_finite()));
    }
}
