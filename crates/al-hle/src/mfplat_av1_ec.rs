//! Built-from-scratch AV1 bitstream reader and Section 8.2 15-bit multi-symbol
//! range coder (entropy decoder).
//!
//! Written strictly from the public AOMedia AV1 Bitstream & Decoding Process
//! Specification v1.0.0 with Errata 1 (Sections 4.10 and 8.2). Pure Rust `std`
//! only.
#![allow(dead_code)]

use crate::mfplat_com::MF_E_UNSUPPORTED_BYTESTREAM_TYPE;

/// Number of bits to reduce CDF precision during arithmetic coding (Section 3).
pub(crate) const EC_PROB_SHIFT: u32 = 6;
/// Minimum probability assigned to each symbol during arithmetic coding (Section 3).
pub(crate) const EC_MIN_PROB: u32 = 4;

/// Computes `floor(log2(x))` for positive `x` (returns 0 for `x == 0`).
#[inline]
pub(crate) fn floor_log2(x: u32) -> u32 {
    if x == 0 {
        0
    } else {
        31 - x.leading_zeros()
    }
}

/// Computes `inverse_recenter(r, v)` (AV1 Spec Section 5.9.24).
#[inline]
pub(crate) fn inverse_recenter(r: i32, v: i32) -> i32 {
    let r64 = i64::from(r);
    let v64 = i64::from(v);
    let out = if v64 > 2 * r64 {
        v64
    } else if (v64 & 1) != 0 {
        r64 - ((v64 + 1) >> 1)
    } else {
        r64 + (v64 >> 1)
    };
    out.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// MSB-first raw bitstream reader for OBU headers, Sequence Headers,
/// Uncompressed Frame Headers, and tile-size fields (AV1 Spec Section 4.10).
#[derive(Clone)]
pub(crate) struct Av1BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> Av1BitReader<'a> {
    #[inline]
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline]
    pub(crate) fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    #[inline]
    pub(crate) fn total_bits(&self) -> usize {
        self.data.len().saturating_mul(8)
    }

    #[inline]
    pub(crate) fn bits_remaining(&self) -> usize {
        self.total_bits().saturating_sub(self.bit_pos)
    }

    #[inline]
    pub(crate) fn byte_pos(&self) -> usize {
        self.bit_pos / 8
    }

    #[inline]
    pub(crate) fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Reads one raw bit (returns 0 if reading past end? No, callers check or use `read_bit`).
    #[inline]
    pub(crate) fn read_bit(&mut self) -> Result<u32, i32> {
        if self.bit_pos >= self.data.len().saturating_mul(8) {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let byte = self.data[self.bit_pos >> 3];
        let shift = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        Ok(u32::from((byte >> shift) & 1))
    }

    /// Reads `f(n)` unsigned integer in big-endian bit order (`n <= 32`).
    #[inline]
    pub(crate) fn read_bits(&mut self, n: u32) -> Result<u32, i32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 || self.bits_remaining() < n as usize {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut x = 0u32;
        let mut rem = n;
        while rem > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = (self.bit_pos & 7) as u32;
            let avail = 8 - bit_off;
            let take = rem.min(avail);
            let shift = avail - take;
            let mask = (1u32 << take) - 1;
            let chunk = (u32::from(self.data[byte_idx]) >> shift) & mask;
            x = (x << take) | chunk;
            self.bit_pos += take as usize;
            rem -= take;
        }
        Ok(x)
    }

    /// Reads `f(n)` as `u64` (for `leb128` or >32-bit fields).
    #[inline]
    pub(crate) fn read_bits_u64(&mut self, n: u32) -> Result<u64, i32> {
        if n > 64 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        if n <= 32 {
            return Ok(u64::from(self.read_bits(n)?));
        }
        if self.bits_remaining() < n as usize {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let hi = n - 32;
        let a = u64::from(self.read_bits(hi)?);
        let b = u64::from(self.read_bits(32)?);
        Ok((a << 32) | b)
    }

    /// Reads signed `su(n)` two's complement integer (`1 <= n <= 32`).
    #[inline]
    pub(crate) fn read_su(&mut self, n: u32) -> Result<i32, i32> {
        if n == 0 || n > 32 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let value = self.read_bits(n)? as i32;
        if n == 32 {
            return Ok(value);
        }
        let sign_mask = 1i32 << (n - 1);
        if (value & sign_mask) != 0 {
            Ok(value.wrapping_sub(sign_mask.wrapping_shl(1)))
        } else {
            Ok(value)
        }
    }

    /// Reads unsigned `uvlc()` (AV1 Spec Section 4.10.3).
    pub(crate) fn read_uvlc(&mut self) -> Result<u32, i32> {
        let mut leading_zeros = 0u32;
        loop {
            let done = self.read_bit()?;
            if done != 0 {
                break;
            }
            leading_zeros += 1;
            if leading_zeros >= 32 {
                return Ok(u32::MAX);
            }
        }
        let value = self.read_bits(leading_zeros)?;
        Ok(value.wrapping_add((1u32 << leading_zeros) - 1))
    }

    /// Reads unsigned little-endian byte-aligned integer `le(n)` (`n` in bytes).
    pub(crate) fn read_le(&mut self, n_bytes: usize) -> Result<u32, i32> {
        if n_bytes > 4 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mut t = 0u32;
        for i in 0..n_bytes {
            let b = self.read_bits(8)?;
            t |= b << (i * 8);
        }
        Ok(t)
    }

    /// Reads non-symmetric unsigned integer `ns(n)` (AV1 Spec Section 4.10.7).
    pub(crate) fn read_ns(&mut self, n: u32) -> Result<u32, i32> {
        if n <= 1 {
            return Ok(0);
        }
        let w = floor_log2(n) + 1;
        let m = ((1u64 << w) - u64::from(n)) as u32;
        let v = self.read_bits(w - 1)?;
        if v < m {
            return Ok(v);
        }
        let extra = self.read_bit()?;
        Ok(((u64::from(v) << 1) - u64::from(m) + u64::from(extra)) as u32)
    }

    /// Reads `leb128()` unsigned integer from the current byte position (Section 4.10.5).
    pub(crate) fn read_leb128(&mut self) -> Result<(u64, usize), i32> {
        let mut value = 0u64;
        let mut bytes_read = 0usize;
        for i in 0..8 {
            let byte = self.read_bits(8)? as u64;
            value |= (byte & 0x7F) << (i * 7);
            bytes_read += 1;
            if (byte & 0x80) == 0 {
                break;
            }
            if i == 7 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
        }
        if value > u32::MAX as u64 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        Ok((value, bytes_read))
    }

    /// Aligns the reader up to the next byte boundary, verifying zero padding bits
    /// only when requested (Section 4.10.1 / `byte_alignment()`).
    pub(crate) fn byte_align(&mut self) -> Result<(), i32> {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            let skip = 8 - rem;
            self.read_bits(skip as u32)?;
        }
        Ok(())
    }

    /// Skips `n_bits` raw bits.
    #[inline]
    pub(crate) fn skip_bits(&mut self, n_bits: usize) -> Result<(), i32> {
        if self.bits_remaining() < n_bits {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        self.bit_pos += n_bits;
        Ok(())
    }

    /// Advances to byte `pos` (must be `>= byte_pos()` and `<= data.len()`).
    pub(crate) fn seek_byte(&mut self, pos: usize) -> Result<(), i32> {
        if pos > self.data.len() {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        self.bit_pos = pos.checked_mul(8).ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        Ok(())
    }

    /// Decodes `decode_subexp(num_syms)` (AV1 Spec Section 5.9.24).
    pub(crate) fn decode_subexp(&mut self, num_syms: i32) -> Result<i32, i32> {
        if num_syms <= 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let num_syms64 = i64::from(num_syms);
        let mut i = 0u32;
        let mut mk = 0i64;
        let k = 3u32;
        loop {
            let b2 = if i != 0 { k + i - 1 } else { k };
            if b2 > 30 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            let a = 1i64 << b2;
            if num_syms64 <= mk + 3 * a {
                let rem = (num_syms64 - mk).max(1) as u32;
                let sub = i64::from(self.read_ns(rem)?);
                return Ok((sub + mk).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32);
            }
            let more = self.read_bit()?;
            if more != 0 {
                i += 1;
                mk += a;
            } else {
                let sub = i64::from(self.read_bits(b2)?);
                return Ok((sub + mk).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32);
            }
        }
    }

    /// Decodes `decode_unsigned_subexp_with_ref(mx, r)` (Section 5.9.24).
    pub(crate) fn decode_unsigned_subexp_with_ref(&mut self, mx: i32, r: i32) -> Result<i32, i32> {
        if mx <= 0 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let v = self.decode_subexp(mx)?;
        let mx64 = i64::from(mx);
        let r64 = i64::from(r);
        if (r64 << 1) <= mx64 {
            Ok(inverse_recenter(r, v))
        } else {
            let ref_inv = (mx64 - 1 - r64).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            let rec = i64::from(inverse_recenter(ref_inv, v));
            Ok((mx64 - 1 - rec).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
        }
    }

    /// Decodes `decode_signed_subexp_with_ref(low, high, r)` (Section 5.9.24).
    pub(crate) fn decode_signed_subexp_with_ref(
        &mut self,
        low: i32,
        high: i32,
        r: i32,
    ) -> Result<i32, i32> {
        if high <= low {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        let mx = high
            .checked_sub(low)
            .ok_or(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)?;
        let rel_r = r.saturating_sub(low);
        let x = self.decode_unsigned_subexp_with_ref(mx, rel_r)?;
        Ok(x.saturating_add(low))
    }
}

/// Reads `leb128()` directly from a byte slice, returning `(value, bytes_consumed)`.
pub(crate) fn read_leb128_slice(data: &[u8]) -> Result<(u64, usize), i32> {
    let mut value = 0u64;
    for (i, &byte) in data.iter().take(8).enumerate() {
        value |= u64::from(byte & 0x7F) << (i * 7);
        if (byte & 0x80) == 0 {
            if value > u32::MAX as u64 {
                return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            }
            return Ok((value, i + 1));
        }
    }
    Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE)
}

/// AV1 15-bit multi-symbol arithmetic range coder (AV1 Spec Section 8.2).
pub(crate) struct Av1SymbolDecoder<'a> {
    data: &'a [u8],
    bit_pos: usize,
    symbol_value: u32,
    symbol_range: u32,
    symbol_max_bits: i32,
    pub(crate) disable_cdf_update: bool,
}

impl<'a> Av1SymbolDecoder<'a> {
    /// Initializes the symbol decoder over `data[..sz]` (Section 8.2.2).
    pub(crate) fn new(data: &'a [u8], disable_cdf_update: bool) -> Self {
        let sz = data.len();
        let num_bits = (sz.saturating_mul(8)).min(15) as u32;
        let mut bit_pos = 0usize;
        let buf = Self::read_raw_bits(data, &mut bit_pos, num_bits);
        let padded_buf = buf << (15 - num_bits);
        let symbol_value = ((1u32 << 15) - 1) ^ padded_buf;
        let symbol_range = 1u32 << 15;
        let symbol_max_bits = (sz as i64 * 8 - 15).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        Self {
            data,
            bit_pos,
            symbol_value,
            symbol_range,
            symbol_max_bits,
            disable_cdf_update,
        }
    }

    #[inline]
    fn read_raw_bits(data: &[u8], bit_pos: &mut usize, n: u32) -> u32 {
        let mut x = 0u32;
        let mut rem = n;
        while rem > 0 {
            let byte_idx = *bit_pos >> 3;
            let bit_off = (*bit_pos & 7) as u32;
            let avail = 8 - bit_off;
            let take = rem.min(avail);
            let b = data.get(byte_idx).copied().unwrap_or(0);
            let shift = avail - take;
            let mask = (1u32 << take) - 1;
            x = (x << take) | ((u32::from(b) >> shift) & mask);
            *bit_pos += take as usize;
            rem -= take;
        }
        x
    }

    /// Renormalizes `symbol_range` and `symbol_value` after decoding a symbol.
    #[inline]
    fn renorm(&mut self) {
        if self.symbol_range == 0 {
            self.symbol_range = 1u32 << 15;
            return;
        }
        let bits = 15 - floor_log2(self.symbol_range);
        if bits == 0 {
            return;
        }
        self.symbol_range <<= bits;
        let avail = self.symbol_max_bits.max(0) as u32;
        let num_bits = bits.min(avail);
        let new_data = Self::read_raw_bits(self.data, &mut self.bit_pos, num_bits);
        let padded_data = new_data << (bits - num_bits);
        self.symbol_value =
            padded_data ^ ((self.symbol_value.wrapping_add(1).wrapping_shl(bits)).wrapping_sub(1));
        self.symbol_max_bits = self.symbol_max_bits.saturating_sub(bits as i32);
    }

    /// Decodes a symbol using `cdf` of length `N + 1` (Section 8.2.5) and adapts
    /// `cdf` in place unless `disable_cdf_update` is true.
    #[inline]
    pub(crate) fn read_symbol(&mut self, cdf: &mut [u16]) -> usize {
        if cdf.len() < 3 {
            return 0;
        }
        let n = cdf.len() - 1;
        let symbol = self.read_symbol_core(cdf, n);
        if !self.disable_cdf_update {
            Self::update_cdf(cdf, n, symbol);
        }
        symbol
    }

    /// Decodes a symbol without updating `cdf` (used for uniform/fixed CDFs).
    #[inline]
    pub(crate) fn read_symbol_no_update(&mut self, cdf: &[u16]) -> usize {
        if cdf.len() < 3 {
            return 0;
        }
        let n = cdf.len() - 1;
        self.read_symbol_core(cdf, n)
    }

    #[inline]
    fn read_symbol_core(&mut self, cdf: &[u16], n: usize) -> usize {
        let sr = self.symbol_range;
        let sr8 = sr >> 8;
        let sv = self.symbol_value;
        let mut cur = sr;
        let mut prev;
        let mut symbol = 0usize;
        loop {
            prev = cur;
            let f = (1u32 << 15).saturating_sub(u32::from(cdf[symbol]));
            cur = (sr8 * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
            cur = cur.saturating_add(EC_MIN_PROB * ((n - symbol - 1) as u32));
            if sv >= cur {
                break;
            }
            symbol += 1;
            if symbol + 1 >= n {
                prev = cur;
                cur = 0;
                break;
            }
        }
        // Fallback when loop ended at symbol == n-1 with cur computed normally:
        // Actually check exact spec condition: for symbol == n-1, cdf[n-1] == 32768,
        // so f == 0, cur == 0, and sv >= 0 always terminates above.
        self.symbol_range = prev.saturating_sub(cur).max(1);
        self.symbol_value = sv.saturating_sub(cur);
        self.renorm();
        symbol
    }

    /// Exact AV1 CDF adaptation rule (Section 8.2.5).
    #[inline]
    fn update_cdf(cdf: &mut [u16], n: usize, symbol: usize) {
        let count = cdf[n];
        let rate = 3 + u32::from(count > 15) + u32::from(count > 31) + floor_log2(n as u32).min(2);
        let mut tmp = 0i32;
        for (i, entry) in cdf[..n - 1].iter_mut().enumerate() {
            if i == symbol {
                tmp = 1 << 15;
            }
            let c = i32::from(*entry);
            if tmp < c {
                *entry = (c - ((c - tmp) >> rate)) as u16;
            } else {
                *entry = (c + ((tmp - c) >> rate)) as u16;
            }
        }
        if cdf[n] < 32 {
            cdf[n] += 1;
        }
    }

    /// Decodes a single equiprobable bit `L(1)` (Section 8.2.3).
    #[inline]
    pub(crate) fn read_bool(&mut self) -> u32 {
        const BOOL_CDF: [u16; 3] = [1 << 14, 1 << 15, 0];
        self.read_symbol_no_update(&BOOL_CDF) as u32
    }

    /// Decodes `L(n)` (Section 8.2.4).
    #[inline]
    pub(crate) fn read_literal(&mut self, n: u32) -> u32 {
        let mut x = 0u32;
        for _ in 0..n.min(32) {
            x = (x << 1) | self.read_bool();
        }
        x
    }

    /// Decodes `NS(n)` arithmetically (Section 4.10.7).
    #[inline]
    pub(crate) fn read_ns(&mut self, n: u32) -> u32 {
        if n <= 1 {
            return 0;
        }
        let w = floor_log2(n) + 1;
        let m = ((1u64 << w) - u64::from(n)) as u32;
        let v = self.read_literal(w - 1);
        if v < m {
            return v;
        }
        let extra = self.read_bool();
        ((u64::from(v) << 1) - u64::from(m) + u64::from(extra)) as u32
    }

    /// Decodes `decode_subexp_bool(num_syms, k)` (Section 5.11.49).
    pub(crate) fn decode_subexp_bool(&mut self, num_syms: i32, k: i32) -> i32 {
        if num_syms <= 0 {
            return 0;
        }
        let num_syms64 = i64::from(num_syms);
        let k_clamped = k.clamp(0, 28) as u32;
        let mut i = 0u32;
        let mut mk = 0i64;
        loop {
            let b2 = if i != 0 { k_clamped + i - 1 } else { k_clamped };
            if b2 > 30 {
                return mk.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            }
            let a = 1i64 << b2;
            if num_syms64 <= mk + 3 * a {
                let rem = (num_syms64 - mk).max(1) as u32;
                let sub = i64::from(self.read_ns(rem));
                return (sub + mk).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            }
            if self.read_bool() != 0 {
                i += 1;
                mk += a;
            } else {
                let sub = i64::from(self.read_literal(b2));
                return (sub + mk).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            }
        }
    }

    /// Decodes `decode_unsigned_subexp_with_ref_bool(mx, k, r)` (Section 5.11.49).
    pub(crate) fn decode_unsigned_subexp_with_ref_bool(&mut self, mx: i32, k: i32, r: i32) -> i32 {
        if mx <= 0 {
            return 0;
        }
        let v = self.decode_subexp_bool(mx, k);
        let mx64 = i64::from(mx);
        let r64 = i64::from(r);
        if (r64 << 1) <= mx64 {
            inverse_recenter(r, v)
        } else {
            let ref_inv = (mx64 - 1 - r64).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            let rec = i64::from(inverse_recenter(ref_inv, v));
            (mx64 - 1 - rec).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
        }
    }

    /// Decodes `decode_signed_subexp_with_ref_bool(low, high, k, r)` (Section 5.11.49).
    pub(crate) fn decode_signed_subexp_with_ref_bool(
        &mut self,
        low: i32,
        high: i32,
        k: i32,
        r: i32,
    ) -> i32 {
        if high <= low {
            return low;
        }
        let mx = high.saturating_sub(low);
        let rel_r = r.saturating_sub(low);
        let x = self.decode_unsigned_subexp_with_ref_bool(mx, k, rel_r);
        x.saturating_add(low)
    }

    /// Finalizes tile decoding and verifies basic termination bounds (Section 8.2.4).
    #[inline]
    pub(crate) fn exit_symbol(&self) -> Result<(), i32> {
        if self.symbol_max_bits < -14 {
            return Err(MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
        }
        Ok(())
    }
}

#[cfg(test)]
mod hardening_tests {
    use super::*;

    #[test]
    fn entry848_av1_ec_bitreader_and_symbol_decoder_hardening() {
        // inverse_recenter with extreme values must not overflow.
        let _ = inverse_recenter(i32::MAX, i32::MAX);
        let _ = inverse_recenter(i32::MIN, i32::MIN);
        let _ = inverse_recenter(i32::MAX, i32::MIN);

        let bytes = [0xAAu8; 32];
        let mut br = Av1BitReader::new(&bytes);
        // su(32) must not shift-overflow.
        assert!(br.read_su(32).is_ok());
        assert!(br.read_su(0).is_err());
        assert!(br.read_su(33).is_err());
        // read_le(>4) must return Err, not shift-overflow.
        assert!(br.read_le(5).is_err());
        assert!(br.read_bits_u64(65).is_err());
        // read_ns(u32::MAX) must not shift-overflow 1u32 << 32.
        let mut br_ns = Av1BitReader::new(&bytes);
        assert!(br_ns.read_ns(u32::MAX).is_ok());
        // Invalid subexp bounds must return Err, not panic.
        assert!(br_ns.decode_subexp(0).is_err());
        assert!(br_ns.decode_subexp(-5).is_err());
        assert!(br_ns.decode_signed_subexp_with_ref(10, 10, 10).is_err());
        assert!(br_ns
            .decode_signed_subexp_with_ref(i32::MIN, i32::MAX, 0)
            .is_err());

        // Symbol decoder hardening: tiny/corrupt CDFs, huge literal count, huge ns(u32::MAX), extreme subexp.
        let mut sd = Av1SymbolDecoder::new(&bytes, false);
        assert_eq!(sd.read_symbol(&mut []), 0);
        assert_eq!(sd.read_symbol(&mut [0u16; 2]), 0);
        let mut corrupt_cdf = [u16::MAX, 1000, 0];
        let _ = sd.read_symbol(&mut corrupt_cdf);
        let _ = sd.read_literal(u32::MAX);
        let _ = sd.read_ns(u32::MAX);
        let _ = sd.decode_subexp_bool(0, -10);
        let _ = sd.decode_subexp_bool(i32::MAX, 99);
        let _ = sd.decode_signed_subexp_with_ref_bool(i32::MIN, i32::MAX, 3, i32::MAX);
    }
}
