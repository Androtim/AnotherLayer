//! Pure-Rust, zero-unsafe cryptographic primitives for Windows CNG (`bcrypt.dll`).
//!
//! Covers FIPS 180-4 SHA-384 / SHA-512, RFC 2104 HMAC (SHA-1/SHA-256/SHA-384/SHA-512),
//! RFC 8018 PBKDF2-HMAC, FIPS 197 AES-128/192/256, NIST SP 800-38A CBC (with optional
//! PKCS#7 padding) & ECB, and NIST SP 800-38D AES-GCM with constant-time tag verification.

use super::{Sha1, Sha256};

/// Digest byte length for FIPS 180-4 SHA-384.
pub const SHA384_DIGEST_LEN: usize = 48;
/// Digest byte length for FIPS 180-4 SHA-512.
pub const SHA512_DIGEST_LEN: usize = 64;
/// Input block byte length for SHA-384 and SHA-512.
pub const SHA512_BLOCK_LEN: usize = 128;
/// AES block byte length (128 bits).
pub const AES_BLOCK_LEN: usize = 16;

const MAX_HMAC_BLOCK_LEN: usize = 128;
const MAX_DIGEST_LEN: usize = 64;
// NIST SP 800-38D Section 5.2.1.1: max plaintext/ciphertext length is (2^39 - 256) bits = (2^36 - 32) bytes.
const MAX_GCM_DATA_BYTES: u64 = (1u64 << 36) - 32;
// NIST SP 800-38D Section 5.2.1.1: max AAD/IV length is (2^64 - 1) bits = (2^61 - 1) bytes.
const MAX_GCM_AAD_BYTES: u64 = (1u64 << 61) - 1;
const GCM_REDUCTION_POLY: u128 = 0xE100_0000_0000_0000_0000_0000_0000_0000;

/// Errors returned by pure-Rust CNG cryptographic primitives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CryptoError {
    InvalidKeyLength,
    InvalidInputLength,
    InvalidNonceLength,
    InvalidTagLength,
    InvalidPadding,
    AuthTagMismatch,
    InvalidParameter,
}

/// Constant-time equality comparison for two byte slices.
#[must_use]
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

/// Common interface implemented by incremental hash primitives for generic HMAC and PBKDF2.
pub trait HashDigest: Clone {
    /// Compression block size in bytes.
    const BLOCK_LEN: usize;
    /// Output digest size in bytes.
    const DIGEST_LEN: usize;

    /// Creates a fresh hasher state.
    fn new_hasher() -> Self;
    /// Feeds arbitrary bytes into the hash state.
    fn update_bytes(&mut self, data: &[u8]);
    /// Finalizes the digest into `out[..Self::DIGEST_LEN]` and returns `Self::DIGEST_LEN`.
    fn finalize_into(self, out: &mut [u8]) -> usize;
}

impl HashDigest for Sha256 {
    const BLOCK_LEN: usize = 64;
    const DIGEST_LEN: usize = 32;

    fn new_hasher() -> Self {
        Self::new()
    }

    fn update_bytes(&mut self, data: &[u8]) {
        self.update(data);
    }

    fn finalize_into(self, out: &mut [u8]) -> usize {
        let digest = self.finalize();
        if let Some(dst) = out.get_mut(..digest.len()) {
            dst.copy_from_slice(&digest);
            digest.len()
        } else {
            0
        }
    }
}

impl HashDigest for Sha1 {
    const BLOCK_LEN: usize = 64;
    const DIGEST_LEN: usize = 20;

    fn new_hasher() -> Self {
        Self::new()
    }

    fn update_bytes(&mut self, data: &[u8]) {
        self.update(data);
    }

    fn finalize_into(self, out: &mut [u8]) -> usize {
        let digest = self.finalize();
        if let Some(dst) = out.get_mut(..digest.len()) {
            dst.copy_from_slice(&digest);
            digest.len()
        } else {
            0
        }
    }
}

/// Shared FIPS 180-4 64-bit compression core used by both SHA-384 and SHA-512.
#[derive(Debug, Clone)]
struct Sha512Core {
    state: [u64; 8],
    block: [u8; SHA512_BLOCK_LEN],
    block_len: usize,
    total_bytes: u128,
}

impl Sha512Core {
    const K: [u64; 80] = [
        0x428a_2f98_d728_ae22,
        0x7137_4491_23ef_65cd,
        0xb5c0_fbcf_ec4d_3b2f,
        0xe9b5_dba5_8189_dbbc,
        0x3956_c25b_f348_b538,
        0x59f1_11f1_b605_d019,
        0x923f_82a4_af19_4f9b,
        0xab1c_5ed5_da6d_8118,
        0xd807_aa98_a303_0242,
        0x1283_5b01_4570_6fbe,
        0x2431_85be_4ee4_b28c,
        0x550c_7dc3_d5ff_b4e2,
        0x72be_5d74_f27b_896f,
        0x80de_b1fe_3b16_96b1,
        0x9bdc_06a7_25c7_1235,
        0xc19b_f174_cf69_2694,
        0xe49b_69c1_9ef1_4ad2,
        0xefbe_4786_384f_25e3,
        0x0fc1_9dc6_8b8c_d5b5,
        0x240c_a1cc_77ac_9c65,
        0x2de9_2c6f_592b_0275,
        0x4a74_84aa_6ea6_e483,
        0x5cb0_a9dc_bd41_fbd4,
        0x76f9_88da_8311_53b5,
        0x983e_5152_ee66_dfab,
        0xa831_c66d_2db4_3210,
        0xb003_27c8_98fb_213f,
        0xbf59_7fc7_beef_0ee4,
        0xc6e0_0bf3_3da8_8fc2,
        0xd5a7_9147_930a_a725,
        0x06ca_6351_e003_826f,
        0x1429_2967_0a0e_6e70,
        0x27b7_0a85_46d2_2ffc,
        0x2e1b_2138_5c26_c926,
        0x4d2c_6dfc_5ac4_2aed,
        0x5338_0d13_9d95_b3df,
        0x650a_7354_8baf_63de,
        0x766a_0abb_3c77_b2a8,
        0x81c2_c92e_47ed_aee6,
        0x9272_2c85_1482_353b,
        0xa2bf_e8a1_4cf1_0364,
        0xa81a_664b_bc42_3001,
        0xc24b_8b70_d0f8_9791,
        0xc76c_51a3_0654_be30,
        0xd192_e819_d6ef_5218,
        0xd699_0624_5565_a910,
        0xf40e_3585_5771_202a,
        0x106a_a070_32bb_d1b8,
        0x19a4_c116_b8d2_d0c8,
        0x1e37_6c08_5141_ab53,
        0x2748_774c_df8e_eb99,
        0x34b0_bcb5_e19b_48a8,
        0x391c_0cb3_c5c9_5a63,
        0x4ed8_aa4a_e341_8acb,
        0x5b9c_ca4f_7763_e373,
        0x682e_6ff3_d6b2_b8a3,
        0x748f_82ee_5def_b2fc,
        0x78a5_636f_4317_2f60,
        0x84c8_7814_a1f0_ab72,
        0x8cc7_0208_1a64_39ec,
        0x90be_fffa_2363_1e28,
        0xa450_6ceb_de82_bde9,
        0xbef9_a3f7_b2c6_7915,
        0xc671_78f2_e372_532b,
        0xca27_3ece_ea26_619c,
        0xd186_b8c7_21c0_c207,
        0xeada_7dd6_cde0_eb1e,
        0xf57d_4f7f_ee6e_d178,
        0x06f0_67aa_7217_6fba,
        0x0a63_7dc5_a2c8_98a6,
        0x113f_9804_bef9_0dae,
        0x1b71_0b35_131c_471b,
        0x28db_77f5_2304_7d84,
        0x32ca_ab7b_40c7_2493,
        0x3c9e_be0a_15c9_bebc,
        0x431d_67c4_9c10_0d4c,
        0x4cc5_d4be_cb3e_42b6,
        0x597f_299c_fc65_7e2a,
        0x5fcb_6fab_3ad6_faec,
        0x6c44_198c_4a47_5817,
    ];

    const fn new(iv: [u64; 8]) -> Self {
        Self {
            state: iv,
            block: [0u8; SHA512_BLOCK_LEN],
            block_len: 0,
            total_bytes: 0,
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(input.len() as u128);
        if self.block_len > 0 && self.block_len < SHA512_BLOCK_LEN {
            let need = SHA512_BLOCK_LEN - self.block_len;
            let take = input.len().min(need);
            self.block[self.block_len..self.block_len + take].copy_from_slice(&input[..take]);
            self.block_len += take;
            input = &input[take..];
            if self.block_len == SHA512_BLOCK_LEN {
                let blk = self.block;
                Self::compress(&mut self.state, &blk);
                self.block_len = 0;
            }
        }
        while input.len() >= SHA512_BLOCK_LEN {
            let (chunk, rest) = input.split_at(SHA512_BLOCK_LEN);
            Self::compress(&mut self.state, chunk);
            input = rest;
        }
        if !input.is_empty() {
            self.block[..input.len()].copy_from_slice(input);
            self.block_len = input.len();
        }
    }

    fn finalize_words(mut self) -> [u64; 8] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        if self.block_len >= SHA512_BLOCK_LEN {
            let blk = self.block;
            Self::compress(&mut self.state, &blk);
            self.block_len = 0;
        }
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 112 {
            self.block[self.block_len..].fill(0);
            let blk = self.block;
            Self::compress(&mut self.state, &blk);
            self.block_len = 0;
        }
        self.block[self.block_len..112].fill(0);
        self.block[112..128].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.block;
        Self::compress(&mut self.state, &blk);
        self.state
    }

    fn compress(state: &mut [u64; 8], block: &[u8]) {
        let mut w = [0u64; 80];
        for (i, chunk) in block.chunks_exact(8).take(16).enumerate() {
            w[i] = u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (i, &wi) in w.iter().enumerate() {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(wi);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

/// Pure-Rust FIPS 180-4 SHA-384 incremental hasher.
#[derive(Debug, Clone)]
pub struct Sha384 {
    core: Sha512Core,
}

impl Default for Sha384 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha384 {
    const H0: [u64; 8] = [
        0xcbbb_9d5d_c105_9ed8,
        0x629a_292a_367c_d507,
        0x9159_015a_3070_dd17,
        0x152f_ecd8_f70e_5939,
        0x6733_2667_ffc0_0b31,
        0x8eb4_4a87_6858_1511,
        0xdb0c_2e0d_64f9_8fa7,
        0x47b5_481d_befa_4fa4,
    ];

    /// Initializes a fresh SHA-384 context.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            core: Sha512Core::new(Self::H0),
        }
    }

    /// Feeds arbitrary bytes into the SHA-384 compression function.
    pub fn update(&mut self, input: &[u8]) {
        self.core.update(input);
    }

    /// Finalizes SHA-384 padding and returns the 48-byte digest.
    #[must_use]
    pub fn finalize(self) -> [u8; SHA384_DIGEST_LEN] {
        let words = self.core.finalize_words();
        let mut out = [0u8; SHA384_DIGEST_LEN];
        for (i, word) in words.iter().take(6).enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

impl HashDigest for Sha384 {
    const BLOCK_LEN: usize = SHA512_BLOCK_LEN;
    const DIGEST_LEN: usize = SHA384_DIGEST_LEN;

    fn new_hasher() -> Self {
        Self::new()
    }

    fn update_bytes(&mut self, data: &[u8]) {
        self.update(data);
    }

    fn finalize_into(self, out: &mut [u8]) -> usize {
        let digest = self.finalize();
        if let Some(dst) = out.get_mut(..digest.len()) {
            dst.copy_from_slice(&digest);
            digest.len()
        } else {
            0
        }
    }
}

/// Pure-Rust FIPS 180-4 SHA-512 incremental hasher.
#[derive(Debug, Clone)]
pub struct Sha512 {
    core: Sha512Core,
}

impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512 {
    const H0: [u64; 8] = [
        0x6a09_e667_f3bc_c908,
        0xbb67_ae85_84ca_a73b,
        0x3c6e_f372_fe94_f82b,
        0xa54f_f53a_5f1d_36f1,
        0x510e_527f_ade6_82d1,
        0x9b05_688c_2b3e_6c1f,
        0x1f83_d9ab_fb41_bd6b,
        0x5be0_cd19_137e_2179,
    ];

    /// Initializes a fresh SHA-512 context.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            core: Sha512Core::new(Self::H0),
        }
    }

    /// Feeds arbitrary bytes into the SHA-512 compression function.
    pub fn update(&mut self, input: &[u8]) {
        self.core.update(input);
    }

    /// Finalizes SHA-512 padding and returns the 64-byte digest.
    #[must_use]
    pub fn finalize(self) -> [u8; SHA512_DIGEST_LEN] {
        let words = self.core.finalize_words();
        let mut out = [0u8; SHA512_DIGEST_LEN];
        for (i, word) in words.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

impl HashDigest for Sha512 {
    const BLOCK_LEN: usize = SHA512_BLOCK_LEN;
    const DIGEST_LEN: usize = SHA512_DIGEST_LEN;

    fn new_hasher() -> Self {
        Self::new()
    }

    fn update_bytes(&mut self, data: &[u8]) {
        self.update(data);
    }

    fn finalize_into(self, out: &mut [u8]) -> usize {
        let digest = self.finalize();
        if let Some(dst) = out.get_mut(..digest.len()) {
            dst.copy_from_slice(&digest);
            digest.len()
        } else {
            0
        }
    }
}

/// Generic RFC 2104 incremental HMAC state over any [`HashDigest`].
#[derive(Debug, Clone)]
pub struct Hmac<H: HashDigest> {
    inner_init: H,
    outer_init: H,
    inner: H,
}

impl<H: HashDigest> Hmac<H> {
    /// Creates an HMAC state initialized with `key` per RFC 2104.
    #[must_use]
    pub fn new(key: &[u8]) -> Self {
        let block_len = H::BLOCK_LEN.min(MAX_HMAC_BLOCK_LEN);
        let mut k0 = [0u8; MAX_HMAC_BLOCK_LEN];
        if key.len() > block_len {
            let mut h = H::new_hasher();
            h.update_bytes(key);
            let _ = h.finalize_into(&mut k0);
        } else {
            k0[..key.len()].copy_from_slice(key);
        }

        let mut ipad = [0u8; MAX_HMAC_BLOCK_LEN];
        let mut opad = [0u8; MAX_HMAC_BLOCK_LEN];
        for i in 0..block_len {
            ipad[i] = k0[i] ^ 0x36;
            opad[i] = k0[i] ^ 0x5c;
        }

        let mut inner_init = H::new_hasher();
        inner_init.update_bytes(&ipad[..block_len]);
        let mut outer_init = H::new_hasher();
        outer_init.update_bytes(&opad[..block_len]);

        k0.fill(0);
        ipad.fill(0);
        opad.fill(0);
        std::hint::black_box(&k0);
        std::hint::black_box(&ipad);
        std::hint::black_box(&opad);

        let inner = inner_init.clone();
        Self {
            inner_init,
            outer_init,
            inner,
        }
    }

    /// Feeds message bytes into the inner HMAC hash.
    pub fn update(&mut self, data: &[u8]) {
        self.inner.update_bytes(data);
    }

    /// Resets this HMAC instance to its post-`ipad` initial state for reuse.
    pub fn reset(&mut self) {
        self.inner = self.inner_init.clone();
    }

    /// Finalizes the HMAC and writes the digest into `out[..H::DIGEST_LEN]`.
    pub fn finalize_into(self, out: &mut [u8]) -> usize {
        let mut inner_buf = [0u8; MAX_DIGEST_LEN];
        let dlen = self.inner.finalize_into(&mut inner_buf).min(MAX_DIGEST_LEN);
        let mut outer = self.outer_init;
        outer.update_bytes(&inner_buf[..dlen]);
        inner_buf.fill(0);
        std::hint::black_box(&inner_buf);
        outer.finalize_into(out)
    }

    /// Finalizes the HMAC and returns the tag as a `Vec<u8>`.
    #[must_use]
    pub fn finalize_vec(self) -> Vec<u8> {
        let mut out = vec![0u8; H::DIGEST_LEN];
        let written = self.finalize_into(&mut out);
        out.truncate(written);
        out
    }

    /// Computes a single-shot tag for `data` without mutating `self`.
    fn mac_single_into(&self, data: &[u8], out: &mut [u8]) -> usize {
        let mut inst = self.clone();
        inst.update(data);
        inst.finalize_into(out)
    }
}

/// HMAC-SHA-256 incremental state.
pub type HmacSha256 = Hmac<Sha256>;
/// HMAC-SHA-512 incremental state.
pub type HmacSha512 = Hmac<Sha512>;
/// HMAC-SHA-384 incremental state.
pub type HmacSha384 = Hmac<Sha384>;
/// HMAC-SHA-1 incremental state.
pub type HmacSha1 = Hmac<Sha1>;

impl Hmac<Sha256> {
    /// Finalizes HMAC-SHA-256 and returns the 32-byte authentication tag.
    #[must_use]
    pub fn finalize(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let _ = self.finalize_into(&mut out);
        out
    }

    /// Computes single-shot HMAC-SHA-256 for `key` and `data`.
    #[must_use]
    pub fn mac(key: &[u8], data: &[u8]) -> [u8; 32] {
        let mut h = Self::new(key);
        h.update(data);
        h.finalize()
    }
}

impl Hmac<Sha512> {
    /// Finalizes HMAC-SHA-512 and returns the 64-byte authentication tag.
    #[must_use]
    pub fn finalize(self) -> [u8; 64] {
        let mut out = [0u8; 64];
        let _ = self.finalize_into(&mut out);
        out
    }

    /// Computes single-shot HMAC-SHA-512 for `key` and `data`.
    #[must_use]
    pub fn mac(key: &[u8], data: &[u8]) -> [u8; 64] {
        let mut h = Self::new(key);
        h.update(data);
        h.finalize()
    }
}

impl Hmac<Sha384> {
    /// Finalizes HMAC-SHA-384 and returns the 48-byte authentication tag.
    #[must_use]
    pub fn finalize(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        let _ = self.finalize_into(&mut out);
        out
    }

    /// Computes single-shot HMAC-SHA-384 for `key` and `data`.
    #[must_use]
    pub fn mac(key: &[u8], data: &[u8]) -> [u8; 48] {
        let mut h = Self::new(key);
        h.update(data);
        h.finalize()
    }
}

impl Hmac<Sha1> {
    /// Finalizes HMAC-SHA-1 and returns the 20-byte authentication tag.
    #[must_use]
    pub fn finalize(self) -> [u8; 20] {
        let mut out = [0u8; 20];
        let _ = self.finalize_into(&mut out);
        out
    }

    /// Computes single-shot HMAC-SHA-1 for `key` and `data`.
    #[must_use]
    pub fn mac(key: &[u8], data: &[u8]) -> [u8; 20] {
        let mut h = Self::new(key);
        h.update(data);
        h.finalize()
    }
}

/// Derives `out` using RFC 8018 PBKDF2 with HMAC over `H`.
pub fn pbkdf2_hmac<H: HashDigest>(
    password: &[u8],
    salt: &[u8],
    iterations: u64,
    out: &mut [u8],
) -> Result<(), CryptoError> {
    if iterations == 0 || out.is_empty() {
        return Err(CryptoError::InvalidParameter);
    }
    let dlen = H::DIGEST_LEN;
    if dlen == 0 || dlen > MAX_DIGEST_LEN {
        return Err(CryptoError::InvalidParameter);
    }
    let max_out = (u32::MAX as u128).saturating_mul(dlen as u128);
    if (out.len() as u128) > max_out {
        return Err(CryptoError::InvalidInputLength);
    }

    let prf_base = Hmac::<H>::new(password);
    let mut block_idx = 1u32;

    for chunk in out.chunks_mut(dlen) {
        let mut prf = prf_base.clone();
        prf.update(salt);
        prf.update(&block_idx.to_be_bytes());
        let mut u = [0u8; MAX_DIGEST_LEN];
        let written = prf.finalize_into(&mut u);
        if written != dlen {
            return Err(CryptoError::InvalidParameter);
        }
        let mut t = u;
        let mut next = [0u8; MAX_DIGEST_LEN];
        for _ in 1..iterations {
            let n = prf_base.mac_single_into(&u[..dlen], &mut next);
            if n != dlen {
                return Err(CryptoError::InvalidParameter);
            }
            for i in 0..dlen {
                t[i] ^= next[i];
            }
            u[..dlen].copy_from_slice(&next[..dlen]);
        }
        chunk.copy_from_slice(&t[..chunk.len()]);
        block_idx = block_idx.wrapping_add(1);
    }
    Ok(())
}

/// Derives `out` using PBKDF2-HMAC-SHA-256 (RFC 8018).
pub fn pbkdf2_hmac_sha256(
    password: &[u8],
    salt: &[u8],
    iterations: u64,
    out: &mut [u8],
) -> Result<(), CryptoError> {
    pbkdf2_hmac::<Sha256>(password, salt, iterations, out)
}

/// Derives `out` using PBKDF2-HMAC-SHA-512 (RFC 8018).
pub fn pbkdf2_hmac_sha512(
    password: &[u8],
    salt: &[u8],
    iterations: u64,
    out: &mut [u8],
) -> Result<(), CryptoError> {
    pbkdf2_hmac::<Sha512>(password, salt, iterations, out)
}

// ---- FIPS 197 AES-128 / AES-192 / AES-256 ----

const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const AES_INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

const AES_RCON: [u8; 11] = [
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36,
];

/// Pure-Rust FIPS 197 AES key schedule supporting 128-, 192-, and 256-bit keys.
#[derive(Debug, Clone)]
pub struct AesKey {
    round_keys: [[u8; AES_BLOCK_LEN]; 15],
    rounds: usize,
}

impl Drop for AesKey {
    fn drop(&mut self) {
        for rk in &mut self.round_keys {
            rk.fill(0);
        }
        std::hint::black_box(&self.round_keys);
    }
}

impl AesKey {
    /// Expands a 16-, 24-, or 32-byte AES key into its round-key schedule.
    pub fn new(key: &[u8]) -> Result<Self, CryptoError> {
        let (nk, rounds) = match key.len() {
            16 => (4usize, 10usize),
            24 => (6usize, 12usize),
            32 => (8usize, 14usize),
            _ => return Err(CryptoError::InvalidKeyLength),
        };

        let total_words = 4 * (rounds + 1);
        let mut w = [[0u8; 4]; 60];
        for (i, chunk) in key.chunks_exact(4).take(nk).enumerate() {
            w[i] = [chunk[0], chunk[1], chunk[2], chunk[3]];
        }

        for i in nk..total_words {
            let mut temp = w[i - 1];
            if i % nk == 0 {
                temp = [
                    AES_SBOX[temp[1] as usize] ^ AES_RCON[i / nk],
                    AES_SBOX[temp[2] as usize],
                    AES_SBOX[temp[3] as usize],
                    AES_SBOX[temp[0] as usize],
                ];
            } else if nk > 6 && i % nk == 4 {
                temp = [
                    AES_SBOX[temp[0] as usize],
                    AES_SBOX[temp[1] as usize],
                    AES_SBOX[temp[2] as usize],
                    AES_SBOX[temp[3] as usize],
                ];
            }
            let prev = w[i - nk];
            w[i] = [
                prev[0] ^ temp[0],
                prev[1] ^ temp[1],
                prev[2] ^ temp[2],
                prev[3] ^ temp[3],
            ];
        }

        let mut round_keys = [[0u8; AES_BLOCK_LEN]; 15];
        for (r, rk) in round_keys.iter_mut().take(rounds + 1).enumerate() {
            for c in 0..4 {
                rk[c * 4..c * 4 + 4].copy_from_slice(&w[r * 4 + c]);
            }
        }
        for word in &mut w {
            word.fill(0);
        }
        std::hint::black_box(&w);

        Ok(Self { round_keys, rounds })
    }

    /// Returns the AES key length in bits (`128`, `192`, or `256`).
    #[must_use]
    pub const fn key_bits(&self) -> u32 {
        ((self.rounds - 6) * 32) as u32
    }

    /// Encrypts a single 16-byte block per FIPS 197.
    #[must_use]
    pub fn encrypt_block(&self, block: [u8; AES_BLOCK_LEN]) -> [u8; AES_BLOCK_LEN] {
        let mut s = xor16(block, self.round_keys[0]);
        for rk in &self.round_keys[1..self.rounds] {
            sub_bytes(&mut s, &AES_SBOX);
            shift_rows(&mut s);
            mix_columns(&mut s);
            s = xor16(s, *rk);
        }
        sub_bytes(&mut s, &AES_SBOX);
        shift_rows(&mut s);
        xor16(s, self.round_keys[self.rounds])
    }

    /// Decrypts a single 16-byte block per FIPS 197.
    #[must_use]
    pub fn decrypt_block(&self, block: [u8; AES_BLOCK_LEN]) -> [u8; AES_BLOCK_LEN] {
        let mut s = xor16(block, self.round_keys[self.rounds]);
        for rk in self.round_keys[1..self.rounds].iter().rev() {
            inv_shift_rows(&mut s);
            sub_bytes(&mut s, &AES_INV_SBOX);
            s = xor16(s, *rk);
            inv_mix_columns(&mut s);
        }
        inv_shift_rows(&mut s);
        sub_bytes(&mut s, &AES_INV_SBOX);
        xor16(s, self.round_keys[0])
    }
}

#[inline]
const fn xor16(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    [
        a[0] ^ b[0],
        a[1] ^ b[1],
        a[2] ^ b[2],
        a[3] ^ b[3],
        a[4] ^ b[4],
        a[5] ^ b[5],
        a[6] ^ b[6],
        a[7] ^ b[7],
        a[8] ^ b[8],
        a[9] ^ b[9],
        a[10] ^ b[10],
        a[11] ^ b[11],
        a[12] ^ b[12],
        a[13] ^ b[13],
        a[14] ^ b[14],
        a[15] ^ b[15],
    ]
}

#[inline]
fn sub_bytes(s: &mut [u8; 16], table: &[u8; 256]) {
    for b in s.iter_mut() {
        *b = table[*b as usize];
    }
}

#[inline]
fn shift_rows(s: &mut [u8; 16]) {
    // Row 1: left by 1
    let t1 = s[1];
    s[1] = s[5];
    s[5] = s[9];
    s[9] = s[13];
    s[13] = t1;
    // Row 2: left by 2
    s.swap(2, 10);
    s.swap(6, 14);
    // Row 3: left by 3 (= right by 1)
    let t3 = s[15];
    s[15] = s[11];
    s[11] = s[7];
    s[7] = s[3];
    s[3] = t3;
}

#[inline]
fn inv_shift_rows(s: &mut [u8; 16]) {
    // Row 1: right by 1
    let t1 = s[13];
    s[13] = s[9];
    s[9] = s[5];
    s[5] = s[1];
    s[1] = t1;
    // Row 2: right by 2
    s.swap(2, 10);
    s.swap(6, 14);
    // Row 3: right by 3 (= left by 1)
    let t3 = s[3];
    s[3] = s[7];
    s[7] = s[11];
    s[11] = s[15];
    s[15] = t3;
}

#[inline]
const fn xtime(x: u8) -> u8 {
    (x << 1) ^ (((x >> 7) & 1).wrapping_neg() & 0x1b)
}

#[inline]
fn mix_columns(s: &mut [u8; 16]) {
    for c in 0..4 {
        let base = c * 4;
        let a0 = s[base];
        let a1 = s[base + 1];
        let a2 = s[base + 2];
        let a3 = s[base + 3];
        let t = a0 ^ a1 ^ a2 ^ a3;
        s[base] = a0 ^ t ^ xtime(a0 ^ a1);
        s[base + 1] = a1 ^ t ^ xtime(a1 ^ a2);
        s[base + 2] = a2 ^ t ^ xtime(a2 ^ a3);
        s[base + 3] = a3 ^ t ^ xtime(a3 ^ a0);
    }
}

#[inline]
fn inv_mix_columns(s: &mut [u8; 16]) {
    for c in 0..4 {
        let base = c * 4;
        let a0 = s[base];
        let a1 = s[base + 1];
        let a2 = s[base + 2];
        let a3 = s[base + 3];

        let u = xtime(xtime(a0 ^ a2));
        let v = xtime(xtime(a1 ^ a3));
        let b0 = a0 ^ u;
        let b1 = a1 ^ v;
        let b2 = a2 ^ u;
        let b3 = a3 ^ v;

        let t = b0 ^ b1 ^ b2 ^ b3;
        s[base] = b0 ^ t ^ xtime(b0 ^ b1);
        s[base + 1] = b1 ^ t ^ xtime(b1 ^ b2);
        s[base + 2] = b2 ^ t ^ xtime(b2 ^ b3);
        s[base + 3] = b3 ^ t ^ xtime(b3 ^ b0);
    }
}

fn verify_and_strip_pkcs7(buf: &mut Vec<u8>) -> Result<(), CryptoError> {
    if buf.len() < AES_BLOCK_LEN || buf.len() % AES_BLOCK_LEN != 0 {
        return Err(CryptoError::InvalidPadding);
    }
    let last_block_start = buf.len() - AES_BLOCK_LEN;
    let pad = buf[buf.len() - 1] as usize;
    let valid_range = (1..=AES_BLOCK_LEN).contains(&pad);
    let expected_len = if valid_range { pad } else { 1 };
    let mut bad = u8::from(!valid_range);
    for (idx, &b) in buf[last_block_start..].iter().enumerate() {
        let mask = u8::from(idx >= AES_BLOCK_LEN - expected_len).wrapping_neg();
        bad |= (b ^ (pad as u8)) & mask;
    }
    if std::hint::black_box(bad) != 0 {
        return Err(CryptoError::InvalidPadding);
    }
    buf.truncate(buf.len() - pad);
    Ok(())
}

/// Computes the exact ciphertext byte length for AES-CBC / AES-ECB encryption.
#[must_use]
pub fn padded_cipher_len(input_len: usize, pkcs7_padding: bool) -> Option<usize> {
    if pkcs7_padding {
        let rem = input_len % AES_BLOCK_LEN;
        input_len.checked_add(AES_BLOCK_LEN - rem)
    } else if input_len % AES_BLOCK_LEN == 0 {
        Some(input_len)
    } else {
        None
    }
}

/// Encrypts `input` with AES-CBC (updating `iv` in place), optionally applying PKCS#7 padding.
pub fn aes_cbc_encrypt(
    key: &AesKey,
    iv: &mut [u8; AES_BLOCK_LEN],
    input: &[u8],
    pkcs7_padding: bool,
) -> Result<Vec<u8>, CryptoError> {
    let out_len =
        padded_cipher_len(input.len(), pkcs7_padding).ok_or(CryptoError::InvalidInputLength)?;
    let mut out = Vec::with_capacity(out_len);

    let mut chunks = input.chunks_exact(AES_BLOCK_LEN);
    for chunk in &mut chunks {
        let mut blk = [0u8; AES_BLOCK_LEN];
        blk.copy_from_slice(chunk);
        let ct = key.encrypt_block(xor16(blk, *iv));
        *iv = ct;
        out.extend_from_slice(&ct);
    }

    if pkcs7_padding {
        let rem = chunks.remainder();
        let pad_byte = (AES_BLOCK_LEN - rem.len()) as u8;
        let mut blk = [pad_byte; AES_BLOCK_LEN];
        blk[..rem.len()].copy_from_slice(rem);
        let ct = key.encrypt_block(xor16(blk, *iv));
        *iv = ct;
        out.extend_from_slice(&ct);
    }

    Ok(out)
}

/// Decrypts `input` with AES-CBC (updating `iv` in place), optionally validating & stripping PKCS#7 padding.
pub fn aes_cbc_decrypt(
    key: &AesKey,
    iv: &mut [u8; AES_BLOCK_LEN],
    input: &[u8],
    pkcs7_padding: bool,
) -> Result<Vec<u8>, CryptoError> {
    if input.len() % AES_BLOCK_LEN != 0 || (pkcs7_padding && input.is_empty()) {
        return Err(CryptoError::InvalidInputLength);
    }
    let mut out = Vec::with_capacity(input.len());
    for chunk in input.chunks_exact(AES_BLOCK_LEN) {
        let mut ct = [0u8; AES_BLOCK_LEN];
        ct.copy_from_slice(chunk);
        let pt = xor16(key.decrypt_block(ct), *iv);
        *iv = ct;
        out.extend_from_slice(&pt);
    }
    if pkcs7_padding {
        verify_and_strip_pkcs7(&mut out)?;
    }
    Ok(out)
}

/// Encrypts `input` with AES-ECB, optionally applying PKCS#7 padding.
pub fn aes_ecb_encrypt(
    key: &AesKey,
    input: &[u8],
    pkcs7_padding: bool,
) -> Result<Vec<u8>, CryptoError> {
    let out_len =
        padded_cipher_len(input.len(), pkcs7_padding).ok_or(CryptoError::InvalidInputLength)?;
    let mut out = Vec::with_capacity(out_len);

    let mut chunks = input.chunks_exact(AES_BLOCK_LEN);
    for chunk in &mut chunks {
        let mut blk = [0u8; AES_BLOCK_LEN];
        blk.copy_from_slice(chunk);
        out.extend_from_slice(&key.encrypt_block(blk));
    }

    if pkcs7_padding {
        let rem = chunks.remainder();
        let pad_byte = (AES_BLOCK_LEN - rem.len()) as u8;
        let mut blk = [pad_byte; AES_BLOCK_LEN];
        blk[..rem.len()].copy_from_slice(rem);
        out.extend_from_slice(&key.encrypt_block(blk));
    }

    Ok(out)
}

/// Decrypts `input` with AES-ECB, optionally validating & stripping PKCS#7 padding.
pub fn aes_ecb_decrypt(
    key: &AesKey,
    input: &[u8],
    pkcs7_padding: bool,
) -> Result<Vec<u8>, CryptoError> {
    if input.len() % AES_BLOCK_LEN != 0 || (pkcs7_padding && input.is_empty()) {
        return Err(CryptoError::InvalidInputLength);
    }
    let mut out = Vec::with_capacity(input.len());
    for chunk in input.chunks_exact(AES_BLOCK_LEN) {
        let mut ct = [0u8; AES_BLOCK_LEN];
        ct.copy_from_slice(chunk);
        out.extend_from_slice(&key.decrypt_block(ct));
    }
    if pkcs7_padding {
        verify_and_strip_pkcs7(&mut out)?;
    }
    Ok(out)
}

// ---- NIST SP 800-38D AES-GCM ----

#[inline]
fn gf128_mul(x: u128, y: u128) -> u128 {
    let mut z = 0u128;
    let mut v = y;
    let mut x_cur = x;
    for _ in 0..128 {
        let bit = (x_cur >> 127) & 1;
        z ^= v & bit.wrapping_neg();
        let lsb = v & 1;
        v = (v >> 1) ^ (lsb.wrapping_neg() & GCM_REDUCTION_POLY);
        x_cur <<= 1;
    }
    z
}

fn ghash_update_padded(acc: &mut u128, h: u128, data: &[u8]) {
    let mut chunks = data.chunks_exact(AES_BLOCK_LEN);
    for chunk in &mut chunks {
        let mut blk = [0u8; AES_BLOCK_LEN];
        blk.copy_from_slice(chunk);
        *acc = gf128_mul(*acc ^ u128::from_be_bytes(blk), h);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut blk = [0u8; AES_BLOCK_LEN];
        blk[..rem.len()].copy_from_slice(rem);
        *acc = gf128_mul(*acc ^ u128::from_be_bytes(blk), h);
    }
}

fn ghash_aad_and_cipher(h: u128, aad: &[u8], cipher: &[u8]) -> [u8; AES_BLOCK_LEN] {
    let mut acc = 0u128;
    ghash_update_padded(&mut acc, h, aad);
    ghash_update_padded(&mut acc, h, cipher);
    let mut len_blk = [0u8; AES_BLOCK_LEN];
    let aad_bits = (aad.len() as u64).wrapping_mul(8);
    let ct_bits = (cipher.len() as u64).wrapping_mul(8);
    len_blk[..8].copy_from_slice(&aad_bits.to_be_bytes());
    len_blk[8..].copy_from_slice(&ct_bits.to_be_bytes());
    acc = gf128_mul(acc ^ u128::from_be_bytes(len_blk), h);
    acc.to_be_bytes()
}

fn compute_j0(h: u128, nonce: &[u8]) -> [u8; AES_BLOCK_LEN] {
    if nonce.len() == 12 {
        let mut j0 = [0u8; AES_BLOCK_LEN];
        j0[..12].copy_from_slice(nonce);
        j0[15] = 1;
        j0
    } else {
        let mut acc = 0u128;
        ghash_update_padded(&mut acc, h, nonce);
        let mut len_blk = [0u8; AES_BLOCK_LEN];
        let nonce_bits = (nonce.len() as u64).wrapping_mul(8);
        len_blk[8..].copy_from_slice(&nonce_bits.to_be_bytes());
        acc = gf128_mul(acc ^ u128::from_be_bytes(len_blk), h);
        acc.to_be_bytes()
    }
}

#[inline]
fn inc32(counter: &mut [u8; AES_BLOCK_LEN]) {
    let c =
        u32::from_be_bytes([counter[12], counter[13], counter[14], counter[15]]).wrapping_add(1);
    counter[12..16].copy_from_slice(&c.to_be_bytes());
}

fn gctr(key: &AesKey, icb: [u8; AES_BLOCK_LEN], input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(input.len());
    let mut cb = icb;
    let mut chunks = input.chunks_exact(AES_BLOCK_LEN);
    for chunk in &mut chunks {
        let ks = key.encrypt_block(cb);
        let mut blk = [0u8; AES_BLOCK_LEN];
        blk.copy_from_slice(chunk);
        out.extend_from_slice(&xor16(blk, ks));
        inc32(&mut cb);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let ks = key.encrypt_block(cb);
        for (i, &b) in rem.iter().enumerate() {
            out.push(b ^ ks[i]);
        }
    }
    out
}

fn validate_gcm_params(
    nonce: &[u8],
    aad: &[u8],
    data: &[u8],
    tag_len: usize,
) -> Result<(), CryptoError> {
    if nonce.is_empty() || (nonce.len() as u64) > MAX_GCM_AAD_BYTES {
        return Err(CryptoError::InvalidNonceLength);
    }
    if (aad.len() as u64) > MAX_GCM_AAD_BYTES || (data.len() as u64) > MAX_GCM_DATA_BYTES {
        return Err(CryptoError::InvalidInputLength);
    }
    if !matches!(tag_len, 4 | 8 | 12 | 13 | 14 | 15 | 16) {
        return Err(CryptoError::InvalidTagLength);
    }
    Ok(())
}

/// Encrypts `plaintext` and authenticates `aad` with AES-GCM (NIST SP 800-38D).
///
/// Returns `(ciphertext, full_16_byte_tag)`. Callers using a shorter tag take `&tag[..tag_len]`.
pub fn aes_gcm_encrypt(
    key: &AesKey,
    nonce: &[u8],
    aad: &[u8],
    plaintext: &[u8],
    tag_len: usize,
) -> Result<(Vec<u8>, [u8; AES_BLOCK_LEN]), CryptoError> {
    validate_gcm_params(nonce, aad, plaintext, tag_len)?;
    let h = u128::from_be_bytes(key.encrypt_block([0u8; AES_BLOCK_LEN]));
    let j0 = compute_j0(h, nonce);
    let mut icb = j0;
    inc32(&mut icb);
    let ciphertext = gctr(key, icb, plaintext);
    let s = ghash_aad_and_cipher(h, aad, &ciphertext);
    let tag = xor16(key.encrypt_block(j0), s);
    Ok((ciphertext, tag))
}

/// Decrypts `ciphertext` and verifies `tag` over `aad` with AES-GCM in constant time.
pub fn aes_gcm_decrypt(
    key: &AesKey,
    nonce: &[u8],
    aad: &[u8],
    ciphertext: &[u8],
    tag: &[u8],
) -> Result<Vec<u8>, CryptoError> {
    validate_gcm_params(nonce, aad, ciphertext, tag.len())?;
    let h = u128::from_be_bytes(key.encrypt_block([0u8; AES_BLOCK_LEN]));
    let j0 = compute_j0(h, nonce);
    let s = ghash_aad_and_cipher(h, aad, ciphertext);
    let expected_tag = xor16(key.encrypt_block(j0), s);
    if !constant_time_eq(tag, &expected_tag[..tag.len()]) {
        return Err(CryptoError::AuthTagMismatch);
    }
    let mut icb = j0;
    inc32(&mut icb);
    Ok(gctr(key, icb, ciphertext))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(bytes: &[u8]) -> String {
        use std::fmt::Write;
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    fn from_hex(hex: &str) -> Vec<u8> {
        let bytes = hex.as_bytes();
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for pair in bytes.chunks_exact(2) {
            let hi = (pair[0] as char).to_digit(16).expect("valid hex") as u8;
            let lo = (pair[1] as char).to_digit(16).expect("valid hex") as u8;
            out.push((hi << 4) | lo);
        }
        out
    }

    #[test]
    fn fips_180_4_sha384_and_sha512_official_vectors() {
        // Empty input
        assert_eq!(
            to_hex(&Sha384::new().finalize()),
            "38b060a751ac96384cd9327eb1b1e36a21fdb71114be07434c0cc7bf63f6e1da274edebfe76f65fbd51ad2f14898b95b"
        );
        assert_eq!(
            to_hex(&Sha512::new().finalize()),
            "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
        );

        // "abc"
        let mut s384 = Sha384::new();
        s384.update(b"abc");
        assert_eq!(
            to_hex(&s384.finalize()),
            "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"
        );
        let mut s512 = Sha512::new();
        s512.update(b"abc");
        assert_eq!(
            to_hex(&s512.finalize()),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );

        // NIST 896-bit (112-byte) multi-block message split across unaligned chunks
        let multi = b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
        let mut m384 = Sha384::new();
        m384.update(&multi[..17]);
        m384.update(&multi[17..63]);
        m384.update(&multi[63..]);
        assert_eq!(
            to_hex(&m384.finalize()),
            "09330c33f71147e83d192fc782cd1b4753111b173b3b05d22fa08086e3b0f712fcc7c71a557e2db966c3e9fa91746039"
        );

        let mut m512 = Sha512::new();
        m512.update(&multi[..29]);
        m512.update(&multi[29..97]);
        m512.update(&multi[97..]);
        assert_eq!(
            to_hex(&m512.finalize()),
            "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909"
        );

        // 1,000,000 'a' vector
        let million_a = vec![b'a'; 1_000_000];
        let mut mil384 = Sha384::new();
        mil384.update(&million_a);
        assert_eq!(
            to_hex(&mil384.finalize()),
            "9d0e1809716474cb086e834e310a4a1ced149e9c00f248527972cec5704c2a5b07b8b3dc38ecc4ebae97ddd87f3d8985"
        );
        let mut mil512 = Sha512::new();
        mil512.update(&million_a);
        assert_eq!(
            to_hex(&mil512.finalize()),
            "e718483d0ce769644e2e42c7bc15b4638e1f98b13b2044285632a803afa973ebde0ff244877ea60a4cb0432ce577c31beb009c5c2c49aa2e4eadb217ad8cc09b"
        );
    }

    #[test]
    fn rfc_4231_hmac_sha256_sha384_sha512_official_vectors() {
        // Test Case 1
        let k1 = [0x0bu8; 20];
        let d1 = b"Hi There";
        assert_eq!(
            to_hex(&HmacSha256::mac(&k1, d1)),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        assert_eq!(
            to_hex(&HmacSha384::mac(&k1, d1)),
            "afd03944d84895626b0825f4ab46907f15f9dadbe4101ec682aa034c7cebc59cfaea9ea9076ede7f4af152e8b2fa9cb6"
        );
        assert_eq!(
            to_hex(&HmacSha512::mac(&k1, d1)),
            "87aa7cdea5ef619d4ff0b4241a1d6cb02379f4e2ce4ec2787ad0b30545e17cdedaa833b7d6b8a702038b274eaea3f4e4be9d914eeb61f1702e696c203a126854"
        );

        // Test Case 2
        let k2 = b"Jefe";
        let d2 = b"what do ya want for nothing?";
        assert_eq!(
            to_hex(&HmacSha256::mac(k2, d2)),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        assert_eq!(
            to_hex(&HmacSha512::mac(k2, d2)),
            "164b7a7bfcf819e2e395fbe73b56e0a387bd64222e831fd610270cd7ea2505549758bf75c05a994a6d034f65f8f0e6fdcaeab1a34d4a6b4b636e070a38bce737"
        );

        // Test Case 3
        let k3 = [0xaau8; 20];
        let d3 = [0xddu8; 50];
        assert_eq!(
            to_hex(&HmacSha256::mac(&k3, &d3)),
            "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe"
        );
        assert_eq!(
            to_hex(&HmacSha512::mac(&k3, &d3)),
            "fa73b0089d56a284efb0f0756c890be9b1b5dbdd8ee81a3655f83e33b2279d39bf3e848279a722c806b485a47e67c807b946a337bee8942674278859e13292fb"
        );

        // Test Case 4
        let k4 = from_hex("0102030405060708090a0b0c0d0e0f10111213141516171819");
        let d4 = [0xcdu8; 50];
        assert_eq!(
            to_hex(&HmacSha256::mac(&k4, &d4)),
            "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b"
        );
        assert_eq!(
            to_hex(&HmacSha512::mac(&k4, &d4)),
            "b0ba465637458c6990e5a8c5f61d4af7e576d97ff94b872de76f8050361ee3dba91ca5c11aa25eb4d679275cc5788063a5f19741120c4f2de2adebeb10a298dd"
        );

        // Test Case 6 (key > block_len)
        let k6 = [0xaau8; 131];
        let d6 = b"Test Using Larger Than Block-Size Key - Hash Key First";
        assert_eq!(
            to_hex(&HmacSha256::mac(&k6, d6)),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
        assert_eq!(
            to_hex(&HmacSha512::mac(&k6, d6)),
            "80b24263c7c1a3ebb71493c1dd7be8b49b46d1f41b4aeec1121b013783f8f3526b56d037e05f2598bd0fd2215d6a1e5295e64f73f63f0aec8b915a985d786598"
        );

        // Test Case 7 (key > block_len & data > block_len + reusable reset check)
        let d7 = b"This is a test using a larger than block-size key and a larger than block-size data. The key needs to be hashed before being used by the HMAC algorithm.";
        let mut h256 = HmacSha256::new(&k6);
        h256.update(&d7[..41]);
        h256.update(&d7[41..]);
        assert_eq!(
            to_hex(&h256.clone().finalize()),
            "9b09ffa71b942fcb27635fbcd5b0e944bfdc63644f0713938a7f51535c3a35e2"
        );
        h256.reset();
        h256.update(d6);
        assert_eq!(
            to_hex(&h256.finalize()),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );

        assert_eq!(
            to_hex(&HmacSha512::mac(&k6, d7)),
            "e37b6a775dc87dbaa4dfa9f96e5e3ffddebd71f8867289865df5a32d20cdc944b6022cac3c4982b10d5eeb55c3e4de15134676fb6de0446065c97440fa8c6a58"
        );
    }

    #[test]
    fn rfc_7914_and_6070_pbkdf2_hmac_vectors() {
        // RFC 7914 Section 11 (PBKDF2-HMAC-SHA256)
        let mut dk = [0u8; 32];
        pbkdf2_hmac_sha256(b"passwd", b"salt", 1, &mut dk).unwrap();
        assert_eq!(
            to_hex(&dk),
            "55ac046e56e3089fec1691c22544b605f94185216dde0465e68b9d57c20dacbc"
        );

        let mut dk64 = [0u8; 64];
        pbkdf2_hmac_sha256(b"Password", b"NaCl", 80_000, &mut dk64).unwrap();
        assert_eq!(
            to_hex(&dk64),
            "4ddcd8f60b98be21830cee5ef22701f9641a4418d04c0414aeff08876b34ab56a1d425a1225833549adb841b51c9b3176a272bdebba1d078478f62b397f33c8d"
        );

        // RFC 6070 PBKDF2-HMAC-SHA256 community vectors (password/salt, c=1, 2, 4096)
        pbkdf2_hmac_sha256(b"password", b"salt", 1, &mut dk).unwrap();
        assert_eq!(
            to_hex(&dk),
            "120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b"
        );
        pbkdf2_hmac_sha256(b"password", b"salt", 2, &mut dk).unwrap();
        assert_eq!(
            to_hex(&dk),
            "ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43"
        );
        pbkdf2_hmac_sha256(b"password", b"salt", 4096, &mut dk).unwrap();
        assert_eq!(
            to_hex(&dk),
            "c5e478d59288c841aa530db6845c4c8d962893a001ce4e11a4963873aa98134a"
        );

        // Boundary rejections
        assert_eq!(
            pbkdf2_hmac_sha256(b"pw", b"salt", 0, &mut dk),
            Err(CryptoError::InvalidParameter)
        );
        assert_eq!(
            pbkdf2_hmac_sha256(b"pw", b"salt", 1, &mut []),
            Err(CryptoError::InvalidParameter)
        );
    }

    #[test]
    fn fips_197_aes_128_256_and_sp800_38a_cbc_vectors() {
        for i in 0..=255u8 {
            assert_eq!(AES_INV_SBOX[AES_SBOX[i as usize] as usize], i);
        }

        // FIPS 197 Appendix B (AES-128)
        let k_app_b = from_hex("2b7e151628aed2a6abf7158809cf4f3c");
        let pt_app_b: [u8; 16] = from_hex("3243f6a8885a308d313198a2e0370734")
            .try_into()
            .unwrap();
        let aes128_b = AesKey::new(&k_app_b).unwrap();
        let ct_app_b = aes128_b.encrypt_block(pt_app_b);
        assert_eq!(to_hex(&ct_app_b), "3925841d02dc09fbdc118597196a0b32");
        assert_eq!(aes128_b.decrypt_block(ct_app_b), pt_app_b);

        // FIPS 197 Appendix C.1 (AES-128)
        let k128 = from_hex("000102030405060708090a0b0c0d0e0f");
        let pt_c: [u8; 16] = from_hex("00112233445566778899aabbccddeeff")
            .try_into()
            .unwrap();
        let aes128 = AesKey::new(&k128).unwrap();
        let ct128 = aes128.encrypt_block(pt_c);
        assert_eq!(to_hex(&ct128), "69c4e0d86a7b0430d8cdb78070b4c55a");
        assert_eq!(aes128.decrypt_block(ct128), pt_c);

        // FIPS 197 Appendix C.3 (AES-256)
        let k256 = from_hex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f");
        let aes256 = AesKey::new(&k256).unwrap();
        let ct256 = aes256.encrypt_block(pt_c);
        assert_eq!(to_hex(&ct256), "8ea2b7ca516745bfeafc49904b496089");
        assert_eq!(aes256.decrypt_block(ct256), pt_c);

        // Invalid key sizes rejected cleanly
        assert_eq!(
            AesKey::new(&[0u8; 15]).unwrap_err(),
            CryptoError::InvalidKeyLength
        );
        assert_eq!(
            AesKey::new(&[0u8; 33]).unwrap_err(),
            CryptoError::InvalidKeyLength
        );

        // NIST SP 800-38A F.2.1 (AES-128-CBC)
        let cbc_pt = from_hex(
            "6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e51\
             30c81c46a35ce411e5fbc1191a0a52eff69f2445df4f9b17ad2b417be66c3710",
        );
        let cbc_iv: [u8; 16] = from_hex("000102030405060708090a0b0c0d0e0f")
            .try_into()
            .unwrap();
        let mut enc_iv = cbc_iv;
        let cbc_ct = aes_cbc_encrypt(&aes128_b, &mut enc_iv, &cbc_pt, false).unwrap();
        assert_eq!(
            to_hex(&cbc_ct),
            "7649abac8119b246cee98e9b12e9197d5086cb9b507219ee95db113a917678b2\
             73bed6b8e3c1743b7116e69e222295163ff1caa1681fac09120eca307586e1a7"
        );
        let mut dec_iv = cbc_iv;
        let cbc_rt = aes_cbc_decrypt(&aes128_b, &mut dec_iv, &cbc_ct, false).unwrap();
        assert_eq!(cbc_rt, cbc_pt);
        assert_eq!(enc_iv, dec_iv);

        // NIST SP 800-38A F.2.5 (AES-256-CBC)
        let k256_cbc = from_hex("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4");
        let aes256_cbc = AesKey::new(&k256_cbc).unwrap();
        let mut enc_iv256 = cbc_iv;
        let cbc256_ct = aes_cbc_encrypt(&aes256_cbc, &mut enc_iv256, &cbc_pt, false).unwrap();
        assert_eq!(
            to_hex(&cbc256_ct),
            "f58c4c04d6e5f1ba779eabfb5f7bfbd69cfc4e967edb808d679f777bc6702c7d\
             39f23369a9d9bacfa530e26304231461b2eb05e2c39be9fcda6c19078c6a9d1b"
        );

        // PKCS#7 padding round-trip (including 0-byte and exact-16-byte inputs) + tamper rejection
        for msg in [
            &b""[..],
            b"hello world",
            b"16_bytes_exact!!",
            b"longer message across multiple blocks",
        ] {
            let mut iv_e = cbc_iv;
            let ct = aes_cbc_encrypt(&aes256_cbc, &mut iv_e, msg, true).unwrap();
            assert_eq!(ct.len() % 16, 0);
            let mut iv_d = cbc_iv;
            let pt = aes_cbc_decrypt(&aes256_cbc, &mut iv_d, &ct, true).unwrap();
            assert_eq!(pt, msg);
        }
        let mut iv_e = cbc_iv;
        let mut padded_ct = aes_cbc_encrypt(&aes256_cbc, &mut iv_e, b"hello", true).unwrap();
        let last = padded_ct.len() - 1;
        padded_ct[last] ^= 0x01;
        let mut iv_d = cbc_iv;
        assert_eq!(
            aes_cbc_decrypt(&aes256_cbc, &mut iv_d, &padded_ct, true),
            Err(CryptoError::InvalidPadding)
        );
    }

    #[test]
    fn nist_sp_800_38d_aes_gcm_vectors_and_tamper_rejection() {
        // Test Case 1: AES-128-GCM, K=0, IV=0(12B), PT="", AAD=""
        let k0 = AesKey::new(&[0u8; 16]).unwrap();
        let iv0 = [0u8; 12];
        let (ct1, tag1) = aes_gcm_encrypt(&k0, &iv0, &[], &[], 16).unwrap();
        assert!(ct1.is_empty());
        assert_eq!(to_hex(&tag1), "58e2fccefa7e3061367f1d57a4e7455a");
        assert_eq!(aes_gcm_decrypt(&k0, &iv0, &[], &ct1, &tag1).unwrap(), b"");

        // Test Case 2: AES-128-GCM, K=0, IV=0(12B), PT=0(16B), AAD=""
        let (ct2, tag2) = aes_gcm_encrypt(&k0, &iv0, &[], &[0u8; 16], 16).unwrap();
        assert_eq!(to_hex(&ct2), "0388dace60b6a392f328c2b971b2fe78");
        assert_eq!(to_hex(&tag2), "ab6e47d42cec13bdf53a67b21257bddf");
        assert_eq!(
            aes_gcm_decrypt(&k0, &iv0, &[], &ct2, &tag2).unwrap(),
            vec![0u8; 16]
        );

        // Test Case 4: AES-128-GCM with PT (60B) + AAD (20B)
        let k4 = AesKey::new(&from_hex("feffe9928665731c6d6a8f9467308308")).unwrap();
        let iv4 = from_hex("cafebabefacedbaddecaf888");
        let pt4 = from_hex(
            "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72\
             1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
        );
        let aad4 = from_hex("feedfacedeadbeeffeedfacedeadbeefabaddad2");
        let (ct4, tag4) = aes_gcm_encrypt(&k4, &iv4, &aad4, &pt4, 16).unwrap();
        assert_eq!(
            to_hex(&ct4),
            "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e\
             21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091"
        );
        assert_eq!(to_hex(&tag4), "5bc94fbc3221a5db94fae95ae7121a47");
        assert_eq!(aes_gcm_decrypt(&k4, &iv4, &aad4, &ct4, &tag4).unwrap(), pt4);

        // Test Case 6: AES-128-GCM with 60-byte (non-96-bit) IV
        let iv6 = from_hex("9313225df88406e555909c5aff5269aa6a7a9538534f7da1e4c303d2a318a728c3c0c95156809539fcf0e2429a6b525416aedbf5a0de6a57a637b39b");
        let (ct6, tag6) = aes_gcm_encrypt(&k4, &iv6, &aad4, &pt4, 16).unwrap();
        assert_eq!(
            to_hex(&ct6),
            "8ce24998625615b603a033aca13fb894be9112a5c3a211a8ba262a3cca7e2ca7\
             01e4a9a4fba43c90ccdcb281d48c7c6fd62875d2aca417034c34aee5"
        );
        assert_eq!(to_hex(&tag6), "619cc5aefffe0bfa462af43c1699d050");
        assert_eq!(aes_gcm_decrypt(&k4, &iv6, &aad4, &ct6, &tag6).unwrap(), pt4);

        // Test Case 16: AES-256-GCM with PT + AAD
        let k16 = AesKey::new(&from_hex(
            "feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308",
        ))
        .unwrap();
        let (ct16, tag16) = aes_gcm_encrypt(&k16, &iv4, &aad4, &pt4, 16).unwrap();
        assert_eq!(
            to_hex(&ct16),
            "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa\
             8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662"
        );
        assert_eq!(to_hex(&tag16), "76fc6ece0f4e1768cddf8853bb2d551b");
        assert_eq!(
            aes_gcm_decrypt(&k16, &iv4, &aad4, &ct16, &tag16).unwrap(),
            pt4
        );

        // Tamper detection (tag, ciphertext, AAD, nonce)
        let mut bad_tag = tag16;
        bad_tag[0] ^= 0x80;
        assert_eq!(
            aes_gcm_decrypt(&k16, &iv4, &aad4, &ct16, &bad_tag),
            Err(CryptoError::AuthTagMismatch)
        );
        let mut bad_ct = ct16.clone();
        bad_ct[5] ^= 0x01;
        assert_eq!(
            aes_gcm_decrypt(&k16, &iv4, &aad4, &bad_ct, &tag16),
            Err(CryptoError::AuthTagMismatch)
        );
        let mut bad_aad = aad4.clone();
        bad_aad[0] ^= 0x01;
        assert_eq!(
            aes_gcm_decrypt(&k16, &iv4, &bad_aad, &ct16, &tag16),
            Err(CryptoError::AuthTagMismatch)
        );
        let mut bad_iv = iv4.clone();
        bad_iv[11] ^= 0x01;
        assert_eq!(
            aes_gcm_decrypt(&k16, &bad_iv, &aad4, &ct16, &tag16),
            Err(CryptoError::AuthTagMismatch)
        );
    }
}
