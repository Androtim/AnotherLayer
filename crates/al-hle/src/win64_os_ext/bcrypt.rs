//! Pure-Rust Windows CNG (`bcrypt.dll`) CSPRNG, FIPS 180-4 SHA-1/256/384/512,
//! RFC 2104 HMAC, RFC 8018 PBKDF2, and FIPS 197 AES-CBC / SP 800-38D AES-GCM primitives.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/bcrypt/
// Spec: https://csrc.nist.gov/pubs/fips/180-4/upd1/final

#[path = "bcrypt_crypto.rs"]
pub mod bcrypt_crypto;

use super::{
    default_os_ext, read_wstr_bounded, NTSTATUS_BUFFER_TOO_SMALL, NTSTATUS_INVALID_HANDLE,
    NTSTATUS_INVALID_PARAMETER, NTSTATUS_NOT_FOUND, NTSTATUS_NOT_IMPLEMENTED,
    NTSTATUS_NOT_SUPPORTED, NTSTATUS_SUCCESS, NTSTATUS_UNSUCCESSFUL,
};
use crate::bcrypt_crypt32::{
    aes_cfb_decrypt, aes_cfb_encrypt, decode_key_data_blob, encode_key_data_blob, HmacMd5, Md5,
    MD5_DIGEST_LEN,
};
use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue,
};
use bcrypt_crypto::{
    aes_cbc_decrypt, aes_cbc_encrypt, aes_ecb_decrypt, aes_ecb_encrypt, aes_gcm_decrypt,
    aes_gcm_encrypt, padded_cipher_len, pbkdf2_hmac, AesKey, CryptoError, HmacSha1, HmacSha256,
    HmacSha384, HmacSha512, Sha384, Sha512, AES_BLOCK_LEN, SHA384_DIGEST_LEN, SHA512_BLOCK_LEN,
    SHA512_DIGEST_LEN,
};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const BCRYPT_DLL: &str = "bcrypt.dll";
const BCRYPTPRIMITIVES_DLL: &str = "bcryptprimitives.dll";

/// Flag for `BCryptOpenAlgorithmProvider` to open an HMAC-capable hash provider.
pub const BCRYPT_ALG_HANDLE_HMAC_FLAG: u32 = 0x0000_0008;
/// Flag for `BCryptGenRandom` to use the system-preferred CSPRNG (`hAlgorithm == NULL`).
pub const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
/// Flag for `BCryptCreateHash` / `BCryptOpenAlgorithmProvider` to allow reusing the hash handle.
pub const BCRYPT_HASH_REUSABLE_FLAG: u32 = 0x0000_0020;
/// Flag for `BCryptEncrypt` / `BCryptDecrypt` to apply/verify PKCS#7 block padding.
pub const BCRYPT_BLOCK_PADDING: u32 = 0x0000_0001;
/// Structure version for `BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO`.
pub const BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO_VERSION: u32 = 1;

/// NTSTATUS code returned when PKCS#7 padding validation fails.
pub const NTSTATUS_DATA_ERROR: i32 = 0xC000_003Eu32 as i32;
/// NTSTATUS code returned when AEAD (AES-GCM) authentication tag verification fails.
pub const NTSTATUS_AUTH_TAG_MISMATCH: i32 = 0xC000_A002u32 as i32;

const MAX_BCRYPT_RANDOM_BYTES: usize = 64 * 1024 * 1024;
const SHA256_DIGEST_LEN: usize = 32;
const SHA1_DIGEST_LEN: usize = 20;
const HASH_BLOCK_LEN: usize = 64;
const HASH_OBJECT_LEN: u32 = 256;
const KEY_OBJECT_LEN: u32 = 256;

/// Win64 `BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO` ABI struct used by AES-GCM.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BcryptAuthenticatedCipherModeInfo {
    pub cb_size: u32,
    pub dw_info_version: u32,
    pub pb_nonce: *mut u8,
    pub cb_nonce: u32,
    pub pb_auth_data: *mut u8,
    pub cb_auth_data: u32,
    pub pb_tag: *mut u8,
    pub cb_tag: u32,
    pub pb_mac_context: *mut u8,
    pub cb_mac_context: u32,
    pub cb_aad: u32,
    pub cb_data: u64,
    pub dw_flags: u32,
}

const _: () = assert!(std::mem::size_of::<BcryptAuthenticatedCipherModeInfo>() == 88);

/// Supported CNG symmetric cipher chaining modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AesChainingMode {
    Cbc,
    Gcm,
    Ecb,
    Cfb,
}

impl AesChainingMode {
    fn from_mode_id(name: &str) -> Option<Self> {
        let trimmed = name.trim_end_matches('\0').trim();
        if trimmed.eq_ignore_ascii_case("ChainingModeCBC") {
            Some(Self::Cbc)
        } else if trimmed.eq_ignore_ascii_case("ChainingModeGCM") {
            Some(Self::Gcm)
        } else if trimmed.eq_ignore_ascii_case("ChainingModeECB") {
            Some(Self::Ecb)
        } else if trimmed.eq_ignore_ascii_case("ChainingModeCFB") {
            Some(Self::Cfb)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cbc => "ChainingModeCBC",
            Self::Gcm => "ChainingModeGCM",
            Self::Ecb => "ChainingModeECB",
            Self::Cfb => "ChainingModeCFB",
        }
    }
}

/// Supported CNG algorithm classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BcryptAlgKind {
    Sha256,
    Sha384,
    Sha512,
    Sha1,
    Md5,
    Rng,
    Aes,
}

impl BcryptAlgKind {
    fn from_alg_id(name: &str) -> Option<Self> {
        let upper = name.trim().to_ascii_uppercase();
        match upper.as_str() {
            "SHA256" => Some(Self::Sha256),
            "SHA384" => Some(Self::Sha384),
            "SHA512" => Some(Self::Sha512),
            "SHA1" => Some(Self::Sha1),
            "MD5" => Some(Self::Md5),
            "RNG" => Some(Self::Rng),
            "AES" => Some(Self::Aes),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sha256 => "SHA256",
            Self::Sha384 => "SHA384",
            Self::Sha512 => "SHA512",
            Self::Sha1 => "SHA1",
            Self::Md5 => "MD5",
            Self::Rng => "RNG",
            Self::Aes => "AES",
        }
    }

    #[must_use]
    pub const fn is_hash(self) -> bool {
        matches!(
            self,
            Self::Sha256 | Self::Sha384 | Self::Sha512 | Self::Sha1 | Self::Md5
        )
    }

    #[must_use]
    pub const fn digest_len(self) -> Option<u32> {
        match self {
            Self::Sha256 => Some(SHA256_DIGEST_LEN as u32),
            Self::Sha384 => Some(SHA384_DIGEST_LEN as u32),
            Self::Sha512 => Some(SHA512_DIGEST_LEN as u32),
            Self::Sha1 => Some(SHA1_DIGEST_LEN as u32),
            Self::Md5 => Some(MD5_DIGEST_LEN as u32),
            Self::Rng | Self::Aes => None,
        }
    }

    #[must_use]
    pub const fn hash_block_len(self) -> Option<u32> {
        match self {
            Self::Sha256 | Self::Sha1 | Self::Md5 => Some(HASH_BLOCK_LEN as u32),
            Self::Sha384 | Self::Sha512 => Some(SHA512_BLOCK_LEN as u32),
            Self::Rng | Self::Aes => None,
        }
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 incremental hasher.
#[derive(Debug, Clone)]
pub struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    block_len: usize,
    total_bytes: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    const H0: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    /// Initializes a fresh SHA-256 context.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Self::H0,
            block: [0u8; 64],
            block_len: 0,
            total_bytes: 0,
        }
    }

    /// Feeds arbitrary bytes into the SHA-256 compression function.
    pub fn update(&mut self, mut input: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(input.len() as u64);
        if self.block_len > 0 {
            let need = HASH_BLOCK_LEN - self.block_len;
            let take = input.len().min(need);
            self.block[self.block_len..self.block_len + take].copy_from_slice(&input[..take]);
            self.block_len += take;
            input = &input[take..];
            if self.block_len == HASH_BLOCK_LEN {
                let blk = self.block;
                Self::compress(&mut self.state, &blk);
                self.block_len = 0;
            }
        }
        while input.len() >= HASH_BLOCK_LEN {
            let (chunk, rest) = input.split_at(HASH_BLOCK_LEN);
            Self::compress(&mut self.state, chunk);
            input = rest;
        }
        if !input.is_empty() {
            self.block[..input.len()].copy_from_slice(input);
            self.block_len = input.len();
        }
    }

    /// Finalizes SHA-256 padding and returns the 32-byte digest.
    #[must_use]
    pub fn finalize(mut self) -> [u8; SHA256_DIGEST_LEN] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            self.block[self.block_len..].fill(0);
            let blk = self.block;
            Self::compress(&mut self.state, &blk);
            self.block_len = 0;
        }
        self.block[self.block_len..56].fill(0);
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.block;
        Self::compress(&mut self.state, &blk);

        let mut out = [0u8; SHA256_DIGEST_LEN];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(state: &mut [u32; 8], block: &[u8]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).take(16).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (i, &wi) in w.iter().enumerate() {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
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

/// Pure-Rust FIPS 180-4 SHA-1 incremental hasher.
#[derive(Debug, Clone)]
pub struct Sha1 {
    state: [u32; 5],
    block: [u8; 64],
    block_len: usize,
    total_bytes: u64,
}

impl Default for Sha1 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha1 {
    const H0: [u32; 5] = [
        0x6745_2301,
        0xefcd_ab89,
        0x98ba_dcfe,
        0x1032_5476,
        0xc3d2_e1f0,
    ];

    /// Initializes a fresh SHA-1 context.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Self::H0,
            block: [0u8; 64],
            block_len: 0,
            total_bytes: 0,
        }
    }

    /// Feeds arbitrary bytes into the SHA-1 compression function.
    pub fn update(&mut self, mut input: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(input.len() as u64);
        if self.block_len > 0 {
            let need = HASH_BLOCK_LEN - self.block_len;
            let take = input.len().min(need);
            self.block[self.block_len..self.block_len + take].copy_from_slice(&input[..take]);
            self.block_len += take;
            input = &input[take..];
            if self.block_len == HASH_BLOCK_LEN {
                let blk = self.block;
                Self::compress(&mut self.state, &blk);
                self.block_len = 0;
            }
        }
        while input.len() >= HASH_BLOCK_LEN {
            let (chunk, rest) = input.split_at(HASH_BLOCK_LEN);
            Self::compress(&mut self.state, chunk);
            input = rest;
        }
        if !input.is_empty() {
            self.block[..input.len()].copy_from_slice(input);
            self.block_len = input.len();
        }
    }

    /// Finalizes SHA-1 padding and returns the 20-byte digest.
    #[must_use]
    pub fn finalize(mut self) -> [u8; SHA1_DIGEST_LEN] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.block[self.block_len] = 0x80;
        self.block_len += 1;
        if self.block_len > 56 {
            self.block[self.block_len..].fill(0);
            let blk = self.block;
            Self::compress(&mut self.state, &blk);
            self.block_len = 0;
        }
        self.block[self.block_len..56].fill(0);
        self.block[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.block;
        Self::compress(&mut self.state, &blk);

        let mut out = [0u8; SHA1_DIGEST_LEN];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(state: &mut [u32; 5], block: &[u8]) {
        let mut w = [0u32; 80];
        for (i, chunk) in block.chunks_exact(4).take(16).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let [mut a, mut b, mut c, mut d, mut e] = *state;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ed9_eba1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1b_bcdcu32),
                _ => (b ^ c ^ d, 0xca62_c1d6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
    }
}

#[derive(Debug, Clone, Copy)]
struct AlgEntry {
    kind: BcryptAlgKind,
    hmac: bool,
    reusable: bool,
    chaining_mode: AesChainingMode,
    cfb_block_len: u32,
}

#[derive(Debug, Clone)]
enum HashEngine {
    Sha256(Sha256),
    Sha384(Sha384),
    Sha512(Sha512),
    Sha1(Sha1),
    Md5(Md5),
    HmacSha256(HmacSha256),
    HmacSha384(HmacSha384),
    HmacSha512(HmacSha512),
    HmacSha1(HmacSha1),
    HmacMd5(HmacMd5),
}

impl HashEngine {
    fn new(alg: AlgEntry, secret: Option<&[u8]>) -> Option<Self> {
        let keyed = alg.hmac || secret.is_some();
        let key = secret.unwrap_or(&[]);
        match (alg.kind, keyed) {
            (BcryptAlgKind::Sha256, false) => Some(Self::Sha256(Sha256::new())),
            (BcryptAlgKind::Sha384, false) => Some(Self::Sha384(Sha384::new())),
            (BcryptAlgKind::Sha512, false) => Some(Self::Sha512(Sha512::new())),
            (BcryptAlgKind::Sha1, false) => Some(Self::Sha1(Sha1::new())),
            (BcryptAlgKind::Md5, false) => Some(Self::Md5(Md5::new())),
            (BcryptAlgKind::Sha256, true) => Some(Self::HmacSha256(HmacSha256::new(key))),
            (BcryptAlgKind::Sha384, true) => Some(Self::HmacSha384(HmacSha384::new(key))),
            (BcryptAlgKind::Sha512, true) => Some(Self::HmacSha512(HmacSha512::new(key))),
            (BcryptAlgKind::Sha1, true) => Some(Self::HmacSha1(HmacSha1::new(key))),
            (BcryptAlgKind::Md5, true) => Some(Self::HmacMd5(HmacMd5::new(key))),
            (BcryptAlgKind::Rng | BcryptAlgKind::Aes, _) => None,
        }
    }

    fn alg_kind(&self) -> BcryptAlgKind {
        match self {
            Self::Sha256(_) | Self::HmacSha256(_) => BcryptAlgKind::Sha256,
            Self::Sha384(_) | Self::HmacSha384(_) => BcryptAlgKind::Sha384,
            Self::Sha512(_) | Self::HmacSha512(_) => BcryptAlgKind::Sha512,
            Self::Sha1(_) | Self::HmacSha1(_) => BcryptAlgKind::Sha1,
            Self::Md5(_) | Self::HmacMd5(_) => BcryptAlgKind::Md5,
        }
    }

    fn update(&mut self, data: &[u8]) {
        match self {
            Self::Sha256(h) => h.update(data),
            Self::Sha384(h) => h.update(data),
            Self::Sha512(h) => h.update(data),
            Self::Sha1(h) => h.update(data),
            Self::Md5(h) => h.update(data),
            Self::HmacSha256(h) => h.update(data),
            Self::HmacSha384(h) => h.update(data),
            Self::HmacSha512(h) => h.update(data),
            Self::HmacSha1(h) => h.update(data),
            Self::HmacMd5(h) => h.update(data),
        }
    }

    fn finish(&mut self, reusable: bool) -> Vec<u8> {
        match self {
            Self::Sha256(h) => {
                let digest = h.clone().finalize().to_vec();
                if reusable {
                    *h = Sha256::new();
                }
                digest
            }
            Self::Sha384(h) => {
                let digest = h.clone().finalize().to_vec();
                if reusable {
                    *h = Sha384::new();
                }
                digest
            }
            Self::Sha512(h) => {
                let digest = h.clone().finalize().to_vec();
                if reusable {
                    *h = Sha512::new();
                }
                digest
            }
            Self::Sha1(h) => {
                let digest = h.clone().finalize().to_vec();
                if reusable {
                    *h = Sha1::new();
                }
                digest
            }
            Self::Md5(h) => {
                let digest = h.clone().finalize().to_vec();
                if reusable {
                    *h = Md5::new();
                }
                digest
            }
            Self::HmacSha256(h) => {
                let digest = h.clone().finalize().to_vec();
                if reusable {
                    h.reset();
                }
                digest
            }
            Self::HmacSha384(h) => {
                let digest = h.clone().finalize().to_vec();
                if reusable {
                    h.reset();
                }
                digest
            }
            Self::HmacSha512(h) => {
                let digest = h.clone().finalize().to_vec();
                if reusable {
                    h.reset();
                }
                digest
            }
            Self::HmacSha1(h) => {
                let digest = h.clone().finalize().to_vec();
                if reusable {
                    h.reset();
                }
                digest
            }
            Self::HmacMd5(h) => {
                let digest = h.clone().finalize().to_vec();
                if reusable {
                    h.reset();
                }
                digest
            }
        }
    }
}

#[derive(Debug, Clone)]
struct HashEntry {
    engine: HashEngine,
    reusable: bool,
    finished: bool,
}

#[derive(Debug, Clone)]
struct KeyEntry {
    key: AesKey,
    raw_key: Vec<u8>,
    chaining_mode: AesChainingMode,
    cfb_block_len: u32,
}

impl Drop for KeyEntry {
    fn drop(&mut self) {
        self.raw_key.fill(0);
        std::hint::black_box(&self.raw_key);
    }
}

#[derive(Debug, Clone, Copy)]
enum PropertyTarget {
    Algorithm(AlgEntry),
    Hash(BcryptAlgKind),
    Key {
        chaining_mode: AesChainingMode,
        key_bits: u32,
        cfb_block_len: u32,
    },
}

fn encode_utf16_z(s: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity((s.len() + 1) * 2);
    for unit in s.encode_utf16().chain(std::iter::once(0)) {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    bytes
}

fn encode_u32_triple(a: u32, b: u32, c: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(12);
    bytes.extend_from_slice(&a.to_le_bytes());
    bytes.extend_from_slice(&b.to_le_bytes());
    bytes.extend_from_slice(&c.to_le_bytes());
    bytes
}

fn map_crypto_err(err: CryptoError) -> i32 {
    match err {
        CryptoError::InvalidPadding => NTSTATUS_DATA_ERROR,
        CryptoError::AuthTagMismatch => NTSTATUS_AUTH_TAG_MISMATCH,
        CryptoError::InvalidKeyLength
        | CryptoError::InvalidInputLength
        | CryptoError::InvalidNonceLength
        | CryptoError::InvalidTagLength
        | CryptoError::InvalidParameter => NTSTATUS_INVALID_PARAMETER,
    }
}

/// Parameters for [`BcryptStore::cipher_gcm`].
#[derive(Debug, Clone, Copy)]
pub struct GcmCipherRequest<'a> {
    pub is_encrypt: bool,
    pub nonce: &'a [u8],
    pub aad: &'a [u8],
    pub input: &'a [u8],
    pub tag_len_or_expected: Result<usize, &'a [u8]>,
}

/// Parameters for [`BcryptStore::derive_key_pbkdf2`].
#[derive(Debug, Clone, Copy)]
pub struct Pbkdf2Params<'a> {
    pub password: &'a [u8],
    pub salt: &'a [u8],
    pub iterations: u64,
    pub derived_len: usize,
    pub flags: u32,
}

/// Thread-safe per-instance CNG (`bcrypt.dll`) provider, hash, and symmetric key state.
#[derive(Debug)]
pub struct BcryptStore {
    next_handle: AtomicU64,
    algorithms: Mutex<BTreeMap<u64, AlgEntry>>,
    hashes: Mutex<BTreeMap<u64, HashEntry>>,
    keys: Mutex<BTreeMap<u64, KeyEntry>>,
}

impl Default for BcryptStore {
    fn default() -> Self {
        Self::new()
    }
}

impl BcryptStore {
    /// Creates an isolated CNG algorithm, hash, and symmetric key handle store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_handle: AtomicU64::new(0x4243_0000_0000_0001),
            algorithms: Mutex::new(BTreeMap::new()),
            hashes: Mutex::new(BTreeMap::new()),
            keys: Mutex::new(BTreeMap::new()),
        }
    }

    /// Returns counts of currently open `(algorithms, hashes)` for leak checks.
    #[must_use]
    pub fn open_counts(&self) -> (usize, usize) {
        let algs = self
            .algorithms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        let hashes = self
            .hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        (algs, hashes)
    }

    /// Returns count of currently open symmetric key handles for leak checks.
    #[must_use]
    pub fn open_key_count(&self) -> usize {
        self.keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Opens an algorithm provider (`SHA256`, `SHA384`, `SHA512`, `SHA1`, `RNG`, or `AES`).
    pub fn open_algorithm_provider(
        &self,
        alg_id: &str,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, i32> {
        self.open_algorithm_provider_with_flags(alg_id, 0, recorder)
    }

    /// Opens an algorithm provider with CNG flags (`BCRYPT_ALG_HANDLE_HMAC_FLAG`, `BCRYPT_HASH_REUSABLE_FLAG`).
    pub fn open_algorithm_provider_with_flags(
        &self,
        alg_id: &str,
        flags: u32,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, i32> {
        let Some(kind) = BcryptAlgKind::from_alg_id(alg_id) else {
            return Err(NTSTATUS_NOT_FOUND);
        };
        let hmac = (flags & BCRYPT_ALG_HANDLE_HMAC_FLAG) != 0;
        let reusable = (flags & BCRYPT_HASH_REUSABLE_FLAG) != 0;
        if (hmac || reusable) && !kind.is_hash() {
            return Err(NTSTATUS_NOT_SUPPORTED);
        }
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.algorithms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                AlgEntry {
                    kind,
                    hmac,
                    reusable,
                    chaining_mode: AesChainingMode::Cbc,
                    cfb_block_len: 1,
                },
            );
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                "BCryptOpenAlgorithmProvider",
                HleCallDisposition::Handled,
            );
        }
        Ok(handle)
    }

    /// Closes an algorithm provider handle.
    pub fn close_algorithm_provider(&self, handle: u64, recorder: Option<&FlightRecorder>) -> i32 {
        let removed = self
            .algorithms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&handle)
            .is_some();
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                "BCryptCloseAlgorithmProvider",
                HleCallDisposition::Handled,
            );
        }
        if removed {
            NTSTATUS_SUCCESS
        } else {
            NTSTATUS_INVALID_HANDLE
        }
    }

    fn lookup_property_target(&self, handle: u64) -> Option<PropertyTarget> {
        if let Some(&alg) = self
            .algorithms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
        {
            return Some(PropertyTarget::Algorithm(alg));
        }
        if let Some(kind) = self
            .hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .map(|h| h.engine.alg_kind())
        {
            return Some(PropertyTarget::Hash(kind));
        }
        self.keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .map(|k| PropertyTarget::Key {
                chaining_mode: k.chaining_mode,
                key_bits: k.key.key_bits(),
                cfb_block_len: k.cfb_block_len,
            })
    }

    /// Queries a CNG property (`ObjectLength`, `HashDigestLength`, `HashBlockLength`, `BlockLength`,
    /// `KeyLength`, `KeyLengths`, `AuthTagLength`, `ChainingMode`, `AlgorithmName`).
    pub fn get_property(
        &self,
        handle: u64,
        property_name: &str,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, i32> {
        let target = self
            .lookup_property_target(handle)
            .ok_or(NTSTATUS_INVALID_HANDLE)?;

        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptGetProperty", HleCallDisposition::Handled);
        }

        let alg_kind = match target {
            PropertyTarget::Algorithm(a) => a.kind,
            PropertyTarget::Hash(k) => k,
            PropertyTarget::Key { .. } => BcryptAlgKind::Aes,
        };

        match property_name {
            "ObjectLength" => match target {
                PropertyTarget::Algorithm(a) if a.kind.is_hash() => {
                    Ok(HASH_OBJECT_LEN.to_le_bytes().to_vec())
                }
                PropertyTarget::Hash(_) => Ok(HASH_OBJECT_LEN.to_le_bytes().to_vec()),
                PropertyTarget::Algorithm(a) if a.kind == BcryptAlgKind::Aes => {
                    Ok(KEY_OBJECT_LEN.to_le_bytes().to_vec())
                }
                PropertyTarget::Key { .. } => Ok(KEY_OBJECT_LEN.to_le_bytes().to_vec()),
                _ => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "HashDigestLength" => match target {
                PropertyTarget::Algorithm(a) => a
                    .kind
                    .digest_len()
                    .map(|len| len.to_le_bytes().to_vec())
                    .ok_or(NTSTATUS_NOT_SUPPORTED),
                PropertyTarget::Hash(k) => k
                    .digest_len()
                    .map(|len| len.to_le_bytes().to_vec())
                    .ok_or(NTSTATUS_NOT_SUPPORTED),
                PropertyTarget::Key { .. } => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "HashBlockLength" => match target {
                PropertyTarget::Algorithm(a) => a
                    .kind
                    .hash_block_len()
                    .map(|len| len.to_le_bytes().to_vec())
                    .ok_or(NTSTATUS_NOT_SUPPORTED),
                PropertyTarget::Hash(k) => k
                    .hash_block_len()
                    .map(|len| len.to_le_bytes().to_vec())
                    .ok_or(NTSTATUS_NOT_SUPPORTED),
                PropertyTarget::Key { .. } => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "BlockLength" => match target {
                PropertyTarget::Algorithm(a) if a.kind == BcryptAlgKind::Aes => {
                    Ok((AES_BLOCK_LEN as u32).to_le_bytes().to_vec())
                }
                PropertyTarget::Key { .. } => Ok((AES_BLOCK_LEN as u32).to_le_bytes().to_vec()),
                _ => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "MessageBlockLength" => match target {
                PropertyTarget::Algorithm(a) if a.kind == BcryptAlgKind::Aes => {
                    let len = if a.chaining_mode == AesChainingMode::Cfb {
                        a.cfb_block_len
                    } else {
                        AES_BLOCK_LEN as u32
                    };
                    Ok(len.to_le_bytes().to_vec())
                }
                PropertyTarget::Key {
                    chaining_mode,
                    cfb_block_len,
                    ..
                } => {
                    let len = if chaining_mode == AesChainingMode::Cfb {
                        cfb_block_len
                    } else {
                        AES_BLOCK_LEN as u32
                    };
                    Ok(len.to_le_bytes().to_vec())
                }
                _ => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "KeyLength" => match target {
                PropertyTarget::Key { key_bits, .. } => Ok(key_bits.to_le_bytes().to_vec()),
                PropertyTarget::Algorithm(a) if a.kind == BcryptAlgKind::Aes => {
                    Ok(128u32.to_le_bytes().to_vec())
                }
                _ => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "KeyLengths" => match target {
                PropertyTarget::Algorithm(a) if a.kind == BcryptAlgKind::Aes => {
                    Ok(encode_u32_triple(128, 256, 64))
                }
                PropertyTarget::Key { .. } => Ok(encode_u32_triple(128, 256, 64)),
                _ => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "AuthTagLength" => match target {
                PropertyTarget::Algorithm(a)
                    if a.kind == BcryptAlgKind::Aes && a.chaining_mode == AesChainingMode::Gcm =>
                {
                    Ok(encode_u32_triple(12, 16, 1))
                }
                PropertyTarget::Key {
                    chaining_mode: AesChainingMode::Gcm,
                    ..
                } => Ok(encode_u32_triple(12, 16, 1)),
                _ => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "ChainingMode" => match target {
                PropertyTarget::Algorithm(a) if a.kind == BcryptAlgKind::Aes => {
                    Ok(encode_utf16_z(a.chaining_mode.as_str()))
                }
                PropertyTarget::Key { chaining_mode, .. } => {
                    Ok(encode_utf16_z(chaining_mode.as_str()))
                }
                _ => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "AlgorithmName" => Ok(encode_utf16_z(alg_kind.as_str())),
            _ => Err(NTSTATUS_NOT_SUPPORTED),
        }
    }

    /// Updates a mutable CNG property (`ChainingMode` or `MessageBlockLength`) on an `AES`
    /// algorithm or key handle.
    pub fn set_property(
        &self,
        handle: u64,
        property_name: &str,
        value: &[u8],
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        if property_name == "MessageBlockLength" {
            if value.len() != 4 {
                return NTSTATUS_INVALID_PARAMETER;
            }
            let block_len = u32::from_le_bytes([value[0], value[1], value[2], value[3]]);
            if !(1..=AES_BLOCK_LEN as u32).contains(&block_len) {
                return NTSTATUS_INVALID_PARAMETER;
            }
            {
                let mut algs = self
                    .algorithms
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(entry) = algs.get_mut(&handle) {
                    if entry.kind != BcryptAlgKind::Aes {
                        return NTSTATUS_NOT_SUPPORTED;
                    }
                    entry.cfb_block_len = block_len;
                    if let Some(rec) = recorder {
                        rec.record_hle_call(
                            BCRYPT_DLL,
                            "BCryptSetProperty",
                            HleCallDisposition::Handled,
                        );
                    }
                    return NTSTATUS_SUCCESS;
                }
            }
            {
                let mut keys = self
                    .keys
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(entry) = keys.get_mut(&handle) {
                    entry.cfb_block_len = block_len;
                    if let Some(rec) = recorder {
                        rec.record_hle_call(
                            BCRYPT_DLL,
                            "BCryptSetProperty",
                            HleCallDisposition::Handled,
                        );
                    }
                    return NTSTATUS_SUCCESS;
                }
            }
            return NTSTATUS_INVALID_HANDLE;
        }
        if property_name != "ChainingMode" {
            let exists = self.lookup_property_target(handle).is_some();
            return if exists {
                NTSTATUS_NOT_SUPPORTED
            } else {
                NTSTATUS_INVALID_HANDLE
            };
        }
        if value.is_empty() || value.len() % 2 != 0 {
            return NTSTATUS_INVALID_PARAMETER;
        }
        let units: Vec<u16> = value
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let mode_str = String::from_utf16_lossy(&units);
        let Some(mode) = AesChainingMode::from_mode_id(&mode_str) else {
            return NTSTATUS_NOT_SUPPORTED;
        };

        {
            let mut algs = self
                .algorithms
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = algs.get_mut(&handle) {
                if entry.kind != BcryptAlgKind::Aes {
                    return NTSTATUS_NOT_SUPPORTED;
                }
                entry.chaining_mode = mode;
                if let Some(rec) = recorder {
                    rec.record_hle_call(
                        BCRYPT_DLL,
                        "BCryptSetProperty",
                        HleCallDisposition::Handled,
                    );
                }
                return NTSTATUS_SUCCESS;
            }
        }
        {
            let mut keys = self
                .keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = keys.get_mut(&handle) {
                entry.chaining_mode = mode;
                if let Some(rec) = recorder {
                    rec.record_hle_call(
                        BCRYPT_DLL,
                        "BCryptSetProperty",
                        HleCallDisposition::Handled,
                    );
                }
                return NTSTATUS_SUCCESS;
            }
        }
        if self
            .hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&handle)
        {
            return NTSTATUS_NOT_SUPPORTED;
        }
        NTSTATUS_INVALID_HANDLE
    }

    /// Creates an unkeyed hash handle for `SHA256`, `SHA384`, `SHA512`, or `SHA1`.
    pub fn create_hash(
        &self,
        alg_handle: u64,
        flags: u32,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, i32> {
        self.create_keyed_hash(alg_handle, None, flags, recorder)
    }

    /// Creates a plain or HMAC-keyed hash handle for `SHA256`, `SHA384`, `SHA512`, or `SHA1`.
    pub fn create_keyed_hash(
        &self,
        alg_handle: u64,
        secret: Option<&[u8]>,
        flags: u32,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, i32> {
        let alg = self
            .algorithms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&alg_handle)
            .copied()
            .ok_or(NTSTATUS_INVALID_HANDLE)?;
        let Some(engine) = HashEngine::new(alg, secret) else {
            return Err(NTSTATUS_NOT_SUPPORTED);
        };
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        let reusable = alg.reusable || ((flags & BCRYPT_HASH_REUSABLE_FLAG) != 0);
        self.hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                HashEntry {
                    engine,
                    reusable,
                    finished: false,
                },
            );
        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptCreateHash", HleCallDisposition::Handled);
        }
        Ok(handle)
    }

    /// Feeds input bytes into an open hash handle.
    pub fn hash_data(
        &self,
        hash_handle: u64,
        input: &[u8],
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        let mut guard = self
            .hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = guard.get_mut(&hash_handle) else {
            return NTSTATUS_INVALID_HANDLE;
        };
        if entry.finished {
            return NTSTATUS_INVALID_PARAMETER;
        }
        entry.engine.update(input);
        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptHashData", HleCallDisposition::Handled);
        }
        NTSTATUS_SUCCESS
    }

    /// Finalizes a hash handle and returns its digest bytes.
    pub fn finish_hash(
        &self,
        hash_handle: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, i32> {
        let mut guard = self
            .hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.get_mut(&hash_handle).ok_or(NTSTATUS_INVALID_HANDLE)?;
        if entry.finished {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        let digest = entry.engine.finish(entry.reusable);
        if !entry.reusable {
            entry.finished = true;
        }
        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptFinishHash", HleCallDisposition::Handled);
        }
        Ok(digest)
    }

    /// Destroys a hash handle.
    pub fn destroy_hash(&self, hash_handle: u64, recorder: Option<&FlightRecorder>) -> i32 {
        let removed = self
            .hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hash_handle)
            .is_some();
        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptDestroyHash", HleCallDisposition::Handled);
        }
        if removed {
            NTSTATUS_SUCCESS
        } else {
            NTSTATUS_INVALID_HANDLE
        }
    }

    /// Duplicates an active hash handle, cloning its running digest/HMAC state.
    pub fn duplicate_hash(
        &self,
        hash_handle: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, i32> {
        let cloned = self
            .hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hash_handle)
            .cloned()
            .ok_or(NTSTATUS_INVALID_HANDLE)?;
        let new_handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(new_handle, cloned);
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                "BCryptDuplicateHash",
                HleCallDisposition::Handled,
            );
        }
        Ok(new_handle)
    }

    /// Computes a single-shot hash or HMAC (`BCryptHash`).
    pub fn one_shot_hash(
        &self,
        alg_handle: u64,
        secret: Option<&[u8]>,
        input: &[u8],
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, i32> {
        let alg = self
            .algorithms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&alg_handle)
            .copied()
            .ok_or(NTSTATUS_INVALID_HANDLE)?;
        let mut engine = HashEngine::new(alg, secret).ok_or(NTSTATUS_NOT_SUPPORTED)?;
        engine.update(input);
        let digest = engine.finish(false);
        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptHash", HleCallDisposition::Handled);
        }
        Ok(digest)
    }

    /// Generates a symmetric AES key handle from `secret` (16, 24, or 32 bytes).
    pub fn generate_symmetric_key(
        &self,
        alg_handle: u64,
        secret: &[u8],
        flags: u32,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, i32> {
        if flags != 0 {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        let alg = self
            .algorithms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&alg_handle)
            .copied()
            .ok_or(NTSTATUS_INVALID_HANDLE)?;
        if alg.kind != BcryptAlgKind::Aes {
            return Err(NTSTATUS_NOT_SUPPORTED);
        }
        let key = AesKey::new(secret).map_err(map_crypto_err)?;
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                KeyEntry {
                    key,
                    raw_key: secret.to_vec(),
                    chaining_mode: alg.chaining_mode,
                    cfb_block_len: alg.cfb_block_len,
                },
            );
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                "BCryptGenerateSymmetricKey",
                HleCallDisposition::Handled,
            );
        }
        Ok(handle)
    }

    /// Exports a symmetric AES key as a Win32 CNG `BCRYPT_KEY_DATA_BLOB`.
    pub fn export_key_data_blob(
        &self,
        key_handle: u64,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, i32> {
        let blob = {
            let guard = self
                .keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = guard.get(&key_handle).ok_or(NTSTATUS_INVALID_HANDLE)?;
            encode_key_data_blob(&entry.raw_key)
        };
        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptExportKey", HleCallDisposition::Handled);
        }
        Ok(blob)
    }

    /// Imports a symmetric AES key from a Win32 CNG `BCRYPT_KEY_DATA_BLOB`.
    pub fn import_key_data_blob(
        &self,
        alg_handle: u64,
        blob: &[u8],
        flags: u32,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, i32> {
        if flags != 0 {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        let raw_key = decode_key_data_blob(blob).map_err(map_crypto_err)?;
        let handle = self.generate_symmetric_key(alg_handle, raw_key, 0, None)?;
        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptImportKey", HleCallDisposition::Handled);
        }
        Ok(handle)
    }

    /// Destroys a symmetric key handle.
    pub fn destroy_key(&self, key_handle: u64, recorder: Option<&FlightRecorder>) -> i32 {
        let removed = self
            .keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&key_handle)
            .is_some();
        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptDestroyKey", HleCallDisposition::Handled);
        }
        if removed {
            NTSTATUS_SUCCESS
        } else {
            NTSTATUS_INVALID_HANDLE
        }
    }

    fn key_chaining_mode(&self, key_handle: u64) -> Result<AesChainingMode, i32> {
        self.keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key_handle)
            .map(|k| k.chaining_mode)
            .ok_or(NTSTATUS_INVALID_HANDLE)
    }

    /// Encrypts or decrypts `input` in AES-CBC or AES-ECB mode, updating `iv` for CBC.
    pub fn cipher_block_mode(
        &self,
        key_handle: u64,
        is_encrypt: bool,
        input: &[u8],
        iv: &mut [u8; AES_BLOCK_LEN],
        pkcs7_padding: bool,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, i32> {
        let entry = self
            .keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key_handle)
            .cloned()
            .ok_or(NTSTATUS_INVALID_HANDLE)?;
        let out = match (entry.chaining_mode, is_encrypt) {
            (AesChainingMode::Cbc, true) => {
                aes_cbc_encrypt(&entry.key, iv, input, pkcs7_padding).map_err(map_crypto_err)?
            }
            (AesChainingMode::Cbc, false) => {
                aes_cbc_decrypt(&entry.key, iv, input, pkcs7_padding).map_err(map_crypto_err)?
            }
            (AesChainingMode::Ecb, true) => {
                aes_ecb_encrypt(&entry.key, input, pkcs7_padding).map_err(map_crypto_err)?
            }
            (AesChainingMode::Ecb, false) => {
                aes_ecb_decrypt(&entry.key, input, pkcs7_padding).map_err(map_crypto_err)?
            }
            (AesChainingMode::Cfb, true) => {
                if pkcs7_padding {
                    return Err(NTSTATUS_INVALID_PARAMETER);
                }
                aes_cfb_encrypt(&entry.key, iv, input, entry.cfb_block_len as usize)
                    .map_err(map_crypto_err)?
            }
            (AesChainingMode::Cfb, false) => {
                if pkcs7_padding {
                    return Err(NTSTATUS_INVALID_PARAMETER);
                }
                aes_cfb_decrypt(&entry.key, iv, input, entry.cfb_block_len as usize)
                    .map_err(map_crypto_err)?
            }
            (AesChainingMode::Gcm, _) => return Err(NTSTATUS_INVALID_PARAMETER),
        };
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                if is_encrypt {
                    "BCryptEncrypt"
                } else {
                    "BCryptDecrypt"
                },
                HleCallDisposition::Handled,
            );
        }
        Ok(out)
    }

    /// Encrypts or decrypts `req.input` in AES-GCM mode (`SP 800-38D`), returning `(output, tag)`.
    pub fn cipher_gcm(
        &self,
        key_handle: u64,
        req: GcmCipherRequest<'_>,
        recorder: Option<&FlightRecorder>,
    ) -> Result<(Vec<u8>, [u8; AES_BLOCK_LEN]), i32> {
        let entry = self
            .keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key_handle)
            .cloned()
            .ok_or(NTSTATUS_INVALID_HANDLE)?;
        if entry.chaining_mode != AesChainingMode::Gcm {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        let res = if req.is_encrypt {
            let tag_len = req
                .tag_len_or_expected
                .map_err(|_| NTSTATUS_INVALID_PARAMETER)?;
            aes_gcm_encrypt(&entry.key, req.nonce, req.aad, req.input, tag_len)
                .map_err(map_crypto_err)?
        } else {
            let expected_tag = req
                .tag_len_or_expected
                .err()
                .ok_or(NTSTATUS_INVALID_PARAMETER)?;
            let pt = aes_gcm_decrypt(&entry.key, req.nonce, req.aad, req.input, expected_tag)
                .map_err(map_crypto_err)?;
            (pt, [0u8; AES_BLOCK_LEN])
        };
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                if req.is_encrypt {
                    "BCryptEncrypt"
                } else {
                    "BCryptDecrypt"
                },
                HleCallDisposition::Handled,
            );
        }
        Ok(res)
    }

    /// Derives `params.derived_len` key bytes via PBKDF2-HMAC (`BCryptDeriveKeyPBKDF2`).
    pub fn derive_key_pbkdf2(
        &self,
        prf_handle: u64,
        params: Pbkdf2Params<'_>,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, i32> {
        if params.flags != 0 || params.iterations == 0 || params.derived_len == 0 {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        let alg = self
            .algorithms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&prf_handle)
            .copied()
            .ok_or(NTSTATUS_INVALID_HANDLE)?;
        if !alg.kind.is_hash() || !alg.hmac {
            return Err(NTSTATUS_INVALID_HANDLE);
        }
        let mut out = vec![0u8; params.derived_len];
        let status = match alg.kind {
            BcryptAlgKind::Sha256 => {
                pbkdf2_hmac::<Sha256>(params.password, params.salt, params.iterations, &mut out)
            }
            BcryptAlgKind::Sha384 => {
                pbkdf2_hmac::<Sha384>(params.password, params.salt, params.iterations, &mut out)
            }
            BcryptAlgKind::Sha512 => {
                pbkdf2_hmac::<Sha512>(params.password, params.salt, params.iterations, &mut out)
            }
            BcryptAlgKind::Sha1 => {
                pbkdf2_hmac::<Sha1>(params.password, params.salt, params.iterations, &mut out)
            }
            BcryptAlgKind::Md5 => {
                pbkdf2_hmac::<Md5>(params.password, params.salt, params.iterations, &mut out)
            }
            BcryptAlgKind::Rng | BcryptAlgKind::Aes => return Err(NTSTATUS_NOT_SUPPORTED),
        };
        status.map_err(map_crypto_err)?;
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                "BCryptDeriveKeyPBKDF2",
                HleCallDisposition::Handled,
            );
        }
        Ok(out)
    }

    /// Fills `buf` using the OS CSPRNG (never a weak fallback PRNG).
    pub fn gen_random(
        &self,
        alg_handle: Option<u64>,
        flags: u32,
        buf: &mut [u8],
        recorder: Option<&FlightRecorder>,
    ) -> Result<i32, i32> {
        if buf.len() > MAX_BCRYPT_RANDOM_BYTES {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        if (flags & BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0 {
            if alg_handle.is_some_and(|h| h != 0) {
                return Err(NTSTATUS_INVALID_PARAMETER);
            }
        } else {
            let Some(h) = alg_handle.filter(|&h| h != 0) else {
                return Err(NTSTATUS_INVALID_HANDLE);
            };
            let alg = self
                .algorithms
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&h)
                .copied();
            if alg.map(|a| a.kind) != Some(BcryptAlgKind::Rng) {
                return Err(NTSTATUS_INVALID_HANDLE);
            }
        }

        let source = fill_os_csprng(buf).map_err(|_| NTSTATUS_UNSUCCESSFUL)?;
        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptGenRandom", HleCallDisposition::Handled);
            let mut fields = BTreeMap::new();
            fields.insert(
                "len_bytes".to_owned(),
                TelemetryValue::U64(buf.len() as u64),
            );
            fields.insert("source".to_owned(), TelemetryValue::Str(source.to_owned()));
            rec.emit_event(
                SubsystemDomain::Hle,
                "hle.win64_os_ext.bcrypt_gen_random",
                None,
                format!("BCryptGenRandom({} B) via {source}", buf.len()),
                fields,
            );
        }
        Ok(NTSTATUS_SUCCESS)
    }
}

/// Fills `buf` strictly from the host OS CSPRNG (Windows system `bcrypt.dll` / Linux `getrandom`
/// syscall + `/dev/urandom`). Never falls back to a weak non-cryptographic PRNG.
pub fn fill_os_csprng(buf: &mut [u8]) -> Result<&'static str, AlError> {
    if buf.is_empty() {
        return Ok("empty");
    }

    #[cfg(target_os = "windows")]
    {
        if try_windows_system_csprng(buf) {
            return Ok("windows_bcrypt");
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        if try_linux_x86_64_getrandom(buf) {
            return Ok("linux_getrandom");
        }
    }

    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            if f.read_exact(buf).is_ok() {
                return Ok("unix_urandom");
            }
        }
    }

    Err(AlError::new(
        ErrorKind::Unsupported,
        "hle::win64_os_ext::bcrypt",
        "OS CSPRNG source unavailable",
    ))
}

#[cfg(target_os = "windows")]
fn try_windows_system_csprng(buf: &mut [u8]) -> bool {
    use core::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *mut c_void;
    }

    unsafe {
        let bcrypt_mod = LoadLibraryA(c"bcrypt.dll".as_ptr().cast::<u8>());
        if bcrypt_mod.is_null() {
            return false;
        }
        let fn_addr = GetProcAddress(bcrypt_mod, c"BCryptGenRandom".as_ptr().cast::<u8>());
        if fn_addr.is_null() {
            return false;
        }
        let func: unsafe extern "system" fn(*mut c_void, *mut u8, u32, u32) -> i32 =
            std::mem::transmute(fn_addr);
        for chunk in buf.chunks_mut(u32::MAX as usize) {
            let len = chunk.len() as u32;
            if func(
                core::ptr::null_mut(),
                chunk.as_mut_ptr(),
                len,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            ) != 0
            {
                return false;
            }
        }
        true
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn try_linux_x86_64_getrandom(buf: &mut [u8]) -> bool {
    const SYS_GETRANDOM: usize = 318;
    const EINTR: isize = -4;
    let mut offset = 0usize;
    while offset < buf.len() {
        let ptr = unsafe { buf.as_mut_ptr().add(offset) };
        let rem = buf.len() - offset;
        let ret: isize;
        // SAFETY: Linux x86_64 `SYS_getrandom(318)` writes at most `rem` random bytes to `ptr`.
        unsafe {
            core::arch::asm!(
                "syscall",
                inlateout("rax") SYS_GETRANDOM => ret,
                in("rdi") ptr,
                in("rsi") rem,
                in("rdx") 0usize,
                out("rcx") _,
                out("r11") _,
                options(nostack),
            );
        }
        if ret == EINTR {
            continue;
        }
        if ret <= 0 {
            return false;
        }
        offset += ret as usize;
    }
    true
}

// ---- Win64 ABI Exports ----

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= 0x10000
}

unsafe fn read_guest_bytes(ptr: *const u8, len: u32) -> Result<Vec<u8>, i32> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if !is_valid_guest_ptr(ptr) {
        return Err(NTSTATUS_INVALID_PARAMETER);
    }
    Ok(unsafe { std::slice::from_raw_parts(ptr, len as usize) }.to_vec())
}

win64_abi_fn!(hle_bcrypt_gen_random(
    h_algorithm: *mut c_void,
    pb_buffer: *mut u8,
    cb_buffer: u32,
    dw_flags: u32,
) -> i32 {
    if !is_valid_guest_ptr(pb_buffer) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let slice = unsafe { std::slice::from_raw_parts_mut(pb_buffer, cb_buffer as usize) };
    let alg = (!h_algorithm.is_null()).then_some(h_algorithm as usize as u64);
    let ctx = default_os_ext();
    match ctx.bcrypt.gen_random(alg, dw_flags, slice, ctx.recorder()) {
        Ok(st) => st,
        Err(st) => st,
    }
});

win64_abi_fn!(hle_bcrypt_open_algorithm_provider(
    ph_algorithm: *mut *mut c_void,
    psz_alg_id: *const u16,
    _psz_implementation: *const u16,
    dw_flags: u32,
) -> i32 {
    if !is_valid_guest_ptr(ph_algorithm) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { *ph_algorithm = std::ptr::null_mut() };
    let Some(alg_id) = (unsafe { read_wstr_bounded(psz_alg_id, 256) }) else {
        return NTSTATUS_INVALID_PARAMETER;
    };
    let ctx = default_os_ext();
    match ctx
        .bcrypt
        .open_algorithm_provider_with_flags(&alg_id, dw_flags, ctx.recorder())
    {
        Ok(h) => {
            unsafe { *ph_algorithm = h as usize as *mut c_void };
            NTSTATUS_SUCCESS
        }
        Err(e) => e,
    }
});

win64_abi_fn!(hle_bcrypt_close_algorithm_provider(
    h_algorithm: *mut c_void,
    _dw_flags: u32,
) -> i32 {
    if h_algorithm.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    let ctx = default_os_ext();
    ctx.bcrypt
        .close_algorithm_provider(h_algorithm as usize as u64, ctx.recorder())
});

win64_abi_fn!(hle_bcrypt_get_property(
    h_object: *mut c_void,
    psz_property: *const u16,
    pb_output: *mut u8,
    cb_output: u32,
    pcb_result: *mut u32,
    _dw_flags: u32,
) -> i32 {
    if h_object.is_null() || !is_valid_guest_ptr(pcb_result) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let Some(prop) = (unsafe { read_wstr_bounded(psz_property, 256) }) else {
        return NTSTATUS_INVALID_PARAMETER;
    };
    let ctx = default_os_ext();
    let bytes = match ctx
        .bcrypt
        .get_property(h_object as usize as u64, &prop, ctx.recorder())
    {
        Ok(v) => v,
        Err(e) => return e,
    };
    let needed = bytes.len() as u32;
    unsafe { *pcb_result = needed };
    if pb_output.is_null() {
        return NTSTATUS_SUCCESS;
    }
    if !is_valid_guest_ptr(pb_output) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    if cb_output < needed {
        return NTSTATUS_BUFFER_TOO_SMALL;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), pb_output, bytes.len());
    }
    NTSTATUS_SUCCESS
});

win64_abi_fn!(hle_bcrypt_set_property(
    h_object: *mut c_void,
    psz_property: *const u16,
    pb_input: *const u8,
    cb_input: u32,
    dw_flags: u32,
) -> i32 {
    if h_object.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if dw_flags != 0 || cb_input == 0 || !is_valid_guest_ptr(pb_input) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let Some(prop) = (unsafe { read_wstr_bounded(psz_property, 256) }) else {
        return NTSTATUS_INVALID_PARAMETER;
    };
    let value = unsafe { std::slice::from_raw_parts(pb_input, cb_input as usize) };
    let ctx = default_os_ext();
    ctx.bcrypt
        .set_property(h_object as usize as u64, &prop, value, ctx.recorder())
});

win64_abi_fn!(hle_bcrypt_create_hash(
    h_algorithm: *mut c_void,
    ph_hash: *mut *mut c_void,
    pb_hash_object: *mut u8,
    cb_hash_object: u32,
    pb_secret: *const u8,
    cb_secret: u32,
    dw_flags: u32,
) -> i32 {
    if !is_valid_guest_ptr(ph_hash) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { *ph_hash = std::ptr::null_mut() };
    if h_algorithm.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if cb_secret > 0 && !is_valid_guest_ptr(pb_secret) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    if !pb_secret.is_null() && !is_valid_guest_ptr(pb_secret) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let secret_buf: Option<Vec<u8>> = if pb_secret.is_null() {
        None
    } else if cb_secret == 0 {
        Some(Vec::new())
    } else {
        Some(unsafe { std::slice::from_raw_parts(pb_secret, cb_secret as usize) }.to_vec())
    };
    if !pb_hash_object.is_null() {
        if !is_valid_guest_ptr(pb_hash_object) {
            return NTSTATUS_INVALID_PARAMETER;
        }
        if cb_hash_object < HASH_OBJECT_LEN {
            return NTSTATUS_BUFFER_TOO_SMALL;
        }
    }
    let ctx = default_os_ext();
    match ctx.bcrypt.create_keyed_hash(
        h_algorithm as usize as u64,
        secret_buf.as_deref(),
        dw_flags,
        ctx.recorder(),
    ) {
        Ok(h) => {
            if !pb_hash_object.is_null() {
                unsafe {
                    std::ptr::write_bytes(pb_hash_object, 0, HASH_OBJECT_LEN as usize);
                    std::ptr::copy_nonoverlapping(h.to_le_bytes().as_ptr(), pb_hash_object, 8);
                }
            }
            unsafe { *ph_hash = h as usize as *mut c_void };
            NTSTATUS_SUCCESS
        }
        Err(e) => e,
    }
});

win64_abi_fn!(hle_bcrypt_hash_data(
    h_hash: *mut c_void,
    pb_input: *const u8,
    cb_input: u32,
    _dw_flags: u32,
) -> i32 {
    if h_hash.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if cb_input > 0 && !is_valid_guest_ptr(pb_input) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let slice = if cb_input == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(pb_input, cb_input as usize) }
    };
    let ctx = default_os_ext();
    ctx.bcrypt
        .hash_data(h_hash as usize as u64, slice, ctx.recorder())
});

win64_abi_fn!(hle_bcrypt_finish_hash(
    h_hash: *mut c_void,
    pb_output: *mut u8,
    cb_output: u32,
    _dw_flags: u32,
) -> i32 {
    if h_hash.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if !is_valid_guest_ptr(pb_output) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let ctx = default_os_ext();
    let hash_id = h_hash as usize as u64;
    let digest_len = match ctx.bcrypt.get_property(hash_id, "HashDigestLength", None) {
        Ok(b) if b.len() == 4 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        Ok(_) => return NTSTATUS_UNSUCCESSFUL,
        Err(e) => return e,
    };
    if cb_output < digest_len {
        return NTSTATUS_BUFFER_TOO_SMALL;
    }
    let digest = match ctx.bcrypt.finish_hash(hash_id, ctx.recorder()) {
        Ok(d) => d,
        Err(e) => return e,
    };
    unsafe {
        std::ptr::copy_nonoverlapping(digest.as_ptr(), pb_output, digest.len());
    }
    NTSTATUS_SUCCESS
});

win64_abi_fn!(hle_bcrypt_destroy_hash(h_hash: *mut c_void) -> i32 {
    if h_hash.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    let ctx = default_os_ext();
    ctx.bcrypt
        .destroy_hash(h_hash as usize as u64, ctx.recorder())
});

win64_abi_fn!(hle_bcrypt_generate_symmetric_key(
    h_algorithm: *mut c_void,
    ph_key: *mut *mut c_void,
    pb_key_object: *mut u8,
    cb_key_object: u32,
    pb_secret: *const u8,
    cb_secret: u32,
    dw_flags: u32,
) -> i32 {
    if !is_valid_guest_ptr(ph_key) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { *ph_key = std::ptr::null_mut() };
    if h_algorithm.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if cb_secret == 0 || !is_valid_guest_ptr(pb_secret) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    if !pb_key_object.is_null() {
        if !is_valid_guest_ptr(pb_key_object) {
            return NTSTATUS_INVALID_PARAMETER;
        }
        if cb_key_object < KEY_OBJECT_LEN {
            return NTSTATUS_BUFFER_TOO_SMALL;
        }
    }
    let secret = unsafe { std::slice::from_raw_parts(pb_secret, cb_secret as usize) };
    let ctx = default_os_ext();
    match ctx.bcrypt.generate_symmetric_key(
        h_algorithm as usize as u64,
        secret,
        dw_flags,
        ctx.recorder(),
    ) {
        Ok(h) => {
            if !pb_key_object.is_null() {
                unsafe {
                    std::ptr::write_bytes(pb_key_object, 0, KEY_OBJECT_LEN as usize);
                    std::ptr::copy_nonoverlapping(h.to_le_bytes().as_ptr(), pb_key_object, 8);
                }
            }
            unsafe { *ph_key = h as usize as *mut c_void };
            NTSTATUS_SUCCESS
        }
        Err(e) => e,
    }
});

win64_abi_fn!(hle_bcrypt_destroy_key(h_key: *mut c_void) -> i32 {
    if h_key.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    let ctx = default_os_ext();
    ctx.bcrypt.destroy_key(h_key as usize as u64, ctx.recorder())
});

#[allow(clippy::too_many_arguments)]
unsafe fn bcrypt_cipher_abi(
    is_encrypt: bool,
    h_key: *mut c_void,
    pb_input: *const u8,
    cb_input: u32,
    p_padding_info: *const c_void,
    pb_iv: *mut u8,
    cb_iv: u32,
    pb_output: *mut u8,
    cb_output: u32,
    pcb_result: *mut u32,
    dw_flags: u32,
) -> i32 {
    if h_key.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if !is_valid_guest_ptr(pcb_result) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { *pcb_result = 0 };
    if cb_input > 0 && !is_valid_guest_ptr(pb_input) {
        return NTSTATUS_INVALID_PARAMETER;
    }

    let ctx = default_os_ext();
    let key_id = h_key as usize as u64;
    let mode = match ctx.bcrypt.key_chaining_mode(key_id) {
        Ok(m) => m,
        Err(e) => return e,
    };

    match mode {
        AesChainingMode::Cbc | AesChainingMode::Ecb | AesChainingMode::Cfb => {
            if (dw_flags & !BCRYPT_BLOCK_PADDING) != 0 {
                return NTSTATUS_INVALID_PARAMETER;
            }
            let pkcs7 = (dw_flags & BCRYPT_BLOCK_PADDING) != 0;
            if mode == AesChainingMode::Cfb && pkcs7 {
                return NTSTATUS_INVALID_PARAMETER;
            }
            let uses_iv = matches!(mode, AesChainingMode::Cbc | AesChainingMode::Cfb);
            if uses_iv {
                if pb_iv.is_null() {
                    if cb_iv != 0 {
                        return NTSTATUS_INVALID_PARAMETER;
                    }
                } else if !is_valid_guest_ptr(pb_iv) || cb_iv != AES_BLOCK_LEN as u32 {
                    return NTSTATUS_INVALID_PARAMETER;
                }
            }
            if pb_output.is_null() {
                let needed = if mode == AesChainingMode::Cfb {
                    cb_input
                } else if is_encrypt {
                    match padded_cipher_len(cb_input as usize, pkcs7) {
                        Some(n) => n as u32,
                        None => return NTSTATUS_INVALID_PARAMETER,
                    }
                } else {
                    if cb_input % (AES_BLOCK_LEN as u32) != 0 || (pkcs7 && cb_input == 0) {
                        return NTSTATUS_INVALID_PARAMETER;
                    }
                    cb_input
                };
                unsafe { *pcb_result = needed };
                return NTSTATUS_SUCCESS;
            }
            if !is_valid_guest_ptr(pb_output) {
                return NTSTATUS_INVALID_PARAMETER;
            }
            let input_buf = match unsafe { read_guest_bytes(pb_input, cb_input) } {
                Ok(b) => b,
                Err(e) => return e,
            };
            let mut iv = [0u8; AES_BLOCK_LEN];
            if uses_iv && !pb_iv.is_null() {
                unsafe {
                    std::ptr::copy_nonoverlapping(pb_iv, iv.as_mut_ptr(), AES_BLOCK_LEN);
                }
            }
            let out = match ctx.bcrypt.cipher_block_mode(
                key_id,
                is_encrypt,
                &input_buf,
                &mut iv,
                pkcs7,
                ctx.recorder(),
            ) {
                Ok(v) => v,
                Err(e) => return e,
            };
            let needed = out.len() as u32;
            if cb_output < needed {
                unsafe { *pcb_result = needed };
                return NTSTATUS_BUFFER_TOO_SMALL;
            }
            if !out.is_empty() {
                unsafe {
                    std::ptr::copy_nonoverlapping(out.as_ptr(), pb_output, out.len());
                }
            }
            if uses_iv && !pb_iv.is_null() {
                unsafe {
                    std::ptr::copy_nonoverlapping(iv.as_ptr(), pb_iv, AES_BLOCK_LEN);
                }
            }
            unsafe { *pcb_result = needed };
            NTSTATUS_SUCCESS
        }
        AesChainingMode::Gcm => {
            if dw_flags != 0 || !is_valid_guest_ptr(p_padding_info) {
                return NTSTATUS_INVALID_PARAMETER;
            }
            let info = unsafe {
                std::ptr::read_unaligned(p_padding_info.cast::<BcryptAuthenticatedCipherModeInfo>())
            };
            if info.cb_size < 88
                || info.dw_info_version != BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO_VERSION
            {
                return NTSTATUS_INVALID_PARAMETER;
            }
            if info.dw_flags != 0 {
                return NTSTATUS_NOT_IMPLEMENTED;
            }
            if info.cb_nonce == 0 || !is_valid_guest_ptr(info.pb_nonce) {
                return NTSTATUS_INVALID_PARAMETER;
            }
            if info.cb_auth_data > 0 && !is_valid_guest_ptr(info.pb_auth_data) {
                return NTSTATUS_INVALID_PARAMETER;
            }
            if pb_output.is_null() {
                unsafe { *pcb_result = cb_input };
                return NTSTATUS_SUCCESS;
            }
            if !is_valid_guest_ptr(pb_output)
                || !is_valid_guest_ptr(info.pb_tag)
                || !matches!(info.cb_tag, 4 | 8 | 12 | 13 | 14 | 15 | 16)
            {
                return NTSTATUS_INVALID_PARAMETER;
            }
            if cb_output < cb_input {
                unsafe { *pcb_result = cb_input };
                return NTSTATUS_BUFFER_TOO_SMALL;
            }
            let input_buf = match unsafe { read_guest_bytes(pb_input, cb_input) } {
                Ok(b) => b,
                Err(e) => return e,
            };
            let nonce_buf = match unsafe { read_guest_bytes(info.pb_nonce, info.cb_nonce) } {
                Ok(b) => b,
                Err(e) => return e,
            };
            let aad_buf = match unsafe { read_guest_bytes(info.pb_auth_data, info.cb_auth_data) } {
                Ok(b) => b,
                Err(e) => return e,
            };
            let tag_buf = if is_encrypt {
                Vec::new()
            } else {
                match unsafe { read_guest_bytes(info.pb_tag, info.cb_tag) } {
                    Ok(b) => b,
                    Err(e) => return e,
                }
            };
            let tag_param = if is_encrypt {
                Ok(info.cb_tag as usize)
            } else {
                Err(tag_buf.as_slice())
            };
            let (out, tag) = match ctx.bcrypt.cipher_gcm(
                key_id,
                GcmCipherRequest {
                    is_encrypt,
                    nonce: &nonce_buf,
                    aad: &aad_buf,
                    input: &input_buf,
                    tag_len_or_expected: tag_param,
                },
                ctx.recorder(),
            ) {
                Ok(v) => v,
                Err(e) => return e,
            };
            if !out.is_empty() {
                unsafe {
                    std::ptr::copy_nonoverlapping(out.as_ptr(), pb_output, out.len());
                }
            }
            if is_encrypt {
                unsafe {
                    std::ptr::copy_nonoverlapping(tag.as_ptr(), info.pb_tag, info.cb_tag as usize);
                }
            }
            unsafe { *pcb_result = out.len() as u32 };
            NTSTATUS_SUCCESS
        }
    }
}

win64_abi_fn!(hle_bcrypt_encrypt(
    h_key: *mut c_void,
    pb_input: *const u8,
    cb_input: u32,
    p_padding_info: *const c_void,
    pb_iv: *mut u8,
    cb_iv: u32,
    pb_output: *mut u8,
    cb_output: u32,
    pcb_result: *mut u32,
    dw_flags: u32,
) -> i32 {
    unsafe {
        bcrypt_cipher_abi(
            true,
            h_key,
            pb_input,
            cb_input,
            p_padding_info,
            pb_iv,
            cb_iv,
            pb_output,
            cb_output,
            pcb_result,
            dw_flags,
        )
    }
});

win64_abi_fn!(hle_bcrypt_decrypt(
    h_key: *mut c_void,
    pb_input: *const u8,
    cb_input: u32,
    p_padding_info: *const c_void,
    pb_iv: *mut u8,
    cb_iv: u32,
    pb_output: *mut u8,
    cb_output: u32,
    pcb_result: *mut u32,
    dw_flags: u32,
) -> i32 {
    unsafe {
        bcrypt_cipher_abi(
            false,
            h_key,
            pb_input,
            cb_input,
            p_padding_info,
            pb_iv,
            cb_iv,
            pb_output,
            cb_output,
            pcb_result,
            dw_flags,
        )
    }
});

win64_abi_fn!(hle_bcrypt_derive_key_pbkdf2(
    h_prf: *mut c_void,
    pb_password: *const u8,
    cb_password: u32,
    pb_salt: *const u8,
    cb_salt: u32,
    c_iterations: u64,
    pb_derived_key: *mut u8,
    cb_derived_key: u32,
    dw_flags: u32,
) -> i32 {
    if h_prf.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if cb_derived_key == 0 || !is_valid_guest_ptr(pb_derived_key) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let password = match unsafe { read_guest_bytes(pb_password, cb_password) } {
        Ok(b) => b,
        Err(e) => return e,
    };
    let salt = match unsafe { read_guest_bytes(pb_salt, cb_salt) } {
        Ok(b) => b,
        Err(e) => return e,
    };
    let ctx = default_os_ext();
    let derived = match ctx.bcrypt.derive_key_pbkdf2(
        h_prf as usize as u64,
        Pbkdf2Params {
            password: &password,
            salt: &salt,
            iterations: c_iterations,
            derived_len: cb_derived_key as usize,
            flags: dw_flags,
        },
        ctx.recorder(),
    ) {
        Ok(d) => d,
        Err(e) => return e,
    };
    unsafe {
        std::ptr::copy_nonoverlapping(derived.as_ptr(), pb_derived_key, derived.len());
    }
    NTSTATUS_SUCCESS
});

win64_abi_fn!(hle_bcrypt_duplicate_hash(
    h_hash: *mut c_void,
    ph_new_hash: *mut *mut c_void,
    pb_hash_object: *mut u8,
    cb_hash_object: u32,
    dw_flags: u32,
) -> i32 {
    if h_hash.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if dw_flags != 0 || !is_valid_guest_ptr(ph_new_hash) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { *ph_new_hash = std::ptr::null_mut() };
    if !pb_hash_object.is_null() {
        if !is_valid_guest_ptr(pb_hash_object) {
            return NTSTATUS_INVALID_PARAMETER;
        }
        if cb_hash_object < HASH_OBJECT_LEN {
            return NTSTATUS_BUFFER_TOO_SMALL;
        }
    }
    let ctx = default_os_ext();
    match ctx
        .bcrypt
        .duplicate_hash(h_hash as usize as u64, ctx.recorder())
    {
        Ok(h) => {
            if !pb_hash_object.is_null() {
                unsafe {
                    std::ptr::write_bytes(pb_hash_object, 0, HASH_OBJECT_LEN as usize);
                    std::ptr::copy_nonoverlapping(h.to_le_bytes().as_ptr(), pb_hash_object, 8);
                }
            }
            unsafe { *ph_new_hash = h as usize as *mut c_void };
            NTSTATUS_SUCCESS
        }
        Err(e) => e,
    }
});

win64_abi_fn!(hle_bcrypt_hash(
    h_algorithm: *mut c_void,
    pb_secret: *const u8,
    cb_secret: u32,
    pb_input: *const u8,
    cb_input: u32,
    pb_output: *mut u8,
    cb_output: u32,
) -> i32 {
    if h_algorithm.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if !is_valid_guest_ptr(pb_output) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let secret = if pb_secret.is_null() {
        if cb_secret != 0 {
            return NTSTATUS_INVALID_PARAMETER;
        }
        None
    } else if cb_secret == 0 {
        if !is_valid_guest_ptr(pb_secret) {
            return NTSTATUS_INVALID_PARAMETER;
        }
        Some(Vec::new())
    } else {
        match unsafe { read_guest_bytes(pb_secret, cb_secret) } {
            Ok(b) => Some(b),
            Err(e) => return e,
        }
    };
    let input = match unsafe { read_guest_bytes(pb_input, cb_input) } {
        Ok(b) => b,
        Err(e) => return e,
    };
    let ctx = default_os_ext();
    let alg_id = h_algorithm as usize as u64;
    let dlen = match ctx.bcrypt.get_property(alg_id, "HashDigestLength", None) {
        Ok(b) if b.len() == 4 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        Ok(_) => return NTSTATUS_UNSUCCESSFUL,
        Err(e) => return e,
    };
    if cb_output < dlen {
        return NTSTATUS_BUFFER_TOO_SMALL;
    }
    let digest = match ctx
        .bcrypt
        .one_shot_hash(alg_id, secret.as_deref(), &input, ctx.recorder())
    {
        Ok(d) => d,
        Err(e) => return e,
    };
    unsafe {
        std::ptr::copy_nonoverlapping(digest.as_ptr(), pb_output, digest.len());
    }
    NTSTATUS_SUCCESS
});

win64_abi_fn!(hle_bcrypt_export_key(
    h_key: *mut c_void,
    _h_export_key: *mut c_void,
    psz_blob_type: *const u16,
    pb_output: *mut u8,
    cb_output: u32,
    pcb_result: *mut u32,
    dw_flags: u32,
) -> i32 {
    if h_key.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if dw_flags != 0 || !is_valid_guest_ptr(pcb_result) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let Some(blob_type) = (unsafe { read_wstr_bounded(psz_blob_type, 128) }) else {
        return NTSTATUS_INVALID_PARAMETER;
    };
    if !blob_type.eq_ignore_ascii_case("KeyDataBlob") {
        return NTSTATUS_NOT_SUPPORTED;
    }
    let ctx = default_os_ext();
    let blob = match ctx
        .bcrypt
        .export_key_data_blob(h_key as usize as u64, ctx.recorder())
    {
        Ok(b) => b,
        Err(e) => return e,
    };
    let needed = blob.len() as u32;
    unsafe { *pcb_result = needed };
    if pb_output.is_null() {
        return NTSTATUS_SUCCESS;
    }
    if !is_valid_guest_ptr(pb_output) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    if cb_output < needed {
        return NTSTATUS_BUFFER_TOO_SMALL;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(blob.as_ptr(), pb_output, blob.len());
    }
    NTSTATUS_SUCCESS
});

win64_abi_fn!(hle_bcrypt_import_key(
    h_algorithm: *mut c_void,
    _h_import_key: *mut c_void,
    psz_blob_type: *const u16,
    ph_key: *mut *mut c_void,
    pb_key_object: *mut u8,
    cb_key_object: u32,
    pb_input: *const u8,
    cb_input: u32,
    dw_flags: u32,
) -> i32 {
    if !is_valid_guest_ptr(ph_key) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { *ph_key = std::ptr::null_mut() };
    if h_algorithm.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    let Some(blob_type) = (unsafe { read_wstr_bounded(psz_blob_type, 128) }) else {
        return NTSTATUS_INVALID_PARAMETER;
    };
    if !blob_type.eq_ignore_ascii_case("KeyDataBlob") {
        return NTSTATUS_NOT_SUPPORTED;
    }
    if !pb_key_object.is_null() {
        if !is_valid_guest_ptr(pb_key_object) {
            return NTSTATUS_INVALID_PARAMETER;
        }
        if cb_key_object < KEY_OBJECT_LEN {
            return NTSTATUS_BUFFER_TOO_SMALL;
        }
    }
    let blob = match unsafe { read_guest_bytes(pb_input, cb_input) } {
        Ok(b) => b,
        Err(e) => return e,
    };
    let ctx = default_os_ext();
    match ctx
        .bcrypt
        .import_key_data_blob(h_algorithm as usize as u64, &blob, dw_flags, ctx.recorder())
    {
        Ok(h) => {
            if !pb_key_object.is_null() {
                unsafe {
                    std::ptr::write_bytes(pb_key_object, 0, KEY_OBJECT_LEN as usize);
                    std::ptr::copy_nonoverlapping(h.to_le_bytes().as_ptr(), pb_key_object, 8);
                }
            }
            unsafe { *ph_key = h as usize as *mut c_void };
            NTSTATUS_SUCCESS
        }
        Err(e) => e,
    }
});

win64_abi_fn!(hle_process_prng(pb_data: *mut u8, cb_data: usize) -> i32 {
    if cb_data == 0 {
        return 1;
    }
    if !is_valid_guest_ptr(pb_data) || cb_data > MAX_BCRYPT_RANDOM_BYTES {
        return 0;
    }
    let slice = unsafe { std::slice::from_raw_parts_mut(pb_data, cb_data) };
    let ok = fill_os_csprng(slice).is_ok();
    if let Some(rec) = default_os_ext().recorder() {
        rec.record_hle_call(
            BCRYPTPRIMITIVES_DLL,
            "ProcessPrng",
            HleCallDisposition::Handled,
        );
    }
    i32::from(ok)
});

pub(super) fn lookup_bcryptprimitives_export(sym: &str) -> Option<u64> {
    match sym {
        "ProcessPrng" => Some(hle_process_prng as *const () as usize as u64),
        _ => None,
    }
}

pub(super) fn lookup_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "BCryptGenRandom" => hle_bcrypt_gen_random as *const () as usize,
        "BCryptOpenAlgorithmProvider" => hle_bcrypt_open_algorithm_provider as *const () as usize,
        "BCryptCloseAlgorithmProvider" => hle_bcrypt_close_algorithm_provider as *const () as usize,
        "BCryptGetProperty" => hle_bcrypt_get_property as *const () as usize,
        "BCryptSetProperty" => hle_bcrypt_set_property as *const () as usize,
        "BCryptCreateHash" => hle_bcrypt_create_hash as *const () as usize,
        "BCryptHashData" => hle_bcrypt_hash_data as *const () as usize,
        "BCryptFinishHash" => hle_bcrypt_finish_hash as *const () as usize,
        "BCryptDestroyHash" => hle_bcrypt_destroy_hash as *const () as usize,
        "BCryptDuplicateHash" => hle_bcrypt_duplicate_hash as *const () as usize,
        "BCryptHash" => hle_bcrypt_hash as *const () as usize,
        "BCryptGenerateSymmetricKey" => hle_bcrypt_generate_symmetric_key as *const () as usize,
        "BCryptDestroyKey" => hle_bcrypt_destroy_key as *const () as usize,
        "BCryptExportKey" => hle_bcrypt_export_key as *const () as usize,
        "BCryptImportKey" => hle_bcrypt_import_key as *const () as usize,
        "BCryptEncrypt" => hle_bcrypt_encrypt as *const () as usize,
        "BCryptDecrypt" => hle_bcrypt_decrypt as *const () as usize,
        "BCryptDeriveKeyPBKDF2" => hle_bcrypt_derive_key_pbkdf2 as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
    }

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn to_hex(bytes: &[u8]) -> String {
        use std::fmt::Write;
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    fn from_hex(hex: &str) -> Vec<u8> {
        hex.as_bytes()
            .chunks_exact(2)
            .map(|p| {
                let hi = (p[0] as char).to_digit(16).unwrap() as u8;
                let lo = (p[1] as char).to_digit(16).unwrap() as u8;
                (hi << 4) | lo
            })
            .collect()
    }

    #[test]
    fn cng_abi_sha384_sha512_hmac_and_pbkdf2() {
        let open_alg: abi_fn!(fn(*mut *mut c_void, *const u16, *const u16, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptOpenAlgorithmProvider").unwrap() as usize)
        };
        let close_alg: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptCloseAlgorithmProvider").unwrap() as usize)
        };
        let get_prop: abi_fn!(fn(*mut c_void, *const u16, *mut u8, u32, *mut u32, u32) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptGetProperty").unwrap() as usize) };
        let create_hash: abi_fn!(
            fn(*mut c_void, *mut *mut c_void, *mut u8, u32, *const u8, u32, u32) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptCreateHash").unwrap() as usize) };
        let hash_data: abi_fn!(fn(*mut c_void, *const u8, u32, u32) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptHashData").unwrap() as usize) };
        let finish_hash: abi_fn!(fn(*mut c_void, *mut u8, u32, u32) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptFinishHash").unwrap() as usize) };
        let destroy_hash: abi_fn!(fn(*mut c_void) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptDestroyHash").unwrap() as usize) };
        let derive_pbkdf2: abi_fn!(
            fn(*mut c_void, *const u8, u32, *const u8, u32, u64, *mut u8, u32, u32) -> i32
        ) = unsafe {
            std::mem::transmute(lookup_export("BCryptDeriveKeyPBKDF2").unwrap() as usize)
        };

        let w_dlen = wide_z("HashDigestLength");
        let w_blen = wide_z("HashBlockLength");

        // 1. SHA-384 and SHA-512 via Win64 ABI
        for (alg, exp_dlen, exp_hex) in [
            (
                "SHA384",
                48u32,
                "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7",
            ),
            (
                "SHA512",
                64u32,
                "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f",
            ),
        ] {
            let w_alg = wide_z(alg);
            let mut h_alg = std::ptr::null_mut();
            let mut dlen = 0u32;
            let mut blen = 0u32;
            let mut res = 0u32;
            unsafe {
                assert_eq!(open_alg(&mut h_alg, w_alg.as_ptr(), std::ptr::null(), 0), 0);
                assert_eq!(get_prop(h_alg, w_dlen.as_ptr(), (&raw mut dlen).cast(), 4, &mut res, 0), 0);
                assert_eq!(dlen, exp_dlen);
                assert_eq!(get_prop(h_alg, w_blen.as_ptr(), (&raw mut blen).cast(), 4, &mut res, 0), 0);
                assert_eq!(blen, 128);

                let mut h_hash = std::ptr::null_mut();
                assert_eq!(create_hash(h_alg, &mut h_hash, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0), 0);
                assert_eq!(hash_data(h_hash, b"ab".as_ptr(), 2, 0), 0);
                assert_eq!(hash_data(h_hash, b"c".as_ptr(), 1, 0), 0);
                let mut out = vec![0u8; dlen as usize];
                assert_eq!(finish_hash(h_hash, out.as_mut_ptr(), dlen, 0), 0);
                assert_eq!(to_hex(&out), exp_hex);
                assert_eq!(destroy_hash(h_hash), 0);
                assert_eq!(close_alg(h_alg, 0), 0);
            }
        }

        // 2. HMAC-SHA256 & HMAC-SHA512 via Win64 ABI (both HMAC-flagged provider and reusable handle)
        let key_tc1 = [0x0bu8; 20];
        let key_long = [0xaau8; 131];
        for (alg, key, msg, exp_hex) in [
            (
                "SHA256",
                &key_tc1[..],
                &b"Hi There"[..],
                "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7",
            ),
            (
                "SHA512",
                &key_long[..],
                &b"Test Using Larger Than Block-Size Key - Hash Key First"[..],
                "80b24263c7c1a3ebb71493c1dd7be8b49b46d1f41b4aeec1121b013783f8f3526b56d037e05f2598bd0fd2215d6a1e5295e64f73f63f0aec8b915a985d786598",
            ),
        ] {
            let w_alg = wide_z(alg);
            let mut h_alg = std::ptr::null_mut();
            let mut dlen = 0u32;
            let mut res = 0u32;
            unsafe {
                assert_eq!(
                    open_alg(&mut h_alg, w_alg.as_ptr(), std::ptr::null(), BCRYPT_ALG_HANDLE_HMAC_FLAG),
                    0
                );
                assert_eq!(get_prop(h_alg, w_dlen.as_ptr(), (&raw mut dlen).cast(), 4, &mut res, 0), 0);
                let mut h_hash = std::ptr::null_mut();
                assert_eq!(
                    create_hash(
                        h_alg,
                        &mut h_hash,
                        std::ptr::null_mut(),
                        0,
                        key.as_ptr(),
                        key.len() as u32,
                        BCRYPT_HASH_REUSABLE_FLAG,
                    ),
                    0
                );
                assert_eq!(hash_data(h_hash, msg.as_ptr(), msg.len() as u32, 0), 0);
                let mut out1 = vec![0u8; dlen as usize];
                assert_eq!(finish_hash(h_hash, out1.as_mut_ptr(), dlen, 0), 0);
                assert_eq!(to_hex(&out1), exp_hex);

                // Verify reusable handle computes identical MAC on second pass
                assert_eq!(hash_data(h_hash, msg.as_ptr(), msg.len() as u32, 0), 0);
                let mut out2 = vec![0u8; dlen as usize];
                assert_eq!(finish_hash(h_hash, out2.as_mut_ptr(), dlen, 0), 0);
                assert_eq!(out1, out2);

                assert_eq!(destroy_hash(h_hash), 0);
                assert_eq!(close_alg(h_alg, 0), 0);
            }
        }

        // 3. Keyed BCryptCreateHash even without BCRYPT_ALG_HANDLE_HMAC_FLAG + BCryptDeriveKeyPBKDF2
        let w_sha256 = wide_z("SHA256");
        let mut h_plain = std::ptr::null_mut();
        let mut h_hmac = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                open_alg(&mut h_plain, w_sha256.as_ptr(), std::ptr::null(), 0),
                0
            );
            let mut h_keyed = std::ptr::null_mut();
            assert_eq!(
                create_hash(
                    h_plain,
                    &mut h_keyed,
                    std::ptr::null_mut(),
                    0,
                    b"Jefe".as_ptr(),
                    4,
                    0,
                ),
                0
            );
            let msg = b"what do ya want for nothing?";
            assert_eq!(hash_data(h_keyed, msg.as_ptr(), msg.len() as u32, 0), 0);
            let mut mac = [0u8; 32];
            assert_eq!(finish_hash(h_keyed, mac.as_mut_ptr(), 32, 0), 0);
            assert_eq!(
                to_hex(&mac),
                "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
            );
            assert_eq!(destroy_hash(h_keyed), 0);

            // PBKDF2 requires HMAC provider handle
            let mut dk = [0u8; 32];
            assert_ne!(
                derive_pbkdf2(
                    h_plain,
                    b"password".as_ptr(),
                    8,
                    b"salt".as_ptr(),
                    4,
                    4096,
                    dk.as_mut_ptr(),
                    32,
                    0,
                ),
                0
            );
            assert_eq!(
                open_alg(
                    &mut h_hmac,
                    w_sha256.as_ptr(),
                    std::ptr::null(),
                    BCRYPT_ALG_HANDLE_HMAC_FLAG
                ),
                0
            );
            assert_eq!(
                derive_pbkdf2(
                    h_hmac,
                    b"password".as_ptr(),
                    8,
                    b"salt".as_ptr(),
                    4,
                    4096,
                    dk.as_mut_ptr(),
                    32,
                    0,
                ),
                0
            );
            assert_eq!(
                to_hex(&dk),
                "c5e478d59288c841aa530db6845c4c8d962893a001ce4e11a4963873aa98134a"
            );
            assert_eq!(close_alg(h_plain, 0), 0);
            assert_eq!(close_alg(h_hmac, 0), 0);
        }
    }

    #[test]
    fn cng_abi_aes_cbc_and_gcm_lifecycle() {
        let open_alg: abi_fn!(fn(*mut *mut c_void, *const u16, *const u16, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptOpenAlgorithmProvider").unwrap() as usize)
        };
        let close_alg: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptCloseAlgorithmProvider").unwrap() as usize)
        };
        let get_prop: abi_fn!(fn(*mut c_void, *const u16, *mut u8, u32, *mut u32, u32) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptGetProperty").unwrap() as usize) };
        let set_prop: abi_fn!(fn(*mut c_void, *const u16, *const u8, u32, u32) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptSetProperty").unwrap() as usize) };
        let gen_key: abi_fn!(
            fn(*mut c_void, *mut *mut c_void, *mut u8, u32, *const u8, u32, u32) -> i32
        ) = unsafe {
            std::mem::transmute(lookup_export("BCryptGenerateSymmetricKey").unwrap() as usize)
        };
        let destroy_key: abi_fn!(fn(*mut c_void) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptDestroyKey").unwrap() as usize) };
        let encrypt: abi_fn!(
            fn(
                *mut c_void,
                *const u8,
                u32,
                *const c_void,
                *mut u8,
                u32,
                *mut u8,
                u32,
                *mut u32,
                u32,
            ) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptEncrypt").unwrap() as usize) };
        let decrypt: abi_fn!(
            fn(
                *mut c_void,
                *const u8,
                u32,
                *const c_void,
                *mut u8,
                u32,
                *mut u8,
                u32,
                *mut u32,
                u32,
            ) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptDecrypt").unwrap() as usize) };

        let w_aes = wide_z("AES");
        let w_chain_prop = wide_z("ChainingMode");
        let w_block_len = wide_z("BlockLength");
        let w_key_obj_len = wide_z("ObjectLength");
        let w_auth_tag_len = wide_z("AuthTagLength");
        let w_gcm = wide_z("ChainingModeGCM");

        // 1. AES-128-CBC with size query, PKCS#7 padding, in-place decrypt, and bad-padding rejection
        let mut h_aes = std::ptr::null_mut();
        let mut h_cbc_key = std::ptr::null_mut();
        let key128 = from_hex("2b7e151628aed2a6abf7158809cf4f3c");
        let iv_init: [u8; 16] = from_hex("000102030405060708090a0b0c0d0e0f")
            .try_into()
            .unwrap();
        let pt = b"AnotherLayer Pure-Rust CNG AES-CBC!";
        unsafe {
            assert_eq!(open_alg(&mut h_aes, w_aes.as_ptr(), std::ptr::null(), 0), 0);
            let mut blk_len = 0u32;
            let mut obj_len = 0u32;
            let mut res = 0u32;
            assert_eq!(
                get_prop(
                    h_aes,
                    w_block_len.as_ptr(),
                    (&raw mut blk_len).cast(),
                    4,
                    &mut res,
                    0
                ),
                0
            );
            assert_eq!(blk_len, 16);
            assert_eq!(
                get_prop(
                    h_aes,
                    w_key_obj_len.as_ptr(),
                    (&raw mut obj_len).cast(),
                    4,
                    &mut res,
                    0
                ),
                0
            );
            let mut key_obj = vec![0u8; obj_len as usize];
            assert_eq!(
                gen_key(
                    h_aes,
                    &mut h_cbc_key,
                    key_obj.as_mut_ptr(),
                    obj_len,
                    key128.as_ptr(),
                    key128.len() as u32,
                    0,
                ),
                0
            );
            let mut ct_len = 0u32;
            assert_eq!(
                encrypt(
                    h_cbc_key,
                    pt.as_ptr(),
                    pt.len() as u32,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    0,
                    &mut ct_len,
                    BCRYPT_BLOCK_PADDING,
                ),
                0
            );
            assert_eq!(ct_len, 48);
            let mut buf = vec![0u8; ct_len as usize];
            let mut iv_enc = iv_init;
            let mut written = 0u32;
            assert_eq!(
                encrypt(
                    h_cbc_key,
                    pt.as_ptr(),
                    pt.len() as u32,
                    std::ptr::null(),
                    iv_enc.as_mut_ptr(),
                    16,
                    buf.as_mut_ptr(),
                    ct_len,
                    &mut written,
                    BCRYPT_BLOCK_PADDING,
                ),
                0
            );
            assert_eq!(written, 48);
            // Verify BUFFER_TOO_SMALL reports needed size without modifying output
            let mut tiny = [0xCCu8; 8];
            let mut needed = 0u32;
            let mut iv_small = iv_init;
            assert_eq!(
                encrypt(
                    h_cbc_key,
                    pt.as_ptr(),
                    pt.len() as u32,
                    std::ptr::null(),
                    iv_small.as_mut_ptr(),
                    16,
                    tiny.as_mut_ptr(),
                    tiny.len() as u32,
                    &mut needed,
                    BCRYPT_BLOCK_PADDING,
                ),
                NTSTATUS_BUFFER_TOO_SMALL
            );
            assert_eq!(needed, 48);
            assert!(tiny.iter().all(|&b| b == 0xCC));
            assert_eq!(iv_small, iv_init);

            // In-place decrypt
            let mut iv_dec = iv_init;
            let mut pt_len = 0u32;
            let ct_copy = buf.clone();
            assert_eq!(
                decrypt(
                    h_cbc_key,
                    buf.as_ptr(),
                    written,
                    std::ptr::null(),
                    iv_dec.as_mut_ptr(),
                    16,
                    buf.as_mut_ptr(),
                    written,
                    &mut pt_len,
                    BCRYPT_BLOCK_PADDING,
                ),
                0
            );
            assert_eq!(&buf[..pt_len as usize], pt);

            // Tampered ciphertext padding must return NTSTATUS_DATA_ERROR
            let mut bad_pad_ct = ct_copy;
            let last_idx = bad_pad_ct.len() - 1;
            bad_pad_ct[last_idx] ^= 0x01;
            let mut iv_bad = iv_init;
            let mut bad_out = vec![0u8; bad_pad_ct.len()];
            assert_eq!(
                decrypt(
                    h_cbc_key,
                    bad_pad_ct.as_ptr(),
                    bad_pad_ct.len() as u32,
                    std::ptr::null(),
                    iv_bad.as_mut_ptr(),
                    16,
                    bad_out.as_mut_ptr(),
                    bad_out.len() as u32,
                    &mut pt_len,
                    BCRYPT_BLOCK_PADDING,
                ),
                NTSTATUS_DATA_ERROR
            );

            // Query KeyLength & ChainingMode properties on the key handle
            let w_key_len = wide_z("KeyLength");
            let w_key_lens = wide_z("KeyLengths");
            let mut key_bits = 0u32;
            assert_eq!(
                get_prop(
                    h_cbc_key,
                    w_key_len.as_ptr(),
                    (&raw mut key_bits).cast(),
                    4,
                    &mut res,
                    0,
                ),
                0
            );
            assert_eq!(key_bits, 128);
            let mut key_lens = [0u32; 3];
            assert_eq!(
                get_prop(
                    h_cbc_key,
                    w_key_lens.as_ptr(),
                    key_lens.as_mut_ptr().cast(),
                    12,
                    &mut res,
                    0,
                ),
                0
            );
            assert_eq!(key_lens, [128, 256, 64]);
            assert_eq!(destroy_key(h_cbc_key), 0);

            // 2. AES-256-GCM NIST SP 800-38D Test Case 16 + tamper rejection via Win64 ABI
            let gcm_bytes: Vec<u8> = w_gcm.iter().flat_map(|u| u.to_le_bytes()).collect();
            assert_eq!(
                set_prop(
                    h_aes,
                    w_chain_prop.as_ptr(),
                    gcm_bytes.as_ptr(),
                    gcm_bytes.len() as u32,
                    0
                ),
                0
            );
            let mut tag_bounds = [0u32; 3];
            assert_eq!(
                get_prop(
                    h_aes,
                    w_auth_tag_len.as_ptr(),
                    tag_bounds.as_mut_ptr().cast(),
                    12,
                    &mut res,
                    0
                ),
                0
            );
            assert_eq!(tag_bounds, [12, 16, 1]);

            let k16 = from_hex("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308");
            let mut iv16 = from_hex("cafebabefacedbaddecaf888");
            let pt16 = from_hex(
                "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72\
                 1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
            );
            let mut aad16 = from_hex("feedfacedeadbeeffeedfacedeadbeefabaddad2");
            let mut h_gcm_key = std::ptr::null_mut();
            assert_eq!(
                gen_key(
                    h_aes,
                    &mut h_gcm_key,
                    std::ptr::null_mut(),
                    0,
                    k16.as_ptr(),
                    k16.len() as u32,
                    0
                ),
                0
            );

            let info_size_query = BcryptAuthenticatedCipherModeInfo {
                cb_size: std::mem::size_of::<BcryptAuthenticatedCipherModeInfo>() as u32,
                dw_info_version: BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO_VERSION,
                pb_nonce: iv16.as_mut_ptr(),
                cb_nonce: iv16.len() as u32,
                pb_auth_data: aad16.as_mut_ptr(),
                cb_auth_data: aad16.len() as u32,
                pb_tag: std::ptr::null_mut(),
                cb_tag: 0,
                pb_mac_context: std::ptr::null_mut(),
                cb_mac_context: 0,
                cb_aad: 0,
                cb_data: 0,
                dw_flags: 0,
            };
            let mut gcm_size_res = 0u32;
            assert_eq!(
                encrypt(
                    h_gcm_key,
                    pt16.as_ptr(),
                    pt16.len() as u32,
                    (&raw const info_size_query).cast(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    0,
                    &mut gcm_size_res,
                    0,
                ),
                0
            );
            assert_eq!(gcm_size_res, pt16.len() as u32);

            let mut tag = [0u8; 16];
            let info = BcryptAuthenticatedCipherModeInfo {
                cb_size: std::mem::size_of::<BcryptAuthenticatedCipherModeInfo>() as u32,
                dw_info_version: BCRYPT_AUTHENTICATED_CIPHER_MODE_INFO_VERSION,
                pb_nonce: iv16.as_mut_ptr(),
                cb_nonce: iv16.len() as u32,
                pb_auth_data: aad16.as_mut_ptr(),
                cb_auth_data: aad16.len() as u32,
                pb_tag: tag.as_mut_ptr(),
                cb_tag: 16,
                pb_mac_context: std::ptr::null_mut(),
                cb_mac_context: 0,
                cb_aad: 0,
                cb_data: 0,
                dw_flags: 0,
            };
            let mut ct16 = vec![0u8; pt16.len()];
            let mut gcm_res = 0u32;
            assert_eq!(
                encrypt(
                    h_gcm_key,
                    pt16.as_ptr(),
                    pt16.len() as u32,
                    (&raw const info).cast(),
                    std::ptr::null_mut(),
                    0,
                    ct16.as_mut_ptr(),
                    ct16.len() as u32,
                    &mut gcm_res,
                    0,
                ),
                0
            );
            assert_eq!(
                to_hex(&ct16),
                "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa\
                 8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662"
            );
            assert_eq!(to_hex(&tag), "76fc6ece0f4e1768cddf8853bb2d551b");

            let mut out_pt = vec![0u8; ct16.len()];
            assert_eq!(
                decrypt(
                    h_gcm_key,
                    ct16.as_ptr(),
                    ct16.len() as u32,
                    (&raw const info).cast(),
                    std::ptr::null_mut(),
                    0,
                    out_pt.as_mut_ptr(),
                    out_pt.len() as u32,
                    &mut gcm_res,
                    0,
                ),
                0
            );
            assert_eq!(out_pt, pt16);

            // Tampered tag must fail with STATUS_AUTH_TAG_MISMATCH and leave output untouched
            let mut tampered_tag = tag;
            tampered_tag[0] ^= 0x01;
            let info_bad = BcryptAuthenticatedCipherModeInfo {
                pb_tag: tampered_tag.as_mut_ptr(),
                ..info
            };
            out_pt.fill(0xAA);
            assert_eq!(
                decrypt(
                    h_gcm_key,
                    ct16.as_ptr(),
                    ct16.len() as u32,
                    (&raw const info_bad).cast(),
                    std::ptr::null_mut(),
                    0,
                    out_pt.as_mut_ptr(),
                    out_pt.len() as u32,
                    &mut gcm_res,
                    0,
                ),
                NTSTATUS_AUTH_TAG_MISMATCH
            );
            assert!(out_pt.iter().all(|&b| b == 0xAA));

            // Empty plaintext + AAD-only GCM
            let mut gmac_tag = [0u8; 16];
            let mut dummy_out = [0u8; 1];
            let info_gmac = BcryptAuthenticatedCipherModeInfo {
                pb_tag: gmac_tag.as_mut_ptr(),
                ..info
            };
            assert_eq!(
                encrypt(
                    h_gcm_key,
                    std::ptr::null(),
                    0,
                    (&raw const info_gmac).cast(),
                    std::ptr::null_mut(),
                    0,
                    dummy_out.as_mut_ptr(),
                    0,
                    &mut gcm_res,
                    0,
                ),
                0
            );
            assert_eq!(gcm_res, 0);
            assert_eq!(
                decrypt(
                    h_gcm_key,
                    std::ptr::null(),
                    0,
                    (&raw const info_gmac).cast(),
                    std::ptr::null_mut(),
                    0,
                    dummy_out.as_mut_ptr(),
                    0,
                    &mut gcm_res,
                    0,
                ),
                0
            );

            assert_eq!(destroy_key(h_gcm_key), 0);
            assert_eq!(close_alg(h_aes, 0), 0);
        }

        // Verify isolated BcryptStore handle counts & import classification
        let store = BcryptStore::new();
        let a = store.open_algorithm_provider("AES", None).unwrap();
        let k = store
            .generate_symmetric_key(a, &[0u8; 16], 0, None)
            .unwrap();
        assert_eq!(store.open_counts(), (1, 0));
        assert_eq!(store.open_key_count(), 1);
        assert_eq!(store.destroy_key(k, None), NTSTATUS_SUCCESS);
        assert_eq!(store.close_algorithm_provider(a, None), NTSTATUS_SUCCESS);
        assert_eq!(store.open_counts(), (0, 0));
        assert_eq!(store.open_key_count(), 0);
        assert_eq!(
            crate::win64_os_ext::classify_win64_os_symbol("bcrypt.dll", "BCryptDeriveKeyPBKDF2"),
            Some(crate::resolver::ImportResolution::HleImplemented)
        );
        assert_eq!(
            crate::win64_os_ext::classify_win64_os_symbol("bcrypt.dll", "BCryptEncrypt"),
            Some(crate::resolver::ImportResolution::HleImplemented)
        );
    }

    #[test]
    fn cng_abi_md5_duplicate_one_shot_cfb_export_import_and_process_prng() {
        let open_alg: abi_fn!(fn(*mut *mut c_void, *const u16, *const u16, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptOpenAlgorithmProvider").unwrap() as usize)
        };
        let close_alg: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptCloseAlgorithmProvider").unwrap() as usize)
        };
        let set_prop: abi_fn!(fn(*mut c_void, *const u16, *const u8, u32, u32) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptSetProperty").unwrap() as usize) };
        let get_prop: abi_fn!(fn(*mut c_void, *const u16, *mut u8, u32, *mut u32, u32) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptGetProperty").unwrap() as usize) };
        let create_hash: abi_fn!(
            fn(*mut c_void, *mut *mut c_void, *mut u8, u32, *const u8, u32, u32) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptCreateHash").unwrap() as usize) };
        let dup_hash: abi_fn!(fn(*mut c_void, *mut *mut c_void, *mut u8, u32, u32) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptDuplicateHash").unwrap() as usize) };
        let hash_data: abi_fn!(fn(*mut c_void, *const u8, u32, u32) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptHashData").unwrap() as usize) };
        let finish_hash: abi_fn!(fn(*mut c_void, *mut u8, u32, u32) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptFinishHash").unwrap() as usize) };
        let destroy_hash: abi_fn!(fn(*mut c_void) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptDestroyHash").unwrap() as usize) };
        let one_shot: abi_fn!(
            fn(*mut c_void, *const u8, u32, *const u8, u32, *mut u8, u32) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptHash").unwrap() as usize) };
        let gen_key: abi_fn!(
            fn(*mut c_void, *mut *mut c_void, *mut u8, u32, *const u8, u32, u32) -> i32
        ) = unsafe {
            std::mem::transmute(lookup_export("BCryptGenerateSymmetricKey").unwrap() as usize)
        };
        let export_key: abi_fn!(
            fn(*mut c_void, *mut c_void, *const u16, *mut u8, u32, *mut u32, u32) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptExportKey").unwrap() as usize) };
        let import_key: abi_fn!(
            fn(
                *mut c_void,
                *mut c_void,
                *const u16,
                *mut *mut c_void,
                *mut u8,
                u32,
                *const u8,
                u32,
                u32,
            ) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptImportKey").unwrap() as usize) };
        let destroy_key: abi_fn!(fn(*mut c_void) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptDestroyKey").unwrap() as usize) };
        let encrypt: abi_fn!(
            fn(
                *mut c_void,
                *const u8,
                u32,
                *const c_void,
                *mut u8,
                u32,
                *mut u8,
                u32,
                *mut u32,
                u32,
            ) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptEncrypt").unwrap() as usize) };
        let decrypt: abi_fn!(
            fn(
                *mut c_void,
                *const u8,
                u32,
                *const c_void,
                *mut u8,
                u32,
                *mut u8,
                u32,
                *mut u32,
                u32,
            ) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptDecrypt").unwrap() as usize) };
        let process_prng: abi_fn!(fn(*mut u8, usize) -> i32) = unsafe {
            std::mem::transmute(lookup_bcryptprimitives_export("ProcessPrng").unwrap() as usize)
        };

        unsafe {
            // 1. MD5 + BCryptDuplicateHash fork + BCryptHash one-shot
            let w_md5 = wide_z("MD5");
            let mut h_md5_alg = std::ptr::null_mut();
            assert_eq!(
                open_alg(&mut h_md5_alg, w_md5.as_ptr(), std::ptr::null(), 0),
                0
            );
            let mut h1 = std::ptr::null_mut();
            assert_eq!(
                create_hash(
                    h_md5_alg,
                    &mut h1,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    0,
                    0
                ),
                0
            );
            assert_eq!(hash_data(h1, b"ab".as_ptr(), 2, 0), 0);
            let mut h2 = std::ptr::null_mut();
            assert_eq!(dup_hash(h1, &mut h2, std::ptr::null_mut(), 0, 0), 0);
            assert_eq!(hash_data(h1, b"c".as_ptr(), 1, 0), 0);
            assert_eq!(hash_data(h2, b"cdefg".as_ptr(), 5, 0), 0);
            let mut d1 = [0u8; 16];
            let mut d2 = [0u8; 16];
            assert_eq!(finish_hash(h1, d1.as_mut_ptr(), 16, 0), 0);
            assert_eq!(finish_hash(h2, d2.as_mut_ptr(), 16, 0), 0);
            assert_eq!(to_hex(&d1), "900150983cd24fb0d6963f7d28e17f72");
            assert_ne!(d1, d2);
            let mut d_oneshot = [0u8; 16];
            assert_eq!(
                one_shot(
                    h_md5_alg,
                    std::ptr::null(),
                    0,
                    b"abcdefg".as_ptr(),
                    7,
                    d_oneshot.as_mut_ptr(),
                    16
                ),
                0
            );
            assert_eq!(d2, d_oneshot);
            assert_eq!(destroy_hash(h1), 0);
            assert_eq!(destroy_hash(h2), 0);
            assert_eq!(close_alg(h_md5_alg, 0), 0);

            // 2. AES-128-CFB128 + ExportKey / ImportKey round-trip
            let w_aes = wide_z("AES");
            let w_chain = wide_z("ChainingMode");
            let w_cfb = wide_z("ChainingModeCFB");
            let w_mbl = wide_z("MessageBlockLength");
            let w_blob = wide_z("KeyDataBlob");
            let cfb_bytes: Vec<u8> = w_cfb.iter().flat_map(|u| u.to_le_bytes()).collect();
            let mut h_aes = std::ptr::null_mut();
            assert_eq!(open_alg(&mut h_aes, w_aes.as_ptr(), std::ptr::null(), 0), 0);
            assert_eq!(
                set_prop(
                    h_aes,
                    w_chain.as_ptr(),
                    cfb_bytes.as_ptr(),
                    cfb_bytes.len() as u32,
                    0
                ),
                0
            );
            let mut default_mbl = 0u32;
            let mut prop_res = 0u32;
            assert_eq!(
                get_prop(
                    h_aes,
                    w_mbl.as_ptr(),
                    (&raw mut default_mbl).cast(),
                    4,
                    &mut prop_res,
                    0
                ),
                0
            );
            assert_eq!(default_mbl, 1);
            let mbl16 = 16u32.to_le_bytes();
            assert_eq!(set_prop(h_aes, w_mbl.as_ptr(), mbl16.as_ptr(), 4, 0), 0);

            let key128 = from_hex("2b7e151628aed2a6abf7158809cf4f3c");
            let iv0: [u8; 16] = from_hex("000102030405060708090a0b0c0d0e0f")
                .try_into()
                .unwrap();
            let mut h_key = std::ptr::null_mut();
            assert_eq!(
                gen_key(
                    h_aes,
                    &mut h_key,
                    std::ptr::null_mut(),
                    0,
                    key128.as_ptr(),
                    16,
                    0
                ),
                0
            );

            // Export key data blob (two-pass sizing)
            let mut blob_len = 0u32;
            assert_eq!(
                export_key(
                    h_key,
                    std::ptr::null_mut(),
                    w_blob.as_ptr(),
                    std::ptr::null_mut(),
                    0,
                    &mut blob_len,
                    0
                ),
                0
            );
            assert_eq!(blob_len, 28);
            let mut blob = vec![0u8; blob_len as usize];
            assert_eq!(
                export_key(
                    h_key,
                    std::ptr::null_mut(),
                    w_blob.as_ptr(),
                    blob.as_mut_ptr(),
                    blob_len,
                    &mut blob_len,
                    0
                ),
                0
            );

            // Import into a second key handle and decrypt what h_key encrypted
            let mut h_key2 = std::ptr::null_mut();
            assert_eq!(
                import_key(
                    h_aes,
                    std::ptr::null_mut(),
                    w_blob.as_ptr(),
                    &mut h_key2,
                    std::ptr::null_mut(),
                    0,
                    blob.as_ptr(),
                    blob.len() as u32,
                    0
                ),
                0
            );
            let pt = b"Unaligned CFB-128 stream test payload!";
            let mut ct = vec![0u8; pt.len()];
            let mut iv_e = iv0;
            let mut out_len = 0u32;
            assert_eq!(
                encrypt(
                    h_key,
                    pt.as_ptr(),
                    pt.len() as u32,
                    std::ptr::null(),
                    iv_e.as_mut_ptr(),
                    16,
                    ct.as_mut_ptr(),
                    ct.len() as u32,
                    &mut out_len,
                    0
                ),
                0
            );
            assert_eq!(out_len as usize, pt.len());
            let mut rt = vec![0u8; ct.len()];
            let mut iv_d = iv0;
            assert_eq!(
                decrypt(
                    h_key2,
                    ct.as_ptr(),
                    ct.len() as u32,
                    std::ptr::null(),
                    iv_d.as_mut_ptr(),
                    16,
                    rt.as_mut_ptr(),
                    rt.len() as u32,
                    &mut out_len,
                    0
                ),
                0
            );
            assert_eq!(rt, pt);
            assert_eq!(destroy_key(h_key), 0);
            assert_eq!(destroy_key(h_key2), 0);
            assert_eq!(close_alg(h_aes, 0), 0);

            // 3. bcryptprimitives.dll!ProcessPrng
            let mut r1 = [0u8; 32];
            let mut r2 = [0u8; 32];
            assert_eq!(process_prng(r1.as_mut_ptr(), r1.len()), 1);
            assert_eq!(process_prng(r2.as_mut_ptr(), r2.len()), 1);
            assert_ne!(r1, [0u8; 32]);
            assert_ne!(r1, r2);
            assert_eq!(process_prng(std::ptr::null_mut(), 16), 0);
        }
    }
}
