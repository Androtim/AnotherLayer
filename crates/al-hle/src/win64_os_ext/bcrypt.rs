//! Pure-Rust Windows CNG (`bcrypt.dll`) CSPRNG, FIPS 180-4 SHA-1/256/384/512,
//! RFC 2104 HMAC, RFC 8018 PBKDF2, and FIPS 197 AES-CBC / SP 800-38D AES-GCM primitives.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/bcrypt/
// Spec: https://csrc.nist.gov/pubs/fips/180-4/upd1/final

#[path = "bcrypt_asym.rs"]
pub mod bcrypt_asym;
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
use bcrypt_asym::{
    decode_ecc_blob, derive_key_capi, ecdh_p256_shared_secret, ecdsa_p256_sign_hash,
    ecdsa_p256_verify_hash, encode_ecc_private_blob, encode_ecc_public_blob, hkdf, hkdf_expand,
    hkdf_extract, p256_generate_keypair, sp800_108_ctr_hmac, tls_p_hash, AsymError, HashAlg,
    RsaKey, BCRYPT_ECDH_PRIVATE_P256_MAGIC, BCRYPT_ECDH_PUBLIC_P256_MAGIC,
    BCRYPT_ECDSA_PRIVATE_P256_MAGIC, BCRYPT_ECDSA_PUBLIC_P256_MAGIC,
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
/// NTSTATUS code returned when cryptographic signature verification fails.
pub const NTSTATUS_INVALID_SIGNATURE: i32 = 0xC000_A000u32 as i32;

/// Padding flag for `BCryptSignHash` / `BCryptVerifySignature`: no padding.
pub const BCRYPT_PAD_NONE: u32 = 0x0000_0001;
/// Padding flag for `BCryptSignHash` / `BCryptVerifySignature`: PKCS#1 v1.5.
pub const BCRYPT_PAD_PKCS1: u32 = 0x0000_0002;
/// Padding flag for `BCryptSignHash` / `BCryptVerifySignature`: RSASSA-PSS.
pub const BCRYPT_PAD_PSS: u32 = 0x0000_0008;

/// `BCryptBufferDesc` version constant (`BCRYPTBUFFER_VERSION`).
pub const BCRYPTBUFFER_VERSION: u32 = 0;

/// CNG `BCryptBuffer` type IDs used by `BCryptDeriveKey` and `BCryptKeyDerivation`.
pub const KDF_HASH_ALGORITHM: u32 = 0x00;
pub const KDF_SECRET_PREPEND: u32 = 0x01;
pub const KDF_SECRET_APPEND: u32 = 0x02;
pub const KDF_HMAC_KEY: u32 = 0x03;
pub const KDF_TLS_PRF_LABEL: u32 = 0x04;
pub const KDF_TLS_PRF_SEED: u32 = 0x05;
pub const KDF_TLS_PRF_PROTOCOL: u32 = 0x07;
pub const KDF_LABEL: u32 = 0x0D;
pub const KDF_CONTEXT: u32 = 0x0E;
pub const KDF_SALT: u32 = 0x0F;
pub const KDF_ITERATION_COUNT: u32 = 0x10;
pub const KDF_GENERIC_PARAMETER: u32 = 0x11;
pub const KDF_HKDF_SALT: u32 = 0x13;
pub const KDF_HKDF_INFO: u32 = 0x14;

/// Win64 `BCryptBuffer` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BcryptBuffer {
    pub cb_buffer: u32,
    pub buffer_type: u32,
    pub pv_buffer: *mut c_void,
}

const _: () = assert!(std::mem::size_of::<BcryptBuffer>() == 16);

/// Win64 `BCryptBufferDesc` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BcryptBufferDesc {
    pub ul_version: u32,
    pub c_buffers: u32,
    pub p_buffers: *mut BcryptBuffer,
}

const _: () = assert!(std::mem::size_of::<BcryptBufferDesc>() == 16);

/// Win64 `BCRYPT_PKCS1_PADDING_INFO` (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BcryptPkcs1PaddingInfo {
    pub psz_alg_id: *const u16,
}

const _: () = assert!(std::mem::size_of::<BcryptPkcs1PaddingInfo>() == 8);

/// Win64 `BCRYPT_PSS_PADDING_INFO` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BcryptPssPaddingInfo {
    pub psz_alg_id: *const u16,
    pub cb_salt: u32,
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<BcryptPssPaddingInfo>() == 16);

const MAX_BCRYPT_RANDOM_BYTES: usize = 64 * 1024 * 1024;
const MAX_BCRYPT_INPUT_BYTES: usize = 64 * 1024 * 1024;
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
    EcdsaP256,
    EcdhP256,
    Ecdsa,
    Ecdh,
    Rsa,
    Hkdf,
    Sp800108CtrHmac,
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
            "ECDSA_P256" => Some(Self::EcdsaP256),
            "ECDH_P256" => Some(Self::EcdhP256),
            "ECDSA" => Some(Self::Ecdsa),
            "ECDH" => Some(Self::Ecdh),
            "RSA" => Some(Self::Rsa),
            "HKDF" => Some(Self::Hkdf),
            "SP800_108_CTR_HMAC" => Some(Self::Sp800108CtrHmac),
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
            Self::EcdsaP256 => "ECDSA_P256",
            Self::EcdhP256 => "ECDH_P256",
            Self::Ecdsa => "ECDSA",
            Self::Ecdh => "ECDH",
            Self::Rsa => "RSA",
            Self::Hkdf => "HKDF",
            Self::Sp800108CtrHmac => "SP800_108_CTR_HMAC",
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
    pub const fn is_ecdsa(self) -> bool {
        matches!(self, Self::EcdsaP256 | Self::Ecdsa)
    }

    #[must_use]
    pub const fn is_ecdh(self) -> bool {
        matches!(self, Self::EcdhP256 | Self::Ecdh)
    }

    #[must_use]
    pub const fn digest_len(self) -> Option<u32> {
        match self {
            Self::Sha256 => Some(SHA256_DIGEST_LEN as u32),
            Self::Sha384 => Some(SHA384_DIGEST_LEN as u32),
            Self::Sha512 => Some(SHA512_DIGEST_LEN as u32),
            Self::Sha1 => Some(SHA1_DIGEST_LEN as u32),
            Self::Md5 => Some(MD5_DIGEST_LEN as u32),
            _ => None,
        }
    }

    #[must_use]
    pub const fn hash_block_len(self) -> Option<u32> {
        match self {
            Self::Sha256 | Self::Sha1 | Self::Md5 => Some(HASH_BLOCK_LEN as u32),
            Self::Sha384 | Self::Sha512 => Some(SHA512_BLOCK_LEN as u32),
            _ => None,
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
    ecc_curve_p256: bool,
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
            _ => None,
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

#[derive(Debug, Clone)]
enum AsymKeyData {
    EccP256 {
        is_ecdh: bool,
        x: [u8; 32],
        y: [u8; 32],
        d: Option<[u8; 32]>,
    },
    Rsa(RsaKey),
    Hkdf {
        hash_alg: HashAlg,
        secret: Vec<u8>,
        prk: Option<Vec<u8>>,
        finalized: bool,
    },
    Sp800108 {
        hash_alg: HashAlg,
        secret: Vec<u8>,
    },
}

impl Drop for AsymKeyData {
    fn drop(&mut self) {
        match self {
            Self::EccP256 {
                d: Some(ref mut d), ..
            } => {
                d.fill(0);
                std::hint::black_box(d);
            }
            Self::Hkdf { secret, prk, .. } => {
                secret.fill(0);
                std::hint::black_box(secret);
                if let Some(ref mut p) = prk {
                    p.fill(0);
                    std::hint::black_box(p);
                }
            }
            Self::Sp800108 { secret, .. } => {
                secret.fill(0);
                std::hint::black_box(secret);
            }
            _ => {}
        }
    }
}

#[derive(Debug, Clone)]
struct AsymKeyEntry {
    alg_kind: BcryptAlgKind,
    data: AsymKeyData,
    finalized: bool,
}

#[derive(Debug, Clone)]
struct SecretEntry {
    shared_x_be: [u8; 32],
}

impl Drop for SecretEntry {
    fn drop(&mut self) {
        self.shared_x_be.fill(0);
        std::hint::black_box(&self.shared_x_be);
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
    AsymKey {
        alg_kind: BcryptAlgKind,
        key_bits: u32,
        sig_len: Option<u32>,
        hash_alg: Option<HashAlg>,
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

fn map_asym_err(err: AsymError) -> i32 {
    match err {
        AsymError::InvalidParameter => NTSTATUS_INVALID_PARAMETER,
        AsymError::InvalidSignature => NTSTATUS_INVALID_SIGNATURE,
        AsymError::InvalidKey => NTSTATUS_INVALID_PARAMETER,
        AsymError::BufferTooSmall => NTSTATUS_BUFFER_TOO_SMALL,
        AsymError::NotSupported => NTSTATUS_NOT_SUPPORTED,
        AsymError::RngFailed => NTSTATUS_UNSUCCESSFUL,
    }
}

/// Parsed RSA padding configuration for `BCryptSignHash` / `BCryptVerifySignature`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RsaPadding {
    Pkcs1(Option<HashAlg>),
    Pss { hash_alg: HashAlg, salt_len: usize },
}

/// Owned parsed parameter list from a Win64 `BCryptBufferDesc`.
#[derive(Debug, Clone, Default)]
pub struct KdfParams {
    pub hash_alg: Option<HashAlg>,
    pub secret_prepend: Option<Vec<u8>>,
    pub secret_append: Option<Vec<u8>>,
    pub hmac_key: Option<Vec<u8>>,
    pub tls_label: Option<Vec<u8>>,
    pub tls_seed: Option<Vec<u8>>,
    pub tls_protocol: Option<u32>,
    pub label: Option<Vec<u8>>,
    pub context: Option<Vec<u8>>,
    pub salt: Option<Vec<u8>>,
    pub generic: Option<Vec<u8>>,
    pub hkdf_salt: Option<Vec<u8>>,
    pub hkdf_info: Option<Vec<u8>>,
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

/// Thread-safe per-instance CNG (`bcrypt.dll`) provider, hash, key, and secret state.
#[derive(Debug)]
pub struct BcryptStore {
    next_handle: AtomicU64,
    algorithms: Mutex<BTreeMap<u64, AlgEntry>>,
    hashes: Mutex<BTreeMap<u64, HashEntry>>,
    keys: Mutex<BTreeMap<u64, KeyEntry>>,
    asym_keys: Mutex<BTreeMap<u64, AsymKeyEntry>>,
    secrets: Mutex<BTreeMap<u64, SecretEntry>>,
}

impl Default for BcryptStore {
    fn default() -> Self {
        Self::new()
    }
}

impl BcryptStore {
    /// Creates an isolated CNG algorithm, hash, key, and secret handle store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_handle: AtomicU64::new(0x4243_0000_0000_0001),
            algorithms: Mutex::new(BTreeMap::new()),
            hashes: Mutex::new(BTreeMap::new()),
            keys: Mutex::new(BTreeMap::new()),
            asym_keys: Mutex::new(BTreeMap::new()),
            secrets: Mutex::new(BTreeMap::new()),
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

    /// Returns count of currently open symmetric and asymmetric key handles for leak checks.
    #[must_use]
    pub fn open_key_count(&self) -> usize {
        let sym = self
            .keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        let asym = self
            .asym_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        sym + asym
    }

    /// Returns count of currently open ECDH secret agreement handles for leak checks.
    #[must_use]
    pub fn open_secret_count(&self) -> usize {
        self.secrets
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
                    ecc_curve_p256: true,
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
        if let Some(k) = self
            .keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
        {
            return Some(PropertyTarget::Key {
                chaining_mode: k.chaining_mode,
                key_bits: k.key.key_bits(),
                cfb_block_len: k.cfb_block_len,
            });
        }
        self.asym_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .map(|ak| {
                let (key_bits, sig_len, hash_alg) = match &ak.data {
                    AsymKeyData::EccP256 { is_ecdh, .. } => (256, (!*is_ecdh).then_some(64), None),
                    AsymKeyData::Rsa(r) => (r.bit_len, Some(r.modulus_len() as u32), None),
                    AsymKeyData::Hkdf {
                        hash_alg, secret, ..
                    } => ((secret.len() * 8) as u32, None, Some(*hash_alg)),
                    AsymKeyData::Sp800108 { hash_alg, secret } => {
                        ((secret.len() * 8) as u32, None, Some(*hash_alg))
                    }
                };
                PropertyTarget::AsymKey {
                    alg_kind: ak.alg_kind,
                    key_bits,
                    sig_len,
                    hash_alg,
                }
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
            PropertyTarget::AsymKey { alg_kind, .. } => alg_kind,
        };

        match property_name {
            "ObjectLength" => match target {
                PropertyTarget::Algorithm(a) if a.kind.is_hash() => {
                    Ok(HASH_OBJECT_LEN.to_le_bytes().to_vec())
                }
                PropertyTarget::Hash(_) => Ok(HASH_OBJECT_LEN.to_le_bytes().to_vec()),
                PropertyTarget::Algorithm(a)
                    if matches!(
                        a.kind,
                        BcryptAlgKind::Aes
                            | BcryptAlgKind::EcdsaP256
                            | BcryptAlgKind::EcdhP256
                            | BcryptAlgKind::Ecdsa
                            | BcryptAlgKind::Ecdh
                            | BcryptAlgKind::Rsa
                            | BcryptAlgKind::Hkdf
                            | BcryptAlgKind::Sp800108CtrHmac
                    ) =>
                {
                    Ok(KEY_OBJECT_LEN.to_le_bytes().to_vec())
                }
                PropertyTarget::Key { .. } | PropertyTarget::AsymKey { .. } => {
                    Ok(KEY_OBJECT_LEN.to_le_bytes().to_vec())
                }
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
                PropertyTarget::Key { .. } | PropertyTarget::AsymKey { .. } => {
                    Err(NTSTATUS_NOT_SUPPORTED)
                }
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
                PropertyTarget::Key { .. } | PropertyTarget::AsymKey { .. } => {
                    Err(NTSTATUS_NOT_SUPPORTED)
                }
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
            "KeyLength" | "KeyStrength" => match target {
                PropertyTarget::Key { key_bits, .. } => Ok(key_bits.to_le_bytes().to_vec()),
                PropertyTarget::AsymKey { key_bits, .. } => Ok(key_bits.to_le_bytes().to_vec()),
                PropertyTarget::Algorithm(a) if a.kind == BcryptAlgKind::Aes => {
                    Ok(128u32.to_le_bytes().to_vec())
                }
                PropertyTarget::Algorithm(a) if a.kind.is_ecdsa() || a.kind.is_ecdh() => {
                    Ok(256u32.to_le_bytes().to_vec())
                }
                PropertyTarget::Algorithm(a) if a.kind == BcryptAlgKind::Rsa => {
                    Ok(2048u32.to_le_bytes().to_vec())
                }
                _ => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "KeyLengths" => match target {
                PropertyTarget::Algorithm(a) if a.kind == BcryptAlgKind::Aes => {
                    Ok(encode_u32_triple(128, 256, 64))
                }
                PropertyTarget::Key { .. } => Ok(encode_u32_triple(128, 256, 64)),
                PropertyTarget::Algorithm(a) if a.kind.is_ecdsa() || a.kind.is_ecdh() => {
                    Ok(encode_u32_triple(256, 256, 0))
                }
                PropertyTarget::Algorithm(a) if a.kind == BcryptAlgKind::Rsa => {
                    Ok(encode_u32_triple(512, 4096, 64))
                }
                PropertyTarget::AsymKey {
                    alg_kind: BcryptAlgKind::Rsa,
                    ..
                } => Ok(encode_u32_triple(512, 4096, 64)),
                PropertyTarget::AsymKey { alg_kind, .. }
                    if alg_kind.is_ecdsa() || alg_kind.is_ecdh() =>
                {
                    Ok(encode_u32_triple(256, 256, 0))
                }
                _ => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "SignatureLength" => match target {
                PropertyTarget::AsymKey {
                    sig_len: Some(len), ..
                } => Ok(len.to_le_bytes().to_vec()),
                PropertyTarget::Algorithm(a) if a.kind.is_ecdsa() => {
                    Ok(64u32.to_le_bytes().to_vec())
                }
                _ => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "ECCCurveName" => match target {
                PropertyTarget::Algorithm(a) if a.kind.is_ecdsa() || a.kind.is_ecdh() => {
                    Ok(encode_utf16_z("nistP256"))
                }
                PropertyTarget::AsymKey { alg_kind, .. }
                    if alg_kind.is_ecdsa() || alg_kind.is_ecdh() =>
                {
                    Ok(encode_utf16_z("nistP256"))
                }
                _ => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "HashAlgorithm" => match target {
                PropertyTarget::AsymKey {
                    hash_alg: Some(h), ..
                } => Ok(encode_utf16_z(h.as_str())),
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
        if property_name == "ECCCurveName" {
            if value.is_empty() || value.len() % 2 != 0 {
                return NTSTATUS_INVALID_PARAMETER;
            }
            let units: Vec<u16> = value
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let curve = String::from_utf16_lossy(&units);
            let trimmed = curve.trim_end_matches('\0').trim();
            if !trimmed.eq_ignore_ascii_case("nistP256")
                && !trimmed.eq_ignore_ascii_case("secP256r1")
            {
                return NTSTATUS_NOT_SUPPORTED;
            }
            let mut algs = self
                .algorithms
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = algs.get_mut(&handle) {
                if !entry.kind.is_ecdsa() && !entry.kind.is_ecdh() {
                    return NTSTATUS_NOT_SUPPORTED;
                }
                entry.ecc_curve_p256 = true;
                if let Some(rec) = recorder {
                    rec.record_hle_call(
                        BCRYPT_DLL,
                        "BCryptSetProperty",
                        HleCallDisposition::Handled,
                    );
                }
                return NTSTATUS_SUCCESS;
            }
            return NTSTATUS_INVALID_HANDLE;
        }
        if property_name == "HashAlgorithm" {
            if value.is_empty() || value.len() % 2 != 0 {
                return NTSTATUS_INVALID_PARAMETER;
            }
            let units: Vec<u16> = value
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let alg_str = String::from_utf16_lossy(&units);
            let Some(h) = HashAlg::from_name(&alg_str) else {
                return NTSTATUS_NOT_SUPPORTED;
            };
            let mut asym = self
                .asym_keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = asym.get_mut(&handle) {
                match &mut entry.data {
                    AsymKeyData::Hkdf {
                        hash_alg,
                        finalized,
                        ..
                    } => {
                        if *finalized {
                            return NTSTATUS_INVALID_PARAMETER;
                        }
                        *hash_alg = h;
                    }
                    AsymKeyData::Sp800108 { hash_alg, .. } => {
                        *hash_alg = h;
                    }
                    _ => return NTSTATUS_NOT_SUPPORTED,
                }
                if let Some(rec) = recorder {
                    rec.record_hle_call(
                        BCRYPT_DLL,
                        "BCryptSetProperty",
                        HleCallDisposition::Handled,
                    );
                }
                return NTSTATUS_SUCCESS;
            }
            return if self.lookup_property_target(handle).is_some() {
                NTSTATUS_NOT_SUPPORTED
            } else {
                NTSTATUS_INVALID_HANDLE
            };
        }
        if property_name == "HkdfSaltAndFinalize" {
            let mut asym = self
                .asym_keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = asym.get_mut(&handle) {
                if let AsymKeyData::Hkdf {
                    hash_alg,
                    secret,
                    prk,
                    finalized,
                } = &mut entry.data
                {
                    if *finalized {
                        return NTSTATUS_INVALID_PARAMETER;
                    }
                    *prk = Some(hkdf_extract(*hash_alg, value, secret));
                    *finalized = true;
                    entry.finalized = true;
                    if let Some(rec) = recorder {
                        rec.record_hle_call(
                            BCRYPT_DLL,
                            "BCryptSetProperty",
                            HleCallDisposition::Handled,
                        );
                    }
                    return NTSTATUS_SUCCESS;
                }
                return NTSTATUS_NOT_SUPPORTED;
            }
            return if self.lookup_property_target(handle).is_some() {
                NTSTATUS_NOT_SUPPORTED
            } else {
                NTSTATUS_INVALID_HANDLE
            };
        }
        if property_name == "HkdfPrkAndFinalize" {
            let mut asym = self
                .asym_keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = asym.get_mut(&handle) {
                if let AsymKeyData::Hkdf {
                    secret,
                    prk,
                    finalized,
                    ..
                } = &mut entry.data
                {
                    if *finalized {
                        return NTSTATUS_INVALID_PARAMETER;
                    }
                    *prk = Some(secret.clone());
                    *finalized = true;
                    entry.finalized = true;
                    if let Some(rec) = recorder {
                        rec.record_hle_call(
                            BCRYPT_DLL,
                            "BCryptSetProperty",
                            HleCallDisposition::Handled,
                        );
                    }
                    return NTSTATUS_SUCCESS;
                }
                return NTSTATUS_NOT_SUPPORTED;
            }
            return if self.lookup_property_target(handle).is_some() {
                NTSTATUS_NOT_SUPPORTED
            } else {
                NTSTATUS_INVALID_HANDLE
            };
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
        if alg.kind == BcryptAlgKind::Hkdf || alg.kind == BcryptAlgKind::Sp800108CtrHmac {
            let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
            let data = if alg.kind == BcryptAlgKind::Hkdf {
                AsymKeyData::Hkdf {
                    hash_alg: HashAlg::Sha256,
                    secret: secret.to_vec(),
                    prk: None,
                    finalized: false,
                }
            } else {
                AsymKeyData::Sp800108 {
                    hash_alg: HashAlg::Sha256,
                    secret: secret.to_vec(),
                }
            };
            self.asym_keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(
                    handle,
                    AsymKeyEntry {
                        alg_kind: alg.kind,
                        data,
                        finalized: alg.kind == BcryptAlgKind::Sp800108CtrHmac,
                    },
                );
            if let Some(rec) = recorder {
                rec.record_hle_call(
                    BCRYPT_DLL,
                    "BCryptGenerateSymmetricKey",
                    HleCallDisposition::Handled,
                );
            }
            return Ok(handle);
        }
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

    /// Exports a symmetric or asymmetric key handle into the requested CNG blob format.
    pub fn export_key(
        &self,
        key_handle: u64,
        blob_type: &str,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, i32> {
        let bt = blob_type.trim_end_matches('\0').trim();
        let blob = if bt.eq_ignore_ascii_case("KeyDataBlob") {
            let guard = self
                .keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = guard.get(&key_handle).ok_or(NTSTATUS_INVALID_HANDLE)?;
            encode_key_data_blob(&entry.raw_key)
        } else {
            let guard = self
                .asym_keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = guard.get(&key_handle).ok_or(NTSTATUS_INVALID_HANDLE)?;
            if !entry.finalized {
                return Err(NTSTATUS_INVALID_PARAMETER);
            }
            match &entry.data {
                AsymKeyData::EccP256 { is_ecdh, x, y, d } => {
                    if bt.eq_ignore_ascii_case("ECCPUBLICBLOB")
                        || bt.eq_ignore_ascii_case("PUBLICBLOB")
                    {
                        let magic = if *is_ecdh {
                            BCRYPT_ECDH_PUBLIC_P256_MAGIC
                        } else {
                            BCRYPT_ECDSA_PUBLIC_P256_MAGIC
                        };
                        encode_ecc_public_blob(magic, x, y)
                    } else if bt.eq_ignore_ascii_case("ECCPRIVATEBLOB")
                        || bt.eq_ignore_ascii_case("PRIVATEBLOB")
                    {
                        let Some(d) = d else {
                            return Err(NTSTATUS_INVALID_PARAMETER);
                        };
                        let magic = if *is_ecdh {
                            BCRYPT_ECDH_PRIVATE_P256_MAGIC
                        } else {
                            BCRYPT_ECDSA_PRIVATE_P256_MAGIC
                        };
                        encode_ecc_private_blob(magic, x, y, d)
                    } else {
                        return Err(NTSTATUS_NOT_SUPPORTED);
                    }
                }
                AsymKeyData::Rsa(rsa) => {
                    if bt.eq_ignore_ascii_case("RSAPUBLICBLOB")
                        || bt.eq_ignore_ascii_case("PUBLICBLOB")
                    {
                        rsa.export_public_blob().map_err(map_asym_err)?
                    } else if bt.eq_ignore_ascii_case("RSAPRIVATEBLOB")
                        || bt.eq_ignore_ascii_case("PRIVATEBLOB")
                    {
                        rsa.export_private_blob().map_err(map_asym_err)?
                    } else if bt.eq_ignore_ascii_case("RSAFULLPRIVATEBLOB") {
                        rsa.export_full_private_blob().map_err(map_asym_err)?
                    } else {
                        return Err(NTSTATUS_NOT_SUPPORTED);
                    }
                }
                _ => return Err(NTSTATUS_NOT_SUPPORTED),
            }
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

    /// Destroys a symmetric, asymmetric, or KDF key handle.
    pub fn destroy_key(&self, key_handle: u64, recorder: Option<&FlightRecorder>) -> i32 {
        let removed_sym = self
            .keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&key_handle)
            .is_some();
        let removed_asym = if removed_sym {
            false
        } else {
            self.asym_keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&key_handle)
                .is_some()
        };
        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptDestroyKey", HleCallDisposition::Handled);
        }
        if removed_sym || removed_asym {
            NTSTATUS_SUCCESS
        } else {
            NTSTATUS_INVALID_HANDLE
        }
    }

    /// Generates an unfinalized asymmetric key pair handle (`BCryptGenerateKeyPair`).
    pub fn generate_key_pair(
        &self,
        alg_handle: u64,
        key_bits: u32,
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
        let data = if alg.kind.is_ecdsa() || alg.kind.is_ecdh() {
            if !alg.ecc_curve_p256 {
                return Err(NTSTATUS_NOT_SUPPORTED);
            }
            if key_bits != 0 && key_bits != 256 {
                return Err(NTSTATUS_NOT_SUPPORTED);
            }
            let (x, y, d) = p256_generate_keypair().map_err(map_asym_err)?;
            AsymKeyData::EccP256 {
                is_ecdh: alg.kind.is_ecdh(),
                x,
                y,
                d: Some(d),
            }
        } else if alg.kind == BcryptAlgKind::Rsa {
            let bits = if key_bits == 0 { 2048 } else { key_bits };
            let rsa = RsaKey::generate(bits).map_err(map_asym_err)?;
            AsymKeyData::Rsa(rsa)
        } else {
            return Err(NTSTATUS_NOT_SUPPORTED);
        };
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.asym_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                AsymKeyEntry {
                    alg_kind: alg.kind,
                    data,
                    finalized: false,
                },
            );
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                "BCryptGenerateKeyPair",
                HleCallDisposition::Handled,
            );
        }
        Ok(handle)
    }

    /// Finalizes a generated asymmetric key pair handle (`BCryptFinalizeKeyPair`).
    pub fn finalize_key_pair(
        &self,
        key_handle: u64,
        flags: u32,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        if flags != 0 {
            return NTSTATUS_INVALID_PARAMETER;
        }
        let mut guard = self
            .asym_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = guard.get_mut(&key_handle) else {
            return NTSTATUS_INVALID_HANDLE;
        };
        if entry.finalized {
            return NTSTATUS_INVALID_PARAMETER;
        }
        entry.finalized = true;
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                "BCryptFinalizeKeyPair",
                HleCallDisposition::Handled,
            );
        }
        NTSTATUS_SUCCESS
    }

    /// Imports an ECC or RSA public/private key blob (`BCryptImportKeyPair`).
    pub fn import_key_pair(
        &self,
        alg_handle: u64,
        blob_type: &str,
        blob: &[u8],
        flags: u32,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, i32> {
        // CNG allows BCRYPT_NO_KEY_VALIDATION (0x8) flag; ignore safely.
        if (flags & !0x0000_0008) != 0 {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        let alg = self
            .algorithms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&alg_handle)
            .copied()
            .ok_or(NTSTATUS_INVALID_HANDLE)?;
        let bt = blob_type.trim_end_matches('\0').trim();
        let data = if alg.kind.is_ecdsa() || alg.kind.is_ecdh() {
            if !alg.ecc_curve_p256 {
                return Err(NTSTATUS_NOT_SUPPORTED);
            }
            let expect_private = if bt.eq_ignore_ascii_case("ECCPRIVATEBLOB")
                || bt.eq_ignore_ascii_case("PRIVATEBLOB")
            {
                true
            } else if bt.eq_ignore_ascii_case("ECCPUBLICBLOB")
                || bt.eq_ignore_ascii_case("PUBLICBLOB")
            {
                false
            } else {
                return Err(NTSTATUS_NOT_SUPPORTED);
            };
            let decoded = decode_ecc_blob(blob, expect_private).map_err(map_asym_err)?;
            let magic_is_ecdh = decoded.magic == BCRYPT_ECDH_PUBLIC_P256_MAGIC
                || decoded.magic == BCRYPT_ECDH_PRIVATE_P256_MAGIC;
            if alg.kind.is_ecdh() != magic_is_ecdh {
                return Err(NTSTATUS_INVALID_PARAMETER);
            }
            AsymKeyData::EccP256 {
                is_ecdh: magic_is_ecdh,
                x: decoded.x,
                y: decoded.y,
                d: decoded.d,
            }
        } else if alg.kind == BcryptAlgKind::Rsa {
            if !bt.eq_ignore_ascii_case("RSAPUBLICBLOB")
                && !bt.eq_ignore_ascii_case("RSAPRIVATEBLOB")
                && !bt.eq_ignore_ascii_case("RSAFULLPRIVATEBLOB")
                && !bt.eq_ignore_ascii_case("PUBLICBLOB")
                && !bt.eq_ignore_ascii_case("PRIVATEBLOB")
            {
                return Err(NTSTATUS_NOT_SUPPORTED);
            }
            let rsa = RsaKey::import_blob(blob).map_err(map_asym_err)?;
            AsymKeyData::Rsa(rsa)
        } else {
            return Err(NTSTATUS_NOT_SUPPORTED);
        };
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.asym_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                AsymKeyEntry {
                    alg_kind: alg.kind,
                    data,
                    finalized: true,
                },
            );
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                "BCryptImportKeyPair",
                HleCallDisposition::Handled,
            );
        }
        Ok(handle)
    }

    /// Queries the required signature byte length for an asymmetric signing key.
    fn signature_len_for_key(&self, key_handle: u64) -> Result<usize, i32> {
        let guard = self
            .asym_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = guard.get(&key_handle).ok_or(NTSTATUS_INVALID_HANDLE)?;
        if !entry.finalized {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        match &entry.data {
            AsymKeyData::EccP256 { is_ecdh: false, .. } => Ok(64),
            AsymKeyData::Rsa(rsa) => Ok(rsa.modulus_len()),
            _ => Err(NTSTATUS_NOT_SUPPORTED),
        }
    }

    /// Signs a pre-hashed digest (`BCryptSignHash`) using ECDSA P-256 or RSA PKCS#1/PSS.
    pub fn sign_hash(
        &self,
        key_handle: u64,
        hash: &[u8],
        padding: Option<RsaPadding>,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, i32> {
        let entry = self
            .asym_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key_handle)
            .cloned()
            .ok_or(NTSTATUS_INVALID_HANDLE)?;
        if !entry.finalized {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        let sig = match &entry.data {
            AsymKeyData::EccP256 {
                is_ecdh: false,
                d: Some(d),
                ..
            } => ecdsa_p256_sign_hash(d, hash)
                .map(|s| s.to_vec())
                .map_err(map_asym_err)?,
            AsymKeyData::Rsa(rsa) => {
                if !rsa.has_private() {
                    return Err(NTSTATUS_INVALID_PARAMETER);
                }
                match padding {
                    Some(RsaPadding::Pkcs1(hash_alg)) => {
                        rsa.sign_pkcs1(hash_alg, hash).map_err(map_asym_err)?
                    }
                    Some(RsaPadding::Pss { hash_alg, salt_len }) => rsa
                        .sign_pss(hash_alg, hash, salt_len)
                        .map_err(map_asym_err)?,
                    None => return Err(NTSTATUS_INVALID_PARAMETER),
                }
            }
            _ => return Err(NTSTATUS_INVALID_PARAMETER),
        };
        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptSignHash", HleCallDisposition::Handled);
        }
        Ok(sig)
    }

    /// Verifies a signature over a pre-hashed digest (`BCryptVerifySignature`).
    pub fn verify_signature(
        &self,
        key_handle: u64,
        hash: &[u8],
        signature: &[u8],
        padding: Option<RsaPadding>,
        recorder: Option<&FlightRecorder>,
    ) -> i32 {
        let entry = {
            let guard = self
                .asym_keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(e) = guard.get(&key_handle) else {
                return NTSTATUS_INVALID_HANDLE;
            };
            e.clone()
        };
        if !entry.finalized {
            return NTSTATUS_INVALID_PARAMETER;
        }
        let ok = match &entry.data {
            AsymKeyData::EccP256 {
                is_ecdh: false,
                x,
                y,
                ..
            } => ecdsa_p256_verify_hash(x, y, hash, signature),
            AsymKeyData::Rsa(rsa) => match padding {
                Some(RsaPadding::Pkcs1(hash_alg)) => rsa.verify_pkcs1(hash_alg, hash, signature),
                Some(RsaPadding::Pss { hash_alg, salt_len }) => {
                    rsa.verify_pss(hash_alg, hash, salt_len, signature)
                }
                None => return NTSTATUS_INVALID_PARAMETER,
            },
            _ => return NTSTATUS_INVALID_PARAMETER,
        };
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                "BCryptVerifySignature",
                HleCallDisposition::Handled,
            );
        }
        if ok {
            NTSTATUS_SUCCESS
        } else {
            NTSTATUS_INVALID_SIGNATURE
        }
    }

    /// Computes an ECDH P-256 shared secret handle (`BCryptSecretAgreement`).
    pub fn secret_agreement(
        &self,
        priv_key_handle: u64,
        pub_key_handle: u64,
        flags: u32,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, i32> {
        if flags != 0 {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        let (priv_entry, pub_entry) = {
            let guard = self
                .asym_keys
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let p1 = guard
                .get(&priv_key_handle)
                .cloned()
                .ok_or(NTSTATUS_INVALID_HANDLE)?;
            let p2 = guard
                .get(&pub_key_handle)
                .cloned()
                .ok_or(NTSTATUS_INVALID_HANDLE)?;
            (p1, p2)
        };
        if !priv_entry.finalized || !pub_entry.finalized {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        let shared_x_be = match (&priv_entry.data, &pub_entry.data) {
            (
                AsymKeyData::EccP256 {
                    is_ecdh: true,
                    d: Some(d),
                    ..
                },
                AsymKeyData::EccP256 {
                    is_ecdh: true,
                    x,
                    y,
                    ..
                },
            ) => ecdh_p256_shared_secret(d, x, y).map_err(map_asym_err)?,
            _ => return Err(NTSTATUS_INVALID_PARAMETER),
        };
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.secrets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, SecretEntry { shared_x_be });
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                "BCryptSecretAgreement",
                HleCallDisposition::Handled,
            );
        }
        Ok(handle)
    }

    /// Destroys an ECDH secret agreement handle (`BCryptDestroySecret`).
    pub fn destroy_secret(&self, secret_handle: u64, recorder: Option<&FlightRecorder>) -> i32 {
        let removed = self
            .secrets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&secret_handle)
            .is_some();
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                "BCryptDestroySecret",
                HleCallDisposition::Handled,
            );
        }
        if removed {
            NTSTATUS_SUCCESS
        } else {
            NTSTATUS_INVALID_HANDLE
        }
    }

    /// Derives key bytes from an ECDH shared secret handle (`BCryptDeriveKey`).
    pub fn derive_key(
        &self,
        secret_handle: u64,
        kdf_name: &str,
        params: &KdfParams,
        out_len: Option<usize>,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, i32> {
        let shared = self
            .secrets
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&secret_handle)
            .map(|s| s.shared_x_be)
            .ok_or(NTSTATUS_INVALID_HANDLE)?;
        let kdf = kdf_name.trim_end_matches('\0').trim();
        let derived = if kdf.eq_ignore_ascii_case("TRUNCATE") {
            // Windows CNG BCRYPT_KDF_RAW_SECRET returns little-endian x-coordinate.
            let mut le = shared;
            le.reverse();
            le.to_vec()
        } else if kdf.eq_ignore_ascii_case("HASH") {
            let hash_alg = params.hash_alg.unwrap_or(HashAlg::Sha256);
            let mut msg = Vec::new();
            if let Some(ref pre) = params.secret_prepend {
                msg.extend_from_slice(pre);
            }
            msg.extend_from_slice(&shared);
            if let Some(ref app) = params.secret_append {
                msg.extend_from_slice(app);
            }
            hash_alg.digest(&msg)
        } else if kdf.eq_ignore_ascii_case("HMAC") {
            let hash_alg = params.hash_alg.unwrap_or(HashAlg::Sha256);
            let key = params.hmac_key.as_deref().unwrap_or(&shared);
            let mut msg = Vec::new();
            if let Some(ref pre) = params.secret_prepend {
                msg.extend_from_slice(pre);
            }
            msg.extend_from_slice(&shared);
            if let Some(ref app) = params.secret_append {
                msg.extend_from_slice(app);
            }
            hash_alg.hmac(key, &msg)
        } else if kdf.eq_ignore_ascii_case("TLS_PRF") {
            let Some(ref label) = params.tls_label else {
                return Err(NTSTATUS_INVALID_PARAMETER);
            };
            let Some(ref seed) = params.tls_seed else {
                return Err(NTSTATUS_INVALID_PARAMETER);
            };
            let mut label_seed = Vec::with_capacity(label.len() + seed.len());
            label_seed.extend_from_slice(label);
            label_seed.extend_from_slice(seed);
            let req_len = out_len.unwrap_or(48);
            if req_len > bcrypt_asym::MAX_KDF_OUT_LEN {
                return Err(NTSTATUS_INVALID_PARAMETER);
            }
            if let Some(hash_alg) = params.hash_alg {
                tls_p_hash(hash_alg, &shared, &label_seed, req_len)
            } else {
                // TLS 1.0/1.1 PRF: P_MD5(S1, label+seed) XOR P_SHA1(S2, label+seed)
                let half = shared.len().div_ceil(2);
                let s1 = &shared[..half];
                let s2 = &shared[shared.len() - half..];
                let p_md5 = tls_p_hash(HashAlg::Md5, s1, &label_seed, req_len);
                let p_sha1 = tls_p_hash(HashAlg::Sha1, s2, &label_seed, req_len);
                p_md5
                    .iter()
                    .zip(p_sha1.iter())
                    .map(|(a, b)| a ^ b)
                    .collect()
            }
        } else if kdf.eq_ignore_ascii_case("HKDF") {
            let hash_alg = params.hash_alg.unwrap_or(HashAlg::Sha256);
            let salt = params.hkdf_salt.as_deref().unwrap_or(&[]);
            let info = params.hkdf_info.as_deref().unwrap_or(&[]);
            let req_len = out_len.unwrap_or(hash_alg.digest_len());
            hkdf(hash_alg, salt, &shared, info, req_len).map_err(map_crypto_err)?
        } else {
            return Err(NTSTATUS_NOT_SUPPORTED);
        };
        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptDeriveKey", HleCallDisposition::Handled);
        }
        Ok(derived)
    }

    /// Derives key bytes from a KDF key handle (`BCryptKeyDerivation`: HKDF / SP 800-108).
    pub fn key_derivation(
        &self,
        key_handle: u64,
        params: &KdfParams,
        out_len: usize,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, i32> {
        let entry = self
            .asym_keys
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key_handle)
            .cloned()
            .ok_or(NTSTATUS_INVALID_HANDLE)?;
        let derived = match &entry.data {
            AsymKeyData::Hkdf {
                hash_alg,
                secret,
                prk,
                ..
            } => {
                let effective_hash = params.hash_alg.unwrap_or(*hash_alg);
                let info = params.hkdf_info.as_deref().unwrap_or(&[]);
                let derived_prk = if let Some(existing_prk) = prk {
                    existing_prk.clone()
                } else {
                    let salt = params
                        .hkdf_salt
                        .as_deref()
                        .or(params.salt.as_deref())
                        .unwrap_or(&[]);
                    hkdf_extract(effective_hash, salt, secret)
                };
                hkdf_expand(effective_hash, &derived_prk, info, out_len).map_err(map_crypto_err)?
            }
            AsymKeyData::Sp800108 { hash_alg, secret } => {
                let effective_hash = params.hash_alg.unwrap_or(*hash_alg);
                sp800_108_ctr_hmac(
                    effective_hash,
                    secret,
                    params.label.as_deref(),
                    params.context.as_deref(),
                    params.generic.as_deref(),
                    out_len,
                )
                .map_err(map_crypto_err)?
            }
            _ => return Err(NTSTATUS_NOT_SUPPORTED),
        };
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                "BCryptKeyDerivation",
                HleCallDisposition::Handled,
            );
        }
        Ok(derived)
    }

    /// Derives a key from a hash handle using the legacy CryptoAPI formula (`BCryptDeriveKeyCapi`).
    pub fn derive_key_capi(
        &self,
        hash_handle: u64,
        out_len: usize,
        flags: u32,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, i32> {
        if flags != 0 || out_len == 0 {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        let (alg_kind, digest) = {
            let mut guard = self
                .hashes
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = guard.get_mut(&hash_handle).ok_or(NTSTATUS_INVALID_HANDLE)?;
            if entry.finished {
                return Err(NTSTATUS_INVALID_PARAMETER);
            }
            let kind = entry.engine.alg_kind();
            let d = entry.engine.finish(entry.reusable);
            if !entry.reusable {
                entry.finished = true;
            }
            (kind, d)
        };
        let hash_alg = match alg_kind {
            BcryptAlgKind::Md5 => HashAlg::Md5,
            BcryptAlgKind::Sha1 => HashAlg::Sha1,
            BcryptAlgKind::Sha256 => HashAlg::Sha256,
            BcryptAlgKind::Sha384 => HashAlg::Sha384,
            BcryptAlgKind::Sha512 => HashAlg::Sha512,
            _ => return Err(NTSTATUS_NOT_SUPPORTED),
        };
        let derived = derive_key_capi(hash_alg, &digest, out_len).map_err(map_crypto_err)?;
        if let Some(rec) = recorder {
            rec.record_hle_call(
                BCRYPT_DLL,
                "BCryptDeriveKeyCapi",
                HleCallDisposition::Handled,
            );
        }
        Ok(derived)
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
            _ => return Err(NTSTATUS_NOT_SUPPORTED),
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
    if !is_valid_guest_ptr(ptr) || (len as usize) > MAX_BCRYPT_INPUT_BYTES {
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
    if !is_valid_guest_ptr(pb_buffer) || (cb_buffer as usize) > MAX_BCRYPT_RANDOM_BYTES {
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
    let ctx = default_os_ext();
    let blob = match ctx
        .bcrypt
        .export_key(h_key as usize as u64, &blob_type, ctx.recorder())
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

unsafe fn parse_kdf_params(p_desc: *const BcryptBufferDesc) -> Result<KdfParams, i32> {
    let mut params = KdfParams::default();
    if p_desc.is_null() {
        return Ok(params);
    }
    if !is_valid_guest_ptr(p_desc) {
        return Err(NTSTATUS_INVALID_PARAMETER);
    }
    let desc = unsafe { std::ptr::read_unaligned(p_desc) };
    if desc.ul_version != BCRYPTBUFFER_VERSION {
        return Err(NTSTATUS_INVALID_PARAMETER);
    }
    if desc.c_buffers == 0 {
        return Ok(params);
    }
    if desc.c_buffers > 64 || !is_valid_guest_ptr(desc.p_buffers) {
        return Err(NTSTATUS_INVALID_PARAMETER);
    }
    for i in 0..desc.c_buffers as usize {
        let buf = unsafe { std::ptr::read_unaligned(desc.p_buffers.add(i)) };
        let bytes = unsafe { read_guest_bytes(buf.pv_buffer.cast::<u8>(), buf.cb_buffer)? };
        match buf.buffer_type {
            KDF_HASH_ALGORITHM => {
                if bytes.len() % 2 != 0 {
                    return Err(NTSTATUS_INVALID_PARAMETER);
                }
                let units: Vec<u16> = bytes
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                let name = String::from_utf16_lossy(&units);
                params.hash_alg = Some(HashAlg::from_name(&name).ok_or(NTSTATUS_NOT_SUPPORTED)?);
            }
            KDF_SECRET_PREPEND => params.secret_prepend = Some(bytes),
            KDF_SECRET_APPEND => params.secret_append = Some(bytes),
            KDF_HMAC_KEY => params.hmac_key = Some(bytes),
            KDF_TLS_PRF_LABEL => params.tls_label = Some(bytes),
            KDF_TLS_PRF_SEED => params.tls_seed = Some(bytes),
            KDF_TLS_PRF_PROTOCOL => {
                if bytes.len() == 4 {
                    params.tls_protocol =
                        Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
                }
            }
            KDF_LABEL => params.label = Some(bytes),
            KDF_CONTEXT => params.context = Some(bytes),
            KDF_SALT => params.salt = Some(bytes),
            KDF_GENERIC_PARAMETER => params.generic = Some(bytes),
            KDF_HKDF_SALT => params.hkdf_salt = Some(bytes),
            KDF_HKDF_INFO => params.hkdf_info = Some(bytes),
            _ => {}
        }
    }
    Ok(params)
}

unsafe fn parse_padding_info(
    p_padding_info: *const c_void,
    dw_flags: u32,
) -> Result<Option<RsaPadding>, i32> {
    if dw_flags == 0 || dw_flags == BCRYPT_PAD_NONE {
        return Ok(None);
    }
    if dw_flags == BCRYPT_PAD_PKCS1 {
        if !is_valid_guest_ptr(p_padding_info) {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        let info =
            unsafe { std::ptr::read_unaligned(p_padding_info.cast::<BcryptPkcs1PaddingInfo>()) };
        let hash_alg = if info.psz_alg_id.is_null() {
            None
        } else {
            let name = unsafe { read_wstr_bounded(info.psz_alg_id, 64) }
                .ok_or(NTSTATUS_INVALID_PARAMETER)?;
            Some(HashAlg::from_name(&name).ok_or(NTSTATUS_NOT_SUPPORTED)?)
        };
        return Ok(Some(RsaPadding::Pkcs1(hash_alg)));
    }
    if dw_flags == BCRYPT_PAD_PSS {
        if !is_valid_guest_ptr(p_padding_info) {
            return Err(NTSTATUS_INVALID_PARAMETER);
        }
        let info =
            unsafe { std::ptr::read_unaligned(p_padding_info.cast::<BcryptPssPaddingInfo>()) };
        let name =
            unsafe { read_wstr_bounded(info.psz_alg_id, 64) }.ok_or(NTSTATUS_INVALID_PARAMETER)?;
        let hash_alg = HashAlg::from_name(&name).ok_or(NTSTATUS_NOT_SUPPORTED)?;
        return Ok(Some(RsaPadding::Pss {
            hash_alg,
            salt_len: info.cb_salt as usize,
        }));
    }
    Err(NTSTATUS_INVALID_PARAMETER)
}

win64_abi_fn!(hle_bcrypt_generate_key_pair(
    h_algorithm: *mut c_void,
    ph_key: *mut *mut c_void,
    dw_length: u32,
    dw_flags: u32,
) -> i32 {
    if !is_valid_guest_ptr(ph_key) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { *ph_key = std::ptr::null_mut() };
    if h_algorithm.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    let ctx = default_os_ext();
    match ctx.bcrypt.generate_key_pair(
        h_algorithm as usize as u64,
        dw_length,
        dw_flags,
        ctx.recorder(),
    ) {
        Ok(h) => {
            unsafe { *ph_key = h as usize as *mut c_void };
            NTSTATUS_SUCCESS
        }
        Err(e) => e,
    }
});

win64_abi_fn!(hle_bcrypt_finalize_key_pair(h_key: *mut c_void, dw_flags: u32) -> i32 {
    if h_key.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    let ctx = default_os_ext();
    ctx.bcrypt
        .finalize_key_pair(h_key as usize as u64, dw_flags, ctx.recorder())
});

win64_abi_fn!(hle_bcrypt_import_key_pair(
    h_algorithm: *mut c_void,
    _h_import_key: *mut c_void,
    psz_blob_type: *const u16,
    ph_key: *mut *mut c_void,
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
    let blob = match unsafe { read_guest_bytes(pb_input, cb_input) } {
        Ok(b) => b,
        Err(e) => return e,
    };
    let ctx = default_os_ext();
    match ctx.bcrypt.import_key_pair(
        h_algorithm as usize as u64,
        &blob_type,
        &blob,
        dw_flags,
        ctx.recorder(),
    ) {
        Ok(h) => {
            unsafe { *ph_key = h as usize as *mut c_void };
            NTSTATUS_SUCCESS
        }
        Err(e) => e,
    }
});

win64_abi_fn!(hle_bcrypt_sign_hash(
    h_key: *mut c_void,
    p_padding_info: *const c_void,
    pb_input: *const u8,
    cb_input: u32,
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
    let ctx = default_os_ext();
    let key_id = h_key as usize as u64;
    if pb_output.is_null() {
        match ctx.bcrypt.signature_len_for_key(key_id) {
            Ok(len) => {
                unsafe { *pcb_result = len as u32 };
                return NTSTATUS_SUCCESS;
            }
            Err(e) => return e,
        }
    }
    if !is_valid_guest_ptr(pb_output) || cb_input == 0 || !is_valid_guest_ptr(pb_input) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let padding = match unsafe { parse_padding_info(p_padding_info, dw_flags) } {
        Ok(p) => p,
        Err(e) => return e,
    };
    let hash = match unsafe { read_guest_bytes(pb_input, cb_input) } {
        Ok(b) => b,
        Err(e) => return e,
    };
    let sig = match ctx.bcrypt.sign_hash(key_id, &hash, padding, ctx.recorder()) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let needed = sig.len() as u32;
    unsafe { *pcb_result = needed };
    if cb_output < needed {
        return NTSTATUS_BUFFER_TOO_SMALL;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(sig.as_ptr(), pb_output, sig.len());
    }
    NTSTATUS_SUCCESS
});

win64_abi_fn!(hle_bcrypt_verify_signature(
    h_key: *mut c_void,
    p_padding_info: *const c_void,
    pb_hash: *const u8,
    cb_hash: u32,
    pb_signature: *const u8,
    cb_signature: u32,
    dw_flags: u32,
) -> i32 {
    if h_key.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if cb_hash == 0
        || !is_valid_guest_ptr(pb_hash)
        || cb_signature == 0
        || !is_valid_guest_ptr(pb_signature)
    {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let padding = match unsafe { parse_padding_info(p_padding_info, dw_flags) } {
        Ok(p) => p,
        Err(e) => return e,
    };
    let hash = match unsafe { read_guest_bytes(pb_hash, cb_hash) } {
        Ok(b) => b,
        Err(e) => return e,
    };
    let sig = match unsafe { read_guest_bytes(pb_signature, cb_signature) } {
        Ok(b) => b,
        Err(e) => return e,
    };
    let ctx = default_os_ext();
    ctx.bcrypt
        .verify_signature(h_key as usize as u64, &hash, &sig, padding, ctx.recorder())
});

win64_abi_fn!(hle_bcrypt_secret_agreement(
    h_priv_key: *mut c_void,
    h_pub_key: *mut c_void,
    ph_agreed_secret: *mut *mut c_void,
    dw_flags: u32,
) -> i32 {
    if !is_valid_guest_ptr(ph_agreed_secret) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { *ph_agreed_secret = std::ptr::null_mut() };
    if h_priv_key.is_null() || h_pub_key.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    let ctx = default_os_ext();
    match ctx.bcrypt.secret_agreement(
        h_priv_key as usize as u64,
        h_pub_key as usize as u64,
        dw_flags,
        ctx.recorder(),
    ) {
        Ok(h) => {
            unsafe { *ph_agreed_secret = h as usize as *mut c_void };
            NTSTATUS_SUCCESS
        }
        Err(e) => e,
    }
});

win64_abi_fn!(hle_bcrypt_destroy_secret(h_secret: *mut c_void) -> i32 {
    if h_secret.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    let ctx = default_os_ext();
    ctx.bcrypt
        .destroy_secret(h_secret as usize as u64, ctx.recorder())
});

win64_abi_fn!(hle_bcrypt_derive_key(
    h_shared_secret: *mut c_void,
    pwsz_kdf: *const u16,
    p_parameter_list: *const BcryptBufferDesc,
    pb_derived_key: *mut u8,
    cb_derived_key: u32,
    pcb_result: *mut u32,
    dw_flags: u32,
) -> i32 {
    if h_shared_secret.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if dw_flags != 0 || !is_valid_guest_ptr(pcb_result) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let Some(kdf_name) = (unsafe { read_wstr_bounded(pwsz_kdf, 128) }) else {
        return NTSTATUS_INVALID_PARAMETER;
    };
    let params = match unsafe { parse_kdf_params(p_parameter_list) } {
        Ok(p) => p,
        Err(e) => return e,
    };
    let req_len = if pb_derived_key.is_null() || cb_derived_key == 0 {
        None
    } else {
        Some(cb_derived_key as usize)
    };
    let ctx = default_os_ext();
    let derived = match ctx.bcrypt.derive_key(
        h_shared_secret as usize as u64,
        &kdf_name,
        &params,
        req_len,
        ctx.recorder(),
    ) {
        Ok(d) => d,
        Err(e) => return e,
    };
    let needed = derived.len() as u32;
    unsafe { *pcb_result = needed };
    if pb_derived_key.is_null() {
        return NTSTATUS_SUCCESS;
    }
    if !is_valid_guest_ptr(pb_derived_key) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    if cb_derived_key < needed {
        return NTSTATUS_BUFFER_TOO_SMALL;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(derived.as_ptr(), pb_derived_key, derived.len());
    }
    NTSTATUS_SUCCESS
});

win64_abi_fn!(hle_bcrypt_key_derivation(
    h_key: *mut c_void,
    p_parameter_list: *const BcryptBufferDesc,
    pb_derived_key: *mut u8,
    cb_derived_key: u32,
    pcb_result: *mut u32,
    dw_flags: u32,
) -> i32 {
    if h_key.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if dw_flags != 0 || !is_valid_guest_ptr(pcb_result) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    if cb_derived_key == 0 || !is_valid_guest_ptr(pb_derived_key) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let params = match unsafe { parse_kdf_params(p_parameter_list) } {
        Ok(p) => p,
        Err(e) => return e,
    };
    let ctx = default_os_ext();
    let derived = match ctx.bcrypt.key_derivation(
        h_key as usize as u64,
        &params,
        cb_derived_key as usize,
        ctx.recorder(),
    ) {
        Ok(d) => d,
        Err(e) => return e,
    };
    unsafe {
        std::ptr::copy_nonoverlapping(derived.as_ptr(), pb_derived_key, derived.len());
        *pcb_result = derived.len() as u32;
    }
    NTSTATUS_SUCCESS
});

win64_abi_fn!(hle_bcrypt_derive_key_capi(
    h_hash: *mut c_void,
    _h_target_alg: *mut c_void,
    pb_derived_key: *mut u8,
    cb_derived_key: u32,
    dw_flags: u32,
) -> i32 {
    if h_hash.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if cb_derived_key == 0 || !is_valid_guest_ptr(pb_derived_key) {
        return NTSTATUS_INVALID_PARAMETER;
    }
    let ctx = default_os_ext();
    let derived = match ctx.bcrypt.derive_key_capi(
        h_hash as usize as u64,
        cb_derived_key as usize,
        dw_flags,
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
        "BCryptGenerateKeyPair" => hle_bcrypt_generate_key_pair as *const () as usize,
        "BCryptFinalizeKeyPair" => hle_bcrypt_finalize_key_pair as *const () as usize,
        "BCryptImportKeyPair" => hle_bcrypt_import_key_pair as *const () as usize,
        "BCryptSignHash" => hle_bcrypt_sign_hash as *const () as usize,
        "BCryptVerifySignature" => hle_bcrypt_verify_signature as *const () as usize,
        "BCryptSecretAgreement" => hle_bcrypt_secret_agreement as *const () as usize,
        "BCryptDeriveKey" => hle_bcrypt_derive_key as *const () as usize,
        "BCryptDestroySecret" => hle_bcrypt_destroy_secret as *const () as usize,
        "BCryptKeyDerivation" => hle_bcrypt_key_derivation as *const () as usize,
        "BCryptDeriveKeyCapi" => hle_bcrypt_derive_key_capi as *const () as usize,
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

    #[test]
    fn cng_abi_ecdsa_p256_rfc6979_and_edge_cases() {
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
        let gen_pair: abi_fn!(fn(*mut c_void, *mut *mut c_void, u32, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptGenerateKeyPair").unwrap() as usize)
        };
        let fin_pair: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptFinalizeKeyPair").unwrap() as usize)
        };
        let import_pair: abi_fn!(
            fn(*mut c_void, *mut c_void, *const u16, *mut *mut c_void, *const u8, u32, u32) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptImportKeyPair").unwrap() as usize) };
        let export_key: abi_fn!(
            fn(*mut c_void, *mut c_void, *const u16, *mut u8, u32, *mut u32, u32) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptExportKey").unwrap() as usize) };
        let destroy_key: abi_fn!(fn(*mut c_void) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptDestroyKey").unwrap() as usize) };
        let sign_hash: abi_fn!(
            fn(*mut c_void, *const c_void, *const u8, u32, *mut u8, u32, *mut u32, u32) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptSignHash").unwrap() as usize) };
        let verify_sig: abi_fn!(
            fn(*mut c_void, *const c_void, *const u8, u32, *const u8, u32, u32) -> i32
        ) = unsafe {
            std::mem::transmute(lookup_export("BCryptVerifySignature").unwrap() as usize)
        };

        // RFC 6979 Appendix A.2.5 (NIST P-256, SHA-256)
        let d_vec = from_hex("c9afa9d845ba75166b5c215767b1d6934e50c3db36e89b127b8a622b120f6721");
        let qx_vec = from_hex("60fed4ba255a9d31c961eb74c6356d68c049b8923b61fa6ce669622e60f29fb6");
        let qy_vec = from_hex("7903fe1008b8bc99a41ae9e95628bc64f2f1b20c2d7e9f5177a3c294d4462299");
        let d_arr: [u8; 32] = d_vec.try_into().unwrap();
        let qx_arr: [u8; 32] = qx_vec.try_into().unwrap();
        let qy_arr: [u8; 32] = qy_vec.try_into().unwrap();

        // Derive public key from private key and confirm exact match with RFC 6979
        let (calc_x, calc_y) = bcrypt_asym::p256_public_from_private(&d_arr).unwrap();
        assert_eq!(calc_x, qx_arr);
        assert_eq!(calc_y, qy_arr);

        let w_ecdsa = wide_z("ECDSA_P256");
        let w_priv_blob = wide_z("ECCPRIVATEBLOB");
        let w_pub_blob = wide_z("ECCPUBLICBLOB");
        let priv_blob = bcrypt_asym::encode_ecc_private_blob(
            BCRYPT_ECDSA_PRIVATE_P256_MAGIC,
            &qx_arr,
            &qy_arr,
            &d_arr,
        );
        let pub_blob =
            bcrypt_asym::encode_ecc_public_blob(BCRYPT_ECDSA_PUBLIC_P256_MAGIC, &qx_arr, &qy_arr);

        unsafe {
            let mut h_alg = std::ptr::null_mut();
            assert_eq!(
                open_alg(&mut h_alg, w_ecdsa.as_ptr(), std::ptr::null(), 0),
                0
            );

            let mut h_priv = std::ptr::null_mut();
            assert_eq!(
                import_pair(
                    h_alg,
                    std::ptr::null_mut(),
                    w_priv_blob.as_ptr(),
                    &mut h_priv,
                    priv_blob.as_ptr(),
                    priv_blob.len() as u32,
                    0
                ),
                0
            );
            let mut h_pub = std::ptr::null_mut();
            assert_eq!(
                import_pair(
                    h_alg,
                    std::ptr::null_mut(),
                    w_pub_blob.as_ptr(),
                    &mut h_pub,
                    pub_blob.as_ptr(),
                    pub_blob.len() as u32,
                    0
                ),
                0
            );

            // Check SignatureLength property == 64
            let w_siglen = wide_z("SignatureLength");
            let mut siglen = 0u32;
            let mut res = 0u32;
            assert_eq!(
                get_prop(
                    h_priv,
                    w_siglen.as_ptr(),
                    (&raw mut siglen).cast(),
                    4,
                    &mut res,
                    0
                ),
                0
            );
            assert_eq!(siglen, 64);

            // RFC 6979 A.2.5 message "sample"
            let mut sha = Sha256::new();
            sha.update(b"sample");
            let h_sample = sha.finalize();
            let mut query_len = 0u32;
            assert_eq!(
                sign_hash(
                    h_priv,
                    std::ptr::null(),
                    h_sample.as_ptr(),
                    32,
                    std::ptr::null_mut(),
                    0,
                    &mut query_len,
                    0
                ),
                0
            );
            assert_eq!(query_len, 64);
            let mut sig_sample = [0u8; 64];
            assert_eq!(
                sign_hash(
                    h_priv,
                    std::ptr::null(),
                    h_sample.as_ptr(),
                    32,
                    sig_sample.as_mut_ptr(),
                    64,
                    &mut query_len,
                    0
                ),
                0
            );
            assert_eq!(
                to_hex(&sig_sample[..32]),
                "efd48b2aacb6a8fd1140dd9cd45e81d69d2c877b56aaf991c34d0ea84eaf3716"
            );
            assert_eq!(
                to_hex(&sig_sample[32..]),
                "f7cb1c942d657c41d436c7a1b6e29f65f3e900dbb9aff4064dc4ab2f843acda8"
            );
            assert_eq!(
                verify_sig(
                    h_pub,
                    std::ptr::null(),
                    h_sample.as_ptr(),
                    32,
                    sig_sample.as_ptr(),
                    64,
                    0
                ),
                0
            );

            // RFC 6979 A.2.5 message "test"
            let mut sha2 = Sha256::new();
            sha2.update(b"test");
            let h_test = sha2.finalize();
            let mut sig_test = [0u8; 64];
            assert_eq!(
                sign_hash(
                    h_priv,
                    std::ptr::null(),
                    h_test.as_ptr(),
                    32,
                    sig_test.as_mut_ptr(),
                    64,
                    &mut query_len,
                    0
                ),
                0
            );
            assert_eq!(
                to_hex(&sig_test[..32]),
                "f1abb023518351cd71d881567b1ea663ed3efcf6c5132b354f28d3b0b7d38367"
            );
            assert_eq!(
                to_hex(&sig_test[32..]),
                "019f4113742a2b14bd25926b49c649155f267e60d3814b4c0cc84250e46f0083"
            );
            assert_eq!(
                verify_sig(
                    h_pub,
                    std::ptr::null(),
                    h_test.as_ptr(),
                    32,
                    sig_test.as_ptr(),
                    64,
                    0
                ),
                0
            );

            // Tampered hash rejection
            let mut bad_hash = h_sample;
            bad_hash[0] ^= 0x01;
            assert_eq!(
                verify_sig(
                    h_pub,
                    std::ptr::null(),
                    bad_hash.as_ptr(),
                    32,
                    sig_sample.as_ptr(),
                    64,
                    0
                ),
                NTSTATUS_INVALID_SIGNATURE
            );

            // r = 0 rejection
            let mut r_zero = sig_sample;
            r_zero[..32].fill(0);
            assert_eq!(
                verify_sig(
                    h_pub,
                    std::ptr::null(),
                    h_sample.as_ptr(),
                    32,
                    r_zero.as_ptr(),
                    64,
                    0
                ),
                NTSTATUS_INVALID_SIGNATURE
            );

            // s >= n rejection (all 0xFF)
            let mut s_overflow = sig_sample;
            s_overflow[32..].fill(0xFF);
            assert_eq!(
                verify_sig(
                    h_pub,
                    std::ptr::null(),
                    h_sample.as_ptr(),
                    32,
                    s_overflow.as_ptr(),
                    64,
                    0
                ),
                NTSTATUS_INVALID_SIGNATURE
            );

            // Export round-trip (public and private)
            let mut exp_len = 0u32;
            assert_eq!(
                export_key(
                    h_priv,
                    std::ptr::null_mut(),
                    w_priv_blob.as_ptr(),
                    std::ptr::null_mut(),
                    0,
                    &mut exp_len,
                    0
                ),
                0
            );
            assert_eq!(exp_len, 104);
            let mut exp_priv = vec![0u8; 104];
            assert_eq!(
                export_key(
                    h_priv,
                    std::ptr::null_mut(),
                    w_priv_blob.as_ptr(),
                    exp_priv.as_mut_ptr(),
                    104,
                    &mut exp_len,
                    0
                ),
                0
            );
            assert_eq!(exp_priv, priv_blob);

            // Reject exporting private blob from public-only key
            assert_ne!(
                export_key(
                    h_pub,
                    std::ptr::null_mut(),
                    w_priv_blob.as_ptr(),
                    exp_priv.as_mut_ptr(),
                    104,
                    &mut exp_len,
                    0
                ),
                0
            );

            assert_eq!(destroy_key(h_priv), 0);
            assert_eq!(destroy_key(h_pub), 0);
            assert_eq!(close_alg(h_alg, 0), 0);

            // Generic ECDSA + ECCCurveName = nistP256 + GenerateKeyPair + FinalizeKeyPair + sign/verify
            let w_ecdsa_gen = wide_z("ECDSA");
            let w_curve = wide_z("ECCCurveName");
            let w_p256 = wide_z("nistP256");
            let p256_bytes: Vec<u8> = w_p256.iter().flat_map(|u| u.to_le_bytes()).collect();
            let mut h_gen = std::ptr::null_mut();
            assert_eq!(
                open_alg(&mut h_gen, w_ecdsa_gen.as_ptr(), std::ptr::null(), 0),
                0
            );
            assert_eq!(
                set_prop(
                    h_gen,
                    w_curve.as_ptr(),
                    p256_bytes.as_ptr(),
                    p256_bytes.len() as u32,
                    0
                ),
                0
            );
            let w_bad_curve = wide_z("nistP999");
            let bad_bytes: Vec<u8> = w_bad_curve.iter().flat_map(|u| u.to_le_bytes()).collect();
            assert_eq!(
                set_prop(
                    h_gen,
                    w_curve.as_ptr(),
                    bad_bytes.as_ptr(),
                    bad_bytes.len() as u32,
                    0
                ),
                NTSTATUS_NOT_SUPPORTED
            );
            let mut h_kp = std::ptr::null_mut();
            assert_eq!(gen_pair(h_gen, &mut h_kp, 256, 0), 0);
            // Signing before FinalizeKeyPair must fail
            let mut s_tmp = [0u8; 64];
            assert_ne!(
                sign_hash(
                    h_kp,
                    std::ptr::null(),
                    h_sample.as_ptr(),
                    32,
                    s_tmp.as_mut_ptr(),
                    64,
                    &mut query_len,
                    0
                ),
                0
            );
            assert_eq!(fin_pair(h_kp, 0), 0);
            assert_eq!(
                sign_hash(
                    h_kp,
                    std::ptr::null(),
                    h_sample.as_ptr(),
                    32,
                    s_tmp.as_mut_ptr(),
                    64,
                    &mut query_len,
                    0
                ),
                0
            );
            assert_eq!(
                verify_sig(
                    h_kp,
                    std::ptr::null(),
                    h_sample.as_ptr(),
                    32,
                    s_tmp.as_ptr(),
                    64,
                    0
                ),
                0
            );
            assert_eq!(destroy_key(h_kp), 0);
            assert_eq!(close_alg(h_gen, 0), 0);
        }
    }

    #[test]
    fn cng_abi_ecdh_p256_rfc5903_hkdf_rfc5869_sp800108_and_capi() {
        let open_alg: abi_fn!(fn(*mut *mut c_void, *const u16, *const u16, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptOpenAlgorithmProvider").unwrap() as usize)
        };
        let close_alg: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptCloseAlgorithmProvider").unwrap() as usize)
        };
        let set_prop: abi_fn!(fn(*mut c_void, *const u16, *const u8, u32, u32) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptSetProperty").unwrap() as usize) };
        let gen_sym: abi_fn!(
            fn(*mut c_void, *mut *mut c_void, *mut u8, u32, *const u8, u32, u32) -> i32
        ) = unsafe {
            std::mem::transmute(lookup_export("BCryptGenerateSymmetricKey").unwrap() as usize)
        };
        let import_pair: abi_fn!(
            fn(*mut c_void, *mut c_void, *const u16, *mut *mut c_void, *const u8, u32, u32) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptImportKeyPair").unwrap() as usize) };
        let destroy_key: abi_fn!(fn(*mut c_void) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptDestroyKey").unwrap() as usize) };
        let secret_agree: abi_fn!(fn(*mut c_void, *mut c_void, *mut *mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptSecretAgreement").unwrap() as usize)
        };
        let derive_key: abi_fn!(
            fn(
                *mut c_void,
                *const u16,
                *const BcryptBufferDesc,
                *mut u8,
                u32,
                *mut u32,
                u32,
            ) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptDeriveKey").unwrap() as usize) };
        let destroy_secret: abi_fn!(fn(*mut c_void) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptDestroySecret").unwrap() as usize) };
        let key_deriv: abi_fn!(
            fn(*mut c_void, *const BcryptBufferDesc, *mut u8, u32, *mut u32, u32) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptKeyDerivation").unwrap() as usize) };
        let create_hash: abi_fn!(
            fn(*mut c_void, *mut *mut c_void, *mut u8, u32, *const u8, u32, u32) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptCreateHash").unwrap() as usize) };
        let hash_data: abi_fn!(fn(*mut c_void, *const u8, u32, u32) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptHashData").unwrap() as usize) };
        let destroy_hash: abi_fn!(fn(*mut c_void) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptDestroyHash").unwrap() as usize) };
        let derive_capi: abi_fn!(fn(*mut c_void, *mut c_void, *mut u8, u32, u32) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptDeriveKeyCapi").unwrap() as usize) };

        // 1. RFC 5903 Section 8.1 (ECDH P-256)
        let priv_i: [u8; 32] =
            from_hex("c88f01f510d9ac3f70a292daa2316de544e9aab8afe84049c62a9c57862d1433")
                .try_into()
                .unwrap();
        let priv_r: [u8; 32] =
            from_hex("c6ef9c5d78ae012a011164acb397ce2088685d8f06bf9be0b283ab46476bee53")
                .try_into()
                .unwrap();
        let (gix, giy) = bcrypt_asym::p256_public_from_private(&priv_i).unwrap();
        let (grx, gry) = bcrypt_asym::p256_public_from_private(&priv_r).unwrap();
        assert!(to_hex(&gix).starts_with("dad0b653"));
        assert!(to_hex(&giy).starts_with("5271a046"));
        assert!(to_hex(&grx).starts_with("d12dfb52"));
        let expected_secret_hex =
            "d6840f6b42f6edafd13116e0e12565202fef8e9ece7dce03812464d04b9442de";

        let w_ecdh = wide_z("ECDH_P256");
        let w_priv = wide_z("ECCPRIVATEBLOB");
        let w_pub = wide_z("ECCPUBLICBLOB");
        let w_raw = wide_z("TRUNCATE");
        let w_hash = wide_z("HASH");
        let w_sha256 = wide_z("SHA256");
        let sha256_bytes: Vec<u8> = w_sha256.iter().flat_map(|u| u.to_le_bytes()).collect();

        let blob_i = bcrypt_asym::encode_ecc_private_blob(
            BCRYPT_ECDH_PRIVATE_P256_MAGIC,
            &gix,
            &giy,
            &priv_i,
        );
        let blob_pub_r =
            bcrypt_asym::encode_ecc_public_blob(BCRYPT_ECDH_PUBLIC_P256_MAGIC, &grx, &gry);
        let blob_r = bcrypt_asym::encode_ecc_private_blob(
            BCRYPT_ECDH_PRIVATE_P256_MAGIC,
            &grx,
            &gry,
            &priv_r,
        );
        let blob_pub_i =
            bcrypt_asym::encode_ecc_public_blob(BCRYPT_ECDH_PUBLIC_P256_MAGIC, &gix, &giy);

        // Off-curve point must be rejected on import
        let mut bad_pub_r = blob_pub_r.clone();
        bad_pub_r[40] ^= 0x01;

        unsafe {
            let mut h_ecdh = std::ptr::null_mut();
            assert_eq!(
                open_alg(&mut h_ecdh, w_ecdh.as_ptr(), std::ptr::null(), 0),
                0
            );

            let mut h_bad = std::ptr::null_mut();
            assert_ne!(
                import_pair(
                    h_ecdh,
                    std::ptr::null_mut(),
                    w_pub.as_ptr(),
                    &mut h_bad,
                    bad_pub_r.as_ptr(),
                    bad_pub_r.len() as u32,
                    0
                ),
                0
            );

            let mut h_i = std::ptr::null_mut();
            let mut h_pr = std::ptr::null_mut();
            let mut h_r = std::ptr::null_mut();
            let mut h_pi = std::ptr::null_mut();
            assert_eq!(
                import_pair(
                    h_ecdh,
                    std::ptr::null_mut(),
                    w_priv.as_ptr(),
                    &mut h_i,
                    blob_i.as_ptr(),
                    blob_i.len() as u32,
                    0
                ),
                0
            );
            assert_eq!(
                import_pair(
                    h_ecdh,
                    std::ptr::null_mut(),
                    w_pub.as_ptr(),
                    &mut h_pr,
                    blob_pub_r.as_ptr(),
                    blob_pub_r.len() as u32,
                    0
                ),
                0
            );
            assert_eq!(
                import_pair(
                    h_ecdh,
                    std::ptr::null_mut(),
                    w_priv.as_ptr(),
                    &mut h_r,
                    blob_r.as_ptr(),
                    blob_r.len() as u32,
                    0
                ),
                0
            );
            assert_eq!(
                import_pair(
                    h_ecdh,
                    std::ptr::null_mut(),
                    w_pub.as_ptr(),
                    &mut h_pi,
                    blob_pub_i.as_ptr(),
                    blob_pub_i.len() as u32,
                    0
                ),
                0
            );

            let mut h_sec1 = std::ptr::null_mut();
            let mut h_sec2 = std::ptr::null_mut();
            assert_eq!(secret_agree(h_i, h_pr, &mut h_sec1, 0), 0);
            assert_eq!(secret_agree(h_r, h_pi, &mut h_sec2, 0), 0);

            // TRUNCATE returns little-endian shared x-coordinate
            let mut raw1 = [0u8; 32];
            let mut raw2 = [0u8; 32];
            let mut out_len = 0u32;
            assert_eq!(
                derive_key(
                    h_sec1,
                    w_raw.as_ptr(),
                    std::ptr::null(),
                    raw1.as_mut_ptr(),
                    32,
                    &mut out_len,
                    0
                ),
                0
            );
            assert_eq!(
                derive_key(
                    h_sec2,
                    w_raw.as_ptr(),
                    std::ptr::null(),
                    raw2.as_mut_ptr(),
                    32,
                    &mut out_len,
                    0
                ),
                0
            );
            assert_eq!(raw1, raw2);
            raw1.reverse();
            assert_eq!(to_hex(&raw1), expected_secret_hex);

            // HASH derivation matches SHA-256(shared_x_be)
            let mut hash_buf = BcryptBuffer {
                cb_buffer: sha256_bytes.len() as u32,
                buffer_type: KDF_HASH_ALGORITHM,
                pv_buffer: sha256_bytes.as_ptr().cast_mut().cast(),
            };
            let desc = BcryptBufferDesc {
                ul_version: BCRYPTBUFFER_VERSION,
                c_buffers: 1,
                p_buffers: &mut hash_buf,
            };
            let mut dk_hash = [0u8; 32];
            assert_eq!(
                derive_key(
                    h_sec1,
                    w_hash.as_ptr(),
                    &desc,
                    dk_hash.as_mut_ptr(),
                    32,
                    &mut out_len,
                    0
                ),
                0
            );
            let mut s = Sha256::new();
            s.update(&from_hex(expected_secret_hex));
            assert_eq!(dk_hash, s.finalize());

            assert_eq!(destroy_secret(h_sec1), 0);
            assert_eq!(destroy_secret(h_sec2), 0);
            assert_eq!(destroy_key(h_i), 0);
            assert_eq!(destroy_key(h_pr), 0);
            assert_eq!(destroy_key(h_r), 0);
            assert_eq!(destroy_key(h_pi), 0);
            assert_eq!(close_alg(h_ecdh, 0), 0);

            // 2. RFC 5869 Test Case 1 (HKDF-SHA256 via BCryptKeyDerivation)
            let ikm = [0x0Bu8; 22];
            let salt = from_hex("000102030405060708090a0b0c");
            let info = from_hex("f0f1f2f3f4f5f6f7f8f9");
            let w_hkdf = wide_z("HKDF");
            let w_hash_prop = wide_z("HashAlgorithm");
            let w_salt_fin = wide_z("HkdfSaltAndFinalize");
            let mut h_hkdf = std::ptr::null_mut();
            let mut h_k = std::ptr::null_mut();
            assert_eq!(
                open_alg(&mut h_hkdf, w_hkdf.as_ptr(), std::ptr::null(), 0),
                0
            );
            assert_eq!(
                gen_sym(
                    h_hkdf,
                    &mut h_k,
                    std::ptr::null_mut(),
                    0,
                    ikm.as_ptr(),
                    ikm.len() as u32,
                    0
                ),
                0
            );
            assert_eq!(
                set_prop(
                    h_k,
                    w_hash_prop.as_ptr(),
                    sha256_bytes.as_ptr(),
                    sha256_bytes.len() as u32,
                    0
                ),
                0
            );
            assert_eq!(
                set_prop(
                    h_k,
                    w_salt_fin.as_ptr(),
                    salt.as_ptr(),
                    salt.len() as u32,
                    0
                ),
                0
            );
            let mut info_buf = BcryptBuffer {
                cb_buffer: info.len() as u32,
                buffer_type: KDF_HKDF_INFO,
                pv_buffer: info.as_ptr().cast_mut().cast(),
            };
            let hkdf_desc = BcryptBufferDesc {
                ul_version: BCRYPTBUFFER_VERSION,
                c_buffers: 1,
                p_buffers: &mut info_buf,
            };
            let mut okm = [0u8; 42];
            let mut hkdf_len = 0u32;
            assert_eq!(
                key_deriv(h_k, &hkdf_desc, okm.as_mut_ptr(), 42, &mut hkdf_len, 0),
                0
            );
            assert_eq!(hkdf_len, 42);
            assert_eq!(
                to_hex(&okm),
                "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
            );
            assert_eq!(destroy_key(h_k), 0);
            assert_eq!(close_alg(h_hkdf, 0), 0);

            // Also verify PRK directly against RFC 5869 TC1
            assert_eq!(
                to_hex(&bcrypt_asym::hkdf_extract(HashAlg::Sha256, &salt, &ikm)),
                "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5"
            );

            // 3. SP 800-108 Counter Mode HMAC via BCryptKeyDerivation
            let w_sp = wide_z("SP800_108_CTR_HMAC");
            let mut h_sp = std::ptr::null_mut();
            let mut h_sk = std::ptr::null_mut();
            assert_eq!(open_alg(&mut h_sp, w_sp.as_ptr(), std::ptr::null(), 0), 0);
            assert_eq!(
                gen_sym(
                    h_sp,
                    &mut h_sk,
                    std::ptr::null_mut(),
                    0,
                    b"master-secret".as_ptr(),
                    13,
                    0
                ),
                0
            );
            let mut sp_bufs = [
                BcryptBuffer {
                    cb_buffer: 5,
                    buffer_type: KDF_LABEL,
                    pv_buffer: b"label".as_ptr().cast_mut().cast(),
                },
                BcryptBuffer {
                    cb_buffer: 7,
                    buffer_type: KDF_CONTEXT,
                    pv_buffer: b"context".as_ptr().cast_mut().cast(),
                },
            ];
            let sp_desc = BcryptBufferDesc {
                ul_version: BCRYPTBUFFER_VERSION,
                c_buffers: 2,
                p_buffers: sp_bufs.as_mut_ptr(),
            };
            let mut sp_out = [0u8; 48];
            let mut sp_len = 0u32;
            assert_eq!(
                key_deriv(h_sk, &sp_desc, sp_out.as_mut_ptr(), 48, &mut sp_len, 0),
                0
            );
            assert_eq!(sp_len, 48);
            assert_ne!(sp_out, [0u8; 48]);
            assert_eq!(destroy_key(h_sk), 0);
            assert_eq!(close_alg(h_sp, 0), 0);

            // 4. BCryptDeriveKeyCapi (SHA-1 20B -> 32B AES-256 expansion via ipad/opad)
            let w_sha1 = wide_z("SHA1");
            let mut h_s1 = std::ptr::null_mut();
            let mut h_h = std::ptr::null_mut();
            assert_eq!(open_alg(&mut h_s1, w_sha1.as_ptr(), std::ptr::null(), 0), 0);
            assert_eq!(
                create_hash(
                    h_s1,
                    &mut h_h,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    0,
                    0
                ),
                0
            );
            assert_eq!(hash_data(h_h, b"passphrase".as_ptr(), 10, 0), 0);
            let mut capi_dk = [0u8; 32];
            assert_eq!(
                derive_capi(h_h, std::ptr::null_mut(), capi_dk.as_mut_ptr(), 32, 0),
                0
            );
            let mut s1 = Sha1::new();
            s1.update(b"passphrase");
            let expected_capi =
                bcrypt_asym::derive_key_capi(HashAlg::Sha1, &s1.finalize(), 32).unwrap();
            assert_eq!(&capi_dk[..], expected_capi.as_slice());
            assert_eq!(destroy_hash(h_h), 0);
            assert_eq!(close_alg(h_s1, 0), 0);
        }
    }

    #[test]
    fn cng_abi_rsa_2048_pkcs1_pss_and_blob_round_trips() {
        let open_alg: abi_fn!(fn(*mut *mut c_void, *const u16, *const u16, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptOpenAlgorithmProvider").unwrap() as usize)
        };
        let close_alg: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptCloseAlgorithmProvider").unwrap() as usize)
        };
        let gen_pair: abi_fn!(fn(*mut c_void, *mut *mut c_void, u32, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptGenerateKeyPair").unwrap() as usize)
        };
        let fin_pair: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_export("BCryptFinalizeKeyPair").unwrap() as usize)
        };
        let export_key: abi_fn!(
            fn(*mut c_void, *mut c_void, *const u16, *mut u8, u32, *mut u32, u32) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptExportKey").unwrap() as usize) };
        let import_pair: abi_fn!(
            fn(*mut c_void, *mut c_void, *const u16, *mut *mut c_void, *const u8, u32, u32) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptImportKeyPair").unwrap() as usize) };
        let destroy_key: abi_fn!(fn(*mut c_void) -> i32) =
            unsafe { std::mem::transmute(lookup_export("BCryptDestroyKey").unwrap() as usize) };
        let sign_hash: abi_fn!(
            fn(*mut c_void, *const c_void, *const u8, u32, *mut u8, u32, *mut u32, u32) -> i32
        ) = unsafe { std::mem::transmute(lookup_export("BCryptSignHash").unwrap() as usize) };
        let verify_sig: abi_fn!(
            fn(*mut c_void, *const c_void, *const u8, u32, *const u8, u32, u32) -> i32
        ) = unsafe {
            std::mem::transmute(lookup_export("BCryptVerifySignature").unwrap() as usize)
        };

        let w_rsa = wide_z("RSA");
        let w_rsa1 = wide_z("RSAPUBLICBLOB");
        let w_rsa2 = wide_z("RSAPRIVATEBLOB");
        let w_rsa3 = wide_z("RSAFULLPRIVATEBLOB");
        let w_sha256 = wide_z("SHA256");

        let mut sha = Sha256::new();
        sha.update(b"AnotherLayer RSA-2048 RFC 8017 verification payload");
        let digest = sha.finalize();

        unsafe {
            let mut h_rsa = std::ptr::null_mut();
            assert_eq!(open_alg(&mut h_rsa, w_rsa.as_ptr(), std::ptr::null(), 0), 0);

            // Generate real 2048-bit RSA key pair
            let mut h_key = std::ptr::null_mut();
            assert_eq!(gen_pair(h_rsa, &mut h_key, 2048, 0), 0);
            assert_eq!(fin_pair(h_key, 0), 0);

            // Export RSA1, RSA2, RSA3 blobs
            let export_blob = |h: *mut c_void, bt: &[u16]| -> Vec<u8> {
                let mut len = 0u32;
                assert_eq!(
                    export_key(
                        h,
                        std::ptr::null_mut(),
                        bt.as_ptr(),
                        std::ptr::null_mut(),
                        0,
                        &mut len,
                        0
                    ),
                    0
                );
                let mut buf = vec![0u8; len as usize];
                assert_eq!(
                    export_key(
                        h,
                        std::ptr::null_mut(),
                        bt.as_ptr(),
                        buf.as_mut_ptr(),
                        len,
                        &mut len,
                        0
                    ),
                    0
                );
                buf
            };
            let b_pub = export_blob(h_key, &w_rsa1);
            let b_priv = export_blob(h_key, &w_rsa2);
            let b_full = export_blob(h_key, &w_rsa3);
            assert_eq!(
                u32::from_le_bytes(b_pub[0..4].try_into().unwrap()),
                0x3141_5352
            );
            assert_eq!(
                u32::from_le_bytes(b_priv[0..4].try_into().unwrap()),
                0x3241_5352
            );
            assert_eq!(
                u32::from_le_bytes(b_full[0..4].try_into().unwrap()),
                0x3341_5352
            );

            // Re-import all three blobs
            let mut h_pub = std::ptr::null_mut();
            let mut h_priv = std::ptr::null_mut();
            let mut h_full = std::ptr::null_mut();
            assert_eq!(
                import_pair(
                    h_rsa,
                    std::ptr::null_mut(),
                    w_rsa1.as_ptr(),
                    &mut h_pub,
                    b_pub.as_ptr(),
                    b_pub.len() as u32,
                    0
                ),
                0
            );
            assert_eq!(
                import_pair(
                    h_rsa,
                    std::ptr::null_mut(),
                    w_rsa2.as_ptr(),
                    &mut h_priv,
                    b_priv.as_ptr(),
                    b_priv.len() as u32,
                    0
                ),
                0
            );
            assert_eq!(
                import_pair(
                    h_rsa,
                    std::ptr::null_mut(),
                    w_rsa3.as_ptr(),
                    &mut h_full,
                    b_full.as_ptr(),
                    b_full.len() as u32,
                    0
                ),
                0
            );

            // RSASSA-PKCS1-v1_5 sign & verify + tamper rejection
            let pkcs1_info = BcryptPkcs1PaddingInfo {
                psz_alg_id: w_sha256.as_ptr(),
            };
            let mut sig_len = 0u32;
            assert_eq!(
                sign_hash(
                    h_key,
                    (&raw const pkcs1_info).cast(),
                    digest.as_ptr(),
                    32,
                    std::ptr::null_mut(),
                    0,
                    &mut sig_len,
                    BCRYPT_PAD_PKCS1
                ),
                0
            );
            assert_eq!(sig_len, 256);
            let mut sig_pkcs1 = vec![0u8; 256];
            assert_eq!(
                sign_hash(
                    h_priv,
                    (&raw const pkcs1_info).cast(),
                    digest.as_ptr(),
                    32,
                    sig_pkcs1.as_mut_ptr(),
                    256,
                    &mut sig_len,
                    BCRYPT_PAD_PKCS1
                ),
                0
            );
            assert_eq!(
                verify_sig(
                    h_pub,
                    (&raw const pkcs1_info).cast(),
                    digest.as_ptr(),
                    32,
                    sig_pkcs1.as_ptr(),
                    256,
                    BCRYPT_PAD_PKCS1
                ),
                0
            );
            let mut bad_sig = sig_pkcs1.clone();
            bad_sig[128] ^= 0x01;
            assert_eq!(
                verify_sig(
                    h_pub,
                    (&raw const pkcs1_info).cast(),
                    digest.as_ptr(),
                    32,
                    bad_sig.as_ptr(),
                    256,
                    BCRYPT_PAD_PKCS1
                ),
                NTSTATUS_INVALID_SIGNATURE
            );

            // RSASSA-PSS (SHA-256, 32-byte salt) sign with RSA3 & verify with RSA1 + tamper rejection
            let pss_info = BcryptPssPaddingInfo {
                psz_alg_id: w_sha256.as_ptr(),
                cb_salt: 32,
                _pad: 0,
            };
            let mut sig_pss = vec![0u8; 256];
            assert_eq!(
                sign_hash(
                    h_full,
                    (&raw const pss_info).cast(),
                    digest.as_ptr(),
                    32,
                    sig_pss.as_mut_ptr(),
                    256,
                    &mut sig_len,
                    BCRYPT_PAD_PSS
                ),
                0
            );
            assert_eq!(
                verify_sig(
                    h_pub,
                    (&raw const pss_info).cast(),
                    digest.as_ptr(),
                    32,
                    sig_pss.as_ptr(),
                    256,
                    BCRYPT_PAD_PSS
                ),
                0
            );
            let mut bad_pss = sig_pss.clone();
            bad_pss[255] ^= 0x01;
            assert_eq!(
                verify_sig(
                    h_pub,
                    (&raw const pss_info).cast(),
                    digest.as_ptr(),
                    32,
                    bad_pss.as_ptr(),
                    256,
                    BCRYPT_PAD_PSS
                ),
                NTSTATUS_INVALID_SIGNATURE
            );

            // Re-signing with wrong padding fails verification
            assert_eq!(
                verify_sig(
                    h_pub,
                    (&raw const pss_info).cast(),
                    digest.as_ptr(),
                    32,
                    sig_pkcs1.as_ptr(),
                    256,
                    BCRYPT_PAD_PSS
                ),
                NTSTATUS_INVALID_SIGNATURE
            );

            // Leak & classification checks
            assert_eq!(destroy_key(h_key), 0);
            assert_eq!(destroy_key(h_pub), 0);
            assert_eq!(destroy_key(h_priv), 0);
            assert_eq!(destroy_key(h_full), 0);
            assert_eq!(close_alg(h_rsa, 0), 0);
        }

        // Verify isolated store has zero leaked handles
        let store = BcryptStore::new();
        let a = store.open_algorithm_provider("ECDSA_P256", None).unwrap();
        let k = store.generate_key_pair(a, 256, 0, None).unwrap();
        assert_eq!(store.finalize_key_pair(k, 0, None), NTSTATUS_SUCCESS);
        assert_eq!(store.open_key_count(), 1);
        assert_eq!(store.destroy_key(k, None), NTSTATUS_SUCCESS);
        assert_eq!(store.close_algorithm_provider(a, None), NTSTATUS_SUCCESS);
        assert_eq!(store.open_counts(), (0, 0));
        assert_eq!(store.open_key_count(), 0);
        assert_eq!(store.open_secret_count(), 0);

        for sym in [
            "BCryptGenerateKeyPair",
            "BCryptFinalizeKeyPair",
            "BCryptImportKeyPair",
            "BCryptSignHash",
            "BCryptVerifySignature",
            "BCryptSecretAgreement",
            "BCryptDeriveKey",
            "BCryptDestroySecret",
            "BCryptKeyDerivation",
            "BCryptDeriveKeyCapi",
        ] {
            assert_eq!(
                crate::win64_os_ext::classify_win64_os_symbol("bcrypt.dll", sym),
                Some(crate::resolver::ImportResolution::HleImplemented)
            );
        }
    }
}
