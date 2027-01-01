//! Pure-Rust std-only cryptography, DPAPI envelope, and ASN.1 DER/X.509 helpers
//! complementing `win64_os_ext::{bcrypt, crypt32_ext}` for Windows desktop applications.
//!
//! Built strictly from public standards with zero external crates:
//! - RFC 1321 (MD5)
//! - RFC 2104 (HMAC)
//! - FIPS 180-4 (SHA-1, SHA-256, SHA-384, SHA-512)
//! - FIPS 197 & NIST SP 800-38A (AES-128/192/256 CFB-8 / CFB-128)
//! - NIST SP 800-38D (AES-256-GCM envelope for sandboxed DPAPI)
//! - Microsoft Win32 CNG (`bcrypt.h`) & CryptoAPI (`wincrypt.h`) public ABI specifications.

use crate::win64_os_ext::bcrypt::bcrypt_crypto::{
    aes_gcm_decrypt, aes_gcm_encrypt, AesKey, CryptoError, HashDigest, Hmac, HmacSha256, Sha384,
    Sha512, AES_BLOCK_LEN,
};
use crate::win64_os_ext::bcrypt::{fill_os_csprng, Sha1, Sha256};
use std::ffi::c_void;

/// Digest length in bytes for RFC 1321 MD5.
pub const MD5_DIGEST_LEN: usize = 16;
/// Compression block length in bytes for RFC 1321 MD5.
pub const MD5_BLOCK_LEN: usize = 64;

/// Magic value for Win32 CNG `BCRYPT_KEY_DATA_BLOB_HEADER` (`"KDBM"`).
pub const BCRYPT_KEY_DATA_BLOB_MAGIC: u32 = 0x4D42_444B;
/// Version value for Win32 CNG `BCRYPT_KEY_DATA_BLOB_HEADER`.
pub const BCRYPT_KEY_DATA_BLOB_VERSION1: u32 = 1;
/// Fixed header size in bytes of `BCRYPT_KEY_DATA_BLOB_HEADER`.
pub const BCRYPT_KEY_DATA_BLOB_HEADER_LEN: usize = 12;

/// Win32 CryptoAPI `ALG_ID` constants used by `CryptHashPublicKeyInfo`.
pub const CALG_MD5: u32 = 0x0000_8003;
pub const CALG_SHA1: u32 = 0x0000_8004;
pub const CALG_SHA_256: u32 = 0x0000_800C;
pub const CALG_SHA_384: u32 = 0x0000_800D;
pub const CALG_SHA_512: u32 = 0x0000_800E;

/// Win32 CryptoAPI `CertGetNameString` name types.
pub const CERT_NAME_EMAIL_TYPE: u32 = 1;
pub const CERT_NAME_RDN_TYPE: u32 = 2;
pub const CERT_NAME_ATTR_TYPE: u32 = 3;
pub const CERT_NAME_SIMPLE_DISPLAY_TYPE: u32 = 4;
pub const CERT_NAME_FRIENDLY_DISPLAY_TYPE: u32 = 5;
/// Win32 CryptoAPI flag selecting the Issuer name instead of Subject name.
pub const CERT_NAME_ISSUER_FLAG: u32 = 0x0000_0001;

/// Sandboxed DPAPI envelope header magic.
const DPAPI_MAGIC: &[u8; 8] = b"ALDPAPI1";
/// Sandboxed DPAPI envelope format version.
const DPAPI_VERSION: u32 = 1;
/// Sandboxed DPAPI GCM nonce length in bytes.
const DPAPI_NONCE_LEN: usize = 12;
/// Sandboxed DPAPI GCM authentication tag length in bytes.
const DPAPI_TAG_LEN: usize = 16;
/// Fixed DPAPI header length: magic(8) + version(4) + flags(4) + nonce(12) + descr_len(4) + ct_len(4).
const DPAPI_HEADER_LEN: usize = 36;
/// Domain separation tag for per-envelope DPAPI key derivation.
const DPAPI_KDF_LABEL: &[u8] = b"AL-DPAPI-AES256GCM-v1";

/// Maximum allowable DPAPI payload size (64 MiB).
pub const MAX_DPAPI_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of subidentifier arcs accepted in a single DER OID.
const MAX_DER_OID_ARCS: usize = 128;
/// Maximum DER-encoded X.509 certificate size accepted by [`ParsedX509Cert::parse`].
const MAX_X509_CERT_BYTES: usize = 65_536;
/// Maximum number of RDN attribute-value pairs extracted from a single Subject or Issuer name.
const MAX_X509_RDN_ATTRS: usize = 128;

// ---- Win64 CryptoAPI ABI Structs ----

/// Win64 `CRYPTOAPI_BLOB` / `DATA_BLOB` / `CRYPT_OBJID_BLOB` / `CRYPT_INTEGER_BLOB` (16 bytes).
#[allow(non_snake_case)]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CryptoApiBlob {
    pub cbData: u32,
    pub _pad: u32,
    pub pbData: *mut u8,
}

const _: () = assert!(std::mem::size_of::<CryptoApiBlob>() == 16);

impl Default for CryptoApiBlob {
    fn default() -> Self {
        Self {
            cbData: 0,
            _pad: 0,
            pbData: std::ptr::null_mut(),
        }
    }
}

/// Win64 `CRYPT_ALGORITHM_IDENTIFIER` (24 bytes).
#[allow(non_snake_case)]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CryptAlgorithmIdentifier {
    pub pszObjId: *mut u8,
    pub Parameters: CryptoApiBlob,
}

const _: () = assert!(std::mem::size_of::<CryptAlgorithmIdentifier>() == 24);

impl Default for CryptAlgorithmIdentifier {
    fn default() -> Self {
        Self {
            pszObjId: std::ptr::null_mut(),
            Parameters: CryptoApiBlob::default(),
        }
    }
}

/// Win64 `CRYPT_BIT_BLOB` (24 bytes).
#[allow(non_snake_case)]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CryptBitBlob {
    pub cbData: u32,
    pub _pad0: u32,
    pub pbData: *mut u8,
    pub cUnusedBits: u32,
    pub _pad1: u32,
}

const _: () = assert!(std::mem::size_of::<CryptBitBlob>() == 24);

impl Default for CryptBitBlob {
    fn default() -> Self {
        Self {
            cbData: 0,
            _pad0: 0,
            pbData: std::ptr::null_mut(),
            cUnusedBits: 0,
            _pad1: 0,
        }
    }
}

/// Win64 `CERT_PUBLIC_KEY_INFO` (48 bytes).
#[allow(non_snake_case)]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CertPublicKeyInfo {
    pub Algorithm: CryptAlgorithmIdentifier,
    pub PublicKey: CryptBitBlob,
}

const _: () = assert!(std::mem::size_of::<CertPublicKeyInfo>() == 48);

/// Win64 `FILETIME` (8 bytes).
#[allow(non_snake_case)]
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WinFileTime {
    pub dwLowDateTime: u32,
    pub dwHighDateTime: u32,
}

impl WinFileTime {
    /// Creates a `FILETIME` from a 64-bit 100ns tick count since 1601-01-01 UTC.
    #[must_use]
    pub const fn from_u64(val: u64) -> Self {
        Self {
            dwLowDateTime: val as u32,
            dwHighDateTime: (val >> 32) as u32,
        }
    }
}

/// Win64 `CERT_INFO` (208 bytes; `NotBefore` at offset 64, `NotAfter` at offset 72).
#[allow(non_snake_case)]
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CertInfo {
    pub dwVersion: u32,
    pub _pad0: u32,
    pub SerialNumber: CryptoApiBlob,
    pub SignatureAlgorithm: CryptAlgorithmIdentifier,
    pub Issuer: CryptoApiBlob,
    pub NotBefore: WinFileTime,
    pub NotAfter: WinFileTime,
    pub Subject: CryptoApiBlob,
    pub SubjectPublicKeyInfo: CertPublicKeyInfo,
    pub IssuerUniqueId: CryptBitBlob,
    pub SubjectUniqueId: CryptBitBlob,
    pub cExtension: u32,
    pub _pad1: u32,
    pub rgExtension: *mut c_void,
}

const _: () = assert!(std::mem::size_of::<CertInfo>() == 208);
const _: () = assert!(std::mem::offset_of!(CertInfo, NotBefore) == 64);
const _: () = assert!(std::mem::offset_of!(CertInfo, NotAfter) == 72);

impl Default for CertInfo {
    fn default() -> Self {
        Self {
            dwVersion: 0,
            _pad0: 0,
            SerialNumber: CryptoApiBlob::default(),
            SignatureAlgorithm: CryptAlgorithmIdentifier::default(),
            Issuer: CryptoApiBlob::default(),
            NotBefore: WinFileTime::default(),
            NotAfter: WinFileTime::default(),
            Subject: CryptoApiBlob::default(),
            SubjectPublicKeyInfo: CertPublicKeyInfo::default(),
            IssuerUniqueId: CryptBitBlob::default(),
            SubjectUniqueId: CryptBitBlob::default(),
            cExtension: 0,
            _pad1: 0,
            rgExtension: std::ptr::null_mut(),
        }
    }
}

// ---- RFC 1321 MD5 ----

/// Pure-Rust RFC 1321 MD5 incremental hasher.
#[derive(Debug, Clone)]
pub struct Md5 {
    state: [u32; 4],
    block: [u8; MD5_BLOCK_LEN],
    block_len: usize,
    total_bytes: u64,
}

impl Default for Md5 {
    fn default() -> Self {
        Self::new()
    }
}

impl Md5 {
    const H0: [u32; 4] = [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476];

    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];

    const K: [u32; 64] = [
        0xD76A_A478,
        0xE8C7_B756,
        0x2420_70DB,
        0xC1BD_CEEE,
        0xF57C_0FAF,
        0x4787_C62A,
        0xA830_4613,
        0xFD46_9501,
        0x6980_98D8,
        0x8B44_F7AF,
        0xFFFF_5BB1,
        0x895C_D7BE,
        0x6B90_1122,
        0xFD98_7193,
        0xA679_438E,
        0x49B4_0821,
        0xF61E_2562,
        0xC040_B340,
        0x265E_5A51,
        0xE9B6_C7AA,
        0xD62F_105D,
        0x0244_1453,
        0xD8A1_E681,
        0xE7D3_FBC8,
        0x21E1_CDE6,
        0xC337_07D6,
        0xF4D5_0D87,
        0x455A_14ED,
        0xA9E3_E905,
        0xFCEF_A3F8,
        0x676F_02D9,
        0x8D2A_4C8A,
        0xFFFA_3942,
        0x8771_F681,
        0x6D9D_6122,
        0xFDE5_380C,
        0xA4BE_EA44,
        0x4BDE_CFA9,
        0xF6BB_4B60,
        0xBEBF_BC70,
        0x289B_7EC6,
        0xEAA1_27FA,
        0xD4EF_3085,
        0x0488_1D05,
        0xD9D4_D039,
        0xE6DB_99E5,
        0x1FA2_7CF8,
        0xC4AC_5665,
        0xF429_2244,
        0x432A_FF97,
        0xAB94_23A7,
        0xFC93_A039,
        0x655B_59C3,
        0x8F0C_CC92,
        0xFFEF_F47D,
        0x8584_5DD1,
        0x6FA8_7E4F,
        0xFE2C_E6E0,
        0xA301_4314,
        0x4E08_11A1,
        0xF753_7E82,
        0xBD3A_F235,
        0x2AD7_D2BB,
        0xEB86_D391,
    ];

    /// Initializes a fresh MD5 context.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: Self::H0,
            block: [0u8; MD5_BLOCK_LEN],
            block_len: 0,
            total_bytes: 0,
        }
    }

    /// Feeds arbitrary bytes into the MD5 compression function.
    pub fn update(&mut self, mut input: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(input.len() as u64);
        if self.block_len > 0 {
            let need = MD5_BLOCK_LEN - self.block_len;
            let take = input.len().min(need);
            self.block[self.block_len..self.block_len + take].copy_from_slice(&input[..take]);
            self.block_len += take;
            input = &input[take..];
            if self.block_len == MD5_BLOCK_LEN {
                let blk = self.block;
                Self::compress(&mut self.state, &blk);
                self.block_len = 0;
            }
        }
        while input.len() >= MD5_BLOCK_LEN {
            let (chunk, rest) = input.split_at(MD5_BLOCK_LEN);
            Self::compress(&mut self.state, chunk);
            input = rest;
        }
        if !input.is_empty() {
            self.block[..input.len()].copy_from_slice(input);
            self.block_len = input.len();
        }
    }

    /// Finalizes MD5 padding and returns the 16-byte digest.
    #[must_use]
    pub fn finalize(mut self) -> [u8; MD5_DIGEST_LEN] {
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
        self.block[56..64].copy_from_slice(&bit_len.to_le_bytes());
        let blk = self.block;
        Self::compress(&mut self.state, &blk);

        let mut out = [0u8; MD5_DIGEST_LEN];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    fn compress(state: &mut [u32; 4], block: &[u8]) {
        let mut m = [0u32; 16];
        for (i, chunk) in block.chunks_exact(4).take(16).enumerate() {
            m[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        let [mut a, mut b, mut c, mut d] = *state;
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            let sum = a
                .wrapping_add(f)
                .wrapping_add(Self::K[i])
                .wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(Self::S[i]));
            a = temp;
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
    }
}

impl HashDigest for Md5 {
    const BLOCK_LEN: usize = MD5_BLOCK_LEN;
    const DIGEST_LEN: usize = MD5_DIGEST_LEN;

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

/// HMAC-MD5 incremental state built on RFC 2104 `Hmac`.
pub type HmacMd5 = Hmac<Md5>;

impl Hmac<Md5> {
    /// Finalizes HMAC-MD5 and returns the 16-byte authentication tag.
    #[must_use]
    pub fn finalize(self) -> [u8; MD5_DIGEST_LEN] {
        let mut out = [0u8; MD5_DIGEST_LEN];
        let _ = self.finalize_into(&mut out);
        out
    }

    /// Computes single-shot HMAC-MD5 for `key` and `data`.
    #[must_use]
    pub fn mac(key: &[u8], data: &[u8]) -> [u8; MD5_DIGEST_LEN] {
        let mut h = Self::new(key);
        h.update(data);
        h.finalize()
    }
}

// ---- NIST SP 800-38A AES-CFB (CFB-8 / CFB-128 / 1..=16 byte feedback) ----

/// Encrypts `input` with AES-CFB using `feedback_bytes` (`1..=16`, updating `iv` in place).
pub fn aes_cfb_encrypt(
    key: &AesKey,
    iv: &mut [u8; AES_BLOCK_LEN],
    input: &[u8],
    feedback_bytes: usize,
) -> Result<Vec<u8>, CryptoError> {
    if !(1..=AES_BLOCK_LEN).contains(&feedback_bytes) {
        return Err(CryptoError::InvalidParameter);
    }
    let mut out = Vec::with_capacity(input.len());
    let mut offset = 0usize;
    while offset < input.len() {
        let take = (input.len() - offset).min(feedback_bytes);
        let ks = key.encrypt_block(*iv);
        let mut ct_chunk = [0u8; AES_BLOCK_LEN];
        for i in 0..take {
            ct_chunk[i] = input[offset + i] ^ ks[i];
        }
        out.extend_from_slice(&ct_chunk[..take]);
        iv.copy_within(take..AES_BLOCK_LEN, 0);
        iv[AES_BLOCK_LEN - take..].copy_from_slice(&ct_chunk[..take]);
        offset += take;
    }
    Ok(out)
}

/// Decrypts `input` with AES-CFB using `feedback_bytes` (`1..=16`, updating `iv` in place).
pub fn aes_cfb_decrypt(
    key: &AesKey,
    iv: &mut [u8; AES_BLOCK_LEN],
    input: &[u8],
    feedback_bytes: usize,
) -> Result<Vec<u8>, CryptoError> {
    if !(1..=AES_BLOCK_LEN).contains(&feedback_bytes) {
        return Err(CryptoError::InvalidParameter);
    }
    let mut out = Vec::with_capacity(input.len());
    let mut offset = 0usize;
    while offset < input.len() {
        let take = (input.len() - offset).min(feedback_bytes);
        let ks = key.encrypt_block(*iv);
        let ct_slice = &input[offset..offset + take];
        for i in 0..take {
            out.push(ct_slice[i] ^ ks[i]);
        }
        iv.copy_within(take..AES_BLOCK_LEN, 0);
        iv[AES_BLOCK_LEN - take..].copy_from_slice(ct_slice);
        offset += take;
    }
    Ok(out)
}

// ---- Win32 CNG BCRYPT_KEY_DATA_BLOB Helpers ----

/// Encodes raw symmetric key bytes into a Win32 CNG `BCRYPT_KEY_DATA_BLOB`.
#[must_use]
pub fn encode_key_data_blob(raw_key: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(BCRYPT_KEY_DATA_BLOB_HEADER_LEN + raw_key.len());
    out.extend_from_slice(&BCRYPT_KEY_DATA_BLOB_MAGIC.to_le_bytes());
    out.extend_from_slice(&BCRYPT_KEY_DATA_BLOB_VERSION1.to_le_bytes());
    out.extend_from_slice(&(raw_key.len() as u32).to_le_bytes());
    out.extend_from_slice(raw_key);
    out
}

/// Decodes and validates a Win32 CNG `BCRYPT_KEY_DATA_BLOB`, returning the raw key slice.
pub fn decode_key_data_blob(blob: &[u8]) -> Result<&[u8], CryptoError> {
    if blob.len() < BCRYPT_KEY_DATA_BLOB_HEADER_LEN {
        return Err(CryptoError::InvalidInputLength);
    }
    let magic = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]);
    let version = u32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]);
    let key_len = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]) as usize;
    if magic != BCRYPT_KEY_DATA_BLOB_MAGIC || version != BCRYPT_KEY_DATA_BLOB_VERSION1 {
        return Err(CryptoError::InvalidParameter);
    }
    let end = BCRYPT_KEY_DATA_BLOB_HEADER_LEN
        .checked_add(key_len)
        .ok_or(CryptoError::InvalidInputLength)?;
    if end > blob.len() {
        return Err(CryptoError::InvalidInputLength);
    }
    let raw = &blob[BCRYPT_KEY_DATA_BLOB_HEADER_LEN..end];
    if !matches!(raw.len(), 16 | 24 | 32) {
        return Err(CryptoError::InvalidKeyLength);
    }
    Ok(raw)
}

// ---- Sandboxed DPAPI Envelope (AES-256-GCM + HMAC-SHA256 Key Derivation) ----

/// Derives a per-envelope 256-bit AES key from the process master key and optional entropy.
#[must_use]
fn dpapi_derive_key(master_key: &[u8; 32], entropy: &[u8]) -> [u8; 32] {
    let mut mac = HmacSha256::new(master_key);
    mac.update(DPAPI_KDF_LABEL);
    mac.update(&(entropy.len() as u64).to_le_bytes());
    mac.update(entropy);
    mac.finalize()
}

/// Output of [`dpapi_unprotect`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DpapiUnprotected {
    pub plaintext: Vec<u8>,
    pub description_utf16: Vec<u16>,
    pub flags: u32,
}

/// Encrypts `plaintext` and optional UTF-16 `description` into a sandboxed DPAPI envelope.
pub fn dpapi_protect(
    master_key: &[u8; 32],
    plaintext: &[u8],
    description_utf16: &[u16],
    entropy: &[u8],
    flags: u32,
) -> Result<Vec<u8>, CryptoError> {
    let descr_byte_len = description_utf16
        .len()
        .checked_mul(2)
        .ok_or(CryptoError::InvalidInputLength)?;
    let combined_len = descr_byte_len
        .checked_add(plaintext.len())
        .ok_or(CryptoError::InvalidInputLength)?;
    if combined_len > MAX_DPAPI_PAYLOAD_BYTES {
        return Err(CryptoError::InvalidInputLength);
    }
    let mut nonce = [0u8; DPAPI_NONCE_LEN];
    fill_os_csprng(&mut nonce).map_err(|_| CryptoError::InvalidParameter)?;

    let mut descr_bytes = Vec::with_capacity(descr_byte_len);
    for &unit in description_utf16 {
        descr_bytes.extend_from_slice(&unit.to_le_bytes());
    }
    let descr_len =
        u32::try_from(descr_bytes.len()).map_err(|_| CryptoError::InvalidInputLength)?;
    let pt_len = u32::try_from(plaintext.len()).map_err(|_| CryptoError::InvalidInputLength)?;

    let mut header = [0u8; DPAPI_HEADER_LEN];
    header[0..8].copy_from_slice(DPAPI_MAGIC);
    header[8..12].copy_from_slice(&DPAPI_VERSION.to_le_bytes());
    header[12..16].copy_from_slice(&flags.to_le_bytes());
    header[16..28].copy_from_slice(&nonce);
    header[28..32].copy_from_slice(&descr_len.to_le_bytes());
    header[32..36].copy_from_slice(&pt_len.to_le_bytes());

    let mut combined = Vec::with_capacity(descr_bytes.len() + plaintext.len());
    combined.extend_from_slice(&descr_bytes);
    combined.extend_from_slice(plaintext);

    let mut env_key_bytes = dpapi_derive_key(master_key, entropy);
    let aes_key = AesKey::new(&env_key_bytes);
    env_key_bytes.fill(0);
    std::hint::black_box(&env_key_bytes);
    let aes_key = aes_key?;

    let (ciphertext, tag) = aes_gcm_encrypt(&aes_key, &nonce, &header, &combined, DPAPI_TAG_LEN)?;

    let mut envelope = Vec::with_capacity(DPAPI_HEADER_LEN + ciphertext.len() + DPAPI_TAG_LEN);
    envelope.extend_from_slice(&header);
    envelope.extend_from_slice(&ciphertext);
    envelope.extend_from_slice(&tag);
    Ok(envelope)
}

/// Decrypts and authenticates a sandboxed DPAPI envelope using `master_key` and optional `entropy`.
pub fn dpapi_unprotect(
    master_key: &[u8; 32],
    envelope: &[u8],
    entropy: &[u8],
) -> Result<DpapiUnprotected, CryptoError> {
    if envelope.len() < DPAPI_HEADER_LEN + DPAPI_TAG_LEN {
        return Err(CryptoError::InvalidInputLength);
    }
    let header = &envelope[..DPAPI_HEADER_LEN];
    if &header[0..8] != DPAPI_MAGIC {
        return Err(CryptoError::InvalidParameter);
    }
    let version = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
    if version != DPAPI_VERSION {
        return Err(CryptoError::InvalidParameter);
    }
    let flags = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
    let mut nonce = [0u8; DPAPI_NONCE_LEN];
    nonce.copy_from_slice(&header[16..28]);
    let descr_len = u32::from_le_bytes([header[28], header[29], header[30], header[31]]) as usize;
    let pt_len = u32::from_le_bytes([header[32], header[33], header[34], header[35]]) as usize;
    if descr_len % 2 != 0 || pt_len > MAX_DPAPI_PAYLOAD_BYTES {
        return Err(CryptoError::InvalidInputLength);
    }
    let expected_ct_len = descr_len
        .checked_add(pt_len)
        .ok_or(CryptoError::InvalidInputLength)?;
    if expected_ct_len > MAX_DPAPI_PAYLOAD_BYTES {
        return Err(CryptoError::InvalidInputLength);
    }
    let expected_total = DPAPI_HEADER_LEN
        .checked_add(expected_ct_len)
        .and_then(|v| v.checked_add(DPAPI_TAG_LEN))
        .ok_or(CryptoError::InvalidInputLength)?;
    if envelope.len() != expected_total {
        return Err(CryptoError::InvalidInputLength);
    }
    let ciphertext = &envelope[DPAPI_HEADER_LEN..DPAPI_HEADER_LEN + expected_ct_len];
    let tag = &envelope[DPAPI_HEADER_LEN + expected_ct_len..];

    let mut env_key_bytes = dpapi_derive_key(master_key, entropy);
    let aes_key = AesKey::new(&env_key_bytes);
    env_key_bytes.fill(0);
    std::hint::black_box(&env_key_bytes);
    let aes_key = aes_key?;

    let combined = aes_gcm_decrypt(&aes_key, &nonce, header, ciphertext, tag)?;
    if combined.len() != expected_ct_len {
        return Err(CryptoError::InvalidInputLength);
    }
    let (descr_bytes, pt_bytes) = combined.split_at(descr_len);
    let mut description_utf16 = Vec::with_capacity(descr_len / 2);
    for pair in descr_bytes.chunks_exact(2) {
        description_utf16.push(u16::from_le_bytes([pair[0], pair[1]]));
    }
    Ok(DpapiUnprotected {
        plaintext: pt_bytes.to_vec(),
        description_utf16,
        flags,
    })
}

// ---- Minimal Pure-Rust ASN.1 DER & X.509 Parser ----

/// Borrowed ASN.1 DER TLV element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DerTlv<'a> {
    pub tag: u8,
    pub value: &'a [u8],
    pub total: &'a [u8],
    pub rest: &'a [u8],
}

/// Parses a single definite-length ASN.1 DER TLV element with strict bounds checking.
#[must_use]
pub fn parse_der_tlv(input: &[u8]) -> Option<DerTlv<'_>> {
    let &tag = input.first()?;
    // Reject ASN.1 high-tag-number form (multi-octet tags, X.690 §8.1.2.4).
    if (tag & 0x1F) == 0x1F {
        return None;
    }
    let &len_byte = input.get(1)?;
    let (header_len, value_len) = if (len_byte & 0x80) == 0 {
        (2usize, len_byte as usize)
    } else {
        let num_octets = (len_byte & 0x7F) as usize;
        if num_octets == 0 || num_octets > std::mem::size_of::<usize>() {
            return None;
        }
        let len_slice = input.get(2..2 + num_octets)?;
        if num_octets > 1 && len_slice[0] == 0 {
            return None;
        }
        let mut val = 0usize;
        for &b in len_slice {
            val = val.checked_shl(8)?.checked_add(b as usize)?;
        }
        // X.690 §10.1: DER lengths < 128 must use short form.
        if val < 0x80 {
            return None;
        }
        (2 + num_octets, val)
    };
    let end = header_len.checked_add(value_len)?;
    if end > input.len() {
        return None;
    }
    Some(DerTlv {
        tag,
        value: &input[header_len..end],
        total: &input[..end],
        rest: &input[end..],
    })
}

/// Encodes an ASN.1 DER length field into `out`.
pub fn push_der_length(len: usize, out: &mut Vec<u8>) {
    if len < 0x80 {
        out.push(len as u8);
    } else {
        let be = len.to_be_bytes();
        let first_nz = be.iter().position(|&b| b != 0).unwrap_or(be.len() - 1);
        let slice = &be[first_nz..];
        out.push(0x80 | (slice.len() as u8));
        out.extend_from_slice(slice);
    }
}

/// Wraps `content` in an ASN.1 DER TLV with the given `tag`.
#[must_use]
pub fn encode_der_tlv(tag: u8, content: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(content.len() + 6);
    out.push(tag);
    push_der_length(content.len(), &mut out);
    out.extend_from_slice(content);
    out
}

/// Decodes a DER base-128 unsigned subidentifier, rejecting non-minimal encodings and `u64` overflow.
fn decode_base128(bytes: &[u8], idx: &mut usize) -> Option<u64> {
    if *idx >= bytes.len() || bytes[*idx] == 0x80 {
        return None;
    }
    let mut val = 0u64;
    while *idx < bytes.len() {
        let b = bytes[*idx];
        *idx += 1;
        val = val.checked_mul(128)?.checked_add(u64::from(b & 0x7F))?;
        if (b & 0x80) == 0 {
            return Some(val);
        }
    }
    None
}

/// Decodes a DER OBJECT IDENTIFIER value slice into dotted-decimal form (e.g. `"2.5.4.3"`).
#[must_use]
pub fn decode_der_oid(bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() {
        return None;
    }
    use std::fmt::Write as _;
    let mut i = 0usize;
    let first = decode_base128(bytes, &mut i)?;
    let (arc0, arc1) = if first < 40 {
        (0u64, first)
    } else if first < 80 {
        (1u64, first - 40)
    } else {
        (2u64, first - 80)
    };
    let mut out = format!("{arc0}.{arc1}");
    let mut arcs = 2usize;
    while i < bytes.len() {
        if arcs >= MAX_DER_OID_ARCS {
            return None;
        }
        let val = decode_base128(bytes, &mut i)?;
        let _ = write!(out, ".{val}");
        arcs += 1;
    }
    Some(out)
}

fn parse_oid_arc(seg: &str) -> Option<u64> {
    if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    seg.parse().ok()
}

/// Encodes a dotted-decimal OID string (e.g. `"1.2.840.113549.1.1.1"`) as a DER OID TLV.
#[must_use]
pub fn encode_der_oid(oid: &str) -> Option<Vec<u8>> {
    let mut parts = oid.split('.');
    let first = parse_oid_arc(parts.next()?)?;
    let second = parse_oid_arc(parts.next()?)?;
    if first > 2 || (first < 2 && second >= 40) {
        return None;
    }
    let mut content = Vec::new();
    let head = first.checked_mul(40)?.checked_add(second)?;
    push_base128(head, &mut content);
    for (arcs, seg) in (2usize..).zip(parts) {
        if arcs >= MAX_DER_OID_ARCS {
            return None;
        }
        let arc = parse_oid_arc(seg)?;
        push_base128(arc, &mut content);
    }
    Some(encode_der_tlv(0x06, &content))
}

fn push_base128(mut value: u64, out: &mut Vec<u8>) {
    let mut tmp = [0u8; 10];
    let mut idx = tmp.len() - 1;
    tmp[idx] = (value & 0x7F) as u8;
    value >>= 7;
    while value > 0 {
        idx -= 1;
        tmp[idx] = ((value & 0x7F) as u8) | 0x80;
        value >>= 7;
    }
    out.extend_from_slice(&tmp[idx..]);
}

/// Encodes an ASN.1 `SubjectPublicKeyInfo` DER sequence from Win32 `CERT_PUBLIC_KEY_INFO` fields.
#[must_use]
pub fn encode_spki_der(
    alg_oid: &str,
    alg_params_der: &[u8],
    pub_key_bytes: &[u8],
    unused_bits: u8,
) -> Option<Vec<u8>> {
    let oid_tlv = encode_der_oid(alg_oid)?;
    let mut alg_seq_body = oid_tlv;
    if alg_params_der.is_empty() {
        alg_seq_body.extend_from_slice(&[0x05, 0x00]); // ASN.1 NULL
    } else {
        alg_seq_body.extend_from_slice(alg_params_der);
    }
    let alg_id_tlv = encode_der_tlv(0x30, &alg_seq_body);

    if unused_bits > 7 || (pub_key_bytes.is_empty() && unused_bits != 0) {
        return None;
    }
    let mut bit_body = Vec::with_capacity(1 + pub_key_bytes.len());
    bit_body.push(unused_bits);
    bit_body.extend_from_slice(pub_key_bytes);
    let bit_string_tlv = encode_der_tlv(0x03, &bit_body);

    let mut spki_body = Vec::with_capacity(alg_id_tlv.len() + bit_string_tlv.len());
    spki_body.extend_from_slice(&alg_id_tlv);
    spki_body.extend_from_slice(&bit_string_tlv);
    Some(encode_der_tlv(0x30, &spki_body))
}

/// Computes the CryptoAPI hash of an encoded `SubjectPublicKeyInfo` using `alg_id`.
#[must_use]
pub fn hash_public_key_info(alg_id: u32, spki_bytes: &[u8]) -> Option<Vec<u8>> {
    let effective = if alg_id == 0 { CALG_SHA1 } else { alg_id };
    match effective {
        CALG_MD5 => {
            let mut h = Md5::new();
            h.update(spki_bytes);
            Some(h.finalize().to_vec())
        }
        CALG_SHA1 => {
            let mut h = Sha1::new();
            h.update(spki_bytes);
            Some(h.finalize().to_vec())
        }
        CALG_SHA_256 => {
            let mut h = Sha256::new();
            h.update(spki_bytes);
            Some(h.finalize().to_vec())
        }
        CALG_SHA_384 => {
            let mut h = Sha384::new();
            h.update(spki_bytes);
            Some(h.finalize().to_vec())
        }
        CALG_SHA_512 => {
            let mut h = Sha512::new();
            h.update(spki_bytes);
            Some(h.finalize().to_vec())
        }
        _ => None,
    }
}

fn decode_asn1_string(tag: u8, bytes: &[u8]) -> String {
    match tag {
        // UTF8String, PrintableString, IA5String, NumericString, VisibleString
        0x0C | 0x12 | 0x13 | 0x16 | 0x1A => String::from_utf8_lossy(bytes).into_owned(),
        // BMPString (UTF-16BE)
        0x1E if bytes.len() % 2 == 0 => {
            let units: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|p| u16::from_be_bytes([p[0], p[1]]))
                .collect();
            String::from_utf16_lossy(&units)
        }
        // TeletexString / Latin-1 fallback
        _ => bytes.iter().map(|&b| b as char).collect(),
    }
}

fn parse_name_rdns(name_seq_value: &[u8]) -> Vec<(String, String)> {
    let mut rdns = Vec::new();
    let mut cur = name_seq_value;
    while let Some(set_tlv) = parse_der_tlv(cur) {
        cur = set_tlv.rest;
        if set_tlv.tag != 0x31 {
            continue;
        }
        let mut attr_cur = set_tlv.value;
        while let Some(attr_seq) = parse_der_tlv(attr_cur) {
            attr_cur = attr_seq.rest;
            if attr_seq.tag != 0x30 {
                continue;
            }
            let Some(oid_tlv) = parse_der_tlv(attr_seq.value) else {
                continue;
            };
            if oid_tlv.tag != 0x06 {
                continue;
            }
            let Some(val_tlv) = parse_der_tlv(oid_tlv.rest) else {
                continue;
            };
            if let Some(oid) = decode_der_oid(oid_tlv.value) {
                if rdns.len() >= MAX_X509_RDN_ATTRS {
                    return rdns;
                }
                let value = decode_asn1_string(val_tlv.tag, val_tlv.value);
                rdns.push((oid, value));
            }
        }
    }
    rdns
}

fn short_rdn_label(oid: &str) -> &str {
    match oid {
        "2.5.4.3" => "CN",
        "2.5.4.6" => "C",
        "2.5.4.7" => "L",
        "2.5.4.8" => "ST",
        "2.5.4.10" => "O",
        "2.5.4.11" => "OU",
        "1.2.840.113549.1.9.1" => "E",
        other => other,
    }
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m = i64::from(month);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn parse_two_digits(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 2 || !bytes[0].is_ascii_digit() || !bytes[1].is_ascii_digit() {
        return None;
    }
    Some(u32::from(bytes[0] - b'0') * 10 + u32::from(bytes[1] - b'0'))
}

fn parse_asn1_time_to_filetime(tag: u8, bytes: &[u8]) -> Option<u64> {
    let (year, rest) = match tag {
        // UTCTime: YYMMDDHHMMSSZ
        0x17 => {
            if bytes.len() != 13 || bytes[12] != b'Z' {
                return None;
            }
            let yy = parse_two_digits(&bytes[0..2])? as i64;
            let year = if yy >= 50 { 1900 + yy } else { 2000 + yy };
            (year, &bytes[2..])
        }
        // GeneralizedTime: YYYYMMDDHHMMSSZ
        0x18 => {
            if bytes.len() != 15 || bytes[14] != b'Z' {
                return None;
            }
            let c = parse_two_digits(&bytes[0..2])? as i64;
            let y = parse_two_digits(&bytes[2..4])? as i64;
            (c * 100 + y, &bytes[4..])
        }
        _ => return None,
    };
    let month = parse_two_digits(&rest[0..2])?;
    let day = parse_two_digits(&rest[2..4])?;
    let hour = parse_two_digits(&rest[4..6])?;
    let min = parse_two_digits(&rest[6..8])?;
    let sec = parse_two_digits(&rest[8..10])?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || hour > 23 || min > 59 || sec > 59 {
        return None;
    }
    let max_day = match month {
        2 if is_leap_year(year) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    if day > max_day {
        return None;
    }
    let unix_days = days_from_civil(year, month, day);
    let unix_secs = unix_days
        .checked_mul(86_400)?
        .checked_add(i64::from(hour) * 3_600 + i64::from(min) * 60 + i64::from(sec))?;
    const UNIX_TO_FILETIME_SECS: i64 = 11_644_473_600;
    let ft_secs = unix_secs.checked_add(UNIX_TO_FILETIME_SECS)?;
    if ft_secs < 0 {
        return None;
    }
    (ft_secs as u64).checked_mul(10_000_000)
}

/// Extracted metadata from a DER-encoded X.509 certificate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedX509Cert {
    pub version: u32,
    pub serial_number: Vec<u8>,
    pub sig_alg_oid: String,
    pub issuer_der: Vec<u8>,
    pub issuer_rdns: Vec<(String, String)>,
    pub not_before_filetime: u64,
    pub not_after_filetime: u64,
    pub subject_der: Vec<u8>,
    pub subject_rdns: Vec<(String, String)>,
    pub spki_alg_oid: String,
    pub spki_alg_params: Vec<u8>,
    pub spki_key_bytes: Vec<u8>,
    pub spki_unused_bits: u32,
    pub spki_der: Vec<u8>,
}

impl ParsedX509Cert {
    /// Attempts to parse a DER-encoded RFC 5280 X.509 `Certificate`.
    #[must_use]
    pub fn parse(der: &[u8]) -> Option<Self> {
        if der.len() > MAX_X509_CERT_BYTES {
            return None;
        }
        let cert_seq = parse_der_tlv(der)?;
        if cert_seq.tag != 0x30 || !cert_seq.rest.is_empty() {
            return None;
        }
        let tbs_seq = parse_der_tlv(cert_seq.value)?;
        if tbs_seq.tag != 0x30 {
            return None;
        }
        let mut cur = tbs_seq.value;
        let first = parse_der_tlv(cur)?;
        let (version, serial_tlv) = if first.tag == 0xA0 {
            let ver_tlv = parse_der_tlv(first.value)?;
            if ver_tlv.tag != 0x02 || ver_tlv.value.len() != 1 || !ver_tlv.rest.is_empty() {
                return None;
            }
            let ver = u32::from(ver_tlv.value[0]);
            if ver > 2 {
                return None;
            }
            let ser = parse_der_tlv(first.rest)?;
            (ver, ser)
        } else {
            (0u32, first)
        };
        if serial_tlv.tag != 0x02 || serial_tlv.value.is_empty() {
            return None;
        }
        cur = serial_tlv.rest;

        let sig_alg_seq = parse_der_tlv(cur)?;
        if sig_alg_seq.tag != 0x30 {
            return None;
        }
        let sig_alg_oid = parse_der_tlv(sig_alg_seq.value)
            .filter(|t| t.tag == 0x06)
            .and_then(|t| decode_der_oid(t.value))
            .unwrap_or_default();
        cur = sig_alg_seq.rest;

        let issuer_seq = parse_der_tlv(cur)?;
        if issuer_seq.tag != 0x30 {
            return None;
        }
        let issuer_rdns = parse_name_rdns(issuer_seq.value);
        cur = issuer_seq.rest;

        let validity_seq = parse_der_tlv(cur)?;
        if validity_seq.tag != 0x30 {
            return None;
        }
        let nb_tlv = parse_der_tlv(validity_seq.value)?;
        let na_tlv = parse_der_tlv(nb_tlv.rest)?;
        if !na_tlv.rest.is_empty() {
            return None;
        }
        let not_before_filetime = parse_asn1_time_to_filetime(nb_tlv.tag, nb_tlv.value)?;
        let not_after_filetime = parse_asn1_time_to_filetime(na_tlv.tag, na_tlv.value)?;
        if not_before_filetime > not_after_filetime {
            return None;
        }
        cur = validity_seq.rest;

        let subject_seq = parse_der_tlv(cur)?;
        if subject_seq.tag != 0x30 {
            return None;
        }
        let subject_rdns = parse_name_rdns(subject_seq.value);
        cur = subject_seq.rest;

        let spki_seq = parse_der_tlv(cur).filter(|t| t.tag == 0x30)?;
        let alg_seq = parse_der_tlv(spki_seq.value).filter(|t| t.tag == 0x30)?;
        let oid_tlv = parse_der_tlv(alg_seq.value).filter(|t| t.tag == 0x06)?;
        let spki_alg_oid = decode_der_oid(oid_tlv.value)?;
        let spki_alg_params = oid_tlv.rest.to_vec();
        let bit_tlv = parse_der_tlv(alg_seq.rest).filter(|t| t.tag == 0x03)?;
        if !bit_tlv.rest.is_empty() {
            return None;
        }
        let (&u, rest) = bit_tlv.value.split_first()?;
        if u > 7 || (rest.is_empty() && u != 0) {
            return None;
        }
        let spki_unused_bits = u32::from(u);
        let spki_key_bytes = rest.to_vec();
        let spki_der = spki_seq.total.to_vec();

        Some(Self {
            version,
            serial_number: serial_tlv.value.to_vec(),
            sig_alg_oid,
            issuer_der: issuer_seq.total.to_vec(),
            issuer_rdns,
            not_before_filetime,
            not_after_filetime,
            subject_der: subject_seq.total.to_vec(),
            subject_rdns,
            spki_alg_oid,
            spki_alg_params,
            spki_key_bytes,
            spki_unused_bits,
            spki_der,
        })
    }

    /// Formats a certificate Subject or Issuer name matching Win32 `CertGetNameString` semantics.
    #[must_use]
    pub fn format_name_string(
        &self,
        dw_type: u32,
        dw_flags: u32,
        attr_oid: Option<&str>,
    ) -> String {
        let rdns = if (dw_flags & CERT_NAME_ISSUER_FLAG) != 0 {
            &self.issuer_rdns
        } else {
            &self.subject_rdns
        };
        if rdns.is_empty() {
            return String::new();
        }
        match dw_type {
            CERT_NAME_EMAIL_TYPE => rdns
                .iter()
                .find(|(oid, _)| oid == "1.2.840.113549.1.9.1")
                .map(|(_, v)| v.clone())
                .unwrap_or_default(),
            CERT_NAME_RDN_TYPE => rdns
                .iter()
                .map(|(oid, v)| format!("{}={v}", short_rdn_label(oid)))
                .collect::<Vec<_>>()
                .join(", "),
            CERT_NAME_ATTR_TYPE => {
                let target = attr_oid.unwrap_or("2.5.4.3");
                rdns.iter()
                    .find(|(oid, _)| oid == target)
                    .map(|(_, v)| v.clone())
                    .unwrap_or_default()
            }
            CERT_NAME_SIMPLE_DISPLAY_TYPE | CERT_NAME_FRIENDLY_DISPLAY_TYPE => {
                for preferred in ["2.5.4.3", "2.5.4.10", "2.5.4.11", "1.2.840.113549.1.9.1"] {
                    if let Some((_, v)) = rdns.iter().find(|(oid, _)| oid == preferred) {
                        return v.clone();
                    }
                }
                rdns[0].1.clone()
            }
            _ => rdns[0].1.clone(),
        }
    }
}

/// Builds a minimal self-signed DER X.509 v3 certificate for testing and diagnostics.
#[cfg(test)]
pub(crate) fn build_test_x509_der(
    subject_cn: &str,
    issuer_cn: &str,
    org: Option<&str>,
    email: Option<&str>,
    spki_key_bytes: &[u8],
) -> Vec<u8> {
    fn rdn_attr(oid: &str, value: &str) -> Vec<u8> {
        let mut seq = encode_der_oid(oid).unwrap();
        seq.extend_from_slice(&encode_der_tlv(0x0C, value.as_bytes()));
        encode_der_tlv(0x31, &encode_der_tlv(0x30, &seq))
    }

    let mut issuer = Vec::new();
    issuer.extend_from_slice(&rdn_attr("2.5.4.3", issuer_cn));
    let issuer_tlv = encode_der_tlv(0x30, &issuer);

    let mut subject = Vec::new();
    if let Some(o) = org {
        subject.extend_from_slice(&rdn_attr("2.5.4.10", o));
    }
    subject.extend_from_slice(&rdn_attr("2.5.4.3", subject_cn));
    if let Some(e) = email {
        subject.extend_from_slice(&rdn_attr("1.2.840.113549.1.9.1", e));
    }
    let subject_tlv = encode_der_tlv(0x30, &subject);

    let version_tlv = encode_der_tlv(0xA0, &encode_der_tlv(0x02, &[2]));
    let serial_tlv = encode_der_tlv(0x02, &[0x01, 0x23, 0x45]);
    let mut sig_alg_body = encode_der_oid("1.2.840.113549.1.1.11").unwrap();
    sig_alg_body.extend_from_slice(&[0x05, 0x00]);
    let sig_alg_tlv = encode_der_tlv(0x30, &sig_alg_body);

    let mut validity_body = encode_der_tlv(0x17, b"260101000000Z");
    validity_body.extend_from_slice(&encode_der_tlv(0x17, b"360101000000Z"));
    let validity_tlv = encode_der_tlv(0x30, &validity_body);

    let spki_tlv = encode_spki_der("1.2.840.113549.1.1.1", &[], spki_key_bytes, 0).unwrap();

    let mut tbs_body = Vec::new();
    tbs_body.extend_from_slice(&version_tlv);
    tbs_body.extend_from_slice(&serial_tlv);
    tbs_body.extend_from_slice(&sig_alg_tlv);
    tbs_body.extend_from_slice(&issuer_tlv);
    tbs_body.extend_from_slice(&validity_tlv);
    tbs_body.extend_from_slice(&subject_tlv);
    tbs_body.extend_from_slice(&spki_tlv);
    let tbs_tlv = encode_der_tlv(0x30, &tbs_body);

    let mut cert_body = tbs_tlv;
    cert_body.extend_from_slice(&sig_alg_tlv);
    cert_body.extend_from_slice(&encode_der_tlv(0x03, &[0x00, 0xAA, 0xBB, 0xCC]));
    encode_der_tlv(0x30, &cert_body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::bcrypt::bcrypt_crypto::{
        aes_cbc_decrypt, aes_cbc_encrypt, aes_ecb_decrypt, aes_ecb_encrypt, pbkdf2_hmac,
    };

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
                let hi = (p[0] as char).to_digit(16).expect("valid hex") as u8;
                let lo = (p[1] as char).to_digit(16).expect("valid hex") as u8;
                (hi << 4) | lo
            })
            .collect()
    }

    #[test]
    fn rfc_1321_md5_and_rfc_2202_hmac_md5_sha1_vectors() {
        for (input, expected) in [
            (&b""[..], "d41d8cd98f00b204e9800998ecf8427e"),
            (b"a", "0cc175b9c0f1b6a831c399e269772661"),
            (b"abc", "900150983cd24fb0d6963f7d28e17f72"),
            (b"message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
            (
                b"abcdefghijklmnopqrstuvwxyz",
                "c3fcd3d76192e4007dfb496cca67e13b",
            ),
            (
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
                "d174ab98d277d9f5a5611c2c9f419d9f",
            ),
            (
                b"12345678901234567890123456789012345678901234567890123456789012345678901234567890",
                "57edf4a22be3c955ac49da2e2107b67a",
            ),
        ] {
            let mut h = Md5::new();
            let mid = input.len() / 2;
            h.update(&input[..mid]);
            h.update(&input[mid..]);
            assert_eq!(to_hex(&h.finalize()), expected);
        }

        // RFC 2202 HMAC-MD5 Test Cases 1, 2, 6
        assert_eq!(
            to_hex(&HmacMd5::mac(&[0x0Bu8; 16], b"Hi There")),
            "9294727a3638bb1c13f48ef8158bfc9d"
        );
        assert_eq!(
            to_hex(&HmacMd5::mac(b"Jefe", b"what do ya want for nothing?")),
            "750c783e6ab0b503eaa86e310a5db738"
        );
        assert_eq!(
            to_hex(&HmacMd5::mac(
                &[0xAAu8; 80],
                b"Test Using Larger Than Block-Size Key - Hash Key First"
            )),
            "6b1ab7fe4bd7bf8f0b62e6ce61b9d0cd"
        );

        // RFC 6070 PBKDF2-HMAC-SHA1 Test Cases (c=1, 2, 4096)
        let mut dk = [0u8; 20];
        pbkdf2_hmac::<Sha1>(b"password", b"salt", 1, &mut dk).unwrap();
        assert_eq!(to_hex(&dk), "0c60c80f961f0e71f3a9b524af6012062fe037a6");
        pbkdf2_hmac::<Sha1>(b"password", b"salt", 2, &mut dk).unwrap();
        assert_eq!(to_hex(&dk), "ea6c014dc72d6f8ccd1ed92ace1d41f0d8de8957");
        pbkdf2_hmac::<Sha1>(b"password", b"salt", 4096, &mut dk).unwrap();
        assert_eq!(to_hex(&dk), "4b007901b765489abead49d926f721d065a429c1");
    }

    #[test]
    fn fips_197_aes192_ecb_cbc_and_sp800_38a_cfb_vectors() {
        // FIPS 197 Appendix C.2 (AES-192)
        let k192 = from_hex("000102030405060708090a0b0c0d0e0f1011121314151617");
        let pt: [u8; 16] = from_hex("00112233445566778899aabbccddeeff")
            .try_into()
            .unwrap();
        let aes192 = AesKey::new(&k192).unwrap();
        let ct192 = aes_ecb_encrypt(&aes192, &pt, false).unwrap();
        assert_eq!(to_hex(&ct192), "dda97ca4864cdfe06eaf70a0ec0d7191");
        assert_eq!(aes_ecb_decrypt(&aes192, &ct192, false).unwrap(), pt);

        // NIST SP 800-38A F.2.3 (AES-192-CBC)
        let k192_cbc = from_hex("8e73b0f7da0e6452c810f32b809079e562f8ead2522c6b7b");
        let cbc_pt = from_hex(
            "6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e51\
             30c81c46a35ce411e5fbc1191a0a52eff69f2445df4f9b17ad2b417be66c3710",
        );
        let iv0: [u8; 16] = from_hex("000102030405060708090a0b0c0d0e0f")
            .try_into()
            .unwrap();
        let key192_cbc = AesKey::new(&k192_cbc).unwrap();
        let mut iv_e = iv0;
        let ct_cbc = aes_cbc_encrypt(&key192_cbc, &mut iv_e, &cbc_pt, false).unwrap();
        assert_eq!(
            to_hex(&ct_cbc),
            "4f021db243bc633d7178183a9fa071e8b4d9ada9ad7dedf4e5e738763f69145a\
             571b242012fb7ae07fa9baac3df102e008b0e27988598881d920a9e64f5615cd"
        );
        let mut iv_d = iv0;
        assert_eq!(
            aes_cbc_decrypt(&key192_cbc, &mut iv_d, &ct_cbc, false).unwrap(),
            cbc_pt
        );

        // NIST SP 800-38A F.3.13 (AES-128-CFB128)
        let k128 = AesKey::new(&from_hex("2b7e151628aed2a6abf7158809cf4f3c")).unwrap();
        let mut cfb_iv_e = iv0;
        let cfb_ct = aes_cfb_encrypt(&k128, &mut cfb_iv_e, &cbc_pt, 16).unwrap();
        assert_eq!(
            to_hex(&cfb_ct),
            "3b3fd92eb72dad20333449f8e83cfb4ac8a64537a0b3a93fcde3cdad9f1ce58b\
             26751f67a3cbb140b1808cf187a4f4dfc04b05357c5d1c0eeac4c66f9ff7f2e6"
        );
        let mut cfb_iv_d = iv0;
        assert_eq!(
            aes_cfb_decrypt(&k128, &mut cfb_iv_d, &cfb_ct, 16).unwrap(),
            cbc_pt
        );

        // NIST SP 800-38A F.3.1 (AES-128-CFB8)
        let cfb8_pt = from_hex("6bc1bee22e409f96e93d7e117393172aae2d");
        let mut cfb8_iv_e = iv0;
        let cfb8_ct = aes_cfb_encrypt(&k128, &mut cfb8_iv_e, &cfb8_pt, 1).unwrap();
        assert_eq!(to_hex(&cfb8_ct), "3b79424c9c0dd436bace9e0ed4586a4f32b9");
        let mut cfb8_iv_d = iv0;
        assert_eq!(
            aes_cfb_decrypt(&k128, &mut cfb8_iv_d, &cfb8_ct, 1).unwrap(),
            cfb8_pt
        );

        // NIST SP 800-38A F.3.17 (AES-256-CFB128)
        let k256 = AesKey::new(&from_hex(
            "603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4",
        ))
        .unwrap();
        let mut iv256_e = iv0;
        let cfb256_ct = aes_cfb_encrypt(&k256, &mut iv256_e, &cbc_pt, 16).unwrap();
        assert_eq!(
            to_hex(&cfb256_ct),
            "dc7e84bfda79164b7ecd8486985d386039ffed143b28b1c832113c6331e5407b\
             df10132415e54b92a13ed0a8267ae2f975a385741ab9cef82031623d55b1e471"
        );
        let mut iv256_d = iv0;
        assert_eq!(
            aes_cfb_decrypt(&k256, &mut iv256_d, &cfb256_ct, 16).unwrap(),
            cbc_pt
        );
    }

    #[test]
    fn key_data_blob_dpapi_and_x509_der_roundtrips() {
        // KeyDataBlob
        let key = [0x42u8; 32];
        let blob = encode_key_data_blob(&key);
        assert_eq!(decode_key_data_blob(&blob).unwrap(), &key[..]);
        let mut bad_blob = blob.clone();
        bad_blob[0] ^= 0xFF;
        assert_eq!(
            decode_key_data_blob(&bad_blob),
            Err(CryptoError::InvalidParameter)
        );
        assert_eq!(
            decode_key_data_blob(&encode_key_data_blob(&[0u8; 15])),
            Err(CryptoError::InvalidKeyLength)
        );

        // DPAPI envelope round-trip, entropy binding, and tamper rejection
        let master = [0x77u8; 32];
        let descr: Vec<u16> = "Local App Token".encode_utf16().collect();
        let env =
            dpapi_protect(&master, b"secret-token-value", &descr, b"entropy-A", 0x01).unwrap();
        let dec = dpapi_unprotect(&master, &env, b"entropy-A").unwrap();
        assert_eq!(dec.plaintext, b"secret-token-value");
        assert_eq!(dec.description_utf16, descr);
        assert_eq!(dec.flags, 0x01);

        assert_eq!(
            dpapi_unprotect(&master, &env, b"entropy-B"),
            Err(CryptoError::AuthTagMismatch)
        );
        let mut tampered = env.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        assert_eq!(
            dpapi_unprotect(&master, &tampered, b"entropy-A"),
            Err(CryptoError::AuthTagMismatch)
        );

        // X.509 DER parsing and name formatting
        let der = build_test_x509_der(
            "desktop.example.local",
            "Sandbox Root CA",
            Some("AnotherLayer Org"),
            Some("user@example.local"),
            &[0x30, 0x05, 0x02, 0x01, 0x03, 0x02, 0x01],
        );
        let parsed = ParsedX509Cert::parse(&der).expect("valid DER cert");
        assert_eq!(parsed.version, 2);
        assert_eq!(parsed.serial_number, vec![0x01, 0x23, 0x45]);
        assert_eq!(
            parsed.format_name_string(CERT_NAME_SIMPLE_DISPLAY_TYPE, 0, None),
            "desktop.example.local"
        );
        assert_eq!(
            parsed.format_name_string(CERT_NAME_SIMPLE_DISPLAY_TYPE, CERT_NAME_ISSUER_FLAG, None),
            "Sandbox Root CA"
        );
        assert_eq!(
            parsed.format_name_string(CERT_NAME_EMAIL_TYPE, 0, None),
            "user@example.local"
        );
        assert_eq!(
            parsed.format_name_string(CERT_NAME_ATTR_TYPE, 0, Some("2.5.4.10")),
            "AnotherLayer Org"
        );
        assert!(parsed
            .format_name_string(CERT_NAME_RDN_TYPE, 0, None)
            .contains("CN=desktop.example.local"));
        assert!(parsed.not_before_filetime > 0);
        assert!(parsed.not_after_filetime > parsed.not_before_filetime);

        // CryptHashPublicKeyInfo hashing via SPKI DER
        let h_sha256 = hash_public_key_info(CALG_SHA_256, &parsed.spki_der).unwrap();
        assert_eq!(h_sha256.len(), 32);
        assert_eq!(
            hash_public_key_info(CALG_MD5, &parsed.spki_der)
                .unwrap()
                .len(),
            16
        );
        assert_eq!(
            hash_public_key_info(CALG_SHA1, &parsed.spki_der)
                .unwrap()
                .len(),
            20
        );
        assert_eq!(
            hash_public_key_info(0, &parsed.spki_der).unwrap(),
            hash_public_key_info(CALG_SHA1, &parsed.spki_der).unwrap()
        );
        assert!(hash_public_key_info(0xFFFF, &parsed.spki_der).is_none());

        // Malformed DER never panics
        assert!(ParsedX509Cert::parse(&[]).is_none());
        assert!(ParsedX509Cert::parse(&[0x30, 0x82, 0xFF, 0xFF]).is_none());
        assert!(ParsedX509Cert::parse(&[0x30, 0x03, 0x02, 0x01, 0x01]).is_none());
    }

    #[test]
    fn bcrypt_crypt32_kat_streaming_duplicate_and_aead_validation() {
        // 1. MD5 & HMAC-MD5 streaming chunking and clone independence
        let payload = b"The quick brown fox jumps over the lazy dog";
        let mut whole = Md5::new();
        whole.update(payload);
        let expected_md5 = whole.finalize();

        let mut streamed = Md5::new();
        for b in payload {
            streamed.update(std::slice::from_ref(b));
        }
        let mut dup = streamed.clone();
        dup.update(b"!");
        assert_eq!(streamed.finalize(), expected_md5);
        assert_ne!(dup.finalize(), expected_md5);

        // HMAC-MD5 empty message with 16-byte key, empty key, and exact block-size (64-byte) key
        assert_eq!(
            to_hex(&HmacMd5::mac(&[0x0Bu8; 16], b"")),
            "c9e99a43cd8fa24a840aa85c7cca0061"
        );
        assert_eq!(
            to_hex(&HmacMd5::mac(b"", b"")),
            "74e6f7298a9c2d168935f58c001bad88"
        );
        let mut hmac_stream = HmacMd5::new(&[0xAAu8; 64]);
        hmac_stream.update(b"hello ");
        let mut hmac_dup = hmac_stream.clone();
        hmac_stream.update(b"world");
        hmac_dup.update(b"other");
        assert_eq!(
            hmac_stream.finalize(),
            HmacMd5::mac(&[0xAAu8; 64], b"hello world")
        );
        assert_eq!(
            hmac_dup.finalize(),
            HmacMd5::mac(&[0xAAu8; 64], b"hello other")
        );

        // 2. AES-GCM round-trip, auth-tag mismatch, and AAD mismatch rejection
        let key = AesKey::new(&[0x42u8; 32]).unwrap();
        let nonce = [0x01u8; 12];
        let aad = b"header-aad";
        let msg = b"authenticated payload";
        let (ct, mut tag) = aes_gcm_encrypt(&key, &nonce, aad, msg, 16).unwrap();
        assert_eq!(aes_gcm_decrypt(&key, &nonce, aad, &ct, &tag).unwrap(), msg);
        assert_eq!(
            aes_gcm_decrypt(&key, &nonce, b"wrong-aad", &ct, &tag),
            Err(CryptoError::AuthTagMismatch)
        );
        tag[0] ^= 0x80;
        assert_eq!(
            aes_gcm_decrypt(&key, &nonce, aad, &ct, &tag),
            Err(CryptoError::AuthTagMismatch)
        );

        // 3. AES-CBC PKCS#7 padding validation
        let iv0 = [0x00u8; 16];
        let mut iv_e = iv0;
        let cbc_ct = aes_cbc_encrypt(&key, &mut iv_e, b"short", true).unwrap();
        let mut iv_d = iv0;
        assert_eq!(
            aes_cbc_decrypt(&key, &mut iv_d, &cbc_ct, true).unwrap(),
            b"short"
        );
        let mut bad_pad = cbc_ct.clone();
        let last = bad_pad.len() - 1;
        bad_pad[last] ^= 0x01;
        let mut iv_d2 = iv0;
        assert!(aes_cbc_decrypt(&key, &mut iv_d2, &bad_pad, true).is_err());

        // 4. AES-CFB invalid feedback size rejection and streaming equivalence
        let mut iv_cfb = iv0;
        assert_eq!(
            aes_cfb_encrypt(&key, &mut iv_cfb, b"abc", 0),
            Err(CryptoError::InvalidParameter)
        );
        assert_eq!(
            aes_cfb_decrypt(&key, &mut iv_cfb, b"abc", 17),
            Err(CryptoError::InvalidParameter)
        );
        let mut iv_cfb_one = iv0;
        let full = aes_cfb_encrypt(&key, &mut iv_cfb_one, b"0123456789abcdefXYZ", 1).unwrap();
        let mut iv_cfb_split = iv0;
        let mut part = aes_cfb_encrypt(&key, &mut iv_cfb_split, b"01234567", 1).unwrap();
        part.extend_from_slice(
            &aes_cfb_encrypt(&key, &mut iv_cfb_split, b"89abcdefXYZ", 1).unwrap(),
        );
        assert_eq!(full, part);

        // 5. DER strictness: non-minimal length, multi-byte OID first arc, non-UTC time, unused_bits
        assert!(parse_der_tlv(&[0x04, 0x81, 0x05, 1, 2, 3, 4, 5]).is_none());
        let encoded_oid = encode_der_oid("2.999.1").expect("valid OID");
        let oid_tlv = parse_der_tlv(&encoded_oid).expect("valid OID TLV");
        assert_eq!(decode_der_oid(oid_tlv.value).as_deref(), Some("2.999.1"));
        assert!(decode_der_oid(&[0x80, 0x01]).is_none());
        assert!(encode_spki_der("1.2.840.113549.1.1.1", &[], &[0x01], 8).is_none());

        assert!(parse_asn1_time_to_filetime(0x17, b"260101000000X").is_none());
        assert!(parse_asn1_time_to_filetime(0x18, b"20260101000000+0200").is_none());
        assert!(parse_asn1_time_to_filetime(0x18, b"20250229000000Z").is_none());
        assert!(parse_asn1_time_to_filetime(0x18, b"20240229000000Z").is_some());

        // 6. DPAPI edge cases: empty payload/description, odd descr_len, truncated, trailing byte
        let master = [0x99u8; 32];
        let empty_env = dpapi_protect(&master, &[], &[], &[], 0).unwrap();
        let dec = dpapi_unprotect(&master, &empty_env, &[]).unwrap();
        assert!(dec.plaintext.is_empty());
        assert!(dec.description_utf16.is_empty());

        let mut odd_descr = empty_env.clone();
        odd_descr[28..32].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            dpapi_unprotect(&master, &odd_descr, &[]),
            Err(CryptoError::InvalidInputLength)
        );
        assert_eq!(
            dpapi_unprotect(&master, &empty_env[..empty_env.len() - 1], &[]),
            Err(CryptoError::InvalidInputLength)
        );
        let mut trailing = empty_env;
        trailing.push(0xAA);
        assert_eq!(
            dpapi_unprotect(&master, &trailing, &[]),
            Err(CryptoError::InvalidInputLength)
        );
    }

    #[test]
    fn bcrypt_crypt32_fuzz_1000_malformed_and_truncated_no_panics() {
        let mut seed: u64 = 0x682B_C2A7_55AA_1234;
        let mut next_u64 = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let master = [0x33u8; 32];
        let aes_key = AesKey::new(&[0x55u8; 16]).unwrap();

        for i in 0..1000usize {
            let len = (next_u64() as usize) % 192;
            let mut buf = vec![0u8; len];
            for b in &mut buf {
                *b = (next_u64() & 0xFF) as u8;
            }

            let _ = parse_der_tlv(&buf);
            let _ = decode_der_oid(&buf);
            let _ = ParsedX509Cert::parse(&buf);
            let _ = decode_key_data_blob(&buf);
            let _ = dpapi_unprotect(&master, &buf, &buf[..len.min(8)]);
            let _ = hash_public_key_info(CALG_SHA_256, &buf);
            let _ = hash_public_key_info((i as u32) | 0x8000, &buf);

            let feedback = (next_u64() as usize) % 20;
            let mut iv_e = [0u8; 16];
            let mut iv_d = [0u8; 16];
            if let Ok(ct) = aes_cfb_encrypt(&aes_key, &mut iv_e, &buf, feedback) {
                let pt = aes_cfb_decrypt(&aes_key, &mut iv_d, &ct, feedback).unwrap();
                assert_eq!(pt, buf);
            }

            // Verify MD5 incremental chunking matches single-shot for arbitrary splits.
            let mut h1 = Md5::new();
            h1.update(&buf);
            let mut h2 = Md5::new();
            let mut off = 0usize;
            while off < buf.len() {
                let step = 1 + ((next_u64() as usize) % 37);
                let end = (off + step).min(buf.len());
                h2.update(&buf[off..end]);
                off = end;
            }
            assert_eq!(h1.finalize(), h2.finalize());
        }
    }
}
