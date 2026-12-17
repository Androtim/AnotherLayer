//! Pure-Rust Windows CNG (`bcrypt.dll`) CSPRNG and FIPS 180-4 SHA-256 / SHA-1 primitives.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/bcrypt/
// Spec: https://csrc.nist.gov/pubs/fips/180-4/upd1/final

use super::{
    default_os_ext, read_wstr_bounded, NTSTATUS_BUFFER_TOO_SMALL, NTSTATUS_INVALID_HANDLE,
    NTSTATUS_INVALID_PARAMETER, NTSTATUS_NOT_FOUND, NTSTATUS_NOT_IMPLEMENTED,
    NTSTATUS_NOT_SUPPORTED, NTSTATUS_SUCCESS, NTSTATUS_UNSUCCESSFUL,
};
use al_core::{
    AlError, ErrorKind, FlightRecorder, HleCallDisposition, SubsystemDomain, TelemetryValue,
};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

const BCRYPT_DLL: &str = "bcrypt.dll";

/// Flag for `BCryptGenRandom` to use the system-preferred CSPRNG (`hAlgorithm == NULL`).
pub const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
/// Flag for `BCryptCreateHash` to allow reusing the hash handle across `BCryptFinishHash` calls.
pub const BCRYPT_HASH_REUSABLE_FLAG: u32 = 0x0000_0020;

const MAX_BCRYPT_RANDOM_BYTES: usize = 64 * 1024 * 1024;
const SHA256_DIGEST_LEN: usize = 32;
const SHA1_DIGEST_LEN: usize = 20;
const HASH_BLOCK_LEN: usize = 64;
const HASH_OBJECT_LEN: u32 = 256;

/// Supported CNG algorithm classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BcryptAlgKind {
    Sha256,
    Sha1,
    Rng,
}

impl BcryptAlgKind {
    fn from_alg_id(name: &str) -> Option<Self> {
        let upper = name.trim().to_ascii_uppercase();
        match upper.as_str() {
            "SHA256" => Some(Self::Sha256),
            "SHA1" => Some(Self::Sha1),
            "RNG" => Some(Self::Rng),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sha256 => "SHA256",
            Self::Sha1 => "SHA1",
            Self::Rng => "RNG",
        }
    }

    #[must_use]
    pub const fn digest_len(self) -> Option<u32> {
        match self {
            Self::Sha256 => Some(SHA256_DIGEST_LEN as u32),
            Self::Sha1 => Some(SHA1_DIGEST_LEN as u32),
            Self::Rng => None,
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

#[derive(Debug, Clone)]
enum HashEngine {
    Sha256(Sha256),
    Sha1(Sha1),
}

impl HashEngine {
    fn new(kind: BcryptAlgKind) -> Option<Self> {
        match kind {
            BcryptAlgKind::Sha256 => Some(Self::Sha256(Sha256::new())),
            BcryptAlgKind::Sha1 => Some(Self::Sha1(Sha1::new())),
            BcryptAlgKind::Rng => None,
        }
    }

    fn alg_kind(&self) -> BcryptAlgKind {
        match self {
            Self::Sha256(_) => BcryptAlgKind::Sha256,
            Self::Sha1(_) => BcryptAlgKind::Sha1,
        }
    }

    fn update(&mut self, data: &[u8]) {
        match self {
            Self::Sha256(h) => h.update(data),
            Self::Sha1(h) => h.update(data),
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
            Self::Sha1(h) => {
                let digest = h.clone().finalize().to_vec();
                if reusable {
                    *h = Sha1::new();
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

/// Thread-safe per-instance CNG (`bcrypt.dll`) provider & hash state.
#[derive(Debug)]
pub struct BcryptStore {
    next_handle: AtomicU64,
    algorithms: Mutex<BTreeMap<u64, BcryptAlgKind>>,
    hashes: Mutex<BTreeMap<u64, HashEntry>>,
}

impl Default for BcryptStore {
    fn default() -> Self {
        Self::new()
    }
}

impl BcryptStore {
    /// Creates an isolated CNG algorithm and hash handle store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_handle: AtomicU64::new(0x4243_0000_0000_0001),
            algorithms: Mutex::new(BTreeMap::new()),
            hashes: Mutex::new(BTreeMap::new()),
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

    /// Opens an algorithm provider (`SHA256`, `SHA1`, or `RNG`).
    pub fn open_algorithm_provider(
        &self,
        alg_id: &str,
        recorder: Option<&FlightRecorder>,
    ) -> Result<u64, i32> {
        let Some(kind) = BcryptAlgKind::from_alg_id(alg_id) else {
            return Err(NTSTATUS_NOT_FOUND);
        };
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.algorithms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, kind);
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

    /// Queries a CNG property (`ObjectLength`, `HashDigestLength`, `HashBlockLength`, `AlgorithmName`).
    pub fn get_property(
        &self,
        handle: u64,
        property_name: &str,
        recorder: Option<&FlightRecorder>,
    ) -> Result<Vec<u8>, i32> {
        let alg = self
            .algorithms
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&handle)
            .copied()
            .or_else(|| {
                self.hashes
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&handle)
                    .map(|h| h.engine.alg_kind())
            })
            .ok_or(NTSTATUS_INVALID_HANDLE)?;

        if let Some(rec) = recorder {
            rec.record_hle_call(BCRYPT_DLL, "BCryptGetProperty", HleCallDisposition::Handled);
        }

        match property_name {
            "ObjectLength" => match alg {
                BcryptAlgKind::Sha256 | BcryptAlgKind::Sha1 => {
                    Ok(HASH_OBJECT_LEN.to_le_bytes().to_vec())
                }
                BcryptAlgKind::Rng => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "HashDigestLength" => alg
                .digest_len()
                .map(|len| len.to_le_bytes().to_vec())
                .ok_or(NTSTATUS_NOT_SUPPORTED),
            "HashBlockLength" => match alg {
                BcryptAlgKind::Sha256 | BcryptAlgKind::Sha1 => {
                    Ok((HASH_BLOCK_LEN as u32).to_le_bytes().to_vec())
                }
                BcryptAlgKind::Rng => Err(NTSTATUS_NOT_SUPPORTED),
            },
            "AlgorithmName" => {
                let mut bytes = Vec::new();
                for unit in alg.as_str().encode_utf16().chain(std::iter::once(0)) {
                    bytes.extend_from_slice(&unit.to_le_bytes());
                }
                Ok(bytes)
            }
            _ => Err(NTSTATUS_NOT_SUPPORTED),
        }
    }

    /// Creates a hash handle for `SHA256` or `SHA1`.
    pub fn create_hash(
        &self,
        alg_handle: u64,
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
        let Some(engine) = HashEngine::new(alg) else {
            return Err(NTSTATUS_NOT_SUPPORTED);
        };
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                HashEntry {
                    engine,
                    reusable: (flags & BCRYPT_HASH_REUSABLE_FLAG) != 0,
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
            if alg != Some(BcryptAlgKind::Rng) {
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

win64_abi_fn!(hle_bcrypt_gen_random(
    h_algorithm: *mut c_void,
    pb_buffer: *mut u8,
    cb_buffer: u32,
    dw_flags: u32,
) -> i32 {
    if pb_buffer.is_null() || (pb_buffer as usize) < 0x10000 {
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
    _dw_flags: u32,
) -> i32 {
    if ph_algorithm.is_null() || (ph_algorithm as usize) < 0x10000 {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { *ph_algorithm = std::ptr::null_mut() };
    let Some(alg_id) = (unsafe { read_wstr_bounded(psz_alg_id, 256) }) else {
        return NTSTATUS_INVALID_PARAMETER;
    };
    let ctx = default_os_ext();
    match ctx.bcrypt.open_algorithm_provider(&alg_id, ctx.recorder()) {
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
    if h_object.is_null() || pcb_result.is_null() || (pcb_result as usize) < 0x10000 {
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
    if (pb_output as usize) < 0x10000 {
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

win64_abi_fn!(hle_bcrypt_create_hash(
    h_algorithm: *mut c_void,
    ph_hash: *mut *mut c_void,
    pb_hash_object: *mut u8,
    cb_hash_object: u32,
    pb_secret: *const u8,
    cb_secret: u32,
    dw_flags: u32,
) -> i32 {
    if ph_hash.is_null() || (ph_hash as usize) < 0x10000 {
        return NTSTATUS_INVALID_PARAMETER;
    }
    unsafe { *ph_hash = std::ptr::null_mut() };
    if h_algorithm.is_null() {
        return NTSTATUS_INVALID_HANDLE;
    }
    if !pb_secret.is_null() && cb_secret > 0 {
        return NTSTATUS_NOT_IMPLEMENTED;
    }
    if !pb_hash_object.is_null() {
        if (pb_hash_object as usize) < 0x10000 {
            return NTSTATUS_INVALID_PARAMETER;
        }
        if cb_hash_object < HASH_OBJECT_LEN {
            return NTSTATUS_BUFFER_TOO_SMALL;
        }
    }
    let ctx = default_os_ext();
    match ctx
        .bcrypt
        .create_hash(h_algorithm as usize as u64, dw_flags, ctx.recorder())
    {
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
    if cb_input > 0 && (pb_input.is_null() || (pb_input as usize) < 0x10000) {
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
    if pb_output.is_null() || (pb_output as usize) < 0x10000 {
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

pub(super) fn lookup_export(sym: &str) -> Option<u64> {
    let addr: usize = match sym {
        "BCryptGenRandom" => hle_bcrypt_gen_random as *const () as usize,
        "BCryptOpenAlgorithmProvider" => hle_bcrypt_open_algorithm_provider as *const () as usize,
        "BCryptCloseAlgorithmProvider" => hle_bcrypt_close_algorithm_provider as *const () as usize,
        "BCryptGetProperty" => hle_bcrypt_get_property as *const () as usize,
        "BCryptCreateHash" => hle_bcrypt_create_hash as *const () as usize,
        "BCryptHashData" => hle_bcrypt_hash_data as *const () as usize,
        "BCryptFinishHash" => hle_bcrypt_finish_hash as *const () as usize,
        "BCryptDestroyHash" => hle_bcrypt_destroy_hash as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}
