//! Sandboxed pure-Rust Win64 HLE extensions for `ninja.exe`, `sqlite3.exe`,
//! `watchexec.exe`, and `cmake.exe` (`kernel32`/`ntdll` job/process/pipe/semaphore/
//! console/locale/threadpool/file helpers, `advapi32` CryptoAPI hash + `RegEnumKeyW`,
//! `ws2_32` WSA event/socket helpers, `crypt32` PFX/ASN.1 helpers, `secur32`
//! `InitSecurityInterfaceW`, `dbghelp` `SymGetModuleBase64`, `iphlpapi` `if_nametoindex`,
//! `ole32` bind/ROT helpers, `user32` `CharPrevExA`, and `oleaut32` `SafeArrayDestroy`).
//!
//! Built with Rust `std` only: zero external crates, zero `std::net`, zero host
//! username/hostname/environment reads, and zero GPU/Vulkan dependencies.

use super::bcrypt::{
    bcrypt_crypto::{Sha384, Sha512},
    Sha1, Sha256,
};
use super::godot_batch5::SafeArray;
use super::sdl3_raylib_wgpu::{compare_str_order, read_counted_wstr};
use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, secur32_ext, ERROR_FILE_NOT_FOUND,
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_MORE_DATA,
    ERROR_SUCCESS,
};
use crate::resolver::ImportResolution;
use crate::threading::ThreadingRuntime;
use crate::vfs::VfsRouter;
use crate::winsock_sandbox::{SandboxSockAddr, WinsockSandbox};
use al_core::{FlightRecorder, HleCallDisposition, HostCpuFeatures, ProvenanceMetadata, RunKind};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{SystemTime as StdSystemTime, UNIX_EPOCH};

const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const NTDLL_DLL: &str = "ntdll.dll";
const ADVAPI32_DLL: &str = "advapi32.dll";
const WS2_32_DLL: &str = "ws2_32.dll";
const WSOCK32_DLL: &str = "wsock32.dll";
const CRYPT32_DLL: &str = "crypt32.dll";
const SECUR32_DLL: &str = "secur32.dll";
const SSPICLI_DLL: &str = "sspicli.dll";
const DBGHELP_DLL: &str = "dbghelp.dll";
const IPHLPAPI_DLL: &str = "iphlpapi.dll";
const OLE32_DLL: &str = "ole32.dll";
const COMBASE_DLL: &str = "combase.dll";
const USER32_DLL: &str = "user32.dll";
const OLEAUT32_DLL: &str = "oleaut32.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VAL: usize = usize::MAX;

const STATUS_SUCCESS: i32 = 0;
const STATUS_INVALID_HANDLE: i32 = 0xC000_0008u32 as i32;
const S_OK: i32 = 0;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
const SEC_E_UNSUPPORTED_FUNCTION: i32 = 0x8009_0302u32 as i32;

const ERROR_BAD_LENGTH: u32 = 24;
const ERROR_INVALID_DATA: u32 = 13;
const ERROR_NOT_FOUND: u32 = 1168;
const ERROR_NO_MORE_FILES: u32 = 18;
const NTE_BAD_ALGID: u32 = 0x8009_0008;
const NTE_BAD_TYPE: u32 = 0x8009_000A;

const SOCKET_ERROR: i32 = -1;
const WSAEINVAL: i32 = 10022;
const WSAEFAULT: i32 = 10014;
const WSAENOTSOCK: i32 = 10038;
const WSA_WAIT_FAILED: u32 = 0xFFFF_FFFF;

const FD_READ: i32 = 0x001;
const FD_WRITE: i32 = 0x002;
const FD_ACCEPT: i32 = 0x008;
const FD_CONNECT: i32 = 0x010;
const FD_CLOSE: i32 = 0x020;

const CALG_MD5: u32 = 0x0000_8003;
const CALG_SHA1: u32 = 0x0000_8004;
const CALG_SHA_256: u32 = 0x0000_800C;
const CALG_SHA_384: u32 = 0x0000_800D;
const CALG_SHA_512: u32 = 0x0000_800E;

const HP_ALGID: u32 = 0x0001;
const HP_HASHVAL: u32 = 0x0002;
const HP_HASHSIZE: u32 = 0x0004;

const CRYPT_DECODE_ALLOC_FLAG: u32 = 0x0000_8000;
const CERT_QUERY_CONTENT_CERT: u32 = 1;
const CERT_QUERY_CONTENT_PKCS7_SIGNED: u32 = 8;
const CERT_QUERY_CONTENT_PFX: u32 = 12;
const CERT_QUERY_FORMAT_BINARY: u32 = 1;
const CERT_QUERY_FORMAT_BASE64_ENCODED: u32 = 2;
const CERT_QUERY_OBJECT_FILE: u32 = 1;
const CERT_QUERY_OBJECT_BLOB: u32 = 2;

const DATE_LONGDATE: u32 = 0x0000_0002;
const TIME_NOMINUTESORSECONDS: u32 = 0x0000_0001;
const TIME_NOSECONDS: u32 = 0x0000_0002;
const TIME_NOTIMEMARKER: u32 = 0x0000_0004;
const TIME_FORCE24HOURFORMAT: u32 = 0x0000_0008;

const PIPE_HANDLE_BASE: usize = 0xC800_0001;
const TP_WORK_HANDLE_BASE: usize = 0xC810_0001;
const FIND_A_HANDLE_BASE: usize = 0xC820_0001;

#[cfg(target_arch = "x86_64")]
macro_rules! cli5_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! cli5_abi_fn {
    ($(#[$meta:meta])* $vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        $(#[$meta])*
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

/// Win64 `SYSTEMTIME` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemTime {
    pub w_year: u16,
    pub w_month: u16,
    pub w_day_of_week: u16,
    pub w_day: u16,
    pub w_hour: u16,
    pub w_minute: u16,
    pub w_second: u16,
    pub w_milliseconds: u16,
}

/// Win64 `SMALL_RECT` (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SmallRect {
    pub left: i16,
    pub top: i16,
    pub right: i16,
    pub bottom: i16,
}

/// Win64 `WSABUF` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WsaBuf {
    pub len: u32,
    pub buf: *mut u8,
}

/// Win64 `WSANETWORKEVENTS` (44 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct WsaNetworkEvents {
    pub l_network_events: i32,
    pub i_error_code: [i32; 10],
}

/// Win64 `CRYPT_INTEGER_BLOB` / `CRYPT_DATA_BLOB` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CryptDataBlob {
    pub cb_data: u32,
    pub pb_data: *mut u8,
}

/// Win64 `CERT_EXTENSION` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CertExtension {
    pub psz_obj_id: *const u8,
    pub f_critical: i32,
    pub value: CryptDataBlob,
}

const _: () = assert!(std::mem::size_of::<SystemTime>() == 16);
const _: () = assert!(std::mem::size_of::<SmallRect>() == 8);
const _: () = assert!(std::mem::size_of::<WsaBuf>() == 16);
const _: () = assert!(std::mem::size_of::<WsaNetworkEvents>() == 44);
const _: () = assert!(std::mem::size_of::<CryptDataBlob>() == 16);
const _: () = assert!(std::mem::size_of::<CertExtension>() == 32);

#[derive(Clone)]
enum HashState {
    Md5(Md5),
    Sha1(Sha1),
    Sha256(Sha256),
    Sha384(Sha384),
    Sha512(Sha512),
}

impl std::fmt::Debug for HashState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Md5(_) => "HashState::Md5",
            Self::Sha1(_) => "HashState::Sha1",
            Self::Sha256(_) => "HashState::Sha256",
            Self::Sha384(_) => "HashState::Sha384",
            Self::Sha512(_) => "HashState::Sha512",
        })
    }
}

impl HashState {
    fn from_algid(algid: u32) -> Option<Self> {
        match algid {
            CALG_MD5 => Some(Self::Md5(Md5::new())),
            CALG_SHA1 => Some(Self::Sha1(Sha1::new())),
            CALG_SHA_256 => Some(Self::Sha256(Sha256::new())),
            CALG_SHA_384 => Some(Self::Sha384(Sha384::new())),
            CALG_SHA_512 => Some(Self::Sha512(Sha512::new())),
            _ => None,
        }
    }

    fn algid(&self) -> u32 {
        match self {
            Self::Md5(_) => CALG_MD5,
            Self::Sha1(_) => CALG_SHA1,
            Self::Sha256(_) => CALG_SHA_256,
            Self::Sha384(_) => CALG_SHA_384,
            Self::Sha512(_) => CALG_SHA_512,
        }
    }

    fn digest_len(&self) -> u32 {
        match self {
            Self::Md5(_) => 16,
            Self::Sha1(_) => 20,
            Self::Sha256(_) => 32,
            Self::Sha384(_) => 48,
            Self::Sha512(_) => 64,
        }
    }

    fn update(&mut self, data: &[u8]) {
        match self {
            Self::Md5(h) => h.update(data),
            Self::Sha1(h) => h.update(data),
            Self::Sha256(h) => h.update(data),
            Self::Sha384(h) => h.update(data),
            Self::Sha512(h) => h.update(data),
        }
    }

    fn finalize_bytes(&self) -> Vec<u8> {
        match self {
            Self::Md5(h) => h.clone().finalize().to_vec(),
            Self::Sha1(h) => h.clone().finalize().to_vec(),
            Self::Sha256(h) => h.clone().finalize().to_vec(),
            Self::Sha384(h) => h.clone().finalize().to_vec(),
            Self::Sha512(h) => h.clone().finalize().to_vec(),
        }
    }
}

/// Pure-Rust RFC 1321 MD5 implementation for legacy `CALG_MD5` CryptoAPI callers.
#[derive(Clone)]
struct Md5 {
    state: [u32; 4],
    count: u64,
    buffer: [u8; 64],
}

impl Md5 {
    fn new() -> Self {
        Self {
            state: [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476],
            count: 0,
            buffer: [0u8; 64],
        }
    }

    fn update(&mut self, input: &[u8]) {
        let mut idx = (self.count % 64) as usize;
        self.count = self.count.wrapping_add(input.len() as u64);
        let mut i = 0usize;
        if idx > 0 {
            let take = (64 - idx).min(input.len());
            self.buffer[idx..idx + take].copy_from_slice(&input[..take]);
            idx += take;
            i += take;
            if idx == 64 {
                let block = self.buffer;
                self.transform(&block);
            }
        }
        while i + 64 <= input.len() {
            let mut block = [0u8; 64];
            block.copy_from_slice(&input[i..i + 64]);
            self.transform(&block);
            i += 64;
        }
        if i < input.len() {
            let rem = input.len() - i;
            self.buffer[..rem].copy_from_slice(&input[i..]);
        }
    }

    fn finalize(mut self) -> [u8; 16] {
        let bit_len = self.count.wrapping_mul(8);
        let idx = (self.count % 64) as usize;
        let pad_len = if idx < 56 { 56 - idx } else { 120 - idx };
        let mut pad = [0u8; 64];
        pad[0] = 0x80;
        let mut rem = pad_len;
        let mut first = true;
        while rem > 0 {
            let take = rem.min(64);
            if first {
                self.update(&pad[..take]);
                first = false;
            } else {
                self.update(&[0u8; 64][..take]);
            }
            rem -= take;
        }
        self.update(&bit_len.to_le_bytes());
        let mut out = [0u8; 16];
        for (i, w) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn transform(&mut self, block: &[u8; 64]) {
        const S: [u32; 64] = [
            7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20,
            5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
            6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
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
        let mut m = [0u32; 16];
        for (i, w) in m.iter_mut().enumerate() {
            *w = u32::from_le_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        let [mut a, mut b, mut c, mut d] = self.state;
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | (!b & d), i),
                16..=31 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(S[i]));
            a = temp;
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
    }
}

#[derive(Clone, Debug)]
struct ThreadpoolWorkEntry {
    callback: usize,
    context: usize,
}

/// Stateful sandboxed HLE store for `cli_batch5_ext`.
#[derive(Debug)]
pub struct CliBatch5State {
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_threading: RwLock<Option<Arc<ThreadingRuntime>>>,
    attached_winsock: RwLock<Option<Arc<WinsockSandbox>>>,
    fallback_threading: ThreadingRuntime,
    fallback_winsock: WinsockSandbox,
    fallback_recorder: Arc<FlightRecorder>,
    last_error_hook: RwLock<Option<fn(u32)>>,
    last_error_fallback: AtomicU32,
    next_hash_handle: AtomicUsize,
    hashes: Mutex<BTreeMap<usize, HashState>>,
    next_pipe_handle: AtomicUsize,
    pipes: Mutex<BTreeSet<usize>>,
    named_semaphores: Mutex<BTreeMap<String, u64>>,
    next_tp_work: AtomicUsize,
    tp_works: Mutex<BTreeMap<usize, ThreadpoolWorkEntry>>,
    next_find_handle: AtomicUsize,
    find_handles: Mutex<BTreeSet<usize>>,
    wsa_socket_events: Mutex<BTreeMap<u64, (u64, i32)>>,
    com_refs: Mutex<BTreeMap<usize, u32>>,
    next_com_id: AtomicU64,
}

impl Default for CliBatch5State {
    fn default() -> Self {
        Self::new()
    }
}

impl CliBatch5State {
    /// Creates a new isolated `cli_batch5_ext` state instance.
    #[must_use]
    pub fn new() -> Self {
        let next_handle = Arc::new(AtomicU64::new(0xC840_0000));
        let fallback_recorder = Arc::new(FlightRecorder::new(ProvenanceMetadata::new(
            "win64-os-ext-cli-batch5",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        )));
        Self {
            attached_recorder: RwLock::new(None),
            attached_vfs: RwLock::new(None),
            attached_threading: RwLock::new(None),
            attached_winsock: RwLock::new(None),
            fallback_threading: ThreadingRuntime::new(next_handle),
            fallback_winsock: WinsockSandbox::new(),
            fallback_recorder,
            last_error_hook: RwLock::new(None),
            last_error_fallback: AtomicU32::new(0),
            next_hash_handle: AtomicUsize::new(0xC830_0001),
            hashes: Mutex::new(BTreeMap::new()),
            next_pipe_handle: AtomicUsize::new(PIPE_HANDLE_BASE),
            pipes: Mutex::new(BTreeSet::new()),
            named_semaphores: Mutex::new(BTreeMap::new()),
            next_tp_work: AtomicUsize::new(TP_WORK_HANDLE_BASE),
            tp_works: Mutex::new(BTreeMap::new()),
            next_find_handle: AtomicUsize::new(FIND_A_HANDLE_BASE),
            find_handles: Mutex::new(BTreeSet::new()),
            wsa_socket_events: Mutex::new(BTreeMap::new()),
            com_refs: Mutex::new(BTreeMap::new()),
            next_com_id: AtomicU64::new(1),
        }
    }

    pub(super) fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    pub(super) fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    pub(super) fn attach_threading(&self, threading: Arc<ThreadingRuntime>) {
        *self
            .attached_threading
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(threading);
    }

    pub(super) fn attach_winsock(&self, winsock: Arc<WinsockSandbox>) {
        *self
            .attached_winsock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(winsock);
    }

    pub(super) fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = setter;
    }

    pub(super) fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_threading
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .attached_winsock
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .last_error_hook
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.hashes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.pipes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.named_semaphores
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.tp_works
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.find_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.wsa_socket_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.com_refs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    fn recorder(&self) -> Arc<FlightRecorder> {
        self.attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
            .unwrap_or_else(|| Arc::clone(&self.fallback_recorder))
    }

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(dll, sym, disp);
        }
    }

    fn vfs(&self) -> Option<Arc<VfsRouter>> {
        self.attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn with_threading<R>(&self, f: impl FnOnce(&ThreadingRuntime) -> R) -> R {
        let guard = self
            .attached_threading
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tr = guard.as_deref().unwrap_or(&self.fallback_threading);
        f(tr)
    }

    fn with_winsock<R>(&self, f: impl FnOnce(&WinsockSandbox) -> R) -> R {
        let guard = self
            .attached_winsock
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ws = guard.as_deref().unwrap_or(&self.fallback_winsock);
        f(ws)
    }

    fn set_last_error(&self, code: u32) {
        self.last_error_fallback.store(code, Ordering::Release);
        if let Some(setter) = *self
            .last_error_hook
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            setter(code);
        }
    }

    /// Returns last Win32 error recorded in standalone tests.
    #[must_use]
    pub fn last_error_for_test(&self) -> u32 {
        self.last_error_fallback.load(Ordering::Acquire)
    }
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

fn current_utc_system_time() -> SystemTime {
    let dur = StdSystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs();
    let millis = dur.subsec_millis() as u16;
    let days = (secs / 86_400) as i64;
    let rem = (secs % 86_400) as u32;
    let hour = (rem / 3_600) as u16;
    let minute = ((rem % 3_600) / 60) as u16;
    let second = (rem % 60) as u16;
    // Howard Hinnant's civil-from-days algorithm (UTC, 1970-01-01 = Thursday = 4).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + i64::from(m <= 2)) as u16;
    let dow = ((days + 4).rem_euclid(7)) as u16;
    SystemTime {
        w_year: year,
        w_month: m as u16,
        w_day_of_week: dow,
        w_day: d as u16,
        w_hour: hour,
        w_minute: minute,
        w_second: second,
        w_milliseconds: millis,
    }
}

fn validate_system_date(st: &SystemTime) -> bool {
    (1..=12).contains(&st.w_month) && (1..=31).contains(&st.w_day)
}

fn validate_system_time(st: &SystemTime) -> bool {
    st.w_hour < 24 && st.w_minute < 60 && st.w_second < 60
}

fn format_win32_date(st: &SystemTime, fmt: &str) -> String {
    const MONTHS_SHORT: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    const MONTHS_LONG: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS_SHORT: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const DAYS_LONG: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    let chars: Vec<char> = fmt.chars().collect();
    let mut out = String::new();
    let mut i = 0usize;
    let m_idx = usize::from(st.w_month.saturating_sub(1)).min(11);
    let d_idx = usize::from(st.w_day_of_week) % 7;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\'' {
            i += 1;
            while i < chars.len() {
                if chars[i] == '\'' {
                    if i + 1 < chars.len() && chars[i + 1] == '\'' {
                        out.push('\'');
                        i += 2;
                    } else {
                        i += 1;
                        break;
                    }
                } else {
                    out.push(chars[i]);
                    i += 1;
                }
            }
            continue;
        }
        if matches!(ch, 'y' | 'M' | 'd') {
            let mut count = 1usize;
            while i + count < chars.len() && chars[i + count] == ch {
                count += 1;
            }
            match ch {
                'y' => match count {
                    1 => out.push_str(&format!("{}", st.w_year % 100)),
                    2 => out.push_str(&format!("{:02}", st.w_year % 100)),
                    _ => out.push_str(&format!("{:04}", st.w_year)),
                },
                'M' => match count {
                    1 => out.push_str(&format!("{}", st.w_month)),
                    2 => out.push_str(&format!("{:02}", st.w_month)),
                    3 => out.push_str(MONTHS_SHORT[m_idx]),
                    _ => out.push_str(MONTHS_LONG[m_idx]),
                },
                'd' => match count {
                    1 => out.push_str(&format!("{}", st.w_day)),
                    2 => out.push_str(&format!("{:02}", st.w_day)),
                    3 => out.push_str(DAYS_SHORT[d_idx]),
                    _ => out.push_str(DAYS_LONG[d_idx]),
                },
                _ => {}
            }
            i += count;
        } else {
            out.push(ch);
            i += 1;
        }
    }
    out
}

fn format_win32_time(st: &SystemTime, fmt: &str, flags: u32) -> String {
    let chars: Vec<char> = fmt.chars().collect();
    let mut out = String::new();
    let mut i = 0usize;
    let h12 = match st.w_hour % 12 {
        0 => 12,
        v => v,
    };
    let am_pm = if st.w_hour < 12 { "AM" } else { "PM" };
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\'' {
            i += 1;
            while i < chars.len() {
                if chars[i] == '\'' {
                    if i + 1 < chars.len() && chars[i + 1] == '\'' {
                        out.push('\'');
                        i += 2;
                    } else {
                        i += 1;
                        break;
                    }
                } else {
                    out.push(chars[i]);
                    i += 1;
                }
            }
            continue;
        }
        if matches!(ch, 'H' | 'h' | 'm' | 's' | 't') {
            let mut count = 1usize;
            while i + count < chars.len() && chars[i + count] == ch {
                count += 1;
            }
            match ch {
                'H' => {
                    if count == 1 {
                        out.push_str(&format!("{}", st.w_hour));
                    } else {
                        out.push_str(&format!("{:02}", st.w_hour));
                    }
                }
                'h' => {
                    let v = if (flags & TIME_FORCE24HOURFORMAT) != 0 {
                        st.w_hour
                    } else {
                        h12
                    };
                    if count == 1 {
                        out.push_str(&format!("{v}"));
                    } else {
                        out.push_str(&format!("{v:02}"));
                    }
                }
                'm' if (flags & TIME_NOMINUTESORSECONDS) == 0 => {
                    if count == 1 {
                        out.push_str(&format!("{}", st.w_minute));
                    } else {
                        out.push_str(&format!("{:02}", st.w_minute));
                    }
                }
                's' if (flags & (TIME_NOSECONDS | TIME_NOMINUTESORSECONDS)) == 0 => {
                    if count == 1 {
                        out.push_str(&format!("{}", st.w_second));
                    } else {
                        out.push_str(&format!("{:02}", st.w_second));
                    }
                }
                't' if (flags & TIME_NOTIMEMARKER) == 0 => {
                    if count == 1 {
                        out.push(am_pm.chars().next().unwrap_or('A'));
                    } else {
                        out.push_str(am_pm);
                    }
                }
                _ => {}
            }
            i += count;
        } else {
            out.push(ch);
            i += 1;
        }
    }
    out.trim().to_owned()
}

unsafe fn write_wide_out(st: &CliBatch5State, text: &str, out_buf: *mut u16, cch_cap: i32) -> i32 {
    let units: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let needed = units.len() as i32;
    if cch_cap < 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if cch_cap == 0 {
        st.set_last_error(ERROR_SUCCESS);
        return needed;
    }
    if !is_valid_guest_mut_ptr(out_buf) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if cch_cap < needed {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: `out_buf` is validated and has capacity >= `needed`.
    unsafe { ptr::copy_nonoverlapping(units.as_ptr(), out_buf, units.len()) };
    st.set_last_error(ERROR_SUCCESS);
    needed
}

fn write_ansi_fixed(dst: *mut u8, cap: usize, s: &str) {
    if cap == 0 {
        return;
    }
    let bytes = s.as_bytes();
    let take = bytes.len().min(cap - 1);
    // SAFETY: Caller provides a valid buffer of at least `cap` bytes.
    unsafe {
        ptr::write_bytes(dst, 0, cap);
        if take > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, take);
        }
    }
}

fn write_sockaddr_out(addr: *mut u8, addrlen: *mut i32, sa: SandboxSockAddr) {
    if !is_valid_guest_mut_ptr(addr) || !is_valid_guest_mut_ptr(addrlen) {
        return;
    }
    // SAFETY: Validated `addrlen` pointer.
    let cap = unsafe { ptr::read_unaligned(addrlen) };
    match sa {
        SandboxSockAddr::V4 { ip, port } => {
            if cap < 16 {
                unsafe { ptr::write_unaligned(addrlen, 16) };
                return;
            }
            let mut raw = [0u8; 16];
            raw[0..2].copy_from_slice(&(sa.family() as u16).to_le_bytes());
            raw[2..4].copy_from_slice(&port.to_be_bytes());
            raw[4..8].copy_from_slice(&ip);
            // SAFETY: `addr` has at least 16 writable bytes and `addrlen` is valid.
            unsafe {
                ptr::copy_nonoverlapping(raw.as_ptr(), addr, 16);
                ptr::write_unaligned(addrlen, 16);
            }
        }
        SandboxSockAddr::V6 { ip, port } => {
            if cap < 28 {
                unsafe { ptr::write_unaligned(addrlen, 28) };
                return;
            }
            let mut raw = [0u8; 28];
            raw[0..2].copy_from_slice(&(sa.family() as u16).to_le_bytes());
            raw[2..4].copy_from_slice(&port.to_be_bytes());
            raw[8..24].copy_from_slice(&ip);
            // SAFETY: `addr` has at least 28 writable bytes and `addrlen` is valid.
            unsafe {
                ptr::copy_nonoverlapping(raw.as_ptr(), addr, 28);
                ptr::write_unaligned(addrlen, 28);
            }
        }
    }
}

// ---- 1. kernel32 / ntdll job, process, sync, pipe, console, locale, file, threadpool ----

cli5_abi_fn!(pub hle_terminate_job_object(h_job: *mut c_void, u_exit_code: u32) -> i32 {
    default_os_ext()
        .cli_batch2_ext
        .terminate_job_object(h_job, u_exit_code)
});

cli5_abi_fn!(pub hle_nt_resume_process(process_handle: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(NTDLL_DLL, "NtResumeProcess", HleCallDisposition::Handled);
    if process_handle.is_null() {
        return STATUS_INVALID_HANDLE;
    }
    STATUS_SUCCESS
});

cli5_abi_fn!(pub hle_nt_set_information_file(
    file_handle: *mut c_void,
    io_status_block: *mut u64,
    file_information: *const u8,
    length: u32,
    _file_information_class: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        NTDLL_DLL,
        "NtSetInformationFile",
        HleCallDisposition::Handled,
    );
    if file_handle.is_null() || file_handle as usize == INVALID_HANDLE_VAL {
        return STATUS_INVALID_HANDLE;
    }
    if !is_valid_guest_mut_ptr(io_status_block)
        || (length > 0 && !is_valid_guest_ptr(file_information))
    {
        return 0xC000_000Du32 as i32; // STATUS_INVALID_PARAMETER
    }
    // SAFETY: Validated 16-byte `IO_STATUS_BLOCK` pointer.
    unsafe {
        ptr::write_unaligned(io_status_block, 0);
        ptr::write_unaligned(io_status_block.add(1), 0);
    }
    STATUS_SUCCESS
});

cli5_abi_fn!(pub hle_debug_break() -> () {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(KERNEL32_DLL, "DebugBreak", HleCallDisposition::Handled);
});

/// Shared `GetDateFormatW` / `GetDateFormatEx` formatter.
///
/// # Safety
/// Non-null `lp_date`, `lp_format`, and `lp_date_str` must be valid guest pointers.
pub(super) unsafe fn format_date_common(
    st: &CliBatch5State,
    dw_flags: u32,
    lp_date: *const SystemTime,
    lp_format: *const u16,
    lp_date_str: *mut u16,
    cch_date: i32,
) -> i32 {
    let sys = if lp_date.is_null() {
        current_utc_system_time()
    } else if !is_valid_guest_ptr(lp_date) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    } else {
        // SAFETY: Validated non-null `SystemTime` pointer.
        let val = unsafe { ptr::read_unaligned(lp_date) };
        if !validate_system_date(&val) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        val
    };
    let fmt = if lp_format.is_null() {
        if (dw_flags & DATE_LONGDATE) != 0 {
            "dddd, MMMM d, yyyy".to_owned()
        } else {
            "M/d/yyyy".to_owned()
        }
    } else {
        let Some(s) = (unsafe { read_wstr_bounded(lp_format, 256) }) else {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        s
    };
    let formatted = format_win32_date(&sys, &fmt);
    unsafe { write_wide_out(st, &formatted, lp_date_str, cch_date) }
}

/// Shared `GetTimeFormatW` / `GetTimeFormatEx` formatter.
///
/// # Safety
/// Non-null `lp_time`, `lp_format`, and `lp_time_str` must be valid guest pointers.
pub(super) unsafe fn format_time_common(
    st: &CliBatch5State,
    dw_flags: u32,
    lp_time: *const SystemTime,
    lp_format: *const u16,
    lp_time_str: *mut u16,
    cch_time: i32,
) -> i32 {
    let sys = if lp_time.is_null() {
        current_utc_system_time()
    } else if !is_valid_guest_ptr(lp_time) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    } else {
        // SAFETY: Validated non-null `SystemTime` pointer.
        let val = unsafe { ptr::read_unaligned(lp_time) };
        if !validate_system_time(&val) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        val
    };
    let fmt = if lp_format.is_null() {
        if (dw_flags & TIME_FORCE24HOURFORMAT) != 0 {
            "HH:mm:ss".to_owned()
        } else {
            "h:mm:ss tt".to_owned()
        }
    } else {
        let Some(s) = (unsafe { read_wstr_bounded(lp_format, 256) }) else {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        s
    };
    let formatted = format_win32_time(&sys, &fmt, dw_flags);
    unsafe { write_wide_out(st, &formatted, lp_time_str, cch_time) }
}

cli5_abi_fn!(pub hle_get_date_format_w(
    _locale: u32,
    dw_flags: u32,
    lp_date: *const SystemTime,
    lp_format: *const u16,
    lp_date_str: *mut u16,
    cch_date: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(KERNEL32_DLL, "GetDateFormatW", HleCallDisposition::Handled);
    unsafe { format_date_common(st, dw_flags, lp_date, lp_format, lp_date_str, cch_date) }
});

cli5_abi_fn!(pub hle_get_time_format_w(
    _locale: u32,
    dw_flags: u32,
    lp_time: *const SystemTime,
    lp_format: *const u16,
    lp_time_str: *mut u16,
    cch_time: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(KERNEL32_DLL, "GetTimeFormatW", HleCallDisposition::Handled);
    unsafe { format_time_common(st, dw_flags, lp_time, lp_format, lp_time_str, cch_time) }
});

cli5_abi_fn!(pub hle_find_first_file_ex_a(
    lp_file_name: *const u8,
    _f_info_level_id: u32,
    lp_find_file_data: *mut u8,
    f_search_op: u32,
    _lp_search_filter: *mut c_void,
    _dw_additional_flags: u32,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "FindFirstFileExA",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lp_find_file_data) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL as *mut c_void;
    }
    let Some(pat) = (unsafe { read_cstr_bounded(lp_file_name, 1024) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL as *mut c_void;
    };
    let trimmed = pat.trim();
    if trimmed.is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL as *mut c_void;
    }
    let Some(vfs) = st.vfs() else {
        st.set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VAL as *mut c_void;
    };
    let norm = trimmed.replace('/', "\\");
    let (dir_part, file_pat) = match norm.rsplit_once('\\') {
        Some((d, f)) => (if d.is_empty() { "." } else { d }, f),
        None => (".", norm.as_str()),
    };
    let Ok((_, host_dir)) = vfs.resolve_guest_path(dir_part) else {
        st.set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VAL as *mut c_void;
    };
    let Ok(rd) = std::fs::read_dir(&host_dir) else {
        st.set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VAL as *mut c_void;
    };
    let mut entries = Vec::new();
    for item in rd.flatten() {
        let name = item.file_name().to_string_lossy().into_owned();
        let matches_pat = file_pat == "*"
            || file_pat == "*.*"
            || name.eq_ignore_ascii_case(file_pat)
            || (file_pat.starts_with('*')
                && name
                    .to_ascii_lowercase()
                    .ends_with(&file_pat[1..].to_ascii_lowercase()));
        if !matches_pat {
            continue;
        }
        let Ok(meta) = item.metadata() else {
            continue;
        };
        let attrs = if meta.is_dir() { 0x10 } else { 0x80 };
        if f_search_op == 1 && (attrs & 0x10) == 0 {
            continue;
        }
        entries.push((name, attrs, meta.len()));
    }
    let Some((first_name, attrs, size)) = entries.first().cloned() else {
        st.set_last_error(ERROR_NO_MORE_FILES);
        return INVALID_HANDLE_VAL as *mut c_void;
    };
    // SAFETY: Caller supplies a 320-byte `WIN32_FIND_DATAA` buffer.
    unsafe {
        ptr::write_bytes(lp_find_file_data, 0, 320);
        ptr::write_unaligned(lp_find_file_data.cast::<u32>(), attrs);
        ptr::write_unaligned(lp_find_file_data.add(28).cast::<u32>(), (size >> 32) as u32);
        ptr::write_unaligned(lp_find_file_data.add(32).cast::<u32>(), size as u32);
        write_ansi_fixed(lp_find_file_data.add(44), 260, &first_name);
    }
    let handle = st.next_find_handle.fetch_add(1, Ordering::Relaxed);
    st.find_handles
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle);
    st.set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

cli5_abi_fn!(pub hle_set_file_attributes_a(
    lp_file_name: *const u8,
    dw_file_attributes: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "SetFileAttributesA",
        HleCallDisposition::Handled,
    );
    let Some(path_a) = (unsafe { read_cstr_bounded(lp_file_name, 2048) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let units: Vec<u16> = path_a.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: `units` is NUL-terminated UTF-16LE.
    unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .set_file_attributes_w(units.as_ptr(), dw_file_attributes)
    }
});

cli5_abi_fn!(pub hle_write_console_output_a(
    h_console_output: *mut c_void,
    lp_buffer: *const u32,
    dw_buffer_size: u32,
    dw_buffer_coord: u32,
    lp_write_region: *mut SmallRect,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "WriteConsoleOutputA",
        HleCallDisposition::Handled,
    );
    if !default_os_ext()
        .godot_kernel32_batch6
        .is_valid_console_output_handle(h_console_output)
    {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_ptr(lp_buffer) || !is_valid_guest_mut_ptr(lp_write_region) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let buf_cols = (dw_buffer_size & 0xFFFF) as u16 as i16;
    let buf_rows = ((dw_buffer_size >> 16) & 0xFFFF) as u16 as i16;
    let coord_x = (dw_buffer_coord & 0xFFFF) as u16 as i16;
    let coord_y = ((dw_buffer_coord >> 16) & 0xFFFF) as u16 as i16;
    if buf_cols <= 0 || buf_rows <= 0 || coord_x < 0 || coord_y < 0 {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lp_write_region` is validated above.
    let mut region = unsafe { ptr::read_unaligned(lp_write_region) };
    let max_cols = buf_cols.saturating_sub(coord_x);
    let max_rows = buf_rows.saturating_sub(coord_y);
    if region.right >= region.left {
        let req_w = region.right.saturating_sub(region.left).saturating_add(1);
        if req_w > max_cols {
            region.right = region.left.saturating_add(max_cols).saturating_sub(1);
        }
    }
    if region.bottom >= region.top {
        let req_h = region.bottom.saturating_sub(region.top).saturating_add(1);
        if req_h > max_rows {
            region.bottom = region.top.saturating_add(max_rows).saturating_sub(1);
        }
    }
    // SAFETY: Validated `lp_write_region`.
    unsafe { ptr::write_unaligned(lp_write_region, region) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli5_abi_fn!(pub hle_get_active_processor_count(group_number: u16) -> u32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetActiveProcessorCount",
        HleCallDisposition::Handled,
    );
    if group_number != 0 && group_number != 0xFFFF {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .clamp(1, 64) as u32
});

cli5_abi_fn!(pub hle_create_named_pipe_a(
    lp_name: *const u8,
    _dw_open_mode: u32,
    _dw_pipe_mode: u32,
    _n_max_instances: u32,
    _n_out_buffer_size: u32,
    _n_in_buffer_size: u32,
    _n_default_time_out: u32,
    _lp_security_attributes: *mut c_void,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "CreateNamedPipeA",
        HleCallDisposition::Handled,
    );
    let Some(name) = (unsafe { read_cstr_bounded(lp_name, 512) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL as *mut c_void;
    };
    if name.trim().is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VAL as *mut c_void;
    }
    let handle = st.next_pipe_handle.fetch_add(1, Ordering::Relaxed);
    st.pipes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle);
    st.set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

cli5_abi_fn!(pub hle_open_semaphore_a(
    _dw_desired_access: u32,
    _b_inherit_handle: i32,
    lp_name: *const u8,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "OpenSemaphoreA",
        HleCallDisposition::Handled,
    );
    let Some(name) = (unsafe { read_cstr_bounded(lp_name, 512) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let key = name.trim();
    if key.is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let existing = st
        .named_semaphores
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(key)
        .copied();
    if let Some(h) = existing {
        st.set_last_error(ERROR_SUCCESS);
        h as usize as *mut c_void
    } else {
        st.set_last_error(ERROR_FILE_NOT_FOUND);
        ptr::null_mut()
    }
});

cli5_abi_fn!(pub hle_compare_string_ex(
    _lp_locale_name: *const u16,
    dw_cmp_flags: u32,
    lp_string1: *const u16,
    cch_count1: i32,
    lp_string2: *const u16,
    cch_count2: i32,
    _lp_version_information: *const c_void,
    _lp_reserved: *const c_void,
    _l_param: isize,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "CompareStringEx",
        HleCallDisposition::Handled,
    );
    let (Some(u1), Some(u2)) = (
        // SAFETY: Validated inside `read_counted_wstr`.
        unsafe { read_counted_wstr(lp_string1, cch_count1) },
        // SAFETY: Validated inside `read_counted_wstr`.
        unsafe { read_counted_wstr(lp_string2, cch_count2) },
    ) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let s1 = String::from_utf16_lossy(&u1);
    let s2 = String::from_utf16_lossy(&u2);
    // NORM_IGNORECASE = 0x1, LINGUISTIC_IGNORECASE = 0x10.
    let ignore_case = (dw_cmp_flags & 0x11) != 0;
    st.set_last_error(ERROR_SUCCESS);
    compare_str_order(&s1, &s2, ignore_case)
});

cli5_abi_fn!(pub hle_create_threadpool_work(
    pfnwk: *const c_void,
    pv: *mut c_void,
    _pcbe: *const c_void,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "CreateThreadpoolWork",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(pfnwk) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    let handle = st.next_tp_work.fetch_add(1, Ordering::Relaxed);
    st.tp_works
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(
            handle,
            ThreadpoolWorkEntry {
                callback: pfnwk as usize,
                context: pv as usize,
            },
        );
    st.set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

cli5_abi_fn!(pub hle_submit_threadpool_work(pwk: *mut c_void) -> () {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "SubmitThreadpoolWork",
        HleCallDisposition::Handled,
    );
    let entry = st
        .tp_works
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(pwk as usize))
        .cloned();
    let Some(entry) = entry else {
        return;
    };
    #[cfg(target_arch = "x86_64")]
    type TpWorkFn = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void);
    #[cfg(not(target_arch = "x86_64"))]
    type TpWorkFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void);
    // SAFETY: `entry.callback` was validated on `CreateThreadpoolWork`.
    let func: TpWorkFn = unsafe { std::mem::transmute(entry.callback) };
    unsafe { func(ptr::null_mut(), entry.context as *mut c_void, pwk) };
});

cli5_abi_fn!(pub hle_close_threadpool_work(pwk: *mut c_void) -> () {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "CloseThreadpoolWork",
        HleCallDisposition::Handled,
    );
    st.tp_works
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&(pwk as usize));
});

cli5_abi_fn!(pub hle_free_library_when_callback_returns(
    _pci: *mut c_void,
    _mod_handle: *mut c_void,
) -> () {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "FreeLibraryWhenCallbackReturns",
        HleCallDisposition::Handled,
    );
});

cli5_abi_fn!(pub hle_queue_user_work_item(
    function: *const c_void,
    context: *mut c_void,
    _flags: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "QueueUserWorkItem",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(function) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    type WorkItemFn = unsafe extern "win64" fn(*mut c_void) -> u32;
    #[cfg(not(target_arch = "x86_64"))]
    type WorkItemFn = unsafe extern "system" fn(*mut c_void) -> u32;
    // SAFETY: `function` validated above.
    let func: WorkItemFn = unsafe { std::mem::transmute(function as usize) };
    let _ = unsafe { func(context) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli5_abi_fn!(pub hle_write_console_input_w(
    h_console_input: *mut c_void,
    lp_buffer: *const u8,
    n_length: u32,
    lp_number_of_events_written: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "WriteConsoleInputW",
        HleCallDisposition::Handled,
    );
    if !default_os_ext()
        .godot_kernel32_batch6
        .is_valid_console_input_handle(h_console_input)
    {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(lp_number_of_events_written)
        || (n_length > 0 && !is_valid_guest_ptr(lp_buffer))
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: The caller supplies a writable DWORD, which need not be aligned.
    unsafe { ptr::write_unaligned(lp_number_of_events_written, n_length) };
    if n_length > 0 {
        let bytes = n_length as usize * super::cli_batch6_ext::INPUT_RECORD_BYTES;
        // SAFETY: The Win64 caller supplies n_length readable records. The address
        // check alone cannot establish the extent of the guest buffer.
        let records = unsafe { std::slice::from_raw_parts(lp_buffer, bytes) };
        default_os_ext()
            .cli_batch6_ext
            .push_console_input_records(records);
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli5_abi_fn!(pub hle_get_named_pipe_server_process_id(
    pipe: *mut c_void,
    server_process_id: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetNamedPipeServerProcessId",
        HleCallDisposition::Handled,
    );
    if pipe.is_null() || pipe as usize == INVALID_HANDLE_VAL {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(server_process_id) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated writable `u32` pointer.
    unsafe { ptr::write_unaligned(server_process_id, 1000) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli5_abi_fn!(pub hle_get_named_pipe_client_process_id(
    pipe: *mut c_void,
    client_process_id: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetNamedPipeClientProcessId",
        HleCallDisposition::Handled,
    );
    if pipe.is_null() || pipe as usize == INVALID_HANDLE_VAL {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_guest_mut_ptr(client_process_id) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Validated writable `u32` pointer.
    unsafe { ptr::write_unaligned(client_process_id, 1000) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli5_abi_fn!(pub hle_get_named_pipe_handle_state_a(
    h_named_pipe: *mut c_void,
    lp_state: *mut u32,
    lp_cur_instances: *mut u32,
    lp_max_collection_count: *mut u32,
    lp_collect_data_timeout: *mut u32,
    lp_user_name: *mut u8,
    n_max_user_name_size: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetNamedPipeHandleStateA",
        HleCallDisposition::Handled,
    );
    if h_named_pipe.is_null() || h_named_pipe as usize == INVALID_HANDLE_VAL {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    for opt_ptr in [
        lp_state,
        lp_cur_instances,
        lp_max_collection_count,
        lp_collect_data_timeout,
    ] {
        if !opt_ptr.is_null() && !is_valid_guest_mut_ptr(opt_ptr) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
    }
    if !lp_user_name.is_null() && n_max_user_name_size > 0 && !is_valid_guest_mut_ptr(lp_user_name)
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: All non-null pointers were validated above.
    unsafe {
        if !lp_state.is_null() {
            ptr::write_unaligned(lp_state, 0);
        }
        if !lp_cur_instances.is_null() {
            ptr::write_unaligned(lp_cur_instances, 1);
        }
        if !lp_max_collection_count.is_null() {
            ptr::write_unaligned(lp_max_collection_count, 0);
        }
        if !lp_collect_data_timeout.is_null() {
            ptr::write_unaligned(lp_collect_data_timeout, 0);
        }
        if !lp_user_name.is_null() && n_max_user_name_size > 0 {
            write_ansi_fixed(lp_user_name, n_max_user_name_size as usize, "sandbox");
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli5_abi_fn!(pub hle_get_cp_info_ex_w(
    code_page: u32,
    dw_flags: u32,
    lp_cp_info_ex: *mut u8,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(KERNEL32_DLL, "GetCPInfoExW", HleCallDisposition::Handled);
    if dw_flags != 0 || !is_valid_guest_mut_ptr(lp_cp_info_ex) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let resolved_cp = match code_page {
        0..=3 => 65001,
        other => other,
    };
    let (max_char, name): (u32, &str) = match resolved_cp {
        65001 => (4, "65001 (UTF-8)"),
        1252 => (1, "1252  (ANSI - Latin I)"),
        437 => (1, "437   (OEM - United States)"),
        1200 => (2, "1200  (UTF-16LE)"),
        932 | 936 | 949 | 950 => (2, "DBCS"),
        _ => (1, "Sandbox CodePage"),
    };
    // Win64 `CPINFOEXW` (544 bytes): MaxCharSize(0), DefaultChar(4..6), LeadByte(6..18),
    // UnicodeDefaultChar(18..20), CodePage(20..24), CodePageName(24..544).
    // SAFETY: Caller supplies a 544-byte `CPINFOEXW` struct.
    unsafe {
        ptr::write_bytes(lp_cp_info_ex, 0, 544);
        ptr::write_unaligned(lp_cp_info_ex.cast::<u32>(), max_char);
        ptr::write_unaligned(lp_cp_info_ex.add(4), b'?');
        ptr::write_unaligned(lp_cp_info_ex.add(18).cast::<u16>(), u16::from(b'?'));
        ptr::write_unaligned(lp_cp_info_ex.add(20).cast::<u32>(), resolved_cp);
        let units: Vec<u16> = name.encode_utf16().take(259).collect();
        for (idx, u) in units.iter().enumerate() {
            ptr::write_unaligned(lp_cp_info_ex.add(24 + idx * 2).cast::<u16>(), *u);
        }
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli5_abi_fn!(pub hle_get_volume_information_a(
    lp_root_path_name: *const u8,
    lp_volume_name_buffer: *mut u8,
    n_volume_name_size: u32,
    lp_volume_serial_number: *mut u32,
    lp_maximum_component_length: *mut u32,
    lp_file_system_flags: *mut u32,
    lp_file_system_name_buffer: *mut u8,
    n_file_system_name_size: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetVolumeInformationA",
        HleCallDisposition::Handled,
    );
    let root_w: Option<Vec<u16>> = if lp_root_path_name.is_null() {
        None
    } else {
        let Some(s) = (unsafe { read_cstr_bounded(lp_root_path_name, 512) }) else {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        };
        Some(s.encode_utf16().chain(std::iter::once(0)).collect())
    };
    let mut vol_w = [0u16; 260];
    let mut fs_w = [0u16; 260];
    // SAFETY: Scratch buffers and validated pointers passed to `get_volume_information_w`.
    let ok = unsafe {
        default_os_ext()
            .godot_kernel32_batch6
            .get_volume_information_w(
                root_w.as_ref().map_or(ptr::null(), Vec::as_ptr),
                if lp_volume_name_buffer.is_null() {
                    ptr::null_mut()
                } else {
                    vol_w.as_mut_ptr()
                },
                if lp_volume_name_buffer.is_null() {
                    0
                } else {
                    vol_w.len() as u32
                },
                lp_volume_serial_number,
                lp_maximum_component_length,
                lp_file_system_flags,
                if lp_file_system_name_buffer.is_null() {
                    ptr::null_mut()
                } else {
                    fs_w.as_mut_ptr()
                },
                if lp_file_system_name_buffer.is_null() {
                    0
                } else {
                    fs_w.len() as u32
                },
            )
    };
    if ok == 0 {
        return 0;
    }
    if !lp_volume_name_buffer.is_null() {
        if !is_valid_guest_mut_ptr(lp_volume_name_buffer) || n_volume_name_size == 0 {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let end = vol_w.iter().position(|&c| c == 0).unwrap_or(vol_w.len());
        let s = String::from_utf16_lossy(&vol_w[..end]);
        if s.len() + 1 > n_volume_name_size as usize {
            st.set_last_error(ERROR_BAD_LENGTH);
            return 0;
        }
        write_ansi_fixed(lp_volume_name_buffer, n_volume_name_size as usize, &s);
    }
    if !lp_file_system_name_buffer.is_null() {
        if !is_valid_guest_mut_ptr(lp_file_system_name_buffer) || n_file_system_name_size == 0 {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let end = fs_w.iter().position(|&c| c == 0).unwrap_or(fs_w.len());
        let s = String::from_utf16_lossy(&fs_w[..end]);
        if s.len() + 1 > n_file_system_name_size as usize {
            st.set_last_error(ERROR_BAD_LENGTH);
            return 0;
        }
        write_ansi_fixed(
            lp_file_system_name_buffer,
            n_file_system_name_size as usize,
            &s,
        );
    }
    1
});

cli5_abi_fn!(pub hle_get_windows_directory_a(lp_buffer: *mut u8, u_size: u32) -> u32 {
    const WINDOWS_DIR: &str = r"C:\Windows";
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "GetWindowsDirectoryA",
        HleCallDisposition::Handled,
    );
    let len = WINDOWS_DIR.len();
    let needed = (len + 1) as u32;
    if lp_buffer.is_null() {
        st.set_last_error(ERROR_SUCCESS);
        return needed;
    }
    if !is_valid_guest_mut_ptr(lp_buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if u_size < needed {
        st.set_last_error(ERROR_SUCCESS);
        return needed;
    }
    write_ansi_fixed(lp_buffer, u_size as usize, WINDOWS_DIR);
    st.set_last_error(ERROR_SUCCESS);
    len as u32
});

cli5_abi_fn!(pub hle_rtl_capture_stack_back_trace(
    _frames_to_skip: u32,
    frames_to_capture: u32,
    back_trace: *mut *mut c_void,
    back_trace_hash: *mut u32,
) -> u16 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "RtlCaptureStackBackTrace",
        HleCallDisposition::Handled,
    );
    if !back_trace_hash.is_null() && is_valid_guest_mut_ptr(back_trace_hash) {
        // SAFETY: Validated non-null writable `u32` pointer.
        unsafe { ptr::write_unaligned(back_trace_hash, 0) };
    }
    if frames_to_capture == 0 || !is_valid_guest_mut_ptr(back_trace) {
        return 0;
    }
    0
});

cli5_abi_fn!(pub hle_search_path_a(
    lp_path: *const u8,
    lp_file_name: *const u8,
    lp_extension: *const u8,
    n_buffer_length: u32,
    lp_buffer: *mut u8,
    lp_file_part: *mut *mut u8,
) -> u32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(KERNEL32_DLL, "SearchPathA", HleCallDisposition::Handled);
    if !lp_file_part.is_null() && is_valid_guest_mut_ptr(lp_file_part) {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(lp_file_part, ptr::null_mut()) };
    }
    let to_wide = |p: *const u8| -> Option<Vec<u16>> {
        if p.is_null() {
            return None;
        }
        let s = unsafe { read_cstr_bounded(p, 2048) }?;
        Some(s.encode_utf16().chain(std::iter::once(0)).collect())
    };
    let path_w = to_wide(lp_path);
    let Some(file_w) = to_wide(lp_file_name) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let ext_w = to_wide(lp_extension);
    let mut out_w = vec![0u16; 1024];
    // SAFETY: Scratch wide buffer passed to `search_path_w`.
    let written = unsafe {
        default_os_ext().godot_kernel32_final.search_path_w(
            path_w.as_ref().map_or(ptr::null(), Vec::as_ptr),
            file_w.as_ptr(),
            ext_w.as_ref().map_or(ptr::null(), Vec::as_ptr),
            out_w.len() as u32,
            out_w.as_mut_ptr(),
            ptr::null_mut(),
        )
    };
    if written == 0 {
        return 0;
    }
    let found = String::from_utf16_lossy(&out_w[..(written as usize).min(out_w.len())]);
    let needed = (found.len() + 1) as u32;
    if lp_buffer.is_null() || n_buffer_length < needed {
        st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return needed;
    }
    if !is_valid_guest_mut_ptr(lp_buffer) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    write_ansi_fixed(lp_buffer, n_buffer_length as usize, &found);
    if !lp_file_part.is_null() && is_valid_guest_mut_ptr(lp_file_part) {
        let offset = found
            .rfind(['\\', '/'])
            .map_or(0, |pos| pos.saturating_add(1));
        // SAFETY: `offset <= found.len() < n_buffer_length`.
        unsafe { ptr::write_unaligned(lp_file_part, lp_buffer.add(offset)) };
    }
    st.set_last_error(ERROR_SUCCESS);
    found.len() as u32
});

cli5_abi_fn!(pub hle_copy_file_w(
    lp_existing_file_name: *const u16,
    lp_new_file_name: *const u16,
    b_fail_if_exists: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(KERNEL32_DLL, "CopyFileW", HleCallDisposition::Handled);
    let flags = if b_fail_if_exists != 0 { 0x0000_0001 } else { 0 };
    // SAFETY: Caller supplies Win64 `CopyFileW` wide string pointers.
    unsafe {
        default_os_ext().godot_kernel32_final.copy_file_ex_w(
            lp_existing_file_name,
            lp_new_file_name,
            ptr::null(),
            ptr::null_mut(),
            ptr::null_mut(),
            flags,
        )
    }
});

cli5_abi_fn!(pub hle_need_current_directory_for_exe_path_w(exe_name: *const u16) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "NeedCurrentDirectoryForExePathW",
        HleCallDisposition::Handled,
    );
    let Some(name) = (unsafe { read_wstr_bounded(exe_name, 1024) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 1;
    };
    st.set_last_error(ERROR_SUCCESS);
    i32::from(!name.contains('\\') && !name.contains('/'))
});

cli5_abi_fn!(pub hle_cancel_synchronous_io(h_thread: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        KERNEL32_DLL,
        "CancelSynchronousIo",
        HleCallDisposition::Handled,
    );
    if h_thread.is_null() {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    st.set_last_error(ERROR_NOT_FOUND);
    0
});

// ---- 2. advapi32.dll CryptoAPI Hash & RegEnumKeyW ----

cli5_abi_fn!(pub hle_crypt_create_hash(
    h_prov: usize,
    algid: u32,
    h_key: usize,
    dw_flags: u32,
    ph_hash: *mut usize,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(ADVAPI32_DLL, "CryptCreateHash", HleCallDisposition::Handled);
    if h_prov == 0 || !default_os_ext().advapi32.is_valid_crypt_provider(h_prov) {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if h_key != 0 || dw_flags != 0 || !is_valid_guest_mut_ptr(ph_hash) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(hash_state) = HashState::from_algid(algid) else {
        st.set_last_error(NTE_BAD_ALGID);
        return 0;
    };
    let h = st.next_hash_handle.fetch_add(1, Ordering::Relaxed);
    st.hashes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, hash_state);
    // SAFETY: `ph_hash` was validated above.
    unsafe { ptr::write_unaligned(ph_hash, h) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli5_abi_fn!(pub hle_crypt_hash_data(
    h_hash: usize,
    pb_data: *const u8,
    dw_data_len: u32,
    dw_flags: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(ADVAPI32_DLL, "CryptHashData", HleCallDisposition::Handled);
    if dw_flags != 0 || (dw_data_len > 0 && !is_valid_guest_ptr(pb_data)) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let slice = if dw_data_len == 0 {
        &[][..]
    } else {
        // SAFETY: Validated non-null `pb_data` with `dw_data_len` bytes.
        unsafe { std::slice::from_raw_parts(pb_data, dw_data_len as usize) }
    };
    let mut map = st
        .hashes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = map.get_mut(&h_hash) else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    entry.update(slice);
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli5_abi_fn!(pub hle_crypt_get_hash_param(
    h_hash: usize,
    dw_param: u32,
    pb_data: *mut u8,
    pdw_data_len: *mut u32,
    dw_flags: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        ADVAPI32_DLL,
        "CryptGetHashParam",
        HleCallDisposition::Handled,
    );
    if dw_flags != 0 || !is_valid_guest_mut_ptr(pdw_data_len) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let map = st
        .hashes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(entry) = map.get(&h_hash) else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let payload: Vec<u8> = match dw_param {
        HP_ALGID => entry.algid().to_le_bytes().to_vec(),
        HP_HASHSIZE => entry.digest_len().to_le_bytes().to_vec(),
        HP_HASHVAL => entry.finalize_bytes(),
        _ => {
            st.set_last_error(NTE_BAD_TYPE);
            return 0;
        }
    };
    let needed = payload.len() as u32;
    // SAFETY: `pdw_data_len` is validated above.
    let cap = unsafe { ptr::read_unaligned(pdw_data_len) };
    unsafe { ptr::write_unaligned(pdw_data_len, needed) };
    if pb_data.is_null() {
        st.set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if !is_valid_guest_mut_ptr(pb_data) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if cap < needed {
        st.set_last_error(ERROR_MORE_DATA);
        return 0;
    }
    // SAFETY: `pb_data` is valid and has capacity >= `needed`.
    unsafe { ptr::copy_nonoverlapping(payload.as_ptr(), pb_data, payload.len()) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli5_abi_fn!(pub hle_crypt_destroy_hash(h_hash: usize) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        ADVAPI32_DLL,
        "CryptDestroyHash",
        HleCallDisposition::Handled,
    );
    let removed = st
        .hashes
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&h_hash)
        .is_some();
    if removed {
        st.set_last_error(ERROR_SUCCESS);
        1
    } else {
        st.set_last_error(ERROR_INVALID_HANDLE);
        0
    }
});

cli5_abi_fn!(pub hle_reg_enum_key_w(
    h_key: usize,
    dw_index: u32,
    lp_name: *mut u16,
    cch_name: u32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(ADVAPI32_DLL, "RegEnumKeyW", HleCallDisposition::Handled);
    if cch_name > 0 && !is_valid_guest_mut_ptr(lp_name) {
        return ERROR_INVALID_PARAMETER as i32;
    }
    let rec = st.recorder();
    match default_os_ext()
        .advapi32
        .reg_enum_key(h_key, dw_index, Some(&rec))
    {
        Ok(name) => {
            let units: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
            if units.len() > cch_name as usize {
                return ERROR_MORE_DATA as i32;
            }
            // SAFETY: `lp_name` has capacity `cch_name >= units.len()`.
            unsafe { ptr::copy_nonoverlapping(units.as_ptr(), lp_name, units.len()) };
            ERROR_SUCCESS as i32
        }
        Err(err) => err as i32,
    }
});

// ---- 3. ws2_32.dll WSA Event & WSARecvFrom ----

cli5_abi_fn!(pub hle_wsa_create_event() -> *mut c_void {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(WS2_32_DLL, "WSACreateEvent", HleCallDisposition::Handled);
    let rec = st.recorder();
    let handle = st.with_threading(|tr| tr.create_event(true, false, &rec));
    st.set_last_error(ERROR_SUCCESS);
    handle as usize as *mut c_void
});

cli5_abi_fn!(pub hle_wsa_close_event(h_event: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(WS2_32_DLL, "WSACloseEvent", HleCallDisposition::Handled);
    if h_event.is_null() {
        st.with_winsock(|ws| ws.set_last_error(WSAEINVAL));
        return 0;
    }
    let rec = st.recorder();
    let closed = st.with_threading(|tr| tr.close_handle(h_event as usize as u64, &rec));
    if closed {
        st.set_last_error(ERROR_SUCCESS);
        1
    } else {
        st.with_winsock(|ws| ws.set_last_error(ERROR_INVALID_HANDLE as i32));
        0
    }
});

cli5_abi_fn!(pub hle_wsa_set_event(h_event: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(WS2_32_DLL, "WSASetEvent", HleCallDisposition::Handled);
    let rec = st.recorder();
    if st.with_threading(|tr| tr.set_event(h_event as usize as u64, &rec)) {
        1
    } else {
        st.with_winsock(|ws| ws.set_last_error(ERROR_INVALID_HANDLE as i32));
        0
    }
});

cli5_abi_fn!(pub hle_wsa_reset_event(h_event: *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(WS2_32_DLL, "WSAResetEvent", HleCallDisposition::Handled);
    let rec = st.recorder();
    if st.with_threading(|tr| tr.reset_event(h_event as usize as u64, &rec)) {
        1
    } else {
        st.with_winsock(|ws| ws.set_last_error(ERROR_INVALID_HANDLE as i32));
        0
    }
});

cli5_abi_fn!(pub hle_wsa_wait_for_multiple_events(
    c_events: u32,
    lph_events: *const *mut c_void,
    f_wait_all: i32,
    dw_timeout: u32,
    _f_alertable: i32,
) -> u32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        WS2_32_DLL,
        "WSAWaitForMultipleEvents",
        HleCallDisposition::Handled,
    );
    if c_events == 0 || c_events > 64 || !is_valid_guest_ptr(lph_events) {
        st.with_winsock(|ws| ws.set_last_error(WSAEINVAL));
        return WSA_WAIT_FAILED;
    }
    let mut handles = Vec::with_capacity(c_events as usize);
    for i in 0..(c_events as usize) {
        // SAFETY: Validated `lph_events` array of `c_events` pointers.
        let p = unsafe { ptr::read_unaligned(lph_events.add(i)) };
        handles.push(p as usize as u64);
    }
    let rec = st.recorder();
    st.with_threading(|tr| {
        tr.wait_for_multiple_objects(&handles, f_wait_all != 0, dw_timeout, &rec)
    })
});

cli5_abi_fn!(pub hle_wsa_async_select(
    s: usize,
    h_wnd: *mut c_void,
    w_msg: u32,
    l_event: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(WS2_32_DLL, "WSAAsyncSelect", HleCallDisposition::Handled);
    if l_event != 0 && h_wnd.is_null() {
        st.with_winsock(|ws| ws.set_last_error(WSAEINVAL));
        return SOCKET_ERROR;
    }
    let sock = s as u64;
    let rec = st.recorder();
    let ready_events = st.with_winsock(|ws| {
        let mut mask = 0i16;
        if (l_event & (FD_READ | FD_ACCEPT | FD_CLOSE)) != 0 {
            mask |= 0x0100; // POLLRDNORM
        }
        if (l_event & (FD_WRITE | FD_CONNECT)) != 0 {
            mask |= 0x0010; // POLLWRNORM
        }
        let mut fds = [(sock, mask, 0i16)];
        ws.poll(&mut fds, 0, &rec).map(|_| fds[0].2)
    });
    if ready_events.is_err() {
        st.with_winsock(|ws| ws.set_last_error(WSAENOTSOCK));
        return SOCKET_ERROR;
    }
    let _ = w_msg;
    0
});

cli5_abi_fn!(pub hle_wsa_event_select(
    s: usize,
    h_event_object: *mut c_void,
    l_network_events: i32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(WS2_32_DLL, "WSAEventSelect", HleCallDisposition::Handled);
    let sock = s as u64;
    let rec = st.recorder();
    let ready_events = st.with_winsock(|ws| {
        let mut mask = 0i16;
        if (l_network_events & (FD_READ | FD_ACCEPT | FD_CLOSE)) != 0 {
            mask |= 0x0100; // POLLRDNORM
        }
        if (l_network_events & (FD_WRITE | FD_CONNECT)) != 0 {
            mask |= 0x0010; // POLLWRNORM
        }
        let mut fds = [(sock, mask, 0i16)];
        ws.poll(&mut fds, 0, &rec).map(|_| fds[0].2)
    });
    let Ok(revents) = ready_events else {
        st.with_winsock(|ws| ws.set_last_error(WSAENOTSOCK));
        return SOCKET_ERROR;
    };
    let mut map = st
        .wsa_socket_events
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if l_network_events == 0 || h_event_object.is_null() {
        map.remove(&sock);
    } else {
        map.insert(sock, (h_event_object as usize as u64, l_network_events));
        if revents != 0 {
            st.with_threading(|tr| {
                let _ = tr.set_event(h_event_object as usize as u64, &rec);
            });
        }
    }
    0
});

cli5_abi_fn!(pub hle_wsa_enum_network_events(
    s: usize,
    h_event_object: *mut c_void,
    lp_network_events: *mut WsaNetworkEvents,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        WS2_32_DLL,
        "WSAEnumNetworkEvents",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(lp_network_events) {
        st.with_winsock(|ws| ws.set_last_error(WSAEFAULT));
        return SOCKET_ERROR;
    }
    let sock = s as u64;
    let rec = st.recorder();
    let registered_mask = st
        .wsa_socket_events
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&sock)
        .map_or(FD_READ | FD_WRITE | FD_CLOSE, |&(_, mask)| mask);
    let mut fds = [(sock, 0x0110i16, 0i16)];
    let poll_res = st.with_winsock(|ws| ws.poll(&mut fds, 0, &rec));
    let Ok(_) = poll_res else {
        st.with_winsock(|ws| ws.set_last_error(WSAENOTSOCK));
        return SOCKET_ERROR;
    };
    let revents = fds[0].2;
    let mut net_events = 0i32;
    if (revents & 0x0100) != 0 && (registered_mask & FD_READ) != 0 {
        net_events |= FD_READ;
    }
    if (revents & 0x0010) != 0 && (registered_mask & FD_WRITE) != 0 {
        net_events |= FD_WRITE;
    }
    if (revents & 0x0002) != 0 && (registered_mask & FD_CLOSE) != 0 {
        net_events |= FD_CLOSE;
    }
    // SAFETY: `lp_network_events` is validated above.
    unsafe {
        ptr::write_unaligned(
            lp_network_events,
            WsaNetworkEvents {
                l_network_events: net_events,
                i_error_code: [0i32; 10],
            },
        );
    }
    if !h_event_object.is_null() {
        st.with_threading(|tr| {
            let _ = tr.reset_event(h_event_object as usize as u64, &rec);
        });
    }
    0
});

cli5_abi_fn!(pub hle_wsa_recv_from(
    s: usize,
    lp_buffers: *const WsaBuf,
    dw_buffer_count: u32,
    lp_number_of_bytes_recvd: *mut u32,
    lp_flags: *mut u32,
    lp_from: *mut u8,
    lp_fromlen: *mut i32,
    lp_overlapped: *mut c_void,
    _lp_completion_routine: *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(WS2_32_DLL, "WSARecvFrom", HleCallDisposition::Handled);
    let rec = st.recorder();
    if lp_overlapped.is_null() && !is_valid_guest_mut_ptr(lp_number_of_bytes_recvd) {
        st.with_winsock(|ws| ws.set_last_error(WSAEFAULT));
        return SOCKET_ERROR;
    }
    if !lp_flags.is_null() && !is_valid_guest_mut_ptr(lp_flags) {
        st.with_winsock(|ws| ws.set_last_error(WSAEFAULT));
        return SOCKET_ERROR;
    }
    if dw_buffer_count > 1024 || (dw_buffer_count > 0 && !is_valid_guest_ptr(lp_buffers)) {
        st.with_winsock(|ws| ws.set_last_error(WSAEINVAL));
        return SOCKET_ERROR;
    }
    let mut total_cap = 0usize;
    for i in 0..(dw_buffer_count as usize) {
        // SAFETY: `lp_buffers` validated for `dw_buffer_count` entries.
        let wb = unsafe { ptr::read_unaligned(lp_buffers.add(i)) };
        if wb.len > 0 {
            if !is_valid_guest_mut_ptr(wb.buf) {
                st.with_winsock(|ws| ws.set_last_error(WSAEFAULT));
                return SOCKET_ERROR;
            }
            total_cap = total_cap.saturating_add(wb.len as usize);
        }
    }
    let recv_res = st.with_winsock(|ws| ws.recvfrom(s as u64, total_cap, &rec));
    let Ok((sa, data)) = recv_res else {
        return SOCKET_ERROR;
    };
    let mut offset = 0usize;
    for i in 0..(dw_buffer_count as usize) {
        if offset >= data.len() {
            break;
        }
        // SAFETY: `lp_buffers` and `wb.buf` validated above.
        let wb = unsafe { ptr::read_unaligned(lp_buffers.add(i)) };
        let take = (wb.len as usize).min(data.len() - offset);
        if take > 0 {
            unsafe { ptr::copy_nonoverlapping(data.as_ptr().add(offset), wb.buf, take) };
            offset += take;
        }
    }
    if is_valid_guest_mut_ptr(lp_number_of_bytes_recvd) {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(lp_number_of_bytes_recvd, offset as u32) };
    }
    if is_valid_guest_mut_ptr(lp_flags) {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(lp_flags, 0) };
    }
    if !lp_from.is_null() && !lp_fromlen.is_null() {
        write_sockaddr_out(lp_from, lp_fromlen, sa);
    }
    0
});

// ---- 4. crypt32.dll PFX / ASN.1 ----

cli5_abi_fn!(pub hle_pfx_is_pfx_blob(p_pfx: *const CryptDataBlob) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(CRYPT32_DLL, "PFXIsPFXBlob", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(p_pfx) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `p_pfx` is validated above.
    let blob = unsafe { ptr::read_unaligned(p_pfx) };
    if blob.cb_data < 4 || !is_valid_guest_ptr(blob.pb_data) {
        st.set_last_error(ERROR_INVALID_DATA);
        return 0;
    }
    // SAFETY: Validated `blob.pb_data` with at least 4 readable bytes.
    let first = unsafe { ptr::read_unaligned(blob.pb_data) };
    let is_seq = first == 0x30;
    st.set_last_error(ERROR_SUCCESS);
    i32::from(is_seq)
});

cli5_abi_fn!(pub hle_pfx_import_cert_store(
    p_pfx: *const CryptDataBlob,
    _sz_password: *const u16,
    _dw_flags: u32,
) -> *mut c_void {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        CRYPT32_DLL,
        "PFXImportCertStore",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(p_pfx) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    }
    // SAFETY: `p_pfx` is validated above.
    let blob = unsafe { ptr::read_unaligned(p_pfx) };
    if blob.cb_data < 4 || !is_valid_guest_ptr(blob.pb_data) {
        st.set_last_error(ERROR_INVALID_DATA);
        return ptr::null_mut();
    }
    // SAFETY: `blob.pb_data` has >= 4 bytes.
    let first = unsafe { ptr::read_unaligned(blob.pb_data) };
    if first != 0x30 {
        st.set_last_error(ERROR_INVALID_DATA);
        return ptr::null_mut();
    }
    let store = default_os_ext()
        .godot_batch2
        .open_sandbox_cert_store_named("pfx_import".to_owned());
    st.set_last_error(ERROR_SUCCESS);
    store
});

cli5_abi_fn!(pub hle_crypt_decode_object_ex(
    _dw_cert_encoding_type: u32,
    lpsz_struct_type: *const u8,
    pb_encoded: *const u8,
    cb_encoded: u32,
    dw_flags: u32,
    _p_decode_para: *const c_void,
    pv_struct_info: *mut c_void,
    pcb_struct_info: *mut u32,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        CRYPT32_DLL,
        "CryptDecodeObjectEx",
        HleCallDisposition::Handled,
    );
    if cb_encoded == 0 || !is_valid_guest_ptr(pb_encoded) || !is_valid_guest_mut_ptr(pcb_struct_info)
    {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let is_alloc = (dw_flags & CRYPT_DECODE_ALLOC_FLAG) != 0;
    // Return a minimal zeroed struct (16 bytes covers CERT_ALT_NAME_INFO, CERT_BASIC_CONSTRAINTS2_INFO, CRYPT_BIT_BLOB).
    let struct_type_atom = lpsz_struct_type as usize;
    let needed: u32 = if struct_type_atom == 12 {
        16
    } else if struct_type_atom > 0xFFFF {
        let _oid = unsafe { read_cstr_bounded(lpsz_struct_type, 128) };
        16
    } else {
        16
    };
    if is_alloc {
        if !is_valid_guest_mut_ptr(pv_struct_info) {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let buf = default_os_ext()
            .cli_batch_ext
            .alloc_local_zeroed(needed as usize);
        if buf.is_null() {
            st.set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        // SAFETY: Validated `pv_struct_info` (`*mut *mut c_void`) and `pcb_struct_info`.
        unsafe {
            ptr::write_unaligned(pv_struct_info.cast::<*mut u8>(), buf);
            ptr::write_unaligned(pcb_struct_info, needed);
        }
        st.set_last_error(ERROR_SUCCESS);
        return 1;
    }
    // SAFETY: `pcb_struct_info` is validated above.
    let cap = unsafe { ptr::read_unaligned(pcb_struct_info) };
    unsafe { ptr::write_unaligned(pcb_struct_info, needed) };
    if pv_struct_info.is_null() {
        st.set_last_error(ERROR_SUCCESS);
        return 1;
    }
    if !is_valid_guest_mut_ptr(pv_struct_info) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if cap < needed {
        st.set_last_error(ERROR_MORE_DATA);
        return 0;
    }
    // SAFETY: `pv_struct_info` has at least `needed` writable bytes.
    unsafe { ptr::write_bytes(pv_struct_info.cast::<u8>(), 0, needed as usize) };
    st.set_last_error(ERROR_SUCCESS);
    1
});

cli5_abi_fn!(pub hle_cert_find_extension(
    psz_obj_id: *const u8,
    c_extensions: u32,
    rg_extensions: *const CertExtension,
) -> *const CertExtension {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        CRYPT32_DLL,
        "CertFindExtension",
        HleCallDisposition::Handled,
    );
    let Some(target_oid) = (unsafe { read_cstr_bounded(psz_obj_id, 128) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null();
    };
    if c_extensions == 0 || !is_valid_guest_ptr(rg_extensions) {
        return ptr::null();
    }
    for i in 0..(c_extensions.min(1024) as usize) {
        // SAFETY: `rg_extensions` is validated for `c_extensions` entries.
        let entry_ptr = unsafe { rg_extensions.add(i) };
        let ext = unsafe { ptr::read_unaligned(entry_ptr) };
        if let Some(oid) = unsafe { read_cstr_bounded(ext.psz_obj_id, 128) } {
            if oid.eq_ignore_ascii_case(&target_oid) {
                st.set_last_error(ERROR_SUCCESS);
                return entry_ptr;
            }
        }
    }
    ptr::null()
});

cli5_abi_fn!(pub hle_crypt_query_object(
    dw_object_type: u32,
    pv_object: *const c_void,
    dw_expected_content_type_flags: u32,
    dw_expected_format_type_flags: u32,
    _dw_flags: u32,
    pdw_msg_and_cert_encoding_type: *mut u32,
    pdw_content_type: *mut u32,
    pdw_format_type: *mut u32,
    ph_cert_store: *mut *mut c_void,
    ph_msg: *mut *mut c_void,
    ppv_context: *mut *const c_void,
) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        CRYPT32_DLL,
        "CryptQueryObject",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(pv_object) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let (content_type, format_type) = match dw_object_type {
        CERT_QUERY_OBJECT_BLOB => {
            // SAFETY: `pv_object` points to `CryptDataBlob`.
            let blob = unsafe { ptr::read_unaligned(pv_object.cast::<CryptDataBlob>()) };
            if blob.cb_data == 0 || !is_valid_guest_ptr(blob.pb_data) {
                st.set_last_error(ERROR_INVALID_DATA);
                return 0;
            }
            // SAFETY: `blob.pb_data` has >= 1 byte.
            let first = unsafe { ptr::read_unaligned(blob.pb_data) };
            let fmt = if first == 0x30 {
                CERT_QUERY_FORMAT_BINARY
            } else {
                CERT_QUERY_FORMAT_BASE64_ENCODED
            };
            let ct = if (dw_expected_content_type_flags & (1 << CERT_QUERY_CONTENT_PFX)) != 0 {
                CERT_QUERY_CONTENT_PFX
            } else if (dw_expected_content_type_flags & (1 << CERT_QUERY_CONTENT_PKCS7_SIGNED))
                != 0
            {
                CERT_QUERY_CONTENT_PKCS7_SIGNED
            } else {
                CERT_QUERY_CONTENT_CERT
            };
            (ct, fmt)
        }
        CERT_QUERY_OBJECT_FILE => {
            let Some(path) = (unsafe { read_wstr_bounded(pv_object.cast::<u16>(), 1024) }) else {
                st.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            let Some(vfs) = st.vfs() else {
                st.set_last_error(ERROR_FILE_NOT_FOUND);
                return 0;
            };
            let Ok((_, host_path)) = vfs.resolve_guest_path(&path) else {
                st.set_last_error(ERROR_FILE_NOT_FOUND);
                return 0;
            };
            let Ok(bytes) = std::fs::read(&host_path) else {
                st.set_last_error(ERROR_FILE_NOT_FOUND);
                return 0;
            };
            let fmt = if bytes.first().copied() == Some(0x30) {
                CERT_QUERY_FORMAT_BINARY
            } else {
                CERT_QUERY_FORMAT_BASE64_ENCODED
            };
            let ct = if (dw_expected_content_type_flags & (1 << CERT_QUERY_CONTENT_PFX)) != 0 {
                CERT_QUERY_CONTENT_PFX
            } else {
                CERT_QUERY_CONTENT_CERT
            };
            (ct, fmt)
        }
        _ => {
            st.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
    };
    if dw_expected_format_type_flags != 0
        && (dw_expected_format_type_flags & (1 << format_type)) == 0
    {
        st.set_last_error(ERROR_INVALID_DATA);
        return 0;
    }
    if is_valid_guest_mut_ptr(pdw_msg_and_cert_encoding_type) {
        // SAFETY: Validated writable pointer. X509_ASN_ENCODING | PKCS_7_ASN_ENCODING = 0x10001.
        unsafe { ptr::write_unaligned(pdw_msg_and_cert_encoding_type, 0x0001_0001) };
    }
    if is_valid_guest_mut_ptr(pdw_content_type) {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(pdw_content_type, content_type) };
    }
    if is_valid_guest_mut_ptr(pdw_format_type) {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(pdw_format_type, format_type) };
    }
    if is_valid_guest_mut_ptr(ph_cert_store) {
        let store = default_os_ext()
            .godot_batch2
            .open_sandbox_cert_store_named("crypt_query".to_owned());
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(ph_cert_store, store) };
    }
    if is_valid_guest_mut_ptr(ph_msg) {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(ph_msg, ptr::null_mut()) };
    }
    if is_valid_guest_mut_ptr(ppv_context) {
        // SAFETY: Validated writable pointer.
        unsafe { ptr::write_unaligned(ppv_context, ptr::null()) };
    }
    st.set_last_error(ERROR_SUCCESS);
    1
});

// ---- 5. secur32.dll InitSecurityInterfaceW ----

#[repr(C)]
struct SecurityFunctionTableW {
    dw_version: u32,
    _pad: u32,
    slots: [usize; 27],
}

const _: () = assert!(std::mem::size_of::<SecurityFunctionTableW>() == 224);

cli5_abi_fn!(hle_sspi_unsupported() -> i32 {
    SEC_E_UNSUPPORTED_FUNCTION
});

cli5_abi_fn!(pub hle_init_security_interface_w() -> *mut c_void {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        SECUR32_DLL,
        "InitSecurityInterfaceW",
        HleCallDisposition::Handled,
    );
    static TABLE: OnceLock<SecurityFunctionTableW> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let sspi = |name: &str| -> usize {
            secur32_ext::lookup_export(name)
                .map_or(hle_sspi_unsupported as *const () as usize, |a| a as usize)
        };
        let stub = hle_sspi_unsupported as *const () as usize;
        SecurityFunctionTableW {
            dw_version: 0x0001_0000,
            _pad: 0,
            slots: [
                sspi("EnumerateSecurityPackagesW"), // 0
                stub,                               // 1: QueryCredentialsAttributesW
                sspi("AcquireCredentialsHandleW"),  // 2
                sspi("FreeCredentialsHandle"),      // 3
                0,                                  // 4: Reserved2
                sspi("InitializeSecurityContextW"), // 5
                sspi("AcceptSecurityContext"),      // 6
                sspi("CompleteAuthToken"),          // 7
                sspi("DeleteSecurityContext"),      // 8
                stub,                               // 9: ApplyControlToken
                sspi("QueryContextAttributesW"),    // 10
                stub,                               // 11: ImpersonateSecurityContext
                stub,                               // 12: RevertSecurityContext
                stub,                               // 13: MakeSignature
                stub,                               // 14: VerifySignature
                sspi("FreeContextBuffer"),          // 15
                sspi("QuerySecurityPackageInfoW"),  // 16
                0,                                  // 17: Reserved3
                0,                                  // 18: Reserved4
                stub,                               // 19: ExportSecurityContext
                stub,                               // 20: ImportSecurityContextW
                stub,                               // 21: AddCredentialsW
                0,                                  // 22: Reserved8
                stub,                               // 23: QuerySecurityContextToken
                sspi("EncryptMessage"),             // 24
                sspi("DecryptMessage"),             // 25
                stub,                               // 26: SetContextAttributesW
            ],
        }
    });
    (table as *const SecurityFunctionTableW)
        .cast_mut()
        .cast::<c_void>()
});

// ---- 6. dbghelp.dll SymGetModuleBase64 ----

cli5_abi_fn!(pub hle_sym_get_module_base_64(h_process: *mut c_void, qw_addr: u64) -> u64 {
    default_os_ext()
        .godot_batch2
        .sym_get_module_base_64(h_process, qw_addr)
});

// ---- 7. iphlpapi.dll if_nametoindex ----

cli5_abi_fn!(pub hle_if_nametoindex(interface_name: *const u8) -> u32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(IPHLPAPI_DLL, "if_nametoindex", HleCallDisposition::Handled);
    let Some(name) = (unsafe { read_cstr_bounded(interface_name, 256) }) else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    st.set_last_error(ERROR_SUCCESS);
    if lower == "lo" || lower == "lo0" || lower.contains("loopback") {
        1
    } else if lower.starts_with("eth") || lower.starts_with("en") || lower == "ethernet" {
        2
    } else {
        0
    }
});

// ---- 8. ole32.dll CreateBindCtx & GetRunningObjectTable ----

#[repr(C)]
struct SandboxComObject {
    vtbl: *const usize,
    id: usize,
}

cli5_abi_fn!(hle_com_query_interface(
    this: *mut SandboxComObject,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_guest_mut_ptr(ppv) || !is_valid_guest_ptr(this) {
        return E_INVALIDARG;
    }
    hle_com_add_ref(this);
    // SAFETY: `ppv` is validated above.
    unsafe { ptr::write_unaligned(ppv, this.cast::<c_void>()) };
    S_OK
});

cli5_abi_fn!(hle_com_add_ref(this: *mut SandboxComObject) -> u32 {
    if !is_valid_guest_ptr(this) {
        return 0;
    }
    // SAFETY: Validated guest object pointer.
    let id = unsafe { (*this).id };
    let mut refs = default_os_ext()
        .cli_batch5_ext
        .com_refs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cnt = refs.entry(id).or_insert(1);
    *cnt = cnt.saturating_add(1);
    *cnt
});

cli5_abi_fn!(hle_com_release(this: *mut SandboxComObject) -> u32 {
    if !is_valid_guest_ptr(this) {
        return 0;
    }
    // SAFETY: Validated guest object pointer.
    let id = unsafe { (*this).id };
    let mut refs = default_os_ext()
        .cli_batch5_ext
        .com_refs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(cnt) = refs.get_mut(&id) {
        if *cnt > 1 {
            *cnt -= 1;
            return *cnt;
        }
        refs.remove(&id);
        drop(refs);
        // SAFETY: `this` was allocated via `Box::into_raw` in `alloc_com_obj`.
        unsafe { drop(Box::from_raw(this)) };
    }
    0
});

cli5_abi_fn!(hle_com_not_impl() -> i32 {
    E_NOTIMPL
});

cli5_abi_fn!(hle_com_s_ok() -> i32 {
    S_OK
});

fn bind_ctx_vtable() -> *const usize {
    static VTABLE: OnceLock<[usize; 13]> = OnceLock::new();
    VTABLE
        .get_or_init(|| {
            [
                hle_com_query_interface as *const () as usize,
                hle_com_add_ref as *const () as usize,
                hle_com_release as *const () as usize,
                hle_com_s_ok as *const () as usize, // RegisterObjectBound
                hle_com_s_ok as *const () as usize, // RevokeObjectBound
                hle_com_s_ok as *const () as usize, // ReleaseBoundObjects
                hle_com_s_ok as *const () as usize, // SetBindOptions
                hle_com_not_impl as *const () as usize, // GetBindOptions
                hle_com_not_impl as *const () as usize, // GetRunningObjectTable
                hle_com_s_ok as *const () as usize, // RegisterObjectParam
                hle_com_not_impl as *const () as usize, // GetObjectParam
                hle_com_not_impl as *const () as usize, // EnumObjectParam
                hle_com_s_ok as *const () as usize, // RevokeObjectParam
            ]
        })
        .as_ptr()
}

fn rot_vtable() -> *const usize {
    static VTABLE: OnceLock<[usize; 10]> = OnceLock::new();
    VTABLE
        .get_or_init(|| {
            [
                hle_com_query_interface as *const () as usize,
                hle_com_add_ref as *const () as usize,
                hle_com_release as *const () as usize,
                hle_com_not_impl as *const () as usize, // Register
                hle_com_s_ok as *const () as usize,     // Revoke
                hle_com_not_impl as *const () as usize, // IsRunning
                hle_com_not_impl as *const () as usize, // GetObject
                hle_com_s_ok as *const () as usize,     // NoteChangeTime
                hle_com_not_impl as *const () as usize, // GetTimeOfLastChange
                hle_com_not_impl as *const () as usize, // EnumRunning
            ]
        })
        .as_ptr()
}

fn alloc_com_obj(st: &CliBatch5State, vtbl: *const usize) -> *mut c_void {
    let id = st.next_com_id.fetch_add(1, Ordering::Relaxed) as usize;
    st.com_refs
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(id, 1);
    Box::into_raw(Box::new(SandboxComObject { vtbl, id })).cast::<c_void>()
}

cli5_abi_fn!(pub hle_create_bind_ctx(reserved: u32, ppbc: *mut *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(OLE32_DLL, "CreateBindCtx", HleCallDisposition::Handled);
    if reserved != 0 || !is_valid_guest_mut_ptr(ppbc) {
        return E_INVALIDARG;
    }
    let obj = alloc_com_obj(st, bind_ctx_vtable());
    // SAFETY: `ppbc` is validated above.
    unsafe { ptr::write_unaligned(ppbc, obj) };
    S_OK
});

cli5_abi_fn!(pub hle_get_running_object_table(reserved: u32, pprot: *mut *mut c_void) -> i32 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(
        OLE32_DLL,
        "GetRunningObjectTable",
        HleCallDisposition::Handled,
    );
    if reserved != 0 || !is_valid_guest_mut_ptr(pprot) {
        return E_INVALIDARG;
    }
    let obj = alloc_com_obj(st, rot_vtable());
    // SAFETY: `pprot` is validated above.
    unsafe { ptr::write_unaligned(pprot, obj) };
    S_OK
});

// ---- 9. user32.dll CharPrevExA ----

fn is_dbcs_lead(cp: u16, b: u8) -> bool {
    match cp {
        932 => (0x81..=0x9F).contains(&b) || (0xE0..=0xFC).contains(&b),
        936 | 949 | 950 => (0x81..=0xFE).contains(&b),
        _ => false,
    }
}

cli5_abi_fn!(pub hle_char_prev_ex_a(
    code_page: u16,
    lp_start: *const u8,
    lp_current_char: *const u8,
    _dw_flags: u32,
) -> *mut u8 {
    let st = &default_os_ext().cli_batch5_ext;
    st.record_call(USER32_DLL, "CharPrevExA", HleCallDisposition::Handled);
    if !is_valid_guest_ptr(lp_start) || !is_valid_guest_ptr(lp_current_char) {
        return lp_current_char.cast_mut();
    }
    let start_addr = lp_start as usize;
    let cur_addr = lp_current_char as usize;
    if cur_addr <= start_addr {
        return lp_start.cast_mut();
    }
    let cp = if code_page == 0 { 65001 } else { code_page };
    if cp == 65001 {
        let mut back = 1usize;
        let max_back = (cur_addr - start_addr).min(4);
        while back < max_back {
            // SAFETY: `cur_addr - back > start_addr`, both within guest string.
            let b = unsafe { ptr::read_unaligned(lp_current_char.sub(back)) };
            if (b & 0xC0) != 0x80 {
                break;
            }
            back += 1;
        }
        // SAFETY: `back <= cur_addr - start_addr`.
        return unsafe { lp_current_char.sub(back).cast_mut() };
    }
    if matches!(cp, 932 | 936 | 949 | 950) {
        let dist = (cur_addr - start_addr).min(65_536);
        let mut pos = 0usize;
        let mut prev = 0usize;
        while pos < dist {
            prev = pos;
            // SAFETY: `pos < dist` within `[lp_start, lp_current_char)`.
            let b = unsafe { ptr::read_unaligned(lp_start.add(pos)) };
            if b == 0 {
                break;
            }
            if is_dbcs_lead(cp, b) && pos + 1 < dist {
                pos += 2;
            } else {
                pos += 1;
            }
        }
        // SAFETY: `prev <= dist`.
        return unsafe { lp_start.add(prev).cast_mut() };
    }
    // SAFETY: `cur_addr > start_addr`.
    unsafe { lp_current_char.sub(1).cast_mut() }
});

// ---- 10. oleaut32.dll SafeArrayDestroy ----

cli5_abi_fn!(pub hle_safe_array_destroy(psa: *mut SafeArray) -> i32 {
    let os_ext = default_os_ext();
    os_ext.cli_batch5_ext.record_call(
        OLEAUT32_DLL,
        "SafeArrayDestroy",
        HleCallDisposition::Handled,
    );
    // SAFETY: Delegates to tracked `SafeArray` registry in `godot_batch5`.
    unsafe {
        os_ext
            .godot_batch5
            .safe_array_destroy(&os_ext.com, &os_ext.engine_ui, psa)
    }
});

// ---- Classification & Export Lookup ----

/// Classifies Win64 OS imports implemented by `cli_batch5_ext`.
#[must_use]
pub(super) fn classify_export(canonical_dll: &str, sym: &str) -> Option<ImportResolution> {
    match (canonical_dll, sym) {
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "TerminateJobObject"
            | "DebugBreak"
            | "GetDateFormatW"
            | "GetTimeFormatW"
            | "FindFirstFileExA"
            | "SetFileAttributesA"
            | "WriteConsoleOutputA"
            | "GetActiveProcessorCount"
            | "CreateNamedPipeA"
            | "OpenSemaphoreA"
            | "CompareStringEx"
            | "CreateThreadpoolWork"
            | "SubmitThreadpoolWork"
            | "CloseThreadpoolWork"
            | "FreeLibraryWhenCallbackReturns"
            | "QueueUserWorkItem"
            | "WriteConsoleInputW"
            | "GetNamedPipeServerProcessId"
            | "GetNamedPipeClientProcessId"
            | "GetNamedPipeHandleStateA"
            | "GetCPInfoExW"
            | "GetVolumeInformationA"
            | "GetWindowsDirectoryA"
            | "RtlCaptureStackBackTrace"
            | "SearchPathA"
            | "CopyFileW"
            | "NeedCurrentDirectoryForExePathW"
            | "CancelSynchronousIo",
        )
        | (NTDLL_DLL, "NtResumeProcess" | "NtSetInformationFile")
        | (
            ADVAPI32_DLL,
            "CryptCreateHash" | "CryptHashData" | "CryptGetHashParam" | "CryptDestroyHash"
            | "RegEnumKeyW",
        )
        | (
            WS2_32_DLL | WSOCK32_DLL,
            "WSACreateEvent"
            | "WSACloseEvent"
            | "WSASetEvent"
            | "WSAResetEvent"
            | "WSAWaitForMultipleEvents"
            | "WSAAsyncSelect"
            | "WSAEventSelect"
            | "WSAEnumNetworkEvents"
            | "WSARecvFrom",
        )
        | (
            CRYPT32_DLL,
            "PFXIsPFXBlob"
            | "PFXImportCertStore"
            | "CryptDecodeObjectEx"
            | "CertFindExtension"
            | "CryptQueryObject",
        )
        | (SECUR32_DLL | SSPICLI_DLL, "InitSecurityInterfaceW")
        | (DBGHELP_DLL, "SymGetModuleBase64")
        | (IPHLPAPI_DLL, "if_nametoindex")
        | (OLE32_DLL | COMBASE_DLL, "CreateBindCtx" | "GetRunningObjectTable")
        | (USER32_DLL, "CharPrevExA")
        | (OLEAUT32_DLL, "SafeArrayDestroy") => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym)`.
#[must_use]
pub(super) fn lookup_export(canonical_dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym) {
        (KERNEL32_DLL | KERNELBASE_DLL, "TerminateJobObject") => {
            hle_terminate_job_object as *const () as usize
        }
        (NTDLL_DLL, "NtResumeProcess") => hle_nt_resume_process as *const () as usize,
        (NTDLL_DLL, "NtSetInformationFile") => hle_nt_set_information_file as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "DebugBreak") => hle_debug_break as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "GetDateFormatW") => {
            hle_get_date_format_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetTimeFormatW") => {
            hle_get_time_format_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FindFirstFileExA") => {
            hle_find_first_file_ex_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SetFileAttributesA") => {
            hle_set_file_attributes_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "WriteConsoleOutputA") => {
            hle_write_console_output_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetActiveProcessorCount") => {
            hle_get_active_processor_count as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateNamedPipeA") => {
            hle_create_named_pipe_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "OpenSemaphoreA") => {
            hle_open_semaphore_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CompareStringEx") => {
            hle_compare_string_ex as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CreateThreadpoolWork") => {
            hle_create_threadpool_work as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SubmitThreadpoolWork") => {
            hle_submit_threadpool_work as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CloseThreadpoolWork") => {
            hle_close_threadpool_work as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "FreeLibraryWhenCallbackReturns") => {
            hle_free_library_when_callback_returns as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "QueueUserWorkItem") => {
            hle_queue_user_work_item as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "WriteConsoleInputW") => {
            hle_write_console_input_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetNamedPipeServerProcessId") => {
            hle_get_named_pipe_server_process_id as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetNamedPipeClientProcessId") => {
            hle_get_named_pipe_client_process_id as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetNamedPipeHandleStateA") => {
            hle_get_named_pipe_handle_state_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetCPInfoExW") => {
            hle_get_cp_info_ex_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetVolumeInformationA") => {
            hle_get_volume_information_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetWindowsDirectoryA") => {
            hle_get_windows_directory_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "RtlCaptureStackBackTrace") => {
            hle_rtl_capture_stack_back_trace as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "SearchPathA") => hle_search_path_a as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "CopyFileW") => hle_copy_file_w as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "NeedCurrentDirectoryForExePathW") => {
            hle_need_current_directory_for_exe_path_w as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "CancelSynchronousIo") => {
            hle_cancel_synchronous_io as *const () as usize
        }

        (ADVAPI32_DLL, "CryptCreateHash") => hle_crypt_create_hash as *const () as usize,
        (ADVAPI32_DLL, "CryptHashData") => hle_crypt_hash_data as *const () as usize,
        (ADVAPI32_DLL, "CryptGetHashParam") => hle_crypt_get_hash_param as *const () as usize,
        (ADVAPI32_DLL, "CryptDestroyHash") => hle_crypt_destroy_hash as *const () as usize,
        (ADVAPI32_DLL, "RegEnumKeyW") => hle_reg_enum_key_w as *const () as usize,

        (WS2_32_DLL | WSOCK32_DLL, "WSACreateEvent") => hle_wsa_create_event as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "WSACloseEvent") => hle_wsa_close_event as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "WSASetEvent") => hle_wsa_set_event as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "WSAResetEvent") => hle_wsa_reset_event as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "WSAWaitForMultipleEvents") => {
            hle_wsa_wait_for_multiple_events as *const () as usize
        }
        (WS2_32_DLL | WSOCK32_DLL, "WSAAsyncSelect") => hle_wsa_async_select as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "WSAEventSelect") => hle_wsa_event_select as *const () as usize,
        (WS2_32_DLL | WSOCK32_DLL, "WSAEnumNetworkEvents") => {
            hle_wsa_enum_network_events as *const () as usize
        }
        (WS2_32_DLL | WSOCK32_DLL, "WSARecvFrom") => hle_wsa_recv_from as *const () as usize,

        (CRYPT32_DLL, "PFXIsPFXBlob") => hle_pfx_is_pfx_blob as *const () as usize,
        (CRYPT32_DLL, "PFXImportCertStore") => hle_pfx_import_cert_store as *const () as usize,
        (CRYPT32_DLL, "CryptDecodeObjectEx") => hle_crypt_decode_object_ex as *const () as usize,
        (CRYPT32_DLL, "CertFindExtension") => hle_cert_find_extension as *const () as usize,
        (CRYPT32_DLL, "CryptQueryObject") => hle_crypt_query_object as *const () as usize,

        (SECUR32_DLL | SSPICLI_DLL, "InitSecurityInterfaceW") => {
            hle_init_security_interface_w as *const () as usize
        }
        (DBGHELP_DLL, "SymGetModuleBase64") => hle_sym_get_module_base_64 as *const () as usize,
        (IPHLPAPI_DLL, "if_nametoindex") => hle_if_nametoindex as *const () as usize,
        (OLE32_DLL | COMBASE_DLL, "CreateBindCtx") => hle_create_bind_ctx as *const () as usize,
        (OLE32_DLL | COMBASE_DLL, "GetRunningObjectTable") => {
            hle_get_running_object_table as *const () as usize
        }
        (USER32_DLL, "CharPrevExA") => hle_char_prev_ex_a as *const () as usize,
        (OLEAUT32_DLL, "SafeArrayDestroy") => hle_safe_array_destroy as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{classify_import, resolve_import_symbol_name, resolve_ordinal_symbol};
    use crate::win64_os_ext::lookup_win64_os_export;
    use al_loader::ImportSymbol;

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn cli_batch5_all_exports_classify_and_resolve() {
        let pairs = [
            ("kernel32.dll", "TerminateJobObject"),
            ("ntdll.dll", "NtResumeProcess"),
            ("ntdll.dll", "NtSetInformationFile"),
            ("kernel32.dll", "DebugBreak"),
            ("kernel32.dll", "GetDateFormatW"),
            ("kernel32.dll", "GetTimeFormatW"),
            ("kernel32.dll", "FindFirstFileExA"),
            ("kernel32.dll", "SetFileAttributesA"),
            ("kernel32.dll", "WriteConsoleOutputA"),
            ("kernel32.dll", "GetActiveProcessorCount"),
            ("kernel32.dll", "CreateNamedPipeA"),
            ("kernel32.dll", "OpenSemaphoreA"),
            ("kernel32.dll", "CompareStringEx"),
            ("kernel32.dll", "CreateThreadpoolWork"),
            ("kernel32.dll", "SubmitThreadpoolWork"),
            ("kernel32.dll", "CloseThreadpoolWork"),
            ("kernel32.dll", "FreeLibraryWhenCallbackReturns"),
            ("kernel32.dll", "QueueUserWorkItem"),
            ("kernel32.dll", "WriteConsoleInputW"),
            ("kernel32.dll", "GetNamedPipeServerProcessId"),
            ("kernel32.dll", "GetNamedPipeClientProcessId"),
            ("kernel32.dll", "GetNamedPipeHandleStateA"),
            ("kernel32.dll", "GetCPInfoExW"),
            ("kernel32.dll", "GetVolumeInformationA"),
            ("kernel32.dll", "GetWindowsDirectoryA"),
            ("kernel32.dll", "RtlCaptureStackBackTrace"),
            ("kernel32.dll", "SearchPathA"),
            ("kernel32.dll", "CopyFileW"),
            ("kernel32.dll", "NeedCurrentDirectoryForExePathW"),
            ("kernel32.dll", "CancelSynchronousIo"),
            ("advapi32.dll", "CryptCreateHash"),
            ("advapi32.dll", "CryptHashData"),
            ("advapi32.dll", "CryptGetHashParam"),
            ("advapi32.dll", "CryptDestroyHash"),
            ("advapi32.dll", "RegEnumKeyW"),
            ("ws2_32.dll", "WSACreateEvent"),
            ("ws2_32.dll", "WSACloseEvent"),
            ("ws2_32.dll", "WSASetEvent"),
            ("ws2_32.dll", "WSAResetEvent"),
            ("ws2_32.dll", "WSAWaitForMultipleEvents"),
            ("ws2_32.dll", "WSAAsyncSelect"),
            ("ws2_32.dll", "WSAEventSelect"),
            ("ws2_32.dll", "WSAEnumNetworkEvents"),
            ("ws2_32.dll", "WSARecvFrom"),
            ("crypt32.dll", "PFXIsPFXBlob"),
            ("crypt32.dll", "PFXImportCertStore"),
            ("crypt32.dll", "CryptDecodeObjectEx"),
            ("crypt32.dll", "CertFindExtension"),
            ("crypt32.dll", "CryptQueryObject"),
            ("secur32.dll", "InitSecurityInterfaceW"),
            ("dbghelp.dll", "SymGetModuleBase64"),
            ("iphlpapi.dll", "if_nametoindex"),
            ("ole32.dll", "CreateBindCtx"),
            ("ole32.dll", "GetRunningObjectTable"),
            ("user32.dll", "CharPrevExA"),
            ("oleaut32.dll", "SafeArrayDestroy"),
        ];
        assert_eq!(pairs.len(), 56);
        for (dll, sym) in pairs {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned()
                    }
                ),
                ImportResolution::HleImplemented,
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup failed for {dll}!{sym}"
            );
        }
        assert_eq!(
            resolve_ordinal_symbol("oleaut32.dll", 16),
            Some("SafeArrayDestroy")
        );
        assert_eq!(
            resolve_import_symbol_name("OLEAUT32.dll", "#16"),
            "SafeArrayDestroy"
        );
    }

    #[test]
    fn date_time_and_cp_info_and_char_prev() {
        let _global = crate::win64_os_ext::lock_global_os_ext_for_test();
        let sys = SystemTime {
            w_year: 2026,
            w_month: 12,
            w_day_of_week: 5,
            w_day: 18,
            w_hour: 15,
            w_minute: 7,
            w_second: 9,
            w_milliseconds: 0,
        };
        let mut date_buf = [0u16; 64];
        let fmt_d = wide_z("yyyy-MM-dd");
        let n_d = unsafe {
            hle_get_date_format_w(
                0,
                0,
                &sys,
                fmt_d.as_ptr(),
                date_buf.as_mut_ptr(),
                date_buf.len() as i32,
            )
        };
        assert_eq!(n_d, 11);
        assert_eq!(String::from_utf16_lossy(&date_buf[..10]), "2026-12-18");

        let mut time_buf = [0u16; 64];
        let fmt_t = wide_z("hh:mm:ss tt");
        let n_t = unsafe {
            hle_get_time_format_w(
                0,
                0,
                &sys,
                fmt_t.as_ptr(),
                time_buf.as_mut_ptr(),
                time_buf.len() as i32,
            )
        };
        assert_eq!(n_t, 12);
        assert_eq!(String::from_utf16_lossy(&time_buf[..11]), "03:07:09 PM");

        let mut cp_buf = [0u8; 544];
        assert_eq!(
            unsafe { hle_get_cp_info_ex_w(65001, 0, cp_buf.as_mut_ptr()) },
            1
        );
        assert_eq!(u32::from_le_bytes(cp_buf[0..4].try_into().unwrap()), 4);
        assert_eq!(
            u32::from_le_bytes(cp_buf[20..24].try_into().unwrap()),
            65001
        );

        let utf8 = "aé";
        let start = utf8.as_ptr();
        let end = unsafe { start.add(utf8.len()) };
        let prev = unsafe { hle_char_prev_ex_a(65001, start, end, 0) };
        assert_eq!(prev as usize - start as usize, 1);
    }

    #[test]
    fn crypto_hash_md5_and_sha256_and_pfx_and_sspi_table() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let prov = default_os_ext().advapi32.crypt_acquire_context(None);
        assert_ne!(prov, 0);

        let mut h_md5 = 0usize;
        assert_eq!(
            unsafe { hle_crypt_create_hash(prov, CALG_MD5, 0, 0, &mut h_md5) },
            1
        );
        assert_eq!(
            unsafe { hle_crypt_hash_data(h_md5, b"abc".as_ptr(), 3, 0) },
            1
        );
        let mut digest = [0u8; 16];
        let mut dlen = 16u32;
        assert_eq!(
            unsafe {
                hle_crypt_get_hash_param(h_md5, HP_HASHVAL, digest.as_mut_ptr(), &mut dlen, 0)
            },
            1
        );
        assert_eq!(dlen, 16);
        assert_eq!(
            digest,
            [
                0x90, 0x01, 0x50, 0x98, 0x3c, 0xd2, 0x4f, 0xb0, 0xd6, 0x96, 0x3f, 0x7d, 0x28, 0xe1,
                0x7f, 0x72
            ]
        );
        assert_eq!(unsafe { hle_crypt_destroy_hash(h_md5) }, 1);

        let mut h_sha = 0usize;
        assert_eq!(
            unsafe { hle_crypt_create_hash(prov, CALG_SHA_256, 0, 0, &mut h_sha) },
            1
        );
        assert_eq!(
            unsafe { hle_crypt_hash_data(h_sha, b"abc".as_ptr(), 3, 0) },
            1
        );
        let mut sha_out = [0u8; 32];
        let mut slen = 32u32;
        assert_eq!(
            unsafe {
                hle_crypt_get_hash_param(h_sha, HP_HASHVAL, sha_out.as_mut_ptr(), &mut slen, 0)
            },
            1
        );
        assert_eq!(sha_out[0], 0xBA);
        assert_eq!(sha_out[1], 0x78);
        assert_eq!(unsafe { hle_crypt_destroy_hash(h_sha) }, 1);
        assert!(default_os_ext().advapi32.crypt_release_context(prov, None));

        let mut der = [0x30u8, 0x03, 0x02, 0x01, 0x03];
        let blob = CryptDataBlob {
            cb_data: der.len() as u32,
            pb_data: der.as_mut_ptr(),
        };
        assert_eq!(unsafe { hle_pfx_is_pfx_blob(&blob) }, 1);
        let store = unsafe { hle_pfx_import_cert_store(&blob, ptr::null(), 0) };
        assert!(!store.is_null());

        let tbl = unsafe { hle_init_security_interface_w() };
        assert!(!tbl.is_null());
        let ver = unsafe { ptr::read_unaligned(tbl.cast::<u32>()) };
        assert_eq!(ver, 0x0001_0000);
    }

    #[test]
    fn wsa_events_job_threadpool_com_and_safearray() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let ev = unsafe { hle_wsa_create_event() };
        assert!(!ev.is_null());
        assert_eq!(unsafe { hle_wsa_set_event(ev) }, 1);
        assert_eq!(
            unsafe { hle_wsa_wait_for_multiple_events(1, &ev, 0, 0, 0) },
            0
        );
        assert_eq!(unsafe { hle_wsa_reset_event(ev) }, 1);
        assert_eq!(unsafe { hle_wsa_close_event(ev) }, 1);

        assert_eq!(unsafe { hle_if_nametoindex(c"lo".as_ptr().cast()) }, 1);
        assert_eq!(unsafe { hle_if_nametoindex(c"eth0".as_ptr().cast()) }, 2);
        assert!(unsafe { hle_get_active_processor_count(0) } >= 1);
        assert_eq!(unsafe { hle_get_active_processor_count(99) }, 0);

        let mut pbc: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { hle_create_bind_ctx(0, &mut pbc) }, S_OK);
        assert!(!pbc.is_null());
        unsafe {
            let vtbl = ptr::read_unaligned(pbc.cast::<*const usize>());
            #[cfg(target_arch = "x86_64")]
            let rel: unsafe extern "win64" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            #[cfg(not(target_arch = "x86_64"))]
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            assert_eq!(rel(pbc), 0);
        }

        let mut prot: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { hle_get_running_object_table(0, &mut prot) }, S_OK);
        assert!(!prot.is_null());
        unsafe {
            let vtbl = ptr::read_unaligned(prot.cast::<*const usize>());
            #[cfg(target_arch = "x86_64")]
            let rel: unsafe extern "win64" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            #[cfg(not(target_arch = "x86_64"))]
            let rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            assert_eq!(rel(prot), 0);
        }

        let sa = default_os_ext()
            .godot_batch5
            .safe_array_create_vector(3, 0, 2);
        assert!(!sa.is_null());
        assert_eq!(unsafe { hle_safe_array_destroy(sa) }, S_OK);
        assert_eq!(unsafe { hle_safe_array_destroy(ptr::null_mut()) }, S_OK);
    }

    #[test]
    fn entry510_wsa_async_select_validates_socket_and_hwnd() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        // Null HWND with non-zero event mask fails with WSAEINVAL.
        assert_eq!(
            unsafe { hle_wsa_async_select(0x1000, ptr::null_mut(), 0x8005, FD_READ) },
            SOCKET_ERROR
        );
        assert_eq!(
            default_os_ext()
                .cli_batch5_ext
                .with_winsock(WinsockSandbox::get_last_error),
            WSAEINVAL
        );
        // Unknown socket handle fails cleanly with WSAENOTSOCK instead of faulting.
        let fake_hwnd = 0x1_0024usize as *mut c_void;
        assert_eq!(
            unsafe { hle_wsa_async_select(0xDEAD_BEEF, fake_hwnd, 0x8005, FD_READ) },
            SOCKET_ERROR
        );
        assert_eq!(
            default_os_ext()
                .cli_batch5_ext
                .with_winsock(WinsockSandbox::get_last_error),
            WSAENOTSOCK
        );
    }
}
