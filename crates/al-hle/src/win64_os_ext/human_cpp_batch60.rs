//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch60`) for Entry #956
//! (M12 Batch 60 real human-written Win64 app compatibility verification on Linux):
//! - `libopenmpt` `0.8.9` (`openmpt123.exe`, `BSD-3-Clause`, C++ MSVC tracker audio
//!   engine and CLI renderer): unlocks `openmpt123.exe` from 15 unique unresolved PE64
//!   imports to 0 unresolved imports across:
//!   - `ole32.dll` / `combase.dll` (2): `CoGetInterfaceAndReleaseStream`,
//!     `CoMarshalInterThreadInterfaceInStream`
//!   - `setupapi.dll` (2): `SetupDiGetDeviceInterfaceAlias`,
//!     `SetupDiOpenDeviceInterfaceRegKey`
//!   - `winmm.dll` (11): `mmioAdvance`, `mmioAscend`, `mmioClose`, `mmioCreateChunk`,
//!     `mmioGetInfo`, `mmioOpenW`, `mmioSetInfo`, `mmioWrite`, `waveInGetErrorTextW`,
//!     `waveInMessage`, `waveOutGetPosition`
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/nf-combaseapi-cogetinterfaceandreleasestream
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/combaseapi/nf-combaseapi-comarshalinterthreadinterfaceinstream
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/setupapi/nf-setupapi-setupdigetdeviceinterfacealias
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/setupapi/nf-setupapi-setupdiopendeviceinterfaceregkey
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mmiscapi/nf-mmiscapi-mmioadvance
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mmiscapi/nf-mmiscapi-mmioascend
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mmiscapi/nf-mmiscapi-mmioclose
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mmiscapi/nf-mmiscapi-mmiocreatechunk
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mmiscapi/nf-mmiscapi-mmiogetinfo
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mmiscapi/nf-mmiscapi-mmioopenw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mmiscapi/nf-mmiscapi-mmiosetinfo
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mmiscapi/nf-mmiscapi-mmiowrite
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mmeapi/nf-mmeapi-waveingeterrortextw
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mmeapi/nf-mmeapi-waveinmessage
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/mmeapi/nf-mmeapi-waveoutgetposition

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::{
    default_os_ext, ERROR_FILE_NOT_FOUND, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER,
    ERROR_NO_MORE_ITEMS, E_INVALIDARG, E_NOTIMPL, E_POINTER,
};
use crate::resolver::ImportResolution;

const OLE32_DLL: &str = "ole32.dll";
const COMBASE_DLL: &str = "combase.dll";
const SETUPAPI_DLL: &str = "setupapi.dll";
const WINMM_DLL: &str = "winmm.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const INVALID_HANDLE_VALUE_USIZE: usize = usize::MAX;
const MAX_MMIO_BUFFER_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_MMIO_BUFFER_BYTES: usize = 8192;

// Multimedia / wave error codes (`mmsyscom.h`).
const MMSYSERR_NOERROR: u32 = 0;
const MMSYSERR_BADDEVICEID: u32 = 2;
const MMSYSERR_INVALHANDLE: u32 = 5;
const MMSYSERR_NOTSUPPORTED: u32 = 8;
const MMSYSERR_INVALPARAM: u32 = 11;

// MMIO flags & errors (`mmiscapi.h`).
const MMIO_READ: u32 = 0x0000_0000;
const MMIO_WRITE: u32 = 0x0000_0001;
const MMIO_READWRITE: u32 = 0x0000_0002;
const MMIO_ALLOCBUF: u32 = 0x0001_0000;
const MMIO_GETTEMP: u32 = 0x0002_0000;
const MMIO_DIRTY: u32 = 0x1000_0000;
const MMIO_CREATERIFF: u32 = 0x0020;
const MMIO_CREATELIST: u32 = 0x0040;
const MMIO_FINDCHUNK: u32 = 0x0010;

const MMIOERR_BASE: u32 = 256;
const MMIOERR_CANNOTOPEN: u32 = MMIOERR_BASE + 1;
const MMIOERR_OUTOFMEMORY: u32 = MMIOERR_BASE + 2;
const MMIOERR_CANNOTWRITE: u32 = MMIOERR_BASE + 5;
const MMIOERR_CANNOTSEEK: u32 = MMIOERR_BASE + 7;
const MMIOERR_INVALIDFILE: u32 = MMIOERR_BASE + 16;

// FOURCC constants (little-endian ASCII).
const FOURCC_RIFF: u32 = u32::from_le_bytes(*b"RIFF");
const FOURCC_LIST: u32 = u32::from_le_bytes(*b"LIST");
const FOURCC_MEM: u32 = u32::from_le_bytes(*b"MEM ");

// MMTIME `wType` constants (`mmsyscom.h`).
const TIME_MS: u32 = 0x0001;
const TIME_SAMPLES: u32 = 0x0002;
const TIME_BYTES: u32 = 0x0004;

// `SP_DEVICE_INTERFACE_DATA` minimum size on Win64 (`cbSize` 4 + `GUID` 16 + `Flags` 4 + pad 4 + `Reserved` 8 = 32).
const SP_DEVINT_DATA_WIN64_SIZE: u32 = 32;

const SYM_CO_GET_IFACE_AND_RELEASE_STREAM: &str = "CoGetInterfaceAndReleaseStream";
const SYM_CO_MARSHAL_INTER_THREAD_IFACE_IN_STREAM: &str = "CoMarshalInterThreadInterfaceInStream";
const SYM_SETUP_DI_GET_DEV_IFACE_ALIAS: &str = "SetupDiGetDeviceInterfaceAlias";
const SYM_SETUP_DI_OPEN_DEV_IFACE_REG_KEY: &str = "SetupDiOpenDeviceInterfaceRegKey";
const SYM_MMIO_ADVANCE: &str = "mmioAdvance";
const SYM_MMIO_ASCEND: &str = "mmioAscend";
const SYM_MMIO_CLOSE: &str = "mmioClose";
const SYM_MMIO_CREATE_CHUNK: &str = "mmioCreateChunk";
const SYM_MMIO_GET_INFO: &str = "mmioGetInfo";
const SYM_MMIO_OPEN_W: &str = "mmioOpenW";
const SYM_MMIO_SET_INFO: &str = "mmioSetInfo";
const SYM_MMIO_WRITE: &str = "mmioWrite";
const SYM_WAVE_IN_GET_ERROR_TEXT_W: &str = "waveInGetErrorTextW";
const SYM_WAVE_IN_MESSAGE: &str = "waveInMessage";
const SYM_WAVE_OUT_GET_POSITION: &str = "waveOutGetPosition";

#[cfg(target_arch = "x86_64")]
macro_rules! hcb60_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / COM ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}
#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb60_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK / COM ABI signature.
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

/// Win64 `MMIOINFO` (`mmiscapi.h` wrapped in `pshpack1.h`, 100 bytes).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct MmioInfo {
    pub dw_flags: u32,
    pub fcc_io_proc: u32,
    pub p_io_proc: *mut c_void,
    pub w_error_ret: u32,
    pub htask: *mut c_void,
    pub cch_buffer: i32,
    pub pch_buffer: *mut u8,
    pub pch_next: *mut u8,
    pub pch_end_read: *mut u8,
    pub pch_end_write: *mut u8,
    pub l_buf_offset: i32,
    pub l_disk_offset: i32,
    pub adw_info: [u32; 3],
    pub dw_reserved1: u32,
    pub dw_reserved2: u32,
    pub hmmio: *mut c_void,
}

const _: () = assert!(std::mem::size_of::<MmioInfo>() == 100);

/// Win32/Win64 `MMCKINFO` (`mmiscapi.h` wrapped in `pshpack1.h`, 20 bytes).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MmioChunkInfo {
    pub ckid: u32,
    pub cksize: u32,
    pub fcc_type: u32,
    pub dw_data_offset: u32,
    pub dw_flags: u32,
}

const _: () = assert!(std::mem::size_of::<MmioChunkInfo>() == 20);

/// Win32/Win64 `MMTIME` (`mmsyscom.h` wrapped in `pshpack1.h`, 12 bytes).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MmTime {
    pub w_type: u32,
    pub u: [u8; 8],
}

const _: () = assert!(std::mem::size_of::<MmTime>() == 12);

struct MmioStream {
    data: Vec<u8>,
    pos: usize,
    flags: u32,
    fcc_io_proc: u32,
    buf_ptr: usize,
    buf_len: usize,
    buf_next_off: usize,
    buf_end_read_off: usize,
    buf_end_write_off: usize,
    buf_offset: usize,
    owns_buf: bool,
    dirty: bool,
}

impl MmioStream {
    fn flush_buffer(&mut self) {
        if !self.dirty || self.buf_ptr == 0 || self.buf_len == 0 {
            self.dirty = false;
            return;
        }
        let write_end = self.buf_next_off.min(self.buf_len);
        if write_end > 0 {
            let needed = self.buf_offset.saturating_add(write_end);
            if needed > self.data.len() && needed <= MAX_MMIO_BUFFER_BYTES {
                self.data.resize(needed, 0);
            }
            let copy_len = write_end.min(self.data.len().saturating_sub(self.buf_offset));
            if copy_len > 0 {
                // SAFETY: `buf_ptr` is either owned by this stream (allocated with `buf_len`)
                // or a caller-provided memory buffer validated on open.
                unsafe {
                    ptr::copy_nonoverlapping(
                        self.buf_ptr as *const u8,
                        self.data.as_mut_ptr().add(self.buf_offset),
                        copy_len,
                    );
                }
            }
            self.pos = self.buf_offset.saturating_add(copy_len);
        }
        self.dirty = false;
    }

    fn write_bytes(&mut self, src: &[u8]) -> usize {
        if src.is_empty() {
            return 0;
        }
        let end = self.pos.saturating_add(src.len());
        if end > MAX_MMIO_BUFFER_BYTES {
            return 0;
        }
        if end > self.data.len() {
            self.data.resize(end, 0);
        }
        self.data[self.pos..end].copy_from_slice(src);
        self.pos = end;
        if self.buf_ptr != 0 && self.buf_len > 0 && self.pos >= self.buf_offset {
            let rel = self.pos - self.buf_offset;
            if rel <= self.buf_len {
                self.buf_next_off = rel;
            }
        }
        src.len()
    }

    fn to_mmio_info(&self, handle: usize) -> MmioInfo {
        let base = self.buf_ptr as *mut u8;
        let next = if self.buf_ptr == 0 {
            ptr::null_mut()
        } else {
            base.wrapping_add(self.buf_next_off.min(self.buf_len))
        };
        let end_read = if self.buf_ptr == 0 {
            ptr::null_mut()
        } else {
            base.wrapping_add(self.buf_end_read_off.min(self.buf_len))
        };
        let end_write = if self.buf_ptr == 0 {
            ptr::null_mut()
        } else {
            base.wrapping_add(self.buf_end_write_off.min(self.buf_len))
        };
        MmioInfo {
            dw_flags: self.flags | if self.dirty { MMIO_DIRTY } else { 0 },
            fcc_io_proc: self.fcc_io_proc,
            p_io_proc: ptr::null_mut(),
            w_error_ret: 0,
            htask: ptr::null_mut(),
            cch_buffer: self.buf_len as i32,
            pch_buffer: base,
            pch_next: next,
            pch_end_read: end_read,
            pch_end_write: end_write,
            l_buf_offset: self.buf_offset as i32,
            l_disk_offset: self.pos as i32,
            adw_info: [0; 3],
            dw_reserved1: 0,
            dw_reserved2: 0,
            hmmio: handle as *mut c_void,
        }
    }
}

impl Drop for MmioStream {
    fn drop(&mut self) {
        if self.owns_buf && self.buf_ptr != 0 && self.buf_len > 0 {
            if let Ok(layout) = Layout::from_size_align(self.buf_len, 16) {
                // SAFETY: `buf_ptr` was allocated with this exact `layout`.
                unsafe {
                    dealloc(self.buf_ptr as *mut u8, layout);
                }
            }
            self.buf_ptr = 0;
            self.buf_len = 0;
        }
    }
}

static NEXT_MMIO_HANDLE: AtomicUsize = AtomicUsize::new(0x6000_0001);
static MMIO_TABLE: OnceLock<Mutex<HashMap<usize, MmioStream>>> = OnceLock::new();

fn mmio_table() -> &'static Mutex<HashMap<usize, MmioStream>> {
    MMIO_TABLE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn set_last_error(code: u32) {
    default_os_ext().godot_kernel32_final.set_last_error(code);
}

#[inline]
fn set_mmio_error(lpmmioinfo: *mut MmioInfo, err: u32) {
    if is_valid_mut_ptr(lpmmioinfo) {
        unsafe {
            let mut info = ptr::read_unaligned(lpmmioinfo);
            info.w_error_ret = err;
            ptr::write_unaligned(lpmmioinfo, info);
        }
    }
}

// ---- ole32.dll / combase.dll ----

// `HRESULT CoMarshalInterThreadInterfaceInStream(REFIID riid, LPUNKNOWN pUnk, LPSTREAM *ppStm)`
hcb60_abi_fn!(pub hle_co_marshal_inter_thread_iface_in_stream(
    riid: *const c_void,
    p_unk: *mut c_void,
    pp_stm: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_stm) {
        return E_POINTER;
    }
    ptr::write_unaligned(pp_stm, ptr::null_mut());
    if !is_valid_ptr(riid) || !is_valid_ptr(p_unk) {
        return E_INVALIDARG;
    }
    E_NOTIMPL
});

// `HRESULT CoGetInterfaceAndReleaseStream(LPSTREAM pStm, REFIID iid, LPVOID *ppv)`
hcb60_abi_fn!(pub hle_co_get_interface_and_release_stream(
    p_stm: *mut c_void,
    iid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_POINTER;
    }
    ptr::write_unaligned(ppv, ptr::null_mut());
    if !is_valid_ptr(p_stm) || !is_valid_ptr(iid) {
        return E_INVALIDARG;
    }
    E_NOTIMPL
});

// ---- setupapi.dll ----

// `BOOL SetupDiGetDeviceInterfaceAlias(HDEVINFO, PSP_DEVICE_INTERFACE_DATA, const GUID*, PSP_DEVICE_INTERFACE_DATA)`
hcb60_abi_fn!(pub hle_setup_di_get_device_interface_alias(
    dev_info_set: *mut c_void,
    dev_iface_data: *const u32,
    alias_guid: *const c_void,
    alias_dev_iface_data: *mut u32,
) -> i32 {
    if dev_info_set.is_null() || dev_info_set as usize == INVALID_HANDLE_VALUE_USIZE {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    if !is_valid_ptr(dev_iface_data)
        || !is_valid_ptr(alias_guid)
        || !is_valid_mut_ptr(alias_dev_iface_data)
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let in_size = ptr::read_unaligned(dev_iface_data);
    let out_size = ptr::read_unaligned(alias_dev_iface_data);
    if in_size < SP_DEVINT_DATA_WIN64_SIZE || out_size < SP_DEVINT_DATA_WIN64_SIZE {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    set_last_error(ERROR_NO_MORE_ITEMS);
    0
});

// `HKEY SetupDiOpenDeviceInterfaceRegKey(HDEVINFO, PSP_DEVICE_INTERFACE_DATA, DWORD Reserved, REGSAM samDesired)`
hcb60_abi_fn!(pub hle_setup_di_open_device_interface_reg_key(
    dev_info_set: *mut c_void,
    dev_iface_data: *const u32,
    reserved: u32,
    _sam_desired: u32,
) -> *mut c_void {
    if dev_info_set.is_null() || dev_info_set as usize == INVALID_HANDLE_VALUE_USIZE {
        set_last_error(ERROR_INVALID_HANDLE);
        return INVALID_HANDLE_VALUE_USIZE as *mut c_void;
    }
    if reserved != 0
        || !is_valid_ptr(dev_iface_data)
        || ptr::read_unaligned(dev_iface_data) < SP_DEVINT_DATA_WIN64_SIZE
    {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE_USIZE as *mut c_void;
    }
    set_last_error(ERROR_FILE_NOT_FOUND);
    INVALID_HANDLE_VALUE_USIZE as *mut c_void
});

// ---- winmm.dll (sandboxed in-memory RIFF/MMIO + wave helpers) ----

// `HMMIO mmioOpenW(LPWSTR pszFileName, LPMMIOINFO pmmioinfo, DWORD fdwOpen)`
hcb60_abi_fn!(pub hle_mmio_open_w(
    psz_file_name: *const u16,
    pmmioinfo: *mut MmioInfo,
    fdw_open: u32,
) -> *mut c_void {
    let mut fcc_io_proc = 0u32;
    let mut req_buf_len = 0usize;
    let mut caller_buf = 0usize;
    let mut init_data = Vec::new();

    if is_valid_mut_ptr(pmmioinfo) {
        let info = ptr::read_unaligned(pmmioinfo);
        fcc_io_proc = info.fcc_io_proc;
        if info.cch_buffer > 0 {
            req_buf_len = (info.cch_buffer as usize).min(MAX_MMIO_BUFFER_BYTES);
        }
        if !info.pch_buffer.is_null() && is_valid_mut_ptr(info.pch_buffer) && req_buf_len > 0 {
            caller_buf = info.pch_buffer as usize;
            if fcc_io_proc == FOURCC_MEM {
                let mut tmp = vec![0u8; req_buf_len];
                ptr::copy_nonoverlapping(info.pch_buffer, tmp.as_mut_ptr(), req_buf_len);
                init_data = tmp;
            }
        }
    }

    if psz_file_name.is_null() && fcc_io_proc != FOURCC_MEM && (fdw_open & MMIO_GETTEMP) == 0 {
        set_mmio_error(pmmioinfo, MMIOERR_CANNOTOPEN);
        return ptr::null_mut();
    }

    let (buf_ptr, buf_len, owns_buf) = if caller_buf != 0 {
        (caller_buf, req_buf_len, false)
    } else if (fdw_open & MMIO_ALLOCBUF) != 0 {
        let sz = if req_buf_len > 0 {
            req_buf_len
        } else {
            DEFAULT_MMIO_BUFFER_BYTES
        };
        let Ok(layout) = Layout::from_size_align(sz, 16) else {
            set_mmio_error(pmmioinfo, MMIOERR_OUTOFMEMORY);
            return ptr::null_mut();
        };
        let p = alloc_zeroed(layout);
        if p.is_null() {
            set_mmio_error(pmmioinfo, MMIOERR_OUTOFMEMORY);
            return ptr::null_mut();
        }
        (p as usize, sz, true)
    } else {
        (0, 0, false)
    };

    let mode = fdw_open & (MMIO_READ | MMIO_WRITE | MMIO_READWRITE);
    let end_write = if buf_ptr != 0 && (mode == MMIO_WRITE || mode == MMIO_READWRITE || fcc_io_proc == FOURCC_MEM) {
        buf_len
    } else {
        0
    };

    let handle = NEXT_MMIO_HANDLE.fetch_add(1, Ordering::Relaxed);
    let stream = MmioStream {
        data: init_data,
        pos: 0,
        flags: fdw_open & !MMIO_DIRTY,
        fcc_io_proc,
        buf_ptr,
        buf_len,
        buf_next_off: 0,
        buf_end_read_off: 0,
        buf_end_write_off: end_write,
        buf_offset: 0,
        owns_buf,
        dirty: false,
    };

    if is_valid_mut_ptr(pmmioinfo) {
        ptr::write_unaligned(pmmioinfo, stream.to_mmio_info(handle));
    }

    mmio_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, stream);
    handle as *mut c_void
});

// `MMRESULT mmioClose(HMMIO hmmio, UINT fuClose)`
hcb60_abi_fn!(pub hle_mmio_close(hmmio: *mut c_void, _fu_close: u32) -> u32 {
    let key = hmmio as usize;
    if key == 0 {
        return MMIOERR_INVALIDFILE;
    }
    let removed = mmio_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&key);
    let Some(mut stream) = removed else {
        return MMIOERR_INVALIDFILE;
    };
    stream.flush_buffer();
    drop(stream);
    MMSYSERR_NOERROR
});

// `LONG mmioWrite(HMMIO hmmio, const char* pch, LONG cch)`
hcb60_abi_fn!(pub hle_mmio_write(
    hmmio: *mut c_void,
    pch: *const u8,
    cch: i32,
) -> i32 {
    let key = hmmio as usize;
    if key == 0 || cch < 0 || (cch > 0 && !is_valid_ptr(pch)) {
        return -1;
    }
    let mut table = mmio_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(stream) = table.get_mut(&key) else {
        return -1;
    };
    if cch == 0 {
        return 0;
    }
    stream.flush_buffer();
    let slice = std::slice::from_raw_parts(pch, cch as usize);
    let written = stream.write_bytes(slice);
    if written == 0 {
        return -1;
    }
    written as i32
});

// `MMRESULT mmioGetInfo(HMMIO hmmio, LPMMIOINFO pmmioinfo, UINT fuInfo)`
hcb60_abi_fn!(pub hle_mmio_get_info(
    hmmio: *mut c_void,
    pmmioinfo: *mut MmioInfo,
    _fu_info: u32,
) -> u32 {
    let key = hmmio as usize;
    if key == 0 || !is_valid_mut_ptr(pmmioinfo) {
        return MMIOERR_INVALIDFILE;
    }
    let table = mmio_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(stream) = table.get(&key) else {
        return MMIOERR_INVALIDFILE;
    };
    ptr::write_unaligned(pmmioinfo, stream.to_mmio_info(key));
    MMSYSERR_NOERROR
});

// `MMRESULT mmioSetInfo(HMMIO hmmio, LPCMMIOINFO pmmioinfo, UINT fuInfo)`
hcb60_abi_fn!(pub hle_mmio_set_info(
    hmmio: *mut c_void,
    pmmioinfo: *const MmioInfo,
    _fu_info: u32,
) -> u32 {
    let key = hmmio as usize;
    if key == 0 || !is_valid_ptr(pmmioinfo) {
        return MMIOERR_INVALIDFILE;
    }
    let mut table = mmio_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(stream) = table.get_mut(&key) else {
        return MMIOERR_INVALIDFILE;
    };
    let info = ptr::read_unaligned(pmmioinfo);
    stream.dirty = (info.dw_flags & MMIO_DIRTY) != 0;
    stream.flags = info.dw_flags & !MMIO_DIRTY;
    if stream.buf_ptr != 0 && stream.buf_len > 0 {
        let base = stream.buf_ptr;
        let next = info.pch_next as usize;
        if next >= base && next <= base + stream.buf_len {
            stream.buf_next_off = next - base;
        }
        let end_r = info.pch_end_read as usize;
        if end_r >= base && end_r <= base + stream.buf_len {
            stream.buf_end_read_off = end_r - base;
        }
        let end_w = info.pch_end_write as usize;
        if end_w >= base && end_w <= base + stream.buf_len {
            stream.buf_end_write_off = end_w - base;
        }
    }
    MMSYSERR_NOERROR
});

// `MMRESULT mmioAdvance(HMMIO hmmio, LPMMIOINFO pmmioinfo, UINT fuAdvance)`
hcb60_abi_fn!(pub hle_mmio_advance(
    hmmio: *mut c_void,
    pmmioinfo: *mut MmioInfo,
    _fu_advance: u32,
) -> u32 {
    let key = hmmio as usize;
    if key == 0 {
        return MMIOERR_INVALIDFILE;
    }
    let mut table = mmio_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(stream) = table.get_mut(&key) else {
        return MMIOERR_INVALIDFILE;
    };
    if is_valid_mut_ptr(pmmioinfo) {
        let info = ptr::read_unaligned(pmmioinfo);
        if (info.dw_flags & MMIO_DIRTY) != 0 {
            stream.dirty = true;
        }
        if stream.buf_ptr != 0 && stream.buf_len > 0 {
            let next = info.pch_next as usize;
            if next >= stream.buf_ptr && next <= stream.buf_ptr + stream.buf_len {
                stream.buf_next_off = next - stream.buf_ptr;
            }
        }
    }
    stream.flush_buffer();
    stream.buf_offset = stream.pos;
    stream.buf_next_off = 0;
    stream.buf_end_read_off = 0;
    stream.buf_end_write_off = stream.buf_len;
    if is_valid_mut_ptr(pmmioinfo) {
        ptr::write_unaligned(pmmioinfo, stream.to_mmio_info(key));
    }
    MMSYSERR_NOERROR
});

// `MMRESULT mmioCreateChunk(HMMIO hmmio, LPMMCKINFO pmmcki, UINT fuCreate)`
hcb60_abi_fn!(pub hle_mmio_create_chunk(
    hmmio: *mut c_void,
    pmmcki: *mut MmioChunkInfo,
    fu_create: u32,
) -> u32 {
    let key = hmmio as usize;
    if key == 0 || !is_valid_mut_ptr(pmmcki) {
        return MMIOERR_INVALIDFILE;
    }
    let mut table = mmio_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(stream) = table.get_mut(&key) else {
        return MMIOERR_INVALIDFILE;
    };
    stream.flush_buffer();
    let mut ck = ptr::read_unaligned(pmmcki);
    let header_off = stream.pos;
    if (fu_create & MMIO_CREATERIFF) != 0 {
        ck.ckid = FOURCC_RIFF;
        let mut hdr = [0u8; 12];
        hdr[0..4].copy_from_slice(&FOURCC_RIFF.to_le_bytes());
        hdr[4..8].copy_from_slice(&ck.cksize.to_le_bytes());
        hdr[8..12].copy_from_slice(&ck.fcc_type.to_le_bytes());
        if stream.write_bytes(&hdr) != hdr.len() {
            return MMIOERR_CANNOTWRITE;
        }
    } else if (fu_create & MMIO_CREATELIST) != 0 {
        ck.ckid = FOURCC_LIST;
        let mut hdr = [0u8; 12];
        hdr[0..4].copy_from_slice(&FOURCC_LIST.to_le_bytes());
        hdr[4..8].copy_from_slice(&ck.cksize.to_le_bytes());
        hdr[8..12].copy_from_slice(&ck.fcc_type.to_le_bytes());
        if stream.write_bytes(&hdr) != hdr.len() {
            return MMIOERR_CANNOTWRITE;
        }
    } else {
        let mut hdr = [0u8; 8];
        hdr[0..4].copy_from_slice(&ck.ckid.to_le_bytes());
        hdr[4..8].copy_from_slice(&ck.cksize.to_le_bytes());
        if stream.write_bytes(&hdr) != hdr.len() {
            return MMIOERR_CANNOTWRITE;
        }
    }
    ck.dw_data_offset = (header_off + 8) as u32;
    ck.dw_flags = MMIO_DIRTY;
    ptr::write_unaligned(pmmcki, ck);
    MMSYSERR_NOERROR
});

// `MMRESULT mmioAscend(HMMIO hmmio, LPMMCKINFO pmmcki, UINT fuAscend)`
hcb60_abi_fn!(pub hle_mmio_ascend(
    hmmio: *mut c_void,
    pmmcki: *mut MmioChunkInfo,
    _fu_ascend: u32,
) -> u32 {
    let key = hmmio as usize;
    if key == 0 || !is_valid_mut_ptr(pmmcki) {
        return MMIOERR_INVALIDFILE;
    }
    let mut table = mmio_table()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(stream) = table.get_mut(&key) else {
        return MMIOERR_INVALIDFILE;
    };
    stream.flush_buffer();
    let mut ck = ptr::read_unaligned(pmmcki);
    let data_off = ck.dw_data_offset as usize;
    if (ck.dw_flags & MMIO_DIRTY) != 0 {
        if stream.pos < data_off || data_off < 4 {
            return MMIOERR_CANNOTSEEK;
        }
        let ck_size = (stream.pos - data_off) as u32;
        ck.cksize = ck_size;
        if data_off <= stream.data.len() {
            stream.data[data_off - 4..data_off].copy_from_slice(&ck_size.to_le_bytes());
        }
        if (ck_size & 1) != 0 && stream.write_bytes(&[0u8]) != 1 {
            return MMIOERR_CANNOTWRITE;
        }
        ck.dw_flags &= !MMIO_DIRTY;
        ptr::write_unaligned(pmmcki, ck);
    } else if (ck.dw_flags & MMIO_FINDCHUNK) == 0 {
        let padded = (ck.cksize as usize).saturating_add((ck.cksize as usize) & 1);
        let next = data_off.saturating_add(padded);
        if next <= stream.data.len() {
            stream.pos = next;
        }
    }
    MMSYSERR_NOERROR
});

// `MMRESULT waveInGetErrorTextW(MMRESULT mmrError, LPWSTR pszText, UINT cchText)`
hcb60_abi_fn!(pub hle_wave_in_get_error_text_w(
    mmr_error: u32,
    psz_text: *mut u16,
    cch_text: u32,
) -> u32 {
    if !is_valid_mut_ptr(psz_text) || cch_text == 0 {
        return MMSYSERR_INVALPARAM;
    }
    let msg = match mmr_error {
        MMSYSERR_NOERROR => "No error",
        MMSYSERR_BADDEVICEID => "Specified device identifier is out of range",
        MMSYSERR_INVALHANDLE => "Specified device handle is invalid",
        _ => "Wave input error",
    };
    let units: Vec<u16> = msg.encode_utf16().collect();
    let copy_n = units.len().min((cch_text as usize) - 1);
    ptr::copy_nonoverlapping(units.as_ptr(), psz_text, copy_n);
    ptr::write_unaligned(psz_text.add(copy_n), 0);
    MMSYSERR_NOERROR
});

// `MMRESULT waveInMessage(HWAVEIN hwi, UINT uMsg, DWORD_PTR dw1, DWORD_PTR dw2)`
hcb60_abi_fn!(pub hle_wave_in_message(
    _hwi: *mut c_void,
    _u_msg: u32,
    _dw1: usize,
    _dw2: usize,
) -> u32 {
    MMSYSERR_NOTSUPPORTED
});

// `MMRESULT waveOutGetPosition(HWAVEOUT hwo, LPMMTIME pmmt, UINT cbmmt)`
hcb60_abi_fn!(pub hle_wave_out_get_position(
    hwo: *mut c_void,
    pmmt: *mut MmTime,
    cbmmt: u32,
) -> u32 {
    if hwo.is_null() {
        return MMSYSERR_INVALHANDLE;
    }
    if !is_valid_mut_ptr(pmmt) || (cbmmt as usize) < std::mem::size_of::<MmTime>() {
        return MMSYSERR_INVALPARAM;
    }
    let req_type = ptr::read_unaligned(pmmt).w_type;
    let out_type = match req_type {
        TIME_MS | TIME_SAMPLES | TIME_BYTES => req_type,
        _ => TIME_BYTES,
    };
    ptr::write_unaligned(
        pmmt,
        MmTime {
            w_type: out_type,
            u: [0; 8],
        },
    );
    MMSYSERR_NOERROR
});

/// Resolves a `human_cpp_batch60` export function address for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        (OLE32_DLL | COMBASE_DLL, SYM_CO_GET_IFACE_AND_RELEASE_STREAM) => {
            hle_co_get_interface_and_release_stream as *const () as usize
        }
        (OLE32_DLL | COMBASE_DLL, SYM_CO_MARSHAL_INTER_THREAD_IFACE_IN_STREAM) => {
            hle_co_marshal_inter_thread_iface_in_stream as *const () as usize
        }
        (SETUPAPI_DLL, SYM_SETUP_DI_GET_DEV_IFACE_ALIAS) => {
            hle_setup_di_get_device_interface_alias as *const () as usize
        }
        (SETUPAPI_DLL, SYM_SETUP_DI_OPEN_DEV_IFACE_REG_KEY) => {
            hle_setup_di_open_device_interface_reg_key as *const () as usize
        }
        (WINMM_DLL, SYM_MMIO_ADVANCE) => hle_mmio_advance as *const () as usize,
        (WINMM_DLL, SYM_MMIO_ASCEND) => hle_mmio_ascend as *const () as usize,
        (WINMM_DLL, SYM_MMIO_CLOSE) => hle_mmio_close as *const () as usize,
        (WINMM_DLL, SYM_MMIO_CREATE_CHUNK) => hle_mmio_create_chunk as *const () as usize,
        (WINMM_DLL, SYM_MMIO_GET_INFO) => hle_mmio_get_info as *const () as usize,
        (WINMM_DLL, SYM_MMIO_OPEN_W) => hle_mmio_open_w as *const () as usize,
        (WINMM_DLL, SYM_MMIO_SET_INFO) => hle_mmio_set_info as *const () as usize,
        (WINMM_DLL, SYM_MMIO_WRITE) => hle_mmio_write as *const () as usize,
        (WINMM_DLL, SYM_WAVE_IN_GET_ERROR_TEXT_W) => {
            hle_wave_in_get_error_text_w as *const () as usize
        }
        (WINMM_DLL, SYM_WAVE_IN_MESSAGE) => hle_wave_in_message as *const () as usize,
        (WINMM_DLL, SYM_WAVE_OUT_GET_POSITION) => hle_wave_out_get_position as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Classifies a `human_cpp_batch60` export as `HleImplemented`.
#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, sym_name).map(|_| ImportResolution::HleImplemented)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_EXPORTS: &[(&str, &str)] = &[
        (OLE32_DLL, SYM_CO_GET_IFACE_AND_RELEASE_STREAM),
        (OLE32_DLL, SYM_CO_MARSHAL_INTER_THREAD_IFACE_IN_STREAM),
        (SETUPAPI_DLL, SYM_SETUP_DI_GET_DEV_IFACE_ALIAS),
        (SETUPAPI_DLL, SYM_SETUP_DI_OPEN_DEV_IFACE_REG_KEY),
        (WINMM_DLL, SYM_MMIO_ADVANCE),
        (WINMM_DLL, SYM_MMIO_ASCEND),
        (WINMM_DLL, SYM_MMIO_CLOSE),
        (WINMM_DLL, SYM_MMIO_CREATE_CHUNK),
        (WINMM_DLL, SYM_MMIO_GET_INFO),
        (WINMM_DLL, SYM_MMIO_OPEN_W),
        (WINMM_DLL, SYM_MMIO_SET_INFO),
        (WINMM_DLL, SYM_MMIO_WRITE),
        (WINMM_DLL, SYM_WAVE_IN_GET_ERROR_TEXT_W),
        (WINMM_DLL, SYM_WAVE_IN_MESSAGE),
        (WINMM_DLL, SYM_WAVE_OUT_GET_POSITION),
    ];

    #[test]
    fn batch60_exports_resolve_through_mod_rs() {
        for &(dll, sym) in ALL_EXPORTS {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing classify for {dll}!{sym}"
            );
            assert_eq!(
                super::super::classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "missing mod.rs classify_win64_os_symbol for {dll}!{sym}"
            );
            assert!(
                super::super::lookup_win64_os_export(dll, sym).is_some(),
                "missing mod.rs lookup_win64_os_export for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn batch60_mmio_riff_wave_roundtrip() {
        unsafe {
            // NUL-terminated UTF-16 virtual filename.
            let name_w: Vec<u16> = "out.wav\0".encode_utf16().collect();
            let mut info = MmioInfo {
                dw_flags: 0,
                fcc_io_proc: 0,
                p_io_proc: ptr::null_mut(),
                w_error_ret: 0,
                htask: ptr::null_mut(),
                cch_buffer: 0,
                pch_buffer: ptr::null_mut(),
                pch_next: ptr::null_mut(),
                pch_end_read: ptr::null_mut(),
                pch_end_write: ptr::null_mut(),
                l_buf_offset: 0,
                l_disk_offset: 0,
                adw_info: [0; 3],
                dw_reserved1: 0,
                dw_reserved2: 0,
                hmmio: ptr::null_mut(),
            };
            let h = hle_mmio_open_w(name_w.as_ptr(), &mut info, MMIO_WRITE | MMIO_ALLOCBUF);
            assert!(!h.is_null());
            assert_eq!(hle_mmio_get_info(h, &mut info, 0), MMSYSERR_NOERROR);
            let cch_buffer = info.cch_buffer;
            assert_eq!(cch_buffer, DEFAULT_MMIO_BUFFER_BYTES as i32);
            assert_eq!(hle_mmio_set_info(h, &info, 0), MMSYSERR_NOERROR);

            let mut riff = MmioChunkInfo {
                fcc_type: u32::from_le_bytes(*b"WAVE"),
                ..MmioChunkInfo::default()
            };
            assert_eq!(
                hle_mmio_create_chunk(h, &mut riff, MMIO_CREATERIFF),
                MMSYSERR_NOERROR
            );
            let mut data_ck = MmioChunkInfo {
                ckid: u32::from_le_bytes(*b"data"),
                ..MmioChunkInfo::default()
            };
            assert_eq!(hle_mmio_create_chunk(h, &mut data_ck, 0), MMSYSERR_NOERROR);
            let payload = [1u8, 2, 3]; // Odd length to verify RIFF even-byte padding.
            assert_eq!(hle_mmio_write(h, payload.as_ptr(), 3), 3);
            assert_eq!(hle_mmio_ascend(h, &mut data_ck, 0), MMSYSERR_NOERROR);
            let data_sz = data_ck.cksize;
            assert_eq!(data_sz, 3);
            assert_eq!(hle_mmio_advance(h, &mut info, 0), MMSYSERR_NOERROR);
            assert_eq!(hle_mmio_ascend(h, &mut riff, 0), MMSYSERR_NOERROR);
            let riff_sz = riff.cksize;
            // "WAVE" (4) + "data" header (8) + 3 bytes + 1 pad byte = 16.
            assert_eq!(riff_sz, 16);

            let snapshot = {
                let table = mmio_table()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                table.get(&(h as usize)).unwrap().data.clone()
            };
            assert_eq!(&snapshot[0..4], b"RIFF");
            assert_eq!(u32::from_le_bytes(snapshot[4..8].try_into().unwrap()), 16);
            assert_eq!(&snapshot[8..12], b"WAVE");
            assert_eq!(&snapshot[12..16], b"data");
            assert_eq!(u32::from_le_bytes(snapshot[16..20].try_into().unwrap()), 3);
            assert_eq!(&snapshot[20..24], &[1, 2, 3, 0]);
            assert_eq!(hle_mmio_close(h, 0), MMSYSERR_NOERROR);
            assert_eq!(hle_mmio_close(h, 0), MMIOERR_INVALIDFILE);
        }
    }

    #[test]
    fn batch60_wave_ole_setupapi_contracts() {
        unsafe {
            // waveInGetErrorTextW
            let mut buf = [0xFFFFu16; 32];
            assert_eq!(
                hle_wave_in_get_error_text_w(MMSYSERR_NOERROR, buf.as_mut_ptr(), 32),
                MMSYSERR_NOERROR
            );
            let end = buf.iter().position(|&u| u == 0).unwrap();
            assert_eq!(String::from_utf16_lossy(&buf[..end]), "No error");
            assert_eq!(
                hle_wave_in_message(0x10000 as *mut c_void, 0, 0, 0),
                MMSYSERR_NOTSUPPORTED
            );

            // waveOutGetPosition
            let mut mt = MmTime {
                w_type: TIME_SAMPLES,
                u: [0xFF; 8],
            };
            assert_eq!(
                hle_wave_out_get_position(0x10000 as *mut c_void, &mut mt, 12),
                MMSYSERR_NOERROR
            );
            let mt_type = mt.w_type;
            assert_eq!(mt_type, TIME_SAMPLES);
            assert_eq!(mt.u, [0; 8]);
            assert_eq!(
                hle_wave_out_get_position(ptr::null_mut(), &mut mt, 12),
                MMSYSERR_INVALHANDLE
            );

            // ole32 marshaling APIs
            let mut stm: *mut c_void = 0x12345 as *mut c_void;
            assert_eq!(
                hle_co_marshal_inter_thread_iface_in_stream(
                    0x20000 as *const c_void,
                    0x20010 as *mut c_void,
                    &mut stm,
                ),
                E_NOTIMPL
            );
            assert!(stm.is_null());
            let mut unk: *mut c_void = 0x12345 as *mut c_void;
            assert_eq!(
                hle_co_get_interface_and_release_stream(
                    0x20000 as *mut c_void,
                    0x20010 as *const c_void,
                    &mut unk,
                ),
                E_NOTIMPL
            );
            assert!(unk.is_null());

            // setupapi device interface APIs
            let mut data = [0u32; 8];
            data[0] = SP_DEVINT_DATA_WIN64_SIZE;
            let mut alias = [0u32; 8];
            alias[0] = SP_DEVINT_DATA_WIN64_SIZE;
            assert_eq!(
                hle_setup_di_get_device_interface_alias(
                    0x30000 as *mut c_void,
                    data.as_ptr(),
                    0x30010 as *const c_void,
                    alias.as_mut_ptr(),
                ),
                0
            );
            assert_eq!(
                hle_setup_di_open_device_interface_reg_key(
                    0x30000 as *mut c_void,
                    data.as_ptr(),
                    0,
                    0,
                ) as usize,
                INVALID_HANDLE_VALUE_USIZE
            );
        }
    }
}
