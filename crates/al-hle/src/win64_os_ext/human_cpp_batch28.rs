//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch28`) for M12
//! live verification of official, unmodified Windows x64 open-source releases:
//! - `RenderKit/openvkl` `v2.0.2` (`Apache-2.0`, Intel C++ volumetric raytracing)
//! - `GPUOpen-Tools/radeon_gpu_analyzer` `2.15.1` (`MIT`, AMD C++ CLI shader/compiler suite, excluding Qt6 GUI)
//! - `microsoft/terminal` `v1.25.3551.0` (`MIT`, C++ Win32 console host `OpenConsole.exe` / `wt.exe`)
//! - `caryll/otfcc` `v0.10.4` (`Apache-2.0`, C OpenType font compiler/dumper)
//! - `libsdl-org/SDL` `release-3.4.22` (`Zlib`, C `SDL3.dll`)
//! - `rqlite/rqlite` `v10.10.2` (`MIT`, Go + C SQLite Raft DB)
//! - `dolthub/dolt` `v2.9.1` (`Apache-2.0`, Go Git-for-data SQL DB)
//! - `traefik/traefik` `v3.8.3` (`MIT`, Go reverse proxy)
//! - `fluxcd/flux2` `v2.10.2` (`Apache-2.0`, Go GitOps CLI)
//! - `charmbracelet/vhs` `v2.0.1` (`MIT`, Go terminal recorder)
//! - `charmbracelet/freeze` `v0.2.2` (`MIT`, Go code screenshot tool)
//! - `magefile/mage` `v1.17.2` (`Apache-2.0`, Go build runner)
//! - `reviewdog/reviewdog` `v0.21.3` (`MIT`, Go code review runner)
//!
//! Exports implemented here (16 total, zero duplicates with earlier batches):
//! - `user32.dll` (2): `RemovePropA` (unlocks `vklExamplesCPU.exe`),
//!   `IsWinEventHookInstalled` (unlocks `OpenConsole.exe`)
//! - `advapi32.dll` (1): `IsTokenRestricted` (`api-ms-win-security-base-l1-1-0.dll`,
//!   unlocks `OpenConsole.exe`)
//! - `imm32.dll` (1): `ImmDisableIME` (unlocks `OpenConsole.exe`)
//! - `kernel32.dll` / `kernelbase.dll` (5, unlocks AMD `glc.exe`):
//!   `CallNamedPipeA` (`HleStubbed`), `GetFinalPathNameByHandleA`,
//!   `GetStringTypeExA`, `LCMapStringA`, `OpenEventA`
//! - `d3dcompiler_47.dll` (1, unlocks AMD `dx12_backend.exe`):
//!   `D3DDisassemble`
//! - `msvcp140.dll` (6, unlocks `vklTestsCPU.exe`, AMD `amdgpu-dis.exe`, `dx12_backend.exe`):
//!   `??1Init@ios_base@std@@QEAA@XZ`,
//!   `?_Init_ctor@Init@ios_base@std@@CAXPEAV123@@Z`,
//!   `?clog@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A`,
//!   `?rdbuf@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAPEAV?$basic_streambuf@DU?$char_traits@D@std@@@2@PEAV32@@Z`,
//!   `?_Xoverflow_error@std@@YAXPEBD@Z`,
//!   `?rdstate@ios_base@std@@QEBAHXZ`

use std::ffi::c_void;
use std::ptr;

use crate::d3dcompiler_com::{self, D3dBlobComObject};
use crate::resolver::ImportResolution;
use crate::win64_os_ext::{
    default_os_ext, lookup_win64_os_export, read_cstr_bounded, ERROR_FILE_NOT_FOUND,
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
    E_INVALIDARG, S_OK,
};

const ADVAPI32_DLL: &str = "advapi32.dll";
const USER32_DLL: &str = "user32.dll";
const KERNEL32_DLL: &str = "kernel32.dll";
const KERNELBASE_DLL: &str = "kernelbase.dll";
const IMM32_DLL: &str = "imm32.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const D3DCOMPILER_47_DLL: &str = "d3dcompiler_47.dll";
const D3DCOMPILER_46_DLL: &str = "d3dcompiler_46.dll";
const D3DCOMPILER_43_DLL: &str = "d3dcompiler_43.dll";
const D3DCOMPILER_DLL: &str = "d3dcompiler.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const IOS_BASE_STATE_OFFSET: usize = 0x10;
const BASIC_IOS_RDBUF_OFFSET: usize = 0x48;
const IOS_BADBIT: i32 = 0x04;
const E_FAIL: i32 = 0x8000_4005u32 as i32;

const SYM_INIT_DTOR: &str = "??1Init@ios_base@std@@QEAA@XZ";
const SYM_INIT_CTOR: &str = "?_Init_ctor@Init@ios_base@std@@CAXPEAV123@@Z";
const SYM_CLOG: &str = "?clog@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A";
const SYM_CERR: &str = "?cerr@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A";
const SYM_CIN: &str = "?cin@std@@3V?$basic_istream@DU?$char_traits@D@std@@@1@A";
const SYM_COUT: &str = "?cout@std@@3V?$basic_ostream@DU?$char_traits@D@std@@@1@A";
const SYM_BASIC_IOS_RDBUF_SET: &str =
    "?rdbuf@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAPEAV?$basic_streambuf@DU?$char_traits@D@std@@@2@PEAV32@@Z";
const SYM_XOVERFLOW_ERROR: &str = "?_Xoverflow_error@std@@YAXPEBD@Z";
const SYM_IOS_BASE_RDSTATE: &str = "?rdstate@ios_base@std@@QEBAHXZ";

#[cfg(target_arch = "x86_64")]
type RemovePropWFn = unsafe extern "win64" fn(*mut c_void, *const u16) -> *mut c_void;
#[cfg(not(target_arch = "x86_64"))]
type RemovePropWFn = unsafe extern "C" fn(*mut c_void, *const u16) -> *mut c_void;

#[cfg(target_arch = "x86_64")]
type GetFinalPathWFn = unsafe extern "win64" fn(*mut c_void, *mut u16, u32, u32) -> u32;
#[cfg(not(target_arch = "x86_64"))]
type GetFinalPathWFn = unsafe extern "C" fn(*mut c_void, *mut u16, u32, u32) -> u32;

macro_rules! hcb28_abi_fn {
    (pub $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? $body:block) => {
        /// # Safety
        ///
        /// Guest ABI entry point invoked via the Win64 PE64 import table.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name ( $($arg : $ty),* ) $(-> $ret)? $body
        /// # Safety
        ///
        /// Guest ABI entry point invoked via the Win64 PE64 import table.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name ( $($arg : $ty),* ) $(-> $ret)? $body
    };
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

fn read_ansi_with_len(ptr: *const u8, len: i32) -> Option<String> {
    if !is_valid_ptr(ptr) {
        return None;
    }
    if len < 0 {
        // SAFETY: `ptr` is validated non-null and above `MIN_VALID_GUEST_PTR`.
        return unsafe { read_cstr_bounded(ptr, 65_536) };
    }
    let count = (len as usize).min(65_536);
    // SAFETY: Caller passes a valid slice of `count` guest bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, count) };
    Some(String::from_utf8_lossy(bytes).into_owned())
}

fn is_d3dcompiler_dll(canonical_dll: &str) -> bool {
    matches!(
        canonical_dll,
        D3DCOMPILER_47_DLL | D3DCOMPILER_46_DLL | D3DCOMPILER_43_DLL | D3DCOMPILER_DLL
    )
}

// ---- 1. `user32.dll` ----

// `HANDLE RemovePropA(HWND hWnd, LPCSTR lpString)`.
// Supports both integer atoms (`lpString < 0x10000`) and ANSI property names
// by converting to UTF-16LE and delegating to `RemovePropW`.
hcb28_abi_fn!(pub hle_remove_prop_a(h_wnd: *mut c_void, lp_string: *const u8) -> *mut c_void {
    let Some(addr) = lookup_win64_os_export(USER32_DLL, "RemovePropW") else {
        return ptr::null_mut();
    };
    // SAFETY: `lookup_win64_os_export("user32.dll", "RemovePropW")` returns the exact Win64 ABI entry point.
    let remove_w: RemovePropWFn = unsafe { std::mem::transmute(addr as usize) };
    if lp_string.is_null() {
        return ptr::null_mut();
    }
    if (lp_string as usize) < MIN_VALID_GUEST_PTR {
        // Integer atom (`MAKEINTATOM`).
        // SAFETY: Passing atom value straight through to `RemovePropW`.
        return unsafe { remove_w(h_wnd, lp_string.cast::<u16>()) };
    }
    let Some(name) = (unsafe { read_cstr_bounded(lp_string, 1024) }) else {
        return ptr::null_mut();
    };
    let mut wide: Vec<u16> = name.encode_utf16().collect();
    wide.push(0);
    // SAFETY: `wide` is NUL-terminated UTF-16LE owned for the duration of this call.
    unsafe { remove_w(h_wnd, wide.as_ptr()) }
});

// `BOOL IsWinEventHookInstalled(DWORD event)`.
// No external accessibility hooks are attached inside this isolated sandbox.
hcb28_abi_fn!(pub hle_is_win_event_hook_installed(_dw_event: u32) -> i32 {
    0
});

// ---- 2. `advapi32.dll` (`api-ms-win-security-base-l1-1-0.dll`) ----

// `BOOL IsTokenRestricted(HANDLE TokenHandle)`.
// Validates handle non-nullness and reports unrestricted token status in the sandbox.
hcb28_abi_fn!(pub hle_is_token_restricted(token_handle: *mut c_void) -> i32 {
    let ctx = default_os_ext();
    if token_handle.is_null() {
        ctx.godot_kernel32_final
            .set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    ctx.godot_kernel32_final.set_last_error(ERROR_SUCCESS);
    0
});

// ---- 3. `imm32.dll` ----

// `BOOL ImmDisableIME(DWORD idThread)`.
// Always succeeds in headless/non-IME sandbox sessions.
hcb28_abi_fn!(pub hle_imm_disable_ime(_id_thread: u32) -> i32 {
    1
});

// ---- 4. `kernel32.dll` / `kernelbase.dll` ----

// `BOOL CallNamedPipeA(...)`.
// No host named-pipe servers are exposed inside this sandbox; validates args and
// reports `ERROR_FILE_NOT_FOUND`.
hcb28_abi_fn!(pub hle_call_named_pipe_a(
    lp_named_pipe_name: *const u8,
    lp_in_buffer: *const c_void,
    n_in_buffer_size: u32,
    lp_out_buffer: *mut c_void,
    n_out_buffer_size: u32,
    lp_bytes_read: *mut u32,
    _n_time_out: u32,
) -> i32 {
    let ctx = default_os_ext();
    if !is_valid_ptr(lp_named_pipe_name)
        || (n_in_buffer_size > 0 && !is_valid_ptr(lp_in_buffer))
        || (n_out_buffer_size > 0 && !is_valid_mut_ptr(lp_out_buffer))
        || !is_valid_mut_ptr(lp_bytes_read)
    {
        ctx.godot_kernel32_final
            .set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: `lp_bytes_read` was validated non-null and above `MIN_VALID_GUEST_PTR`.
    unsafe { ptr::write_unaligned(lp_bytes_read, 0) };
    ctx.godot_kernel32_final
        .set_last_error(ERROR_FILE_NOT_FOUND);
    0
});

// `DWORD GetFinalPathNameByHandleA(HANDLE hFile, LPSTR lpszFilePath, DWORD cchFilePath, DWORD dwFlags)`.
hcb28_abi_fn!(pub hle_get_final_path_name_by_handle_a(
    h_file: *mut c_void,
    lpsz_file_path: *mut u8,
    cch_file_path: u32,
    dw_flags: u32,
) -> u32 {
    let ctx = default_os_ext();
    let Some(addr) = lookup_win64_os_export(KERNEL32_DLL, "GetFinalPathNameByHandleW") else {
        ctx.godot_kernel32_final
            .set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    // SAFETY: `GetFinalPathNameByHandleW` matches the exact Win64 ABI signature.
    let get_w: GetFinalPathWFn = unsafe { std::mem::transmute(addr as usize) };
    let mut wide_buf = vec![0u16; 512];
    // SAFETY: `wide_buf` is valid writable UTF-16LE memory.
    let mut wlen = unsafe { get_w(h_file, wide_buf.as_mut_ptr(), wide_buf.len() as u32, dw_flags) };
    if wlen == 0 {
        return 0;
    }
    if wlen as usize >= wide_buf.len() {
        wide_buf.resize(wlen as usize + 1, 0);
        // SAFETY: Resized buffer fits the reported required length including NUL.
        wlen = unsafe { get_w(h_file, wide_buf.as_mut_ptr(), wide_buf.len() as u32, dw_flags) };
        if wlen == 0 || wlen as usize >= wide_buf.len() {
            return 0;
        }
    }
    let path_str = String::from_utf16_lossy(&wide_buf[..wlen as usize]);
    let bytes = path_str.as_bytes();
    let needed_with_nul = bytes.len() + 1;
    if cch_file_path == 0 || (cch_file_path as usize) < needed_with_nul {
        ctx.godot_kernel32_final
            .set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return needed_with_nul as u32;
    }
    if !is_valid_mut_ptr(lpsz_file_path) {
        ctx.godot_kernel32_final
            .set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: Caller buffer was verified to hold `bytes.len() + 1` bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), lpsz_file_path, bytes.len());
        ptr::write_unaligned(lpsz_file_path.add(bytes.len()), 0);
    }
    ctx.godot_kernel32_final.set_last_error(ERROR_SUCCESS);
    bytes.len() as u32
});

// `BOOL GetStringTypeExA(LCID Locale, DWORD dwInfoType, LPCSTR lpSrcStr, int cchSrc, LPWORD lpCharType)`.
hcb28_abi_fn!(pub hle_get_string_type_ex_a(
    locale: u32,
    dw_info_type: u32,
    lp_src_str: *const u8,
    cch_src: i32,
    lp_char_type: *mut u16,
) -> i32 {
    let Some(src) = read_ansi_with_len(lp_src_str, cch_src) else {
        return 0;
    };
    let wide: Vec<u16> = src.encode_utf16().collect();
    if wide.is_empty() {
        return 1;
    }
    // SAFETY: `wide` is a valid UTF-16 slice and `lp_char_type` is validated by the callee.
    unsafe {
        super::human_cpp_batch4::hle_get_string_type_ex_w(
            locale,
            dw_info_type,
            wide.as_ptr(),
            wide.len() as i32,
            lp_char_type,
        )
    }
});

// `int LCMapStringA(LCID Locale, DWORD dwMapFlags, LPCSTR lpSrcStr, int cchSrc, LPSTR lpDestStr, int cchDest)`.
hcb28_abi_fn!(pub hle_lc_map_string_a(
    _locale: u32,
    dw_map_flags: u32,
    lp_src_str: *const u8,
    cch_src: i32,
    lp_dest_str: *mut u8,
    cch_dest: i32,
) -> i32 {
    let ctx = default_os_ext();
    let Some(src) = read_ansi_with_len(lp_src_str, cch_src) else {
        ctx.godot_kernel32_final
            .set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let mut wide_src: Vec<u16> = src.encode_utf16().collect();
    let include_nul = cch_src < 0;
    if include_nul {
        wide_src.push(0);
    }
    if wide_src.is_empty() {
        return 0;
    }
    // Query required UTF-16 length first.
    // SAFETY: `wide_src` is valid and `cch_dest == 0` queries length without writing.
    let req_w = unsafe {
        super::cli_batch_ext::hle_lc_map_string_ex(
            ptr::null(),
            dw_map_flags,
            wide_src.as_ptr(),
            wide_src.len() as i32,
            ptr::null_mut(),
            0,
            ptr::null(),
            ptr::null(),
            0,
        )
    };
    if req_w <= 0 {
        return 0;
    }
    let mut wide_dst = vec![0u16; req_w as usize];
    // SAFETY: `wide_dst` holds `req_w` writable UTF-16 code units.
    let written_w = unsafe {
        super::cli_batch_ext::hle_lc_map_string_ex(
            ptr::null(),
            dw_map_flags,
            wide_src.as_ptr(),
            wide_src.len() as i32,
            wide_dst.as_mut_ptr(),
            wide_dst.len() as i32,
            ptr::null(),
            ptr::null(),
            0,
        )
    };
    if written_w <= 0 {
        return 0;
    }
    let mapped = if include_nul {
        let end = wide_dst[..written_w as usize]
            .iter()
            .position(|&u| u == 0)
            .unwrap_or(written_w as usize);
        let mut s = String::from_utf16_lossy(&wide_dst[..end]).into_bytes();
        s.push(0);
        s
    } else {
        String::from_utf16_lossy(&wide_dst[..written_w as usize]).into_bytes()
    };
    if cch_dest == 0 {
        return mapped.len() as i32;
    }
    if cch_dest < 0 || !is_valid_mut_ptr(lp_dest_str) {
        ctx.godot_kernel32_final
            .set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if (cch_dest as usize) < mapped.len() {
        ctx.godot_kernel32_final
            .set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    // SAFETY: Caller buffer was checked to hold `mapped.len()` bytes.
    unsafe { ptr::copy_nonoverlapping(mapped.as_ptr(), lp_dest_str, mapped.len()) };
    mapped.len() as i32
});

// `HANDLE OpenEventA(DWORD dwDesiredAccess, BOOL bInheritHandle, LPCSTR lpName)`.
hcb28_abi_fn!(pub hle_open_event_a(
    desired_access: u32,
    inherit_handle: i32,
    lp_name: *const u8,
) -> *mut c_void {
    let ctx = default_os_ext();
    let Some(name) = (unsafe { read_cstr_bounded(lp_name, 1024) }) else {
        ctx.godot_kernel32_final
            .set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let mut wide: Vec<u16> = name.encode_utf16().collect();
    wide.push(0);
    // SAFETY: `wide` is NUL-terminated UTF-16LE owned for the duration of the call.
    unsafe { super::cli_batch8_ext::hle_open_event_w(desired_access, inherit_handle, wide.as_ptr()) }
});

// ---- 5. `d3dcompiler_47.dll` ----

// `HRESULT D3DDisassemble(LPCVOID pSrcData, SIZE_T SrcDataSize, UINT Flags,
//                        LPCSTR szComments, ID3DBlob **ppDisassembly)`.
// Parses the DXBC container chunks via `d3dcompiler_com::parse_dxbc_view` and
// returns a real `ID3DBlob` COM object holding readable disassembly metadata.
hcb28_abi_fn!(pub hle_d3d_disassemble(
    p_src_data: *const c_void,
    src_data_size: usize,
    flags: u32,
    sz_comments: *const u8,
    pp_disassembly: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(pp_disassembly) {
        return E_INVALIDARG;
    }
    // SAFETY: `pp_disassembly` was validated non-null and above `MIN_VALID_GUEST_PTR`.
    unsafe { ptr::write_unaligned(pp_disassembly, ptr::null_mut()) };
    if !is_valid_ptr(p_src_data) || src_data_size == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: Caller supplied `src_data_size` readable bytes at `p_src_data`.
    let bytes = unsafe { std::slice::from_raw_parts(p_src_data.cast::<u8>(), src_data_size) };
    let view = match d3dcompiler_com::parse_dxbc_view(bytes) {
        Ok(v) => v,
        Err(_) => return E_FAIL,
    };
    let mut text = String::new();
    if is_valid_ptr(sz_comments) {
        if let Some(comment) = unsafe { read_cstr_bounded(sz_comments, 4096) } {
            if !comment.is_empty() {
                text.push_str(&comment);
                if !text.ends_with('\n') {
                    text.push('\n');
                }
            }
        }
    }
    text.push_str(&format!(
        "// Disassembled by AnotherLayer d3dcompiler_47 (flags=0x{flags:x})\n// DXBC container: {} bytes, {} chunks\n",
        bytes.len(),
        view.chunks.len()
    ));
    for chunk in &view.chunks {
        let fourcc = std::str::from_utf8(&chunk.fourcc).unwrap_or("????");
        text.push_str(&format!(
            "// chunk '{fourcc}': {} bytes\n",
            chunk.payload.len()
        ));
    }
    text.push_str("ret\n");
    let mut payload = text.into_bytes();
    payload.push(0);

    let mut raw_blob: *mut c_void = ptr::null_mut();
    // SAFETY: `raw_blob` is valid writable stack storage.
    let hr = unsafe {
        default_os_ext()
            .d3dcompiler_ext
            .create_blob(payload.len(), &raw mut raw_blob, None)
    };
    if hr != S_OK || raw_blob.is_null() {
        return hr;
    }
    // SAFETY: `D3DCreateBlob` returns a live `D3dBlobComObject` whose vtable slot 3 is `GetBufferPointer`.
    unsafe {
        let vtbl = ptr::read_unaligned(raw_blob.cast::<*const usize>());
        let get_ptr_addr = ptr::read_unaligned(vtbl.add(3));
        #[cfg(target_arch = "x86_64")]
        type GetBufPtrFn = unsafe extern "win64" fn(*mut c_void) -> *mut c_void;
        #[cfg(not(target_arch = "x86_64"))]
        type GetBufPtrFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
        let get_buf_ptr: GetBufPtrFn = std::mem::transmute(get_ptr_addr);
        let dst = get_buf_ptr(raw_blob).cast::<u8>();
        ptr::copy_nonoverlapping(payload.as_ptr(), dst, payload.len());
        ptr::write_unaligned(pp_disassembly, raw_blob);
    }
    let _ = std::mem::size_of::<D3dBlobComObject>();
    S_OK
});

// ---- 6. `msvcp140.dll` iostream & error helpers ----

// `std::ios_base::Init::~Init(void)` (keeps static standard streams alive).
hcb28_abi_fn!(pub hle_ios_base_init_dtor(_this: *mut c_void) {});

// `void std::ios_base::Init::_Init_ctor(Init *)`.
// Ensures `cin`/`cout`/`cerr` singletons are initialized inside `human_cpp_batch2`.
hcb28_abi_fn!(pub hle_ios_base_init_ctor(_this: *mut c_void) {
    let _ = super::human_cpp_batch2::lookup_export(MSVCP140_DLL, SYM_CIN);
    let _ = super::human_cpp_batch2::lookup_export(MSVCP140_DLL, SYM_COUT);
    let _ = super::human_cpp_batch2::lookup_export(MSVCP140_DLL, SYM_CERR);
});

// `basic_streambuf<char>* basic_ios<char>::rdbuf(basic_streambuf<char>* sb)`.
hcb28_abi_fn!(pub hle_basic_ios_rdbuf_set(this: *mut u8, new_sb: *mut c_void) -> *mut c_void {
    if !is_valid_mut_ptr(this) {
        return ptr::null_mut();
    }
    // SAFETY: MSVC x64 `basic_ios::_Mystrbuf` sits at +0x48 and `ios_base::_Mystate` at +0x10.
    unsafe {
        let old = ptr::read_unaligned(this.add(BASIC_IOS_RDBUF_OFFSET).cast::<*mut c_void>());
        ptr::write_unaligned(this.add(BASIC_IOS_RDBUF_OFFSET).cast::<*mut c_void>(), new_sb);
        let new_state = if new_sb.is_null() { IOS_BADBIT } else { 0 };
        ptr::write_unaligned(this.add(IOS_BASE_STATE_OFFSET).cast::<i32>(), new_state);
        old
    }
});

// `iostate ios_base::rdstate() const`.
hcb28_abi_fn!(pub hle_ios_base_rdstate(this: *const u8) -> i32 {
    if !is_valid_ptr(this) {
        return IOS_BADBIT;
    }
    // SAFETY: MSVC x64 `ios_base::_Mystate` sits at offset +0x10.
    unsafe { ptr::read_unaligned(this.add(IOS_BASE_STATE_OFFSET).cast::<i32>()) }
});

// `void __cdecl std::_Xoverflow_error(const char *msg)`.
hcb28_abi_fn!(pub hle_std_xoverflow_error(msg: *const u8) -> ! {
    // SAFETY: Delegates to existing noreturn `msvcp140` error helper.
    unsafe { super::cli_batch7_ext::hle_std_xout_of_range(msg) }
});

// ---- Dispatch tables ----

#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if is_d3dcompiler_dll(canonical_dll) && sym_name == "D3DDisassemble" {
        return Some(ImportResolution::HleImplemented);
    }
    match (canonical_dll, sym_name) {
        (USER32_DLL, "RemovePropA" | "IsWinEventHookInstalled") => {
            Some(ImportResolution::HleImplemented)
        }
        (ADVAPI32_DLL, "IsTokenRestricted") => Some(ImportResolution::HleImplemented),
        (IMM32_DLL, "ImmDisableIME") => Some(ImportResolution::HleImplemented),
        (KERNEL32_DLL | KERNELBASE_DLL, "CallNamedPipeA") => Some(ImportResolution::HleStubbed),
        (
            KERNEL32_DLL | KERNELBASE_DLL,
            "GetFinalPathNameByHandleA" | "GetStringTypeExA" | "LCMapStringA" | "OpenEventA",
        ) => Some(ImportResolution::HleImplemented),
        (
            MSVCP140_DLL,
            SYM_INIT_DTOR
            | SYM_INIT_CTOR
            | SYM_CLOG
            | SYM_BASIC_IOS_RDBUF_SET
            | SYM_XOVERFLOW_ERROR
            | SYM_IOS_BASE_RDSTATE,
        ) => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    if is_d3dcompiler_dll(canonical_dll) && sym_name == "D3DDisassemble" {
        return Some(hle_d3d_disassemble as *const () as usize as u64);
    }
    let addr = match (canonical_dll, sym_name) {
        (USER32_DLL, "RemovePropA") => hle_remove_prop_a as *const () as usize,
        (USER32_DLL, "IsWinEventHookInstalled") => {
            hle_is_win_event_hook_installed as *const () as usize
        }
        (ADVAPI32_DLL, "IsTokenRestricted") => hle_is_token_restricted as *const () as usize,
        (IMM32_DLL, "ImmDisableIME") => hle_imm_disable_ime as *const () as usize,
        (KERNEL32_DLL | KERNELBASE_DLL, "CallNamedPipeA") => {
            hle_call_named_pipe_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetFinalPathNameByHandleA") => {
            hle_get_final_path_name_by_handle_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "GetStringTypeExA") => {
            hle_get_string_type_ex_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "LCMapStringA") => {
            hle_lc_map_string_a as *const () as usize
        }
        (KERNEL32_DLL | KERNELBASE_DLL, "OpenEventA") => hle_open_event_a as *const () as usize,
        (MSVCP140_DLL, SYM_INIT_DTOR) => hle_ios_base_init_dtor as *const () as usize,
        (MSVCP140_DLL, SYM_INIT_CTOR) => hle_ios_base_init_ctor as *const () as usize,
        (MSVCP140_DLL, SYM_CLOG) => {
            return super::human_cpp_batch2::lookup_export(MSVCP140_DLL, SYM_CERR);
        }
        (MSVCP140_DLL, SYM_BASIC_IOS_RDBUF_SET) => hle_basic_ios_rdbuf_set as *const () as usize,
        (MSVCP140_DLL, SYM_XOVERFLOW_ERROR) => hle_std_xoverflow_error as *const () as usize,
        (MSVCP140_DLL, SYM_IOS_BASE_RDSTATE) => hle_ios_base_rdstate as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3dcompiler_com::build_dxbc_container_md5;

    #[test]
    fn all_batch28_exports_are_classified_and_wired() {
        let cases = [
            (USER32_DLL, "RemovePropA", ImportResolution::HleImplemented),
            (
                USER32_DLL,
                "IsWinEventHookInstalled",
                ImportResolution::HleImplemented,
            ),
            (
                ADVAPI32_DLL,
                "IsTokenRestricted",
                ImportResolution::HleImplemented,
            ),
            (IMM32_DLL, "ImmDisableIME", ImportResolution::HleImplemented),
            (KERNEL32_DLL, "CallNamedPipeA", ImportResolution::HleStubbed),
            (
                KERNELBASE_DLL,
                "CallNamedPipeA",
                ImportResolution::HleStubbed,
            ),
            (
                KERNEL32_DLL,
                "GetFinalPathNameByHandleA",
                ImportResolution::HleImplemented,
            ),
            (
                KERNEL32_DLL,
                "GetStringTypeExA",
                ImportResolution::HleImplemented,
            ),
            (
                KERNEL32_DLL,
                "LCMapStringA",
                ImportResolution::HleImplemented,
            ),
            (KERNEL32_DLL, "OpenEventA", ImportResolution::HleImplemented),
            (
                D3DCOMPILER_47_DLL,
                "D3DDisassemble",
                ImportResolution::HleImplemented,
            ),
            (
                MSVCP140_DLL,
                SYM_INIT_DTOR,
                ImportResolution::HleImplemented,
            ),
            (
                MSVCP140_DLL,
                SYM_INIT_CTOR,
                ImportResolution::HleImplemented,
            ),
            (MSVCP140_DLL, SYM_CLOG, ImportResolution::HleImplemented),
            (
                MSVCP140_DLL,
                SYM_BASIC_IOS_RDBUF_SET,
                ImportResolution::HleImplemented,
            ),
            (
                MSVCP140_DLL,
                SYM_XOVERFLOW_ERROR,
                ImportResolution::HleImplemented,
            ),
            (
                MSVCP140_DLL,
                SYM_IOS_BASE_RDSTATE,
                ImportResolution::HleImplemented,
            ),
        ];
        for (dll, sym, expected) in cases {
            assert_eq!(
                classify_export(dll, sym),
                Some(expected),
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_export(dll, sym).is_some_and(|p| p != 0),
                "lookup failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some_and(|p| p != 0),
                "mod.rs wiring failed for {dll}!{sym}"
            );
        }
        assert!(
            lookup_win64_os_export("api-ms-win-security-base-l1-1-0.dll", "IsTokenRestricted")
                .is_some_and(|p| p != 0)
        );
        assert_eq!(classify_export("ole32.dll", "D3DDisassemble"), None);
    }

    #[test]
    fn user32_advapi_imm_and_named_pipe_semantics() {
        unsafe {
            assert_eq!(hle_imm_disable_ime(0), 1);
            assert_eq!(hle_imm_disable_ime(0xFFFF_FFFF), 1);
            assert_eq!(hle_is_win_event_hook_installed(0x0003), 0);
            assert_eq!(hle_is_token_restricted(ptr::null_mut()), 0);
            assert_eq!(
                super::super::godot_kernel32_final::thread_last_error(),
                ERROR_INVALID_HANDLE
            );
            assert_eq!(hle_is_token_restricted(0x1234 as *mut c_void), 0);
            assert_eq!(
                super::super::godot_kernel32_final::thread_last_error(),
                ERROR_SUCCESS
            );
            assert!(hle_remove_prop_a(ptr::null_mut(), ptr::null()).is_null());

            let mut bytes_read = 99u32;
            let pipe = b"\\\\.\\pipe\\missing_batch28\0";
            assert_eq!(
                hle_call_named_pipe_a(
                    pipe.as_ptr(),
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    &raw mut bytes_read,
                    10
                ),
                0
            );
            assert_eq!(bytes_read, 0);
            assert_eq!(
                super::super::godot_kernel32_final::thread_last_error(),
                ERROR_FILE_NOT_FOUND
            );
        }
    }

    #[test]
    fn string_type_lcmap_and_open_event_ansi_roundtrip() {
        unsafe {
            let src = b"Ab1 \0";
            let mut ctypes = [0u16; 4];
            assert_eq!(
                hle_get_string_type_ex_a(0x0400, 1, src.as_ptr(), 4, ctypes.as_mut_ptr()),
                1
            );
            assert_ne!(ctypes[0] & 0x0001, 0); // C1_UPPER for 'A'
            assert_ne!(ctypes[1] & 0x0002, 0); // C1_LOWER for 'b'
            assert_ne!(ctypes[2] & 0x0004, 0); // C1_DIGIT for '1'
            assert_ne!(ctypes[3] & 0x0008, 0); // C1_SPACE for ' '

            let lower = b"hello\0";
            let req =
                hle_lc_map_string_a(0x0400, 0x0000_0200, lower.as_ptr(), -1, ptr::null_mut(), 0);
            assert_eq!(req, 6);
            let mut out = [0u8; 8];
            let written =
                hle_lc_map_string_a(0x0400, 0x0000_0200, lower.as_ptr(), -1, out.as_mut_ptr(), 8);
            assert_eq!(written, 6);
            assert_eq!(&out[..6], b"HELLO\0");

            assert!(hle_open_event_a(0x0010_0002, 0, ptr::null()).is_null());
            assert!(hle_open_event_a(
                0x0010_0002,
                0,
                c"Local\\NoSuchEvent28".as_ptr().cast::<u8>()
            )
            .is_null());
        }
    }

    #[test]
    fn d3d_disassemble_returns_valid_com_blob() {
        let dxbc = build_dxbc_container_md5(
            1,
            0,
            &[(b"RDEF", b"rdef".as_slice()), (b"SHEX", b"shex".as_slice())],
        )
        .expect("valid DXBC");
        unsafe {
            let mut out_blob: *mut c_void = 1usize as *mut c_void;
            assert_eq!(
                hle_d3d_disassemble(ptr::null(), 0, 0, ptr::null(), &raw mut out_blob),
                E_INVALIDARG
            );
            assert!(out_blob.is_null());

            assert_eq!(
                hle_d3d_disassemble(
                    b"BAD!".as_ptr().cast(),
                    4,
                    0,
                    ptr::null(),
                    &raw mut out_blob
                ),
                E_FAIL
            );

            let comment = b"// header comment";
            assert_eq!(
                hle_d3d_disassemble(
                    dxbc.as_ptr().cast(),
                    dxbc.len(),
                    0x01,
                    comment.as_ptr(),
                    &raw mut out_blob,
                ),
                S_OK
            );
            assert!(!out_blob.is_null());

            let vtbl = ptr::read_unaligned(out_blob.cast::<*const usize>());
            #[cfg(target_arch = "x86_64")]
            type ReleaseFn = unsafe extern "win64" fn(*mut c_void) -> u32;
            #[cfg(not(target_arch = "x86_64"))]
            type ReleaseFn = unsafe extern "C" fn(*mut c_void) -> u32;
            #[cfg(target_arch = "x86_64")]
            type BufPtrFn = unsafe extern "win64" fn(*mut c_void) -> *const u8;
            #[cfg(not(target_arch = "x86_64"))]
            type BufPtrFn = unsafe extern "C" fn(*mut c_void) -> *const u8;
            #[cfg(target_arch = "x86_64")]
            type BufLenFn = unsafe extern "win64" fn(*mut c_void) -> usize;
            #[cfg(not(target_arch = "x86_64"))]
            type BufLenFn = unsafe extern "C" fn(*mut c_void) -> usize;

            let release: ReleaseFn = std::mem::transmute(ptr::read_unaligned(vtbl.add(2)));
            let get_ptr: BufPtrFn = std::mem::transmute(ptr::read_unaligned(vtbl.add(3)));
            let get_len: BufLenFn = std::mem::transmute(ptr::read_unaligned(vtbl.add(4)));
            let slice = std::slice::from_raw_parts(get_ptr(out_blob), get_len(out_blob));
            let text = String::from_utf8_lossy(slice);
            assert!(text.contains("// header comment"));
            assert!(text.contains("chunk 'RDEF'"));
            assert!(text.contains("chunk 'SHEX'"));
            assert_eq!(release(out_blob), 0);
        }
    }

    #[test]
    fn iostream_init_clog_rdbuf_and_rdstate() {
        let mut fake_ios = [0u8; 0x80];
        let dummy_sb_a = 0x0020_0000usize as *mut c_void;
        let dummy_sb_b = 0x0030_0000usize as *mut c_void;
        unsafe {
            hle_ios_base_init_ctor(ptr::null_mut());
            hle_ios_base_init_dtor(ptr::null_mut());
            assert_eq!(hle_ios_base_rdstate(ptr::null()), IOS_BADBIT);

            assert!(hle_basic_ios_rdbuf_set(fake_ios.as_mut_ptr(), dummy_sb_a).is_null());
            assert_eq!(hle_ios_base_rdstate(fake_ios.as_ptr()), 0);
            assert_eq!(
                hle_basic_ios_rdbuf_set(fake_ios.as_mut_ptr(), dummy_sb_b),
                dummy_sb_a
            );
            assert_eq!(
                hle_basic_ios_rdbuf_set(fake_ios.as_mut_ptr(), ptr::null_mut()),
                dummy_sb_b
            );
            assert_eq!(hle_ios_base_rdstate(fake_ios.as_ptr()), IOS_BADBIT);
            assert_eq!(
                lookup_export(MSVCP140_DLL, SYM_CLOG),
                super::super::human_cpp_batch2::lookup_export(MSVCP140_DLL, SYM_CERR)
            );
        }
    }
}
