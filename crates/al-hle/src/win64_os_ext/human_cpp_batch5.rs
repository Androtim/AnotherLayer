//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch5`) for Entry #390
//! closing ADVAPI32 LSA, `api-ms-win-core-path-l1-1-0` PathCch, COMCTL32, GDI32,
//! KERNEL32, SHELL32, SHLWAPI, and USER32 (LoadBitmapW + DDEML) gaps surfaced by
//! 7zFM.exe 26.06, matepath.exe, and minipath.exe.
//!
//! Zero external crates, zero host registry/device/network escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::default_os_ext;
use super::gui_apps_batch2::hle_il_create_from_path_w;
use super::kernel32_rsrc::parse_resource_str_or_hash_id;
use super::ole32::hle_co_task_mem_alloc;
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use al_loader::resources::ResourceId;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const MAX_STR_SCAN: usize = 65_536;
const S_OK: i32 = 0;
const S_FALSE: i32 = 1;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const STRSAFE_E_INSUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;
const STATUS_SUCCESS: i32 = 0;
const STATUS_INVALID_HANDLE: i32 = 0xC000_0008u32 as i32;
const DMLERR_NO_ERROR: u32 = 0;
const LANG_EN_US: u16 = 0x0409;
const TRUETYPE_FONTTYPE: u32 = 0x0004;

#[cfg(target_arch = "x86_64")]
macro_rules! hcb5_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch5`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb5_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint (`human_cpp_batch5`).
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

static NEXT_LSA_HANDLE: AtomicUsize = AtomicUsize::new(0x4C53_0001);
static NEXT_DDE_INST: AtomicU32 = AtomicU32::new(1);
static NEXT_DDE_HSZ: AtomicUsize = AtomicUsize::new(0x4853_0001);
static NEXT_BITMAP_HANDLE: AtomicUsize = AtomicUsize::new(0x4C42_0001);
static LSA_HANDLES: OnceLock<Mutex<BTreeSet<usize>>> = OnceLock::new();
static DDE_STRINGS: OnceLock<Mutex<BTreeSet<usize>>> = OnceLock::new();

fn lsa_handles() -> &'static Mutex<BTreeSet<usize>> {
    LSA_HANDLES.get_or_init(|| Mutex::new(BTreeSet::new()))
}

fn dde_strings() -> &'static Mutex<BTreeSet<usize>> {
    DDE_STRINGS.get_or_init(|| Mutex::new(BTreeSet::new()))
}

fn is_valid_ptr<T>(p: *const T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    (p as usize) >= MIN_VALID_GUEST_PTR
}

unsafe fn read_wstr_vec(p: *const u16, max_len: usize) -> Vec<u16> {
    if !is_valid_ptr(p) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..max_len {
        let ch = ptr::read_unaligned(p.add(i));
        if ch == 0 {
            break;
        }
        out.push(ch);
    }
    out
}

unsafe fn write_wstr_exact(dst: *mut u16, cap: usize, units: &[u16]) -> bool {
    if !is_valid_mut_ptr(dst) || cap == 0 || units.len() >= cap {
        return false;
    }
    for (i, &ch) in units.iter().enumerate() {
        ptr::write_unaligned(dst.add(i), ch);
    }
    ptr::write_unaligned(dst.add(units.len()), 0);
    true
}

fn is_sep(ch: u16) -> bool {
    ch == b'\\' as u16 || ch == b'/' as u16
}

fn ascii_lower(ch: u16) -> u16 {
    if ch >= b'A' as u16 && ch <= b'Z' as u16 {
        ch + 32
    } else {
        ch
    }
}

fn is_drive_prefix(units: &[u16]) -> bool {
    units.len() >= 2
        && ((units[0] >= b'A' as u16 && units[0] <= b'Z' as u16)
            || (units[0] >= b'a' as u16 && units[0] <= b'z' as u16))
        && units[1] == b':' as u16
}

fn root_prefix_len(units: &[u16]) -> usize {
    if units.len() >= 2 && is_sep(units[0]) && is_sep(units[1]) {
        // UNC path: \\server\share
        let mut i = 2;
        while i < units.len() && !is_sep(units[i]) {
            i += 1;
        }
        if i >= units.len() {
            return units.len();
        }
        i += 1;
        while i < units.len() && !is_sep(units[i]) {
            i += 1;
        }
        if i < units.len() && is_sep(units[i]) {
            i + 1
        } else {
            i
        }
    } else if is_drive_prefix(units) {
        if units.len() >= 3 && is_sep(units[2]) {
            3
        } else {
            2
        }
    } else if !units.is_empty() && is_sep(units[0]) {
        1
    } else {
        0
    }
}

fn canonicalize_utf16_path(input: &[u16]) -> Vec<u16> {
    if input.is_empty() {
        return Vec::new();
    }
    let normalized: Vec<u16> = input
        .iter()
        .map(|&ch| if ch == b'/' as u16 { b'\\' as u16 } else { ch })
        .collect();
    let root_len = root_prefix_len(&normalized);
    let mut prefix: Vec<u16> = normalized[..root_len].to_vec();
    let is_abs = root_len > 0 && prefix.last().copied().is_some_and(is_sep);
    let rest = &normalized[root_len..];

    let mut segments: Vec<&[u16]> = Vec::new();
    for part in rest.split(|&ch| ch == b'\\' as u16) {
        if part.is_empty() || part == [b'.' as u16] {
            continue;
        }
        if part == [b'.' as u16, b'.' as u16] {
            if let Some(last) = segments.last() {
                if *last != [b'.' as u16, b'.' as u16] {
                    segments.pop();
                    continue;
                }
            }
            if !is_abs {
                segments.push(part);
            }
        } else {
            segments.push(part);
        }
    }

    if prefix.is_empty() && segments.is_empty() {
        return vec![b'.' as u16];
    }
    if !prefix.is_empty()
        && !prefix.last().copied().is_some_and(is_sep)
        && !segments.is_empty()
        && !is_drive_prefix(&prefix)
    {
        prefix.push(b'\\' as u16);
    }
    for (idx, seg) in segments.iter().enumerate() {
        if idx > 0 {
            prefix.push(b'\\' as u16);
        }
        prefix.extend_from_slice(seg);
    }
    prefix
}

fn csidl_to_guest_path(csidl: i32) -> &'static str {
    match csidl & 0x00FF {
        0x0000 | 0x0010 => "C:\\Users\\Public\\Desktop",
        0x0002 | 0x000B | 0x0016 | 0x0017 => "C:\\ProgramData\\Microsoft\\Windows\\Start Menu",
        0x0005 => "C:\\Users\\User\\Documents",
        0x0006 => "C:\\Users\\User\\Favorites",
        0x000D => "C:\\Users\\User\\Music",
        0x000E => "C:\\Users\\User\\Videos",
        0x0011 => "C:\\",
        0x0014 => "C:\\Windows\\Fonts",
        0x001A => "C:\\Users\\User\\AppData\\Roaming",
        0x001C => "C:\\Users\\User\\AppData\\Local",
        0x0023 => "C:\\ProgramData",
        0x0024 => "C:\\Windows",
        0x0025 => "C:\\Windows\\System32",
        0x0026 => "C:\\Program Files",
        0x0027 => "C:\\Users\\User\\Pictures",
        0x0028 => "C:\\Users\\User",
        0x002A => "C:\\Program Files (x86)",
        _ => "C:\\Users\\User",
    }
}

// ---- 1. ADVAPI32.dll (LSA Policy) ----

hcb5_abi_fn!(pub hle_lsa_open_policy(
    _system_name: *const c_void,
    _object_attributes: *const c_void,
    _desired_access: u32,
    policy_handle: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(policy_handle) {
        return E_INVALIDARG;
    }
    let handle = NEXT_LSA_HANDLE.fetch_add(1, Ordering::Relaxed);
    lsa_handles()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle);
    ptr::write_unaligned(policy_handle, handle as *mut c_void);
    STATUS_SUCCESS
});

hcb5_abi_fn!(pub hle_lsa_close(object_handle: *mut c_void) -> i32 {
    let raw = object_handle as usize;
    if raw == 0 {
        return STATUS_INVALID_HANDLE;
    }
    let removed = lsa_handles()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&raw);
    if removed {
        STATUS_SUCCESS
    } else {
        STATUS_INVALID_HANDLE
    }
});

hcb5_abi_fn!(pub hle_lsa_add_account_rights(
    policy_handle: *mut c_void,
    account_sid: *const c_void,
    _user_rights: *const c_void,
    _count_of_rights: u32,
) -> i32 {
    if policy_handle.is_null() || !is_valid_ptr(account_sid) {
        return STATUS_INVALID_HANDLE;
    }
    STATUS_SUCCESS
});

// ---- 2. api-ms-win-core-path-l1-1-0.dll (PathCch*) ----

hcb5_abi_fn!(pub hle_path_cch_add_backslash(psz_path: *mut u16, cch_path: usize) -> i32 {
    if !is_valid_mut_ptr(psz_path) || cch_path == 0 {
        return E_INVALIDARG;
    }
    let mut len = 0usize;
    while len < cch_path {
        if ptr::read_unaligned(psz_path.add(len)) == 0 {
            break;
        }
        len += 1;
    }
    if len == cch_path {
        return E_INVALIDARG;
    }
    if len == 0 {
        return S_FALSE;
    }
    let last = ptr::read_unaligned(psz_path.add(len - 1));
    if is_sep(last) {
        return S_FALSE;
    }
    if len + 1 >= cch_path {
        return STRSAFE_E_INSUFFICIENT_BUFFER;
    }
    ptr::write_unaligned(psz_path.add(len), b'\\' as u16);
    ptr::write_unaligned(psz_path.add(len + 1), 0);
    S_OK
});

hcb5_abi_fn!(pub hle_path_cch_append(
    psz_path: *mut u16,
    cch_path: usize,
    psz_more: *const u16,
) -> i32 {
    if !is_valid_mut_ptr(psz_path) || cch_path == 0 {
        return E_INVALIDARG;
    }
    let mut base = read_wstr_vec(psz_path, cch_path);
    let more = read_wstr_vec(psz_more, MAX_STR_SCAN);
    if more.is_empty() {
        return S_OK;
    }
    let more_trimmed = if root_prefix_len(&more) > 0 && !is_sep(more[0]) {
        base.clear();
        more.as_slice()
    } else if !more.is_empty() && is_sep(more[0]) {
        let root_len = root_prefix_len(&base);
        base.truncate(root_len);
        &more[1..]
    } else {
        more.as_slice()
    };
    if !base.is_empty() && !base.last().copied().is_some_and(is_sep) {
        base.push(b'\\' as u16);
    }
    base.extend_from_slice(more_trimmed);
    let canon = canonicalize_utf16_path(&base);
    if !write_wstr_exact(psz_path, cch_path, &canon) {
        return STRSAFE_E_INSUFFICIENT_BUFFER;
    }
    S_OK
});

hcb5_abi_fn!(pub hle_path_cch_canonicalize(
    psz_path_out: *mut u16,
    cch_path_out: usize,
    psz_path_in: *const u16,
) -> i32 {
    if !is_valid_mut_ptr(psz_path_out) || cch_path_out == 0 {
        return E_INVALIDARG;
    }
    if !is_valid_ptr(psz_path_in) {
        ptr::write_unaligned(psz_path_out, 0);
        return E_INVALIDARG;
    }
    let input = read_wstr_vec(psz_path_in, MAX_STR_SCAN);
    let canon = canonicalize_utf16_path(&input);
    if !write_wstr_exact(psz_path_out, cch_path_out, &canon) {
        ptr::write_unaligned(psz_path_out, 0);
        return STRSAFE_E_INSUFFICIENT_BUFFER;
    }
    S_OK
});

hcb5_abi_fn!(pub hle_path_cch_rename_extension(
    psz_path: *mut u16,
    cch_path: usize,
    psz_ext: *const u16,
) -> i32 {
    if !is_valid_mut_ptr(psz_path) || cch_path == 0 {
        return E_INVALIDARG;
    }
    let mut path = read_wstr_vec(psz_path, cch_path);
    let ext = read_wstr_vec(psz_ext, MAX_STR_SCAN);
    let last_sep = path.iter().rposition(|&ch| is_sep(ch));
    let search_start = last_sep.map_or(0, |i| i + 1);
    if let Some(rel_dot) = path[search_start..].iter().rposition(|&ch| ch == b'.' as u16) {
        path.truncate(search_start + rel_dot);
    }
    if !ext.is_empty() {
        if ext[0] != b'.' as u16 {
            path.push(b'.' as u16);
        }
        path.extend_from_slice(&ext);
    }
    if !write_wstr_exact(psz_path, cch_path, &path) {
        return STRSAFE_E_INSUFFICIENT_BUFFER;
    }
    S_OK
});

// ---- 3. COMCTL32.dll ----

hcb5_abi_fn!(pub hle_create_toolbar_ex(
    hwnd: *mut c_void,
    _ws: u32,
    w_id: u32,
    _n_bitmaps: i32,
    _h_bm_inst: *mut c_void,
    _w_bm_id: usize,
    _lp_buttons: *const c_void,
    _i_num_buttons: i32,
    _dx_button: i32,
    _dy_button: i32,
    _dx_bitmap: i32,
    _dy_bitmap: i32,
    _u_struct_size: u32,
) -> *mut c_void {
    if hwnd.is_null() {
        return ptr::null_mut();
    }
    (0x5442_0000usize | ((w_id as usize) & 0xFFFF)) as *mut c_void
});

hcb5_abi_fn!(pub hle_property_sheet_w(lppsph: *const c_void) -> isize {
    if !is_valid_ptr(lppsph) {
        return -1;
    }
    0
});

// ---- 4. GDI32.dll ----

hcb5_abi_fn!(pub hle_get_clip_rgn(_hdc: *mut c_void, _hrgn: *mut c_void) -> i32 {
    0
});

hcb5_abi_fn!(pub hle_enum_fonts_w(
    _hdc: *mut c_void,
    lp_face_name: *const u16,
    lp_font_func: *const c_void,
    l_param: isize,
) -> i32 {
    if !is_valid_ptr(lp_font_func) {
        return 0;
    }
    let requested = if is_valid_ptr(lp_face_name) {
        let v = read_wstr_vec(lp_face_name, 31);
        if v.is_empty() {
            "Segoe UI".encode_utf16().collect()
        } else {
            v
        }
    } else {
        "Segoe UI".encode_utf16().collect()
    };

    // Win64 ENUMLOGFONTW = 284 bytes (LOGFONTW 92 + elfFullName 128 + elfStyle 64).
    let mut elf = [0u8; 284];
    elf[0..4].copy_from_slice(&16i32.to_le_bytes()); // lfHeight
    elf[16..20].copy_from_slice(&400i32.to_le_bytes()); // lfWeight = FW_NORMAL
    elf[23] = 1; // lfCharSet = DEFAULT_CHARSET
    for (i, &unit) in requested.iter().take(31).enumerate() {
        let off = 28 + i * 2;
        elf[off..off + 2].copy_from_slice(&unit.to_le_bytes());
        let foff = 92 + i * 2;
        elf[foff..foff + 2].copy_from_slice(&unit.to_le_bytes());
    }
    for (i, unit) in "Regular".encode_utf16().enumerate() {
        let soff = 220 + i * 2;
        elf[soff..soff + 2].copy_from_slice(&unit.to_le_bytes());
    }

    // Win64 NEWTEXTMETRICW = 76 bytes.
    let mut ntm = [0u8; 76];
    ntm[0..4].copy_from_slice(&16i32.to_le_bytes()); // tmHeight
    ntm[4..8].copy_from_slice(&13i32.to_le_bytes()); // tmAscent
    ntm[8..12].copy_from_slice(&3i32.to_le_bytes()); // tmDescent
    ntm[20..24].copy_from_slice(&8i32.to_le_bytes()); // tmAveCharWidth
    ntm[24..28].copy_from_slice(&16i32.to_le_bytes()); // tmMaxCharWidth
    ntm[28..32].copy_from_slice(&400i32.to_le_bytes()); // tmWeight
    ntm[52] = 1; // tmCharSet = DEFAULT_CHARSET

    #[cfg(target_arch = "x86_64")]
    type FontEnumProc = unsafe extern "win64" fn(*const u8, *const u8, u32, isize) -> i32;
    #[cfg(not(target_arch = "x86_64"))]
    type FontEnumProc = unsafe extern "system" fn(*const u8, *const u8, u32, isize) -> i32;

    let cb: FontEnumProc = std::mem::transmute(lp_font_func);
    cb(elf.as_ptr(), ntm.as_ptr(), TRUETYPE_FONTTYPE, l_param)
});

// ---- 5. KERNEL32.dll ----

hcb5_abi_fn!(pub hle_get_user_default_lang_id() -> u16 {
    LANG_EN_US
});

hcb5_abi_fn!(pub hle_lstrcmpi_w(lp_string1: *const u16, lp_string2: *const u16) -> i32 {
    if lp_string1 == lp_string2 {
        return 0;
    }
    let s1 = read_wstr_vec(lp_string1, MAX_STR_SCAN);
    let s2 = read_wstr_vec(lp_string2, MAX_STR_SCAN);
    let min_len = s1.len().min(s2.len());
    for i in 0..min_len {
        let a = ascii_lower(s1[i]);
        let b = ascii_lower(s2[i]);
        if a != b {
            return if a < b { -1 } else { 1 };
        }
    }
    match s1.len().cmp(&s2.len()) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
});

hcb5_abi_fn!(pub hle_set_thread_preferred_ui_languages(
    _dw_flags: u32,
    pwsz_languages_buffer: *const u16,
    pul_num_languages: *mut u32,
) -> i32 {
    let mut count = 0u32;
    if is_valid_ptr(pwsz_languages_buffer) {
        let mut idx = 0usize;
        while idx < MAX_STR_SCAN {
            let ch = ptr::read_unaligned(pwsz_languages_buffer.add(idx));
            if ch == 0 {
                break;
            }
            count += 1;
            while idx < MAX_STR_SCAN {
                let c = ptr::read_unaligned(pwsz_languages_buffer.add(idx));
                idx += 1;
                if c == 0 {
                    break;
                }
            }
        }
    }
    if is_valid_mut_ptr(pul_num_languages) {
        ptr::write_unaligned(pul_num_languages, count);
    }
    1
});

// ---- 6. SHELL32.dll ----

hcb5_abi_fn!(pub hle_sh_get_special_folder_location(
    _hwnd: *mut c_void,
    csidl: i32,
    ppidl: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppidl) {
        return E_INVALIDARG;
    }
    let wide: Vec<u16> = csidl_to_guest_path(csidl)
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let pidl = hle_il_create_from_path_w(wide.as_ptr());
    ptr::write_unaligned(ppidl, pidl);
    if pidl.is_null() {
        E_INVALIDARG
    } else {
        S_OK
    }
});

hcb5_abi_fn!(pub hle_sh_get_known_folder_id_list(
    rfid: *const c_void,
    _dw_flags: u32,
    _h_token: *mut c_void,
    ppidl: *mut *mut c_void,
) -> i32 {
    if !is_valid_ptr(rfid) || !is_valid_mut_ptr(ppidl) {
        return E_INVALIDARG;
    }
    let wide: Vec<u16> = "C:\\Users\\User"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let pidl = hle_il_create_from_path_w(wide.as_ptr());
    ptr::write_unaligned(ppidl, pidl);
    if pidl.is_null() {
        E_INVALIDARG
    } else {
        S_OK
    }
});

// ---- 7. SHLWAPI.dll ----

hcb5_abi_fn!(pub hle_path_is_same_root_w(psz_path1: *const u16, psz_path2: *const u16) -> i32 {
    if !is_valid_ptr(psz_path1) || !is_valid_ptr(psz_path2) {
        return 0;
    }
    let p1 = read_wstr_vec(psz_path1, MAX_STR_SCAN);
    let p2 = read_wstr_vec(psz_path2, MAX_STR_SCAN);
    let r1 = root_prefix_len(&p1);
    let r2 = root_prefix_len(&p2);
    if r1 == 0 || r1 != r2 {
        return 0;
    }
    for i in 0..r1 {
        let a = if is_sep(p1[i]) {
            b'\\' as u16
        } else {
            ascii_lower(p1[i])
        };
        let b = if is_sep(p2[i]) {
            b'\\' as u16
        } else {
            ascii_lower(p2[i])
        };
        if a != b {
            return 0;
        }
    }
    1
});

hcb5_abi_fn!(pub hle_str_copy_n_w(
    psz_dst: *mut u16,
    psz_src: *const u16,
    cch_max: i32,
) -> *mut u16 {
    if !is_valid_mut_ptr(psz_dst) || cch_max <= 0 {
        return psz_dst;
    }
    let max_chars = (cch_max as usize).saturating_sub(1);
    let mut written = 0usize;
    if is_valid_ptr(psz_src) {
        while written < max_chars {
            let ch = ptr::read_unaligned(psz_src.add(written));
            if ch == 0 {
                break;
            }
            ptr::write_unaligned(psz_dst.add(written), ch);
            written += 1;
        }
    }
    ptr::write_unaligned(psz_dst.add(written), 0);
    psz_dst
});

// ---- 8. USER32.dll (LoadBitmapW + DDEML) ----

hcb5_abi_fn!(pub hle_load_bitmap_w(h_instance: *mut c_void, lp_bitmap_name: *const u16) -> *mut c_void {
    if lp_bitmap_name.is_null() {
        return ptr::null_mut();
    }
    let res_id = if (lp_bitmap_name as usize) <= 0xFFFF {
        Some(ResourceId::Id(lp_bitmap_name as usize as u32))
    } else {
        let units = unsafe { read_wstr_vec(lp_bitmap_name, 1024) };
        let text = String::from_utf16_lossy(&units);
        parse_resource_str_or_hash_id(&text).ok()
    };
    if let Some(res_name) = res_id {
        let ext = default_os_ext();
        if let Some(decoded) = ext
            .kernel32_rsrc
            .load_bitmap_resource(h_instance as usize, &res_name)
        {
            if let Some(handle) = ext.godot_msvcrt_gdi_final.register_rgba8_bitmap(
                decoded.width,
                decoded.height,
                &decoded.pixels_rgba8,
            ) {
                return handle as *mut c_void;
            }
        }
    }
    NEXT_BITMAP_HANDLE.fetch_add(1, Ordering::Relaxed) as *mut c_void
});

hcb5_abi_fn!(pub hle_dde_initialize_w(
    pid_inst: *mut u32,
    _pfn_callback: *const c_void,
    _af_cmd: u32,
    _ul_res: u32,
) -> u32 {
    if is_valid_mut_ptr(pid_inst) {
        let cur = ptr::read_unaligned(pid_inst);
        if cur == 0 {
            let id = NEXT_DDE_INST.fetch_add(1, Ordering::Relaxed);
            ptr::write_unaligned(pid_inst, id);
        }
    }
    DMLERR_NO_ERROR
});

hcb5_abi_fn!(pub hle_dde_uninitialize(_id_inst: u32) -> i32 {
    1
});

hcb5_abi_fn!(pub hle_dde_create_string_handle_w(
    _id_inst: u32,
    psz: *const u16,
    _i_code_page: i32,
) -> *mut c_void {
    if !is_valid_ptr(psz) {
        return ptr::null_mut();
    }
    let hsz = NEXT_DDE_HSZ.fetch_add(1, Ordering::Relaxed);
    dde_strings()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(hsz);
    hsz as *mut c_void
});

hcb5_abi_fn!(pub hle_dde_free_string_handle(_id_inst: u32, hsz: *mut c_void) -> i32 {
    let raw = hsz as usize;
    if raw == 0 {
        return 0;
    }
    dde_strings()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&raw);
    1
});

hcb5_abi_fn!(pub hle_dde_connect(
    _id_inst: u32,
    _hsz_service: *mut c_void,
    _hsz_topic: *mut c_void,
    _p_cc: *const c_void,
) -> *mut c_void {
    ptr::null_mut()
});

hcb5_abi_fn!(pub hle_dde_disconnect(_h_conv: *mut c_void) -> i32 {
    1
});

hcb5_abi_fn!(pub hle_dde_client_transaction(
    _p_data: *const u8,
    _cb_data: u32,
    _h_conv: *mut c_void,
    _hsz_item: *mut c_void,
    _w_fmt: u32,
    _w_type: u32,
    _dw_timeout: u32,
    pdw_result: *mut u32,
) -> *mut c_void {
    if is_valid_mut_ptr(pdw_result) {
        ptr::write_unaligned(pdw_result, 0);
    }
    ptr::null_mut()
});

// ---- 9. Minimal sandboxed COM IShellFolder + IEnumIDList ----

const E_NOTIMPL_HR: i32 = 0x8000_4001u32 as i32;

#[repr(C)]
struct ComObject {
    vtable: *const *const (),
}

unsafe impl Sync for ComObject {}

hcb5_abi_fn!(sf_query_interface(this: *mut c_void, _riid: *const c_void, ppv: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_INVALIDARG;
    }
    ptr::write_unaligned(ppv, this);
    S_OK
});

hcb5_abi_fn!(sf_add_ref(_this: *mut c_void) -> u32 {
    1
});

hcb5_abi_fn!(sf_release(_this: *mut c_void) -> u32 {
    0
});

hcb5_abi_fn!(sf_parse_display_name(
    _this: *mut c_void,
    _hwnd: *mut c_void,
    _pbc: *mut c_void,
    _psz_name: *const u16,
    _pch_eaten: *mut u32,
    ppidl: *mut *mut c_void,
    _pdw_attr: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(ppidl) {
        ptr::write_unaligned(ppidl, ptr::null_mut());
    }
    E_NOTIMPL_HR
});

hcb5_abi_fn!(sf_enum_objects(
    _this: *mut c_void,
    _hwnd: *mut c_void,
    _grf_flags: u32,
    ppenum: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppenum) {
        return E_INVALIDARG;
    }
    ptr::write_unaligned(ppenum, (&raw const STUB_ENUM_ID_LIST).cast_mut().cast());
    S_OK
});

hcb5_abi_fn!(sf_bind_to_object(
    _this: *mut c_void,
    _pidl: *const c_void,
    _pbc: *mut c_void,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(ppv) {
        return E_INVALIDARG;
    }
    ptr::write_unaligned(ppv, (&raw const STUB_SHELL_FOLDER).cast_mut().cast());
    S_OK
});

hcb5_abi_fn!(sf_bind_to_storage(
    _this: *mut c_void,
    _pidl: *const c_void,
    _pbc: *mut c_void,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv) {
        ptr::write_unaligned(ppv, ptr::null_mut());
    }
    E_NOTIMPL_HR
});

hcb5_abi_fn!(sf_compare_ids(
    _this: *mut c_void,
    _lparam: isize,
    _pidl1: *const c_void,
    _pidl2: *const c_void,
) -> i32 {
    S_OK
});

hcb5_abi_fn!(sf_create_view_object(
    _this: *mut c_void,
    _hwnd_owner: *mut c_void,
    _riid: *const c_void,
    ppv: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv) {
        ptr::write_unaligned(ppv, ptr::null_mut());
    }
    E_NOTIMPL_HR
});

hcb5_abi_fn!(sf_get_attributes_of(
    _this: *mut c_void,
    _cidl: u32,
    _apidl: *const *const c_void,
    rgf_in_out: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(rgf_in_out) {
        ptr::write_unaligned(rgf_in_out, 0);
    }
    S_OK
});

hcb5_abi_fn!(sf_get_ui_object_of(
    _this: *mut c_void,
    _hwnd_owner: *mut c_void,
    _cidl: u32,
    _apidl: *const *const c_void,
    _riid: *const c_void,
    _rgf_reserved: *mut u32,
    ppv: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppv) {
        ptr::write_unaligned(ppv, ptr::null_mut());
    }
    E_NOTIMPL_HR
});

hcb5_abi_fn!(sf_get_display_name_of(
    _this: *mut c_void,
    _pidl: *const c_void,
    _u_flags: u32,
    p_name: *mut u8,
) -> i32 {
    if !is_valid_mut_ptr(p_name) {
        return E_INVALIDARG;
    }
    // STRRET_WSTR (0) with empty wide string allocated via CoTaskMemAlloc.
    ptr::write_unaligned(p_name.cast::<u32>(), 0);
    let mem = hle_co_task_mem_alloc(2).cast::<u16>();
    if !mem.is_null() {
        ptr::write_unaligned(mem, 0);
    }
    ptr::write_unaligned(p_name.add(8).cast::<*mut u16>(), mem);
    S_OK
});

hcb5_abi_fn!(sf_set_name_of(
    _this: *mut c_void,
    _hwnd: *mut c_void,
    _pidl: *const c_void,
    _psz_name: *const u16,
    _u_flags: u32,
    ppidl_out: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(ppidl_out) {
        ptr::write_unaligned(ppidl_out, ptr::null_mut());
    }
    E_NOTIMPL_HR
});

hcb5_abi_fn!(enum_id_next(
    _this: *mut c_void,
    _celt: u32,
    _rgelt: *mut *mut c_void,
    pcelt_fetched: *mut u32,
) -> i32 {
    if is_valid_mut_ptr(pcelt_fetched) {
        ptr::write_unaligned(pcelt_fetched, 0);
    }
    S_FALSE
});

hcb5_abi_fn!(enum_id_skip(_this: *mut c_void, _celt: u32) -> i32 {
    S_FALSE
});

hcb5_abi_fn!(enum_id_reset(_this: *mut c_void) -> i32 {
    S_OK
});

hcb5_abi_fn!(enum_id_clone(_this: *mut c_void, ppenum: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(ppenum) {
        return E_INVALIDARG;
    }
    ptr::write_unaligned(ppenum, (&raw const STUB_ENUM_ID_LIST).cast_mut().cast());
    S_OK
});

#[repr(C)]
struct ShellFolderVtbl([*const (); 13]);
unsafe impl Sync for ShellFolderVtbl {}

#[repr(C)]
struct EnumIdListVtbl([*const (); 7]);
unsafe impl Sync for EnumIdListVtbl {}

static SHELL_FOLDER_VTBL: ShellFolderVtbl = ShellFolderVtbl([
    sf_query_interface as *const (),
    sf_add_ref as *const (),
    sf_release as *const (),
    sf_parse_display_name as *const (),
    sf_enum_objects as *const (),
    sf_bind_to_object as *const (),
    sf_bind_to_storage as *const (),
    sf_compare_ids as *const (),
    sf_create_view_object as *const (),
    sf_get_attributes_of as *const (),
    sf_get_ui_object_of as *const (),
    sf_get_display_name_of as *const (),
    sf_set_name_of as *const (),
]);

static ENUM_ID_LIST_VTBL: EnumIdListVtbl = EnumIdListVtbl([
    sf_query_interface as *const (),
    sf_add_ref as *const (),
    sf_release as *const (),
    enum_id_next as *const (),
    enum_id_skip as *const (),
    enum_id_reset as *const (),
    enum_id_clone as *const (),
]);

static STUB_SHELL_FOLDER: ComObject = ComObject {
    vtable: SHELL_FOLDER_VTBL.0.as_ptr(),
};

static STUB_ENUM_ID_LIST: ComObject = ComObject {
    vtable: ENUM_ID_LIST_VTBL.0.as_ptr(),
};

/// Returns a sandboxed minimal COM `IShellFolder*` for `SHGetDesktopFolder`.
///
/// # Safety
/// Caller must pass a valid writable `ppshf` pointer.
pub unsafe fn create_stub_desktop_folder(ppshf: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(ppshf) {
        return 0x8000_4003u32 as i32; // E_POINTER
    }
    ptr::write_unaligned(ppshf, (&raw const STUB_SHELL_FOLDER).cast_mut().cast());
    S_OK
}

/// Classifies symbols implemented in `human_cpp_batch5`.
#[must_use]
pub fn classify_export(canonical_dll: &str, name: &str) -> Option<ImportResolution> {
    lookup_export(canonical_dll, name).map(|_| ImportResolution::HleImplemented)
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let dll = canonical_module_name(canonical_dll);
    let addr = match (dll.as_str(), sym_name) {
        ("advapi32.dll", "LsaOpenPolicy") => hle_lsa_open_policy as *const () as usize,
        ("advapi32.dll", "LsaClose") => hle_lsa_close as *const () as usize,
        ("advapi32.dll", "LsaAddAccountRights") => hle_lsa_add_account_rights as *const () as usize,
        (
            "api-ms-win-core-path-l1-1-0.dll" | "kernelbase.dll" | "kernel32.dll",
            "PathCchAddBackslash",
        ) => hle_path_cch_add_backslash as *const () as usize,
        (
            "api-ms-win-core-path-l1-1-0.dll" | "kernelbase.dll" | "kernel32.dll",
            "PathCchAppend",
        ) => hle_path_cch_append as *const () as usize,
        (
            "api-ms-win-core-path-l1-1-0.dll" | "kernelbase.dll" | "kernel32.dll",
            "PathCchCanonicalize",
        ) => hle_path_cch_canonicalize as *const () as usize,
        (
            "api-ms-win-core-path-l1-1-0.dll" | "kernelbase.dll" | "kernel32.dll",
            "PathCchRenameExtension",
        ) => hle_path_cch_rename_extension as *const () as usize,
        ("comctl32.dll", "CreateToolbarEx") => hle_create_toolbar_ex as *const () as usize,
        ("comctl32.dll", "PropertySheetW") => hle_property_sheet_w as *const () as usize,
        ("gdi32.dll", "GetClipRgn") => hle_get_clip_rgn as *const () as usize,
        ("gdi32.dll", "EnumFontsW") => hle_enum_fonts_w as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "GetUserDefaultLangID") => {
            hle_get_user_default_lang_id as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "lstrcmpiW") => hle_lstrcmpi_w as *const () as usize,
        ("kernel32.dll" | "kernelbase.dll", "SetThreadPreferredUILanguages") => {
            hle_set_thread_preferred_ui_languages as *const () as usize
        }
        ("shell32.dll", "SHGetSpecialFolderLocation") => {
            hle_sh_get_special_folder_location as *const () as usize
        }
        ("shell32.dll", "SHGetKnownFolderIDList") => {
            hle_sh_get_known_folder_id_list as *const () as usize
        }
        ("shlwapi.dll", "PathIsSameRootW") => hle_path_is_same_root_w as *const () as usize,
        ("shlwapi.dll", "StrCpyNW") => hle_str_copy_n_w as *const () as usize,
        ("user32.dll", "LoadBitmapW") => hle_load_bitmap_w as *const () as usize,
        ("user32.dll", "DdeInitializeW") => hle_dde_initialize_w as *const () as usize,
        ("user32.dll", "DdeUninitialize") => hle_dde_uninitialize as *const () as usize,
        ("user32.dll", "DdeCreateStringHandleW") => {
            hle_dde_create_string_handle_w as *const () as usize
        }
        ("user32.dll", "DdeFreeStringHandle") => hle_dde_free_string_handle as *const () as usize,
        ("user32.dll", "DdeConnect") => hle_dde_connect as *const () as usize,
        ("user32.dll", "DdeDisconnect") => hle_dde_disconnect as *const () as usize,
        ("user32.dll", "DdeClientTransaction") => hle_dde_client_transaction as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::gui_apps_batch2::hle_il_free;

    fn to_wide_buf(s: &str, cap: usize) -> Vec<u16> {
        let mut buf: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
        buf.resize(cap, 0);
        buf
    }

    fn from_wide_buf(buf: &[u16]) -> String {
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..end])
    }

    #[test]
    fn path_cch_operations_behave_per_win32_spec() {
        let mut buf = to_wide_buf("C:\\foo", 64);
        unsafe {
            assert_eq!(
                hle_path_cch_add_backslash(buf.as_mut_ptr(), buf.len()),
                S_OK
            );
            assert_eq!(from_wide_buf(&buf), "C:\\foo\\");
            assert_eq!(
                hle_path_cch_add_backslash(buf.as_mut_ptr(), buf.len()),
                S_FALSE
            );
            let more = to_wide_buf("bar\\..\\baz.txt", 32);
            assert_eq!(
                hle_path_cch_append(buf.as_mut_ptr(), buf.len(), more.as_ptr()),
                S_OK
            );
            assert_eq!(from_wide_buf(&buf), "C:\\foo\\baz.txt");
            let ext = to_wide_buf("log", 16);
            assert_eq!(
                hle_path_cch_rename_extension(buf.as_mut_ptr(), buf.len(), ext.as_ptr()),
                S_OK
            );
            assert_eq!(from_wide_buf(&buf), "C:\\foo\\baz.log");

            let mut out = vec![0u16; 64];
            let inp = to_wide_buf("C:/alpha/./beta/../gamma.zip", 64);
            assert_eq!(
                hle_path_cch_canonicalize(out.as_mut_ptr(), out.len(), inp.as_ptr()),
                S_OK
            );
            assert_eq!(from_wide_buf(&out), "C:\\alpha\\gamma.zip");
        }
    }

    #[test]
    fn lsa_dde_string_and_shell_helpers_round_trip() {
        unsafe {
            let mut h_pol: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_lsa_open_policy(ptr::null(), ptr::null(), 0, &mut h_pol),
                STATUS_SUCCESS
            );
            assert!(!h_pol.is_null());
            assert_eq!(hle_lsa_close(h_pol), STATUS_SUCCESS);
            assert_eq!(hle_lsa_close(h_pol), STATUS_INVALID_HANDLE);

            let mut inst = 0u32;
            assert_eq!(
                hle_dde_initialize_w(&mut inst, ptr::null(), 0, 0),
                DMLERR_NO_ERROR
            );
            assert!(inst >= 1);
            let svc = to_wide_buf("Notepad3", 32);
            let hsz = hle_dde_create_string_handle_w(inst, svc.as_ptr(), 1200);
            assert!(!hsz.is_null());
            assert_eq!(hle_dde_free_string_handle(inst, hsz), 1);
            assert!(hle_dde_connect(inst, hsz, hsz, ptr::null()).is_null());
            assert_eq!(hle_dde_uninitialize(inst), 1);

            let a = to_wide_buf("C:\\Alpha\\one.txt", 32);
            let b = to_wide_buf("c:/Beta/two.txt", 32);
            let c = to_wide_buf("c:\\Beta\\two.txt", 32);
            assert_eq!(hle_path_is_same_root_w(a.as_ptr(), b.as_ptr()), 1);
            assert_eq!(hle_lstrcmpi_w(a.as_ptr(), c.as_ptr()), -1);

            let mut dst = vec![0u16; 6];
            let src = to_wide_buf("HelloWorld", 32);
            assert_eq!(
                hle_str_copy_n_w(dst.as_mut_ptr(), src.as_ptr(), 6),
                dst.as_mut_ptr()
            );
            assert_eq!(from_wide_buf(&dst), "Hello");

            let mut pidl: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_sh_get_special_folder_location(ptr::null_mut(), 0x001A, &mut pidl),
                S_OK
            );
            assert!(!pidl.is_null());
            hle_il_free(pidl);
        }
    }

    #[test]
    fn load_bitmap_w_and_load_image_w_decode_rt_bitmap_resource() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        use super::super::kernel32_rsrc::{ResourceDirectory, ResourceDirectoryItem};
        use al_loader::resources::{LANG_NEUTRAL, RT_BITMAP};

        // 2x2 top-down 24-bpp BI_RGB DIB (40-byte BITMAPINFOHEADER, 8-byte aligned rows).
        let mut dib = Vec::with_capacity(40 + 16);
        dib.extend_from_slice(&40u32.to_le_bytes()); // biSize
        dib.extend_from_slice(&2i32.to_le_bytes()); // biWidth = 2
        dib.extend_from_slice(&(-2i32).to_le_bytes()); // biHeight = -2 (top-down)
        dib.extend_from_slice(&1u16.to_le_bytes()); // biPlanes = 1
        dib.extend_from_slice(&24u16.to_le_bytes()); // biBitCount = 24
        dib.extend_from_slice(&0u32.to_le_bytes()); // biCompression = BI_RGB
        dib.extend_from_slice(&16u32.to_le_bytes()); // biSizeImage
        dib.extend_from_slice(&0u32.to_le_bytes());
        dib.extend_from_slice(&0u32.to_le_bytes());
        dib.extend_from_slice(&0u32.to_le_bytes());
        dib.extend_from_slice(&0u32.to_le_bytes());
        // Row 0 (BGR): red (0,0,255), green (0,255,0), 2 bytes padding.
        dib.extend_from_slice(&[0x00, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0x00, 0x00]);
        // Row 1 (BGR): blue (255,0,0), white (255,255,255), 2 bytes padding.
        dib.extend_from_slice(&[0xFF, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0x00, 0x00]);

        let hmod = 0x7F39_8001usize;
        let dir = ResourceDirectory {
            has_rsrc: true,
            entries: vec![ResourceDirectoryItem {
                res_type: ResourceId::Id(RT_BITMAP),
                res_name: ResourceId::Id(42),
                language: LANG_NEUTRAL,
                code_page: 0,
                data: dib,
            }],
        };
        let ext = default_os_ext();
        ext.kernel32_rsrc.register_directory(hmod, dir);

        unsafe {
            let hbm = hle_load_bitmap_w(hmod as *mut c_void, 42usize as *const u16);
            assert!(!hbm.is_null());
            let obj = ext
                .godot_msvcrt_gdi_final
                .query_bitmap_object(hbm as usize)
                .expect("decoded RT_BITMAP registered in GDI state");
            assert_eq!(i32::from_le_bytes([obj[4], obj[5], obj[6], obj[7]]), 2);
            assert_eq!(i32::from_le_bytes([obj[8], obj[9], obj[10], obj[11]]), 2);
            assert_eq!(u16::from_le_bytes([obj[18], obj[19]]), 32);

            let (w, h, bpp, bgra) = ext
                .godot_msvcrt_gdi_final
                .query_bitmap_pixels(hbm as usize)
                .expect("pixels stored");
            assert_eq!((w, h, bpp), (2, 2, 32));
            assert_eq!(&bgra[0..4], &[0x00, 0x00, 0xFF, 0xFF]); // red in BGRA
            assert_eq!(&bgra[4..8], &[0x00, 0xFF, 0x00, 0xFF]); // green in BGRA
            assert_eq!(&bgra[8..12], &[0xFF, 0x00, 0x00, 0xFF]); // blue in BGRA
            assert_eq!(&bgra[12..16], &[0xFF, 0xFF, 0xFF, 0xFF]); // white in BGRA

            let load_image_addr =
                super::super::lookup_win64_os_export("user32.dll", "LoadImageW").unwrap();
            #[cfg(target_arch = "x86_64")]
            let load_image_w: unsafe extern "win64" fn(
                *mut c_void,
                *const u16,
                u32,
                i32,
                i32,
                u32,
            ) -> *mut c_void = std::mem::transmute(load_image_addr as usize);
            #[cfg(not(target_arch = "x86_64"))]
            let load_image_w: unsafe extern "system" fn(
                *mut c_void,
                *const u16,
                u32,
                i32,
                i32,
                u32,
            ) -> *mut c_void = std::mem::transmute(load_image_addr as usize);
            let hbm2 = load_image_w(hmod as *mut c_void, 42usize as *const u16, 0, 0, 0, 0);
            assert!(!hbm2.is_null());
            let (w2, h2, _, bgra2) = ext
                .godot_msvcrt_gdi_final
                .query_bitmap_pixels(hbm2 as usize)
                .expect("LoadImageW decoded pixels");
            assert_eq!((w2, h2), (2, 2));
            assert_eq!(bgra2, bgra);
        }

        ext.kernel32_rsrc.unregister_module(hmod);
    }
}
