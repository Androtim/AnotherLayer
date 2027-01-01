//! Sandboxed pure-Rust Win64 HLE extensions (`human_cpp_batch1`) closing classic native Win32,
//! GDI, ANSI dialog/menu, UxTheme, UCRT, and MSVC atomic-wait gaps surfaced while bringing up
//! established human-written permissive C and C++ desktop applications on Linux Wayland for
//! Entry #365:
//! - `putty.exe`, `puttygen.exe`, `pterm.exe`, `pageant.exe` (MIT, C native Win32)
//! - `SciTE.exe` (HPND/MIT-like, C++ native Win32)
//! - `love.exe` (Zlib, C++ SDL2/OpenGL, unblocking MSVCR120 cascade)
//! - `SHADERed.exe` (MIT, C++ Dear ImGui/SDL2/OpenGL, unblocking SDL2 cascade)
//! - `tracy-profiler.exe` (BSD-3-Clause, C++ Dear ImGui/OpenGL)
//!
//! Zero external crates, zero host device/registry/system-clock escapes, pure Rust `std` only.
//! Authored from public Microsoft Win32 SDK, UCRT, and C++20 STL ABI documentation.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/

use super::default_os_ext;
use super::gui_apps_ext;
use super::read_cstr_bounded;
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use al_loader::resource_decoders::{DecodedAccelerator, MenuTemplate};
use al_loader::resources::ResourceId;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};
use std::time::Duration;

const MIN_VALID_GUEST_PTR: usize = 0x10000;

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_NO_MORE_ITEMS: u32 = 259;
const S_OK: i32 = 0;
const E_POINTER: i32 = -2147467261; // 0x80004003
const E_FAIL: i32 = -2147467259; // 0x80004005

const MM_TEXT: i32 = 1;
const TRANSPARENT_BK: i32 = 1;
const SIMPLEREGION: i32 = 2;
const ERROR_RGN: i32 = 0;
const CLR_INVALID: u32 = 0xFFFF_FFFF;
const CP_ACP: u32 = 1252;
const DEFAULT_CHAR_WIDTH_PX: i32 = 8;
const DEFAULT_CHAR_HEIGHT_PX: i32 = 16;

const PALETTE_HANDLE_BASE: usize = 0x5041_0001;
const ACCEL_HANDLE_BASE: usize = 0x4143_0001;
const DWP_HANDLE_BASE: usize = 0x4457_0001;
const BRUSH_HANDLE_BASE: usize = 0x4252_0001;
const PEN_HANDLE_BASE: usize = 0x5045_0001;
const TIMERQ_HANDLE_BASE: usize = 0x5451_0001;

static NEXT_PALETTE_HANDLE: AtomicUsize = AtomicUsize::new(PALETTE_HANDLE_BASE);
static NEXT_ACCEL_HANDLE: AtomicUsize = AtomicUsize::new(ACCEL_HANDLE_BASE);
static NEXT_DWP_HANDLE: AtomicUsize = AtomicUsize::new(DWP_HANDLE_BASE);
static NEXT_BRUSH_HANDLE: AtomicUsize = AtomicUsize::new(BRUSH_HANDLE_BASE);
static NEXT_PEN_HANDLE: AtomicUsize = AtomicUsize::new(PEN_HANDLE_BASE);
static NEXT_TIMERQ_HANDLE: AtomicUsize = AtomicUsize::new(TIMERQ_HANDLE_BASE);
static CURRENT_MAP_MODE: AtomicUsize = AtomicUsize::new(MM_TEXT as usize);

static DLG_CHECK_STATE: OnceLock<Mutex<BTreeMap<(usize, i32), u32>>> = OnceLock::new();
static DLG_TEXT_STATE: OnceLock<Mutex<BTreeMap<(usize, i32), String>>> = OnceLock::new();
type DlgListMap = BTreeMap<(usize, i32), Vec<String>>;
static DLG_LIST_ITEMS: OnceLock<Mutex<DlgListMap>> = OnceLock::new();
static DLG_CUR_SEL: OnceLock<Mutex<BTreeMap<(usize, i32), i32>>> = OnceLock::new();
static PALETTE_ENTRIES: OnceLock<Mutex<BTreeMap<usize, Vec<u32>>>> = OnceLock::new();
static LOADED_MENUS: OnceLock<Mutex<BTreeMap<usize, MenuTemplate>>> = OnceLock::new();
static LOADED_ACCELS: OnceLock<Mutex<BTreeMap<usize, Vec<DecodedAccelerator>>>> = OnceLock::new();
static LOADED_ICONS: OnceLock<Mutex<BTreeMap<usize, (u32, u32)>>> = OnceLock::new();
static NEXT_MENU_HANDLE: AtomicUsize = AtomicUsize::new(0x4D4E_0001);
static NEXT_ICON_HANDLE: AtomicUsize = AtomicUsize::new(0x4943_0001);
static LAST_ATOMIC_NOTIFY_COUNT: AtomicU64 = AtomicU64::new(0);

/// Runtime hooks enabling `CreateDialogParamA/W` and `DialogBoxParamA/W` to create real
/// Win32 dialog/control HWNDs, dispatch `WM_INITDIALOG`, paint via GDI32 to Wayland,
/// and run modal dialog message loops inside `al-runtime`.
#[derive(Clone, Copy)]
pub struct DialogRuntimeHooks {
    pub create_dialog_param: fn(
        h_instance: usize,
        res_name: ResourceId,
        h_wnd_parent: usize,
        dlg_proc: usize,
        init_param: isize,
        wide: bool,
    ) -> usize,
    pub dialog_box_param: fn(
        h_instance: usize,
        res_name: ResourceId,
        h_wnd_parent: usize,
        dlg_proc: usize,
        init_param: isize,
        wide: bool,
    ) -> isize,
}

/// Optional runtime hook applying deferred `SetWindowPos` geometry updates from
/// `BeginDeferWindowPos` / `DeferWindowPos` / `EndDeferWindowPos`.
pub type ApplyWindowPosFn =
    fn(h_wnd: usize, h_wnd_insert_after: usize, x: i32, y: i32, cx: i32, cy: i32, u_flags: u32);

/// Runtime hooks enabling `TranslateAcceleratorA/W` to read live modifier key state
/// and dispatch `WM_COMMAND` messages through `al-runtime`.
#[derive(Clone, Copy)]
pub struct AcceleratorRuntimeHooks {
    pub get_key_state: fn(vkey: i32) -> i16,
    pub send_command: fn(hwnd: usize, cmd_id: u16, wide: bool) -> isize,
}

static ACTIVE_DIALOG_HOOKS: RwLock<Option<DialogRuntimeHooks>> = RwLock::new(None);
static ACTIVE_ACCEL_HOOKS: RwLock<Option<AcceleratorRuntimeHooks>> = RwLock::new(None);
static ACTIVE_DEFER_POS_HOOK: RwLock<Option<ApplyWindowPosFn>> = RwLock::new(None);
#[derive(Debug, Clone, Copy)]
struct DeferredWindowPosOp {
    hwnd: usize,
    insert_after: usize,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    flags: u32,
}
static DEFERRED_WIN_POS: OnceLock<Mutex<BTreeMap<usize, Vec<DeferredWindowPosOp>>>> =
    OnceLock::new();

fn deferred_win_pos() -> &'static Mutex<BTreeMap<usize, Vec<DeferredWindowPosOp>>> {
    DEFERRED_WIN_POS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Installs or clears the runtime callback used by `EndDeferWindowPos`.
pub fn set_defer_window_pos_hook(hook: Option<ApplyWindowPosFn>) {
    *ACTIVE_DEFER_POS_HOOK
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hook;
}

/// Installs or clears active `DialogRuntimeHooks` for `al-runtime`.
pub fn set_dialog_runtime_hooks(hooks: Option<DialogRuntimeHooks>) {
    *ACTIVE_DIALOG_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

fn active_dialog_hooks() -> Option<DialogRuntimeHooks> {
    *ACTIVE_DIALOG_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn dlg_list_items() -> &'static Mutex<DlgListMap> {
    DLG_LIST_ITEMS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn dlg_cur_sel() -> &'static Mutex<BTreeMap<(usize, i32), i32>> {
    DLG_CUR_SEL.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn loaded_menus() -> &'static Mutex<BTreeMap<usize, MenuTemplate>> {
    LOADED_MENUS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn loaded_accels() -> &'static Mutex<BTreeMap<usize, Vec<DecodedAccelerator>>> {
    LOADED_ACCELS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Installs or clears runtime hooks for `TranslateAcceleratorA/W`.
pub fn set_accelerator_hooks(hooks: Option<AcceleratorRuntimeHooks>) {
    *ACTIVE_ACCEL_HOOKS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hooks;
}

/// Returns the currently installed accelerator runtime hooks, if any.
#[must_use]
pub fn active_accelerator_hooks() -> Option<AcceleratorRuntimeHooks> {
    *ACTIVE_ACCEL_HOOKS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Registers decoded accelerator entries and returns a fresh `HACCEL` handle.
#[must_use]
pub fn register_accelerator_entries(entries: Vec<DecodedAccelerator>) -> usize {
    let handle = NEXT_ACCEL_HANDLE.fetch_add(1, Ordering::Relaxed);
    loaded_accels()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, entries);
    handle
}

/// Loads and decodes an `RT_ACCELERATOR` resource from `kernel32_rsrc`, allocating an `HACCEL`.
#[must_use]
pub fn load_accelerators_from_rsrc(h_instance: usize, res_name: &ResourceId) -> Option<usize> {
    let entries = default_os_ext()
        .kernel32_rsrc
        .load_accelerator_table(h_instance, res_name)?;
    Some(register_accelerator_entries(entries))
}

/// Returns a cloned copy of the decoded accelerator entries for `h_accel`.
#[must_use]
pub fn lookup_loaded_accelerators(h_accel: usize) -> Option<Vec<DecodedAccelerator>> {
    loaded_accels()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h_accel)
        .cloned()
}

/// Translates a Win64 `MSG` pointer against a loaded `RT_ACCELERATOR` table and dispatches
/// `WM_COMMAND` (with `HIWORD(wParam) = 1`) via the active accelerator runtime hook.
///
/// # Safety
/// If non-null, `lp_msg` must point to a readable 48-byte Win64 `MSG` struct.
pub unsafe fn translate_accelerator_msg(
    h_wnd: *mut c_void,
    h_acc_table: *mut c_void,
    lp_msg: *const c_void,
    wide: bool,
) -> i32 {
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_CHAR: u32 = 0x0102;
    const WM_SYSKEYDOWN: u32 = 0x0104;
    const WM_SYSCHAR: u32 = 0x0106;
    const VK_SHIFT: i32 = 0x10;
    const VK_CONTROL: i32 = 0x11;
    const VK_MENU: i32 = 0x12;

    if h_wnd.is_null() || h_acc_table.is_null() || !is_valid_ptr(lp_msg) {
        return 0;
    }
    let Some(entries) = lookup_loaded_accelerators(h_acc_table as usize) else {
        return 0;
    };
    let msg_bytes = unsafe { std::slice::from_raw_parts(lp_msg.cast::<u8>(), 32) };
    let message = u32::from_le_bytes([msg_bytes[8], msg_bytes[9], msg_bytes[10], msg_bytes[11]]);
    if !matches!(message, WM_KEYDOWN | WM_SYSKEYDOWN | WM_CHAR | WM_SYSCHAR) {
        return 0;
    }
    let w_param = u64::from_le_bytes([
        msg_bytes[16],
        msg_bytes[17],
        msg_bytes[18],
        msg_bytes[19],
        msg_bytes[20],
        msg_bytes[21],
        msg_bytes[22],
        msg_bytes[23],
    ]);
    let l_param = i64::from_le_bytes([
        msg_bytes[24],
        msg_bytes[25],
        msg_bytes[26],
        msg_bytes[27],
        msg_bytes[28],
        msg_bytes[29],
        msg_bytes[30],
        msg_bytes[31],
    ]);
    let hooks = active_accelerator_hooks();
    let key_down =
        |vk: i32| -> bool { hooks.is_some_and(|h| ((h.get_key_state)(vk) as u16 & 0x8000) != 0) };
    let shift_down = key_down(VK_SHIFT);
    let ctrl_down = key_down(VK_CONTROL);
    let alt_down = key_down(VK_MENU) || (l_param & (1i64 << 29)) != 0;
    let key_code = (w_param & 0xFFFF) as u16;

    for entry in entries {
        let matched = if entry.is_virt_key() {
            matches!(message, WM_KEYDOWN | WM_SYSKEYDOWN)
                && key_code == entry.key
                && shift_down == entry.is_shift()
                && ctrl_down == entry.is_control()
                && alt_down == entry.is_alt()
        } else {
            matches!(message, WM_CHAR | WM_SYSCHAR)
                && key_code == entry.key
                && alt_down == entry.is_alt()
        };
        if matched {
            if let Some(h) = hooks {
                let _ = (h.send_command)(h_wnd as usize, entry.id, wide);
            }
            return 1;
        }
    }
    0
}

fn loaded_icons() -> &'static Mutex<BTreeMap<usize, (u32, u32)>> {
    LOADED_ICONS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Appends a list/combobox/treeview item string for `(h_dlg, id_dlg_item)`.
pub fn push_dlg_list_item(h_dlg: usize, id_dlg_item: i32, text: String) -> usize {
    let mut lists = dlg_list_items()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let vec = lists.entry((h_dlg, id_dlg_item)).or_default();
    let idx = vec.len();
    vec.push(text);
    idx
}

/// Records text override for `(h_dlg, id_dlg_item)`.
pub fn set_dlg_item_text_value(h_dlg: usize, id_dlg_item: i32, text: String) {
    dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((h_dlg, id_dlg_item), text);
}

/// Records button check state for `(h_dlg, id_dlg_item)`.
pub fn set_dlg_check_value(h_dlg: usize, id_dlg_item: i32, checked: u32) {
    dlg_check_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((h_dlg, id_dlg_item), checked);
}

/// Records selected item index for `(h_dlg, id_dlg_item)`.
pub fn set_dlg_cur_sel_value(h_dlg: usize, id_dlg_item: i32, sel: i32) {
    dlg_cur_sel()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((h_dlg, id_dlg_item), sel);
}

/// Returns the checked button state stored for `(h_dlg, id_dlg_item)`.
#[must_use]
pub fn query_dlg_check_state(h_dlg: usize, id_dlg_item: i32) -> u32 {
    dlg_check_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_dlg, id_dlg_item))
        .copied()
        .unwrap_or(0)
}

/// Returns the text override stored for `(h_dlg, id_dlg_item)`.
#[must_use]
pub fn query_dlg_item_text(h_dlg: usize, id_dlg_item: i32) -> Option<String> {
    dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_dlg, id_dlg_item))
        .cloned()
}

/// Returns list/combo items added via `LB_ADDSTRING` / `CB_ADDSTRING` for `(h_dlg, id_dlg_item)`.
#[must_use]
pub fn query_dlg_list_items(h_dlg: usize, id_dlg_item: i32) -> Vec<String> {
    dlg_list_items()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_dlg, id_dlg_item))
        .cloned()
        .unwrap_or_default()
}

/// Returns selected item index for a listbox/combobox control (`-1` if none).
#[must_use]
pub fn query_dlg_cur_sel(h_dlg: usize, id_dlg_item: i32) -> i32 {
    dlg_cur_sel()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_dlg, id_dlg_item))
        .copied()
        .unwrap_or(0)
}

/// Clears transient dialog control state for `h_dlg` on destroy.
pub fn clear_dlg_state(h_dlg: usize) {
    dlg_check_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|&(d, _), _| d != h_dlg);
    dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|&(d, _), _| d != h_dlg);
    dlg_list_items()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|&(d, _), _| d != h_dlg);
    dlg_cur_sel()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|&(d, _), _| d != h_dlg);
}

/// Resolves an `RT_GROUP_ICON` + `RT_ICON` resource from `kernel32_rsrc` and allocates an `HICON`.
#[must_use]
pub fn load_icon_from_rsrc(h_instance: usize, res_name: &ResourceId) -> Option<usize> {
    let rsrc = &default_os_ext().kernel32_rsrc;
    if let Some(group) = rsrc.load_group_icon(h_instance, res_name) {
        let best = group.entries.iter().max_by_key(|e| {
            (
                u32::from(e.effective_width()) * u32::from(e.effective_height()),
                u32::from(e.bit_count),
            )
        });
        if let Some(entry) = best {
            if let Some((info, _bytes)) = rsrc.load_icon_image_info(h_instance, entry.icon_id) {
                let handle = NEXT_ICON_HANDLE.fetch_add(1, Ordering::Relaxed);
                loaded_icons()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(handle, (info.width, info.height));
                return Some(handle);
            }
        }
        let handle = NEXT_ICON_HANDLE.fetch_add(1, Ordering::Relaxed);
        loaded_icons()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, (32, 32));
        return Some(handle);
    }
    if let ResourceId::Id(id) = *res_name {
        if let Ok(id16) = u16::try_from(id) {
            if let Some((info, _)) = rsrc.load_icon_image_info(h_instance, id16) {
                let handle = NEXT_ICON_HANDLE.fetch_add(1, Ordering::Relaxed);
                loaded_icons()
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .insert(handle, (info.width, info.height));
                return Some(handle);
            }
        }
    }
    None
}

/// Returns decoded `(width, height)` for an `HICON` created via [`load_icon_from_rsrc`].
#[must_use]
pub fn lookup_loaded_icon_size(h_icon: usize) -> Option<(u32, u32)> {
    loaded_icons()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h_icon)
        .copied()
}

/// Loads and decodes an `RT_MENU` resource from `kernel32_rsrc`, allocating an `HMENU`.
#[must_use]
pub fn load_menu_from_rsrc(h_instance: usize, res_name: &ResourceId) -> Option<usize> {
    let tpl = default_os_ext()
        .kernel32_rsrc
        .load_menu_template(h_instance, res_name)?;
    let handle = NEXT_MENU_HANDLE.fetch_add(1, Ordering::Relaxed);
    loaded_menus()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, tpl);
    Some(handle)
}

/// Returns the decoded `MenuTemplate` for an `HMENU` loaded via `LoadMenuA/W`.
#[must_use]
pub fn lookup_loaded_menu(h_menu: usize) -> Option<MenuTemplate> {
    loaded_menus()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&h_menu)
        .cloned()
}

unsafe fn parse_res_id_a(ptr: *const u8) -> Option<ResourceId> {
    let raw = ptr as usize;
    if raw == 0 {
        return None;
    }
    if raw <= 0xFFFF {
        return Some(ResourceId::Id(raw as u32));
    }
    let s = unsafe { read_cstr_bounded(ptr, 1024) }?;
    super::kernel32_rsrc::parse_resource_str_or_hash_id(&s).ok()
}

unsafe fn parse_res_id_w(ptr: *const u16) -> Option<ResourceId> {
    let raw = ptr as usize;
    if raw == 0 {
        return None;
    }
    if raw <= 0xFFFF {
        return Some(ResourceId::Id(raw as u32));
    }
    let s = unsafe { read_utf16_z(ptr, 1024) }?;
    super::kernel32_rsrc::parse_resource_str_or_hash_id(&s).ok()
}

fn dlg_check_state() -> &'static Mutex<BTreeMap<(usize, i32), u32>> {
    DLG_CHECK_STATE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn dlg_text_state() -> &'static Mutex<BTreeMap<(usize, i32), String>> {
    DLG_TEXT_STATE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn palette_entries() -> &'static Mutex<BTreeMap<usize, Vec<u32>>> {
    PALETTE_ENTRIES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn atomic_wait_lock() -> &'static (Mutex<u64>, Condvar) {
    static LOCK: OnceLock<(Mutex<u64>, Condvar)> = OnceLock::new();
    LOCK.get_or_init(|| (Mutex::new(0), Condvar::new()))
}

#[inline]
fn set_last_error(code: u32) {
    default_os_ext().godot_user32_batch6.set_last_error(code);
}

#[inline]
fn is_valid_ptr<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_VALID_GUEST_PTR
}

#[cfg(target_arch = "x86_64")]
macro_rules! hcb1_abi_fn {
    ($vis:vis $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! hcb1_abi_fn {
    ($vis:vis $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) -> $ret:ty $body:block) => {
        /// # Safety
        /// Caller must obey the system ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

// ---- Win32 ABI Structs ----

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WinPoint {
    pub x: i32,
    pub y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WinSize {
    pub cx: i32,
    pub cy: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WinRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryStatus {
    pub dw_length: u32,
    pub dw_memory_load: u32,
    pub dw_total_phys: usize,
    pub dw_avail_phys: usize,
    pub dw_total_page_file: usize,
    pub dw_avail_page_file: usize,
    pub dw_total_virtual: usize,
    pub dw_avail_virtual: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LogFontA {
    pub lf_height: i32,
    pub lf_width: i32,
    pub lf_escapement: i32,
    pub lf_orientation: i32,
    pub lf_weight: i32,
    pub lf_italic: u8,
    pub lf_underline: u8,
    pub lf_strike_out: u8,
    pub lf_char_set: u8,
    pub lf_out_precision: u8,
    pub lf_clip_precision: u8,
    pub lf_quality: u8,
    pub lf_pitch_and_family: u8,
    pub lf_face_name: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TextMetricA {
    pub tm_height: i32,
    pub tm_ascent: i32,
    pub tm_descent: i32,
    pub tm_internal_leading: i32,
    pub tm_external_leading: i32,
    pub tm_ave_char_width: i32,
    pub tm_max_char_width: i32,
    pub tm_weight: i32,
    pub tm_overhang: i32,
    pub tm_digitized_aspect_x: i32,
    pub tm_digitized_aspect_y: i32,
    pub tm_first_char: u8,
    pub tm_last_char: u8,
    pub tm_default_char: u8,
    pub tm_break_char: u8,
    pub tm_italic: u8,
    pub tm_underlined: u8,
    pub tm_struck_out: u8,
    pub tm_pitch_and_family: u8,
    pub tm_char_set: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AbcFloat {
    pub abcf_a: f32,
    pub abcf_b: f32,
    pub abcf_c: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct LogPaletteHeader {
    pub pal_version: u16,
    pub pal_num_entries: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CharsetInfo {
    pub ci_charset: u32,
    pub ci_acp: u32,
    pub fs_usb: [u32; 4],
    pub fs_csb: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GcpResultsW {
    pub l_struct_size: u32,
    pub lp_out_string: *mut u16,
    pub lp_order: *mut u32,
    pub lp_dx: *mut i32,
    pub lp_caret_pos: *mut i32,
    pub lp_class: *mut u8,
    pub lp_glyphs: *mut u16,
    pub n_glyphs: u32,
    pub n_max_fit: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ScrollInfo {
    pub cb_size: u32,
    pub f_mask: u32,
    pub n_min: i32,
    pub n_max: i32,
    pub n_page: u32,
    pub n_pos: i32,
    pub n_track_pos: i32,
}

const SIF_RANGE: u32 = 0x0001;
const SIF_PAGE: u32 = 0x0002;
const SIF_POS: u32 = 0x0004;
const SIF_TRACKPOS: u32 = 0x0010;

fn scroll_info_map() -> &'static Mutex<BTreeMap<(usize, i32), ScrollInfo>> {
    static MAP: OnceLock<Mutex<BTreeMap<(usize, i32), ScrollInfo>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Updates tracked scrollbar state for `(hwnd, n_bar)` respecting Win32 `fMask` flags.
pub fn store_scroll_info(hwnd: usize, n_bar: i32, incoming: ScrollInfo) -> i32 {
    let mut map = scroll_info_map()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = map.entry((hwnd, n_bar)).or_insert(ScrollInfo {
        cb_size: std::mem::size_of::<ScrollInfo>() as u32,
        f_mask: 0,
        n_min: 0,
        n_max: 100,
        n_page: 0,
        n_pos: 0,
        n_track_pos: 0,
    });
    if (incoming.f_mask & SIF_RANGE) != 0 {
        entry.n_min = incoming.n_min;
        entry.n_max = incoming.n_max;
    }
    if (incoming.f_mask & SIF_PAGE) != 0 {
        entry.n_page = incoming.n_page;
    }
    if (incoming.f_mask & SIF_POS) != 0 {
        let hi = if entry.n_max >= entry.n_min {
            entry.n_max
        } else {
            entry.n_min
        };
        entry.n_pos = incoming.n_pos.clamp(entry.n_min, hi);
    }
    if (incoming.f_mask & SIF_TRACKPOS) != 0 {
        entry.n_track_pos = incoming.n_track_pos;
    }
    entry.n_pos
}

/// Reads tracked scrollbar state for `(hwnd, n_bar)` into `out` honoring `out.f_mask`.
#[must_use]
pub fn load_scroll_info(hwnd: usize, n_bar: i32, out: &mut ScrollInfo) -> bool {
    let map = scroll_info_map()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(saved) = map.get(&(hwnd, n_bar)) else {
        return false;
    };
    if (out.f_mask & SIF_RANGE) != 0 {
        out.n_min = saved.n_min;
        out.n_max = saved.n_max;
    }
    if (out.f_mask & SIF_PAGE) != 0 {
        out.n_page = saved.n_page;
    }
    if (out.f_mask & SIF_POS) != 0 {
        out.n_pos = saved.n_pos;
    }
    if (out.f_mask & SIF_TRACKPOS) != 0 {
        out.n_track_pos = saved.n_track_pos;
    }
    true
}

unsafe fn write_cstr_buf(dst: *mut u8, cap: usize, text: &str) -> usize {
    if !is_valid_mut_ptr(dst) || cap == 0 {
        return 0;
    }
    let bytes = text.as_bytes();
    let copy_len = bytes.len().min(cap - 1);
    if copy_len > 0 {
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, copy_len) };
    }
    unsafe { ptr::write_unaligned(dst.add(copy_len), 0) };
    copy_len
}

unsafe fn read_utf16_z(src: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_ptr(src) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        let u = unsafe { ptr::read_unaligned(src.add(i)) };
        if u == 0 {
            break;
        }
        units.push(u);
    }
    Some(String::from_utf16_lossy(&units))
}

// ---- 1. advapi32.dll (Legacy ANSI registry wrappers -> sandboxed advapi32 state) ----

hcb1_abi_fn!(pub hle_reg_open_key_a(
    h_key: usize,
    lp_sub_key: *const u8,
    phk_result: *mut usize,
) -> u32 {
    if !is_valid_mut_ptr(phk_result) {
        return ERROR_INVALID_PARAMETER;
    }
    let sub = unsafe { read_cstr_bounded(lp_sub_key, 1024) };
    match default_os_ext()
        .advapi32
        .reg_open_key(h_key, sub.as_deref(), false, None)
    {
        Ok(handle) => {
            unsafe { ptr::write_unaligned(phk_result, handle) };
            ERROR_SUCCESS
        }
        Err(err) => {
            unsafe { ptr::write_unaligned(phk_result, 0) };
            err
        }
    }
});

hcb1_abi_fn!(pub hle_reg_delete_key_a(
    h_key: usize,
    lp_sub_key: *const u8,
) -> u32 {
    let Some(sub) = (unsafe { read_cstr_bounded(lp_sub_key, 1024) }) else {
        return ERROR_INVALID_PARAMETER;
    };
    let _ = (h_key, sub);
    // Do not touch host registry; report not found in clean sandbox hive.
    ERROR_FILE_NOT_FOUND
});

hcb1_abi_fn!(pub hle_reg_enum_key_a(
    _h_key: usize,
    _dw_index: u32,
    lp_name: *mut u8,
    cch_name: u32,
) -> u32 {
    if is_valid_mut_ptr(lp_name) && cch_name > 0 {
        unsafe { ptr::write_unaligned(lp_name, 0) };
    }
    ERROR_NO_MORE_ITEMS
});

// ---- 2. kernel32.dll ----

hcb1_abi_fn!(pub hle_global_memory_status(lp_buffer: *mut MemoryStatus) -> () {
    if !is_valid_mut_ptr(lp_buffer) {
        return;
    }
    let total_phys: usize = 8 * 1024 * 1024 * 1024;
    let avail_phys: usize = 4 * 1024 * 1024 * 1024;
    let status = MemoryStatus {
        dw_length: std::mem::size_of::<MemoryStatus>() as u32,
        dw_memory_load: 50,
        dw_total_phys: total_phys,
        dw_avail_phys: avail_phys,
        dw_total_page_file: total_phys * 2,
        dw_avail_page_file: avail_phys * 2,
        dw_total_virtual: 0x7FFF_FFFF,
        dw_avail_virtual: 0x7000_0000,
    };
    unsafe { ptr::write_unaligned(lp_buffer, status) };
});

hcb1_abi_fn!(pub hle_set_local_time(_lp_system_time: *const u16) -> i32 {
    // Sandboxed: never alter the host OS clock.
    set_last_error(ERROR_SUCCESS);
    1
});

hcb1_abi_fn!(pub hle_create_timer_queue() -> *mut c_void {
    set_last_error(ERROR_SUCCESS);
    NEXT_TIMERQ_HANDLE.fetch_add(1, Ordering::Relaxed) as *mut c_void
});

// ---- 3. shell32.dll ----

hcb1_abi_fn!(pub hle_shell_notify_icon_a(_dw_message: u32, lp_data: *const c_void) -> i32 {
    if !is_valid_ptr(lp_data) {
        return 0;
    }
    1
});

#[repr(C)]
#[allow(dead_code)]
struct ImallocVtable {
    query_interface: usize,
    add_ref: usize,
    release: usize,
    alloc: usize,
    realloc: usize,
    free: usize,
    get_size: usize,
    did_alloc: usize,
    heap_minimize: usize,
}

hcb1_abi_fn!(imalloc_qi(_this: *mut c_void, _riid: *const c_void, ppv: *mut *mut c_void) -> i32 {
    if is_valid_mut_ptr(ppv) {
        unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    }
    E_FAIL
});
hcb1_abi_fn!(imalloc_add_ref(_this: *mut c_void) -> u32 { 1 });
hcb1_abi_fn!(imalloc_release(_this: *mut c_void) -> u32 { 1 });
hcb1_abi_fn!(imalloc_alloc(_this: *mut c_void, cb: usize) -> *mut c_void {
    unsafe { super::ole32::hle_co_task_mem_alloc(cb) }
});
hcb1_abi_fn!(imalloc_realloc(_this: *mut c_void, pv: *mut c_void, cb: usize) -> *mut c_void {
    unsafe {
        super::ole32::hle_co_task_mem_free(pv);
        super::ole32::hle_co_task_mem_alloc(cb)
    }
});
hcb1_abi_fn!(imalloc_free(_this: *mut c_void, pv: *mut c_void) -> () {
    unsafe { super::ole32::hle_co_task_mem_free(pv) };
});
hcb1_abi_fn!(imalloc_get_size(_this: *mut c_void, _pv: *const c_void) -> usize { usize::MAX });
hcb1_abi_fn!(imalloc_did_alloc(_this: *mut c_void, _pv: *const c_void) -> i32 { -1 });
hcb1_abi_fn!(imalloc_heap_minimize(_this: *mut c_void) -> () {});

static IMALLOC_OBJ: OnceLock<usize> = OnceLock::new();

fn sandbox_imalloc_ptr() -> *mut c_void {
    let addr = *IMALLOC_OBJ.get_or_init(|| {
        let vt = Box::leak(Box::new(ImallocVtable {
            query_interface: imalloc_qi as *const () as usize,
            add_ref: imalloc_add_ref as *const () as usize,
            release: imalloc_release as *const () as usize,
            alloc: imalloc_alloc as *const () as usize,
            realloc: imalloc_realloc as *const () as usize,
            free: imalloc_free as *const () as usize,
            get_size: imalloc_get_size as *const () as usize,
            did_alloc: imalloc_did_alloc as *const () as usize,
            heap_minimize: imalloc_heap_minimize as *const () as usize,
        }));
        let obj = Box::leak(Box::new(vt as *const ImallocVtable as usize));
        obj as *mut usize as usize
    });
    addr as *mut c_void
}

hcb1_abi_fn!(pub hle_sh_get_malloc(pp_malloc: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(pp_malloc) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pp_malloc, sandbox_imalloc_ptr()) };
    S_OK
});

// ---- 4. gdi32.dll ----

hcb1_abi_fn!(pub hle_create_font_a(
    c_height: i32,
    c_width: i32,
    c_escapement: i32,
    c_orientation: i32,
    c_weight: i32,
    b_italic: u32,
    b_underline: u32,
    b_strike_out: u32,
    i_char_set: u32,
    i_out_precision: u32,
    i_clip_precision: u32,
    i_quality: u32,
    i_pitch_and_family: u32,
    psz_face_name: *const u8,
) -> *mut c_void {
    let face = unsafe { read_cstr_bounded(psz_face_name, 64) }.unwrap_or_default();
    let mut wide: Vec<u16> = face.encode_utf16().collect();
    wide.push(0);
    unsafe {
        gui_apps_ext::hle_create_font_w(
            c_height,
            c_width,
            c_escapement,
            c_orientation,
            c_weight,
            b_italic,
            b_underline,
            b_strike_out,
            i_char_set,
            i_out_precision,
            i_clip_precision,
            i_quality,
            i_pitch_and_family,
            wide.as_ptr(),
        )
    }
});

hcb1_abi_fn!(pub hle_create_font_indirect_a(lplf: *const LogFontA) -> *mut c_void {
    if !is_valid_ptr(lplf) {
        return ptr::null_mut();
    }
    let lf = unsafe { ptr::read_unaligned(lplf) };
    let nul = lf
        .lf_face_name
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(lf.lf_face_name.len());
    let mut face_buf = [0u8; 33];
    face_buf[..nul].copy_from_slice(&lf.lf_face_name[..nul]);
    unsafe {
        hle_create_font_a(
            lf.lf_height,
            lf.lf_width,
            lf.lf_escapement,
            lf.lf_orientation,
            lf.lf_weight,
            u32::from(lf.lf_italic),
            u32::from(lf.lf_underline),
            u32::from(lf.lf_strike_out),
            u32::from(lf.lf_char_set),
            u32::from(lf.lf_out_precision),
            u32::from(lf.lf_clip_precision),
            u32::from(lf.lf_quality),
            u32::from(lf.lf_pitch_and_family),
            face_buf.as_ptr(),
        )
    }
});

hcb1_abi_fn!(pub hle_create_palette(plpal: *const LogPaletteHeader) -> *mut c_void {
    if !is_valid_ptr(plpal) {
        return ptr::null_mut();
    }
    let hdr = unsafe { ptr::read_unaligned(plpal) };
    let n = hdr.pal_num_entries as usize;
    let base = unsafe { plpal.cast::<u8>().add(4).cast::<u32>() };
    let mut entries = Vec::with_capacity(n);
    for i in 0..n {
        entries.push(unsafe { ptr::read_unaligned(base.add(i)) });
    }
    let h = NEXT_PALETTE_HANDLE.fetch_add(1, Ordering::Relaxed);
    palette_entries()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(h, entries);
    h as *mut c_void
});

hcb1_abi_fn!(pub hle_select_palette(
    _hdc: *mut c_void,
    h_pal: *mut c_void,
    _b_force_bkgd: i32,
) -> *mut c_void {
    h_pal
});

hcb1_abi_fn!(pub hle_realize_palette(_hdc: *mut c_void) -> u32 { 0 });
hcb1_abi_fn!(pub hle_unrealize_object(_h: *mut c_void) -> i32 { 1 });
hcb1_abi_fn!(pub hle_update_colors(_hdc: *mut c_void) -> i32 { 1 });

hcb1_abi_fn!(pub hle_set_palette_entries(
    h_pal: *mut c_void,
    i_start: u32,
    c_entries: u32,
    p_pal_entries: *const u32,
) -> u32 {
    if h_pal.is_null() || (c_entries > 0 && !is_valid_ptr(p_pal_entries)) {
        return 0;
    }
    let mut guard = palette_entries()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(vec) = guard.get_mut(&(h_pal as usize)) else {
        return 0;
    };
    let start = i_start as usize;
    let mut written = 0u32;
    for i in 0..c_entries as usize {
        if start + i >= vec.len() {
            break;
        }
        vec[start + i] = unsafe { ptr::read_unaligned(p_pal_entries.add(i)) };
        written += 1;
    }
    written
});

hcb1_abi_fn!(pub hle_ext_text_out_a(
    hdc: *mut c_void,
    x: i32,
    y: i32,
    options: u32,
    lprect: *const gui_apps_ext::GuiRect,
    lp_string: *const u8,
    c: u32,
    lp_dx: *const i32,
) -> i32 {
    if hdc.is_null() || (c > 0 && !is_valid_ptr(lp_string)) {
        return 0;
    }
    let mut wide = Vec::with_capacity((c as usize).min(4096));
    for i in 0..(c as usize).min(4096) {
        let b = unsafe { ptr::read_unaligned(lp_string.add(i)) };
        wide.push(u16::from(b));
    }
    unsafe {
        gui_apps_ext::hle_ext_text_out_w(
            hdc,
            x,
            y,
            options,
            lprect,
            wide.as_ptr(),
            wide.len() as u32,
            lp_dx,
        )
    }
});

hcb1_abi_fn!(pub hle_text_out_a(
    hdc: *mut c_void,
    x: i32,
    y: i32,
    lp_string: *const u8,
    c: i32,
) -> i32 {
    if c < 0 {
        return 0;
    }
    unsafe {
        hle_ext_text_out_a(
            hdc,
            x,
            y,
            0,
            ptr::null(),
            lp_string,
            c as u32,
            ptr::null(),
        )
    }
});

hcb1_abi_fn!(pub hle_get_bk_mode(hdc: *mut c_void) -> i32 {
    if hdc.is_null() {
        TRANSPARENT_BK
    } else {
        super::godot_batch4::lookup_dc_bk_mode(hdc as usize)
    }
});

hcb1_abi_fn!(pub hle_get_text_metrics_a(_hdc: *mut c_void, lptm: *mut TextMetricA) -> i32 {
    if !is_valid_mut_ptr(lptm) {
        return 0;
    }
    let tm = TextMetricA {
        tm_height: DEFAULT_CHAR_HEIGHT_PX,
        tm_ascent: 13,
        tm_descent: 3,
        tm_internal_leading: 2,
        tm_external_leading: 0,
        tm_ave_char_width: DEFAULT_CHAR_WIDTH_PX,
        tm_max_char_width: DEFAULT_CHAR_WIDTH_PX,
        tm_weight: 400,
        tm_overhang: 0,
        tm_digitized_aspect_x: 96,
        tm_digitized_aspect_y: 96,
        tm_first_char: 32,
        tm_last_char: 255,
        tm_default_char: b'?',
        tm_break_char: b' ',
        tm_italic: 0,
        tm_underlined: 0,
        tm_struck_out: 0,
        tm_pitch_and_family: 0,
        tm_char_set: 0,
    };
    unsafe { ptr::write_unaligned(lptm, tm) };
    1
});

hcb1_abi_fn!(pub hle_get_outline_text_metrics_a(
    _hdc: *mut c_void,
    cj_copy: u32,
    potm: *mut u8,
) -> u32 {
    const OTM_MIN_SIZE: u32 = 212;
    if potm.is_null() || cj_copy == 0 {
        return OTM_MIN_SIZE;
    }
    if !is_valid_mut_ptr(potm) {
        return 0;
    }
    let n = (cj_copy as usize).min(OTM_MIN_SIZE as usize);
    unsafe { ptr::write_bytes(potm, 0, n) };
    if cj_copy >= 4 {
        unsafe { ptr::write_unaligned(potm.cast::<u32>(), OTM_MIN_SIZE) };
    }
    if cj_copy >= 4 + std::mem::size_of::<TextMetricA>() as u32 {
        unsafe { hle_get_text_metrics_a(ptr::null_mut(), potm.add(4).cast::<TextMetricA>()) };
    }
    n as u32
});

hcb1_abi_fn!(pub hle_get_char_width_32_a(
    _hdc: *mut c_void,
    i_first: u32,
    i_last: u32,
    lp_buffer: *mut i32,
) -> i32 {
    if !is_valid_mut_ptr(lp_buffer) || i_last < i_first {
        return 0;
    }
    let count = (i_last - i_first + 1).min(65536) as usize;
    for i in 0..count {
        unsafe { ptr::write_unaligned(lp_buffer.add(i), DEFAULT_CHAR_WIDTH_PX) };
    }
    1
});

hcb1_abi_fn!(pub hle_get_char_width_32_w(
    hdc: *mut c_void,
    i_first: u32,
    i_last: u32,
    lp_buffer: *mut i32,
) -> i32 {
    unsafe { hle_get_char_width_32_a(hdc, i_first, i_last, lp_buffer) }
});

hcb1_abi_fn!(pub hle_get_char_width_a(
    hdc: *mut c_void,
    i_first: u32,
    i_last: u32,
    lp_buffer: *mut i32,
) -> i32 {
    unsafe { hle_get_char_width_32_a(hdc, i_first, i_last, lp_buffer) }
});

hcb1_abi_fn!(pub hle_get_char_width_w(
    hdc: *mut c_void,
    i_first: u32,
    i_last: u32,
    lp_buffer: *mut i32,
) -> i32 {
    unsafe { hle_get_char_width_32_a(hdc, i_first, i_last, lp_buffer) }
});

hcb1_abi_fn!(pub hle_get_char_abc_widths_float_a(
    _hdc: *mut c_void,
    i_first: u32,
    i_last: u32,
    lp_abcf: *mut AbcFloat,
) -> i32 {
    if !is_valid_mut_ptr(lp_abcf) || i_last < i_first {
        return 0;
    }
    let count = (i_last - i_first + 1).min(65536) as usize;
    let abc = AbcFloat {
        abcf_a: 0.0,
        abcf_b: DEFAULT_CHAR_WIDTH_PX as f32,
        abcf_c: 0.0,
    };
    for i in 0..count {
        unsafe { ptr::write_unaligned(lp_abcf.add(i), abc) };
    }
    1
});

hcb1_abi_fn!(pub hle_get_character_placement_w(
    _hdc: *mut c_void,
    lp_string: *const u16,
    n_count: i32,
    n_mex_extent: i32,
    lp_results: *mut GcpResultsW,
    _dw_flags: u32,
) -> u32 {
    if !is_valid_ptr(lp_string) || n_count < 0 {
        return 0;
    }
    let mut fit = n_count;
    if n_mex_extent > 0 {
        fit = fit.min(n_mex_extent / DEFAULT_CHAR_WIDTH_PX);
    }
    let total_w = (fit * DEFAULT_CHAR_WIDTH_PX).max(0) as u32;
    if is_valid_mut_ptr(lp_results) {
        let mut res = unsafe { ptr::read_unaligned(lp_results) };
        let cap = (res.n_glyphs as usize).min(n_count as usize);
        for i in 0..cap {
            if is_valid_mut_ptr(res.lp_out_string) {
                let ch = unsafe { ptr::read_unaligned(lp_string.add(i)) };
                unsafe { ptr::write_unaligned(res.lp_out_string.add(i), ch) };
            }
            if is_valid_mut_ptr(res.lp_order) {
                unsafe { ptr::write_unaligned(res.lp_order.add(i), i as u32) };
            }
            if is_valid_mut_ptr(res.lp_dx) {
                unsafe { ptr::write_unaligned(res.lp_dx.add(i), DEFAULT_CHAR_WIDTH_PX) };
            }
            if is_valid_mut_ptr(res.lp_caret_pos) {
                unsafe {
                    ptr::write_unaligned(res.lp_caret_pos.add(i), (i as i32) * DEFAULT_CHAR_WIDTH_PX)
                };
            }
            if is_valid_mut_ptr(res.lp_glyphs) {
                let ch = unsafe { ptr::read_unaligned(lp_string.add(i)) };
                unsafe { ptr::write_unaligned(res.lp_glyphs.add(i), ch) };
            }
        }
        res.n_glyphs = cap as u32;
        res.n_max_fit = fit;
        unsafe { ptr::write_unaligned(lp_results, res) };
    }
    total_w | ((DEFAULT_CHAR_HEIGHT_PX as u32) << 16)
});

hcb1_abi_fn!(pub hle_get_text_extent_point_a(
    _hdc: *mut c_void,
    lp_string: *const u8,
    c: i32,
    lpsz: *mut WinSize,
) -> i32 {
    if !is_valid_mut_ptr(lpsz) || c < 0 || (c > 0 && !is_valid_ptr(lp_string)) {
        return 0;
    }
    let sz = WinSize {
        cx: c.saturating_mul(DEFAULT_CHAR_WIDTH_PX),
        cy: DEFAULT_CHAR_HEIGHT_PX,
    };
    unsafe { ptr::write_unaligned(lpsz, sz) };
    1
});

hcb1_abi_fn!(pub hle_get_text_extent_ex_point_a(
    hdc: *mut c_void,
    lp_string: *const u8,
    cch_string: i32,
    n_max_extent: i32,
    lpn_fit: *mut i32,
    lpn_dx: *mut i32,
    lp_size: *mut WinSize,
) -> i32 {
    if cch_string < 0 || (cch_string > 0 && !is_valid_ptr(lp_string)) {
        return 0;
    }
    if is_valid_mut_ptr(lpn_fit) {
        let fit = if n_max_extent > 0 {
            cch_string.min(n_max_extent / DEFAULT_CHAR_WIDTH_PX)
        } else {
            0
        };
        unsafe { ptr::write_unaligned(lpn_fit, fit) };
    }
    if is_valid_mut_ptr(lpn_dx) {
        for i in 0..cch_string as usize {
            unsafe {
                ptr::write_unaligned(lpn_dx.add(i), ((i as i32) + 1) * DEFAULT_CHAR_WIDTH_PX)
            };
        }
    }
    unsafe { hle_get_text_extent_point_a(hdc, lp_string, cch_string, lp_size) }
});

hcb1_abi_fn!(pub hle_intersect_clip_rect(
    hdc: *mut c_void,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
) -> i32 {
    if hdc.is_null() {
        return ERROR_RGN;
    }
    super::godot_batch4::intersect_dc_clip_rect(hdc as usize, left, top, right, bottom);
    SIMPLEREGION
});

hcb1_abi_fn!(pub hle_polyline(hdc: *mut c_void, apt: *const WinPoint, cpt: i32) -> i32 {
    if hdc.is_null() || cpt < 2 || !is_valid_ptr(apt) {
        return 0;
    }
    let key = hdc as usize;
    if let Some(pen) = super::godot_batch4::resolve_dc_pen(key) {
        let count = (cpt as usize).min(4096);
        let mut pts = Vec::with_capacity(count);
        for i in 0..count {
            let p = unsafe { ptr::read_unaligned(apt.add(i)) };
            pts.push((p.x, p.y));
        }
        let clip = super::godot_batch4::lookup_dc_clip_rect(key);
        super::gdi_raster::draw_polyline(
            super::gdi_framebuffer::GdiFramebufferStore::global(),
            key,
            &pts,
            pen,
            clip,
        );
    }
    1
});

hcb1_abi_fn!(pub hle_polygon(hdc: *mut c_void, apt: *const WinPoint, cpt: i32) -> i32 {
    if hdc.is_null() || cpt < 2 || !is_valid_ptr(apt) {
        return 0;
    }
    let key = hdc as usize;
    let brush = super::godot_batch4::resolve_dc_brush(key);
    let pen = super::godot_batch4::resolve_dc_pen(key);
    let store = super::gdi_framebuffer::GdiFramebufferStore::global();
    // Avoid expanding an already-allocated surface with uninitialized padding
    // when a polygon extends past the visible canvas edge without an explicit clip rect.
    let clip = super::godot_batch4::lookup_dc_clip_rect(key).or_else(|| {
        store
            .surface_size(key)
            .map(|(w, h)| [0, 0, w as i32, h as i32])
    });
    let count = (cpt as usize).min(4096);
    let mut pts = Vec::with_capacity(count);
    for i in 0..count {
        let p = unsafe { ptr::read_unaligned(apt.add(i)) };
        pts.push((p.x, p.y));
    }
    super::gdi_raster::draw_polygon(store, key, &pts, brush, pen, clip);
    1
});

hcb1_abi_fn!(pub hle_set_map_mode(_hdc: *mut c_void, i_mode: i32) -> i32 {
    CURRENT_MAP_MODE.swap(i_mode as usize, Ordering::Relaxed) as i32
});

hcb1_abi_fn!(pub hle_dp_to_lp(_hdc: *mut c_void, lppt: *mut WinPoint, c: i32) -> i32 {
    if c > 0 && !is_valid_mut_ptr(lppt) {
        return 0;
    }
    // In MM_TEXT (1:1 pixel mapping), device points equal logical points.
    1
});

hcb1_abi_fn!(pub hle_gdi_transparent_blt(
    hdc_dest: *mut c_void,
    _x_dest: i32,
    _y_dest: i32,
    w_dest: i32,
    h_dest: i32,
    hdc_src: *mut c_void,
    _x_src: i32,
    _y_src: i32,
    _w_src: i32,
    _h_src: i32,
    _cr_transparent: u32,
) -> i32 {
    if hdc_dest.is_null() || hdc_src.is_null() || w_dest < 0 || h_dest < 0 {
        return 0;
    }
    1
});

hcb1_abi_fn!(pub hle_get_nearest_color(hdc: *mut c_void, color: u32) -> u32 {
    if hdc.is_null() {
        return CLR_INVALID;
    }
    color & 0x00FF_FFFF
});

hcb1_abi_fn!(pub hle_translate_charset_info(
    lp_src: *const u32,
    lp_cs: *mut CharsetInfo,
    dw_flags: u32,
) -> i32 {
    if !is_valid_mut_ptr(lp_cs) {
        return 0;
    }
    // TCI_SRCCHARSET = 1, TCI_SRCCODEPAGE = 2, TCI_SRCFONTSIG = 3
    let raw = if dw_flags == 3 {
        if is_valid_ptr(lp_src) {
            unsafe { ptr::read_unaligned(lp_src) }
        } else {
            return 0;
        }
    } else {
        lp_src as usize as u32
    };
    let (charset, acp) = match dw_flags {
        1 => (raw, CP_ACP),
        2 => (0, raw),
        _ => (0, CP_ACP),
    };
    let info = CharsetInfo {
        ci_charset: charset,
        ci_acp: acp,
        fs_usb: [1, 0, 0, 0],
        fs_csb: [1, 0],
    };
    unsafe { ptr::write_unaligned(lp_cs, info) };
    1
});

hcb1_abi_fn!(pub hle_get_bitmap_bits(_hbm: *mut c_void, cb: i32, lpv_bits: *mut u8) -> i32 {
    if cb < 0 || !is_valid_mut_ptr(lpv_bits) {
        return 0;
    }
    unsafe { ptr::write_bytes(lpv_bits, 0, cb as usize) };
    cb
});

hcb1_abi_fn!(pub hle_create_pattern_brush(hbm: *mut c_void) -> *mut c_void {
    if hbm.is_null() {
        return ptr::null_mut();
    }
    NEXT_BRUSH_HANDLE.fetch_add(1, Ordering::Relaxed) as *mut c_void
});

hcb1_abi_fn!(pub hle_ext_create_pen(
    i_pen_style: u32,
    c_width: u32,
    plbrush: *const c_void,
    _c_style: u32,
    _pstyle: *const u32,
) -> *mut c_void {
    if !is_valid_ptr(plbrush) {
        return ptr::null_mut();
    }
    let lb_color = unsafe { ptr::read_unaligned(plbrush.cast::<u8>().add(4).cast::<u32>()) };
    let h = NEXT_PEN_HANDLE.fetch_add(1, Ordering::Relaxed);
    super::godot_batch4::register_pen_object(h, i_pen_style & 0x000F, c_width as i32, lb_color);
    h as *mut c_void
});

hcb1_abi_fn!(pub hle_gdi_alpha_blend(
    hdc_dest: *mut c_void,
    _x_dest: i32,
    _y_dest: i32,
    w_dest: i32,
    h_dest: i32,
    hdc_src: *mut c_void,
    _x_src: i32,
    _y_src: i32,
    w_src: i32,
    h_src: i32,
    _ftn: u32,
) -> i32 {
    if hdc_dest.is_null() || hdc_src.is_null() || w_dest < 0 || h_dest < 0 || w_src < 0 || h_src < 0 {
        return 0;
    }
    1
});

hcb1_abi_fn!(pub hle_get_text_extent_ex_point_w(
    _hdc: *mut c_void,
    lp_string: *const u16,
    cch_string: i32,
    n_max_extent: i32,
    lpn_fit: *mut i32,
    lpn_dx: *mut i32,
    lp_size: *mut WinSize,
) -> i32 {
    if cch_string < 0 || (cch_string > 0 && !is_valid_ptr(lp_string)) || !is_valid_mut_ptr(lp_size) {
        return 0;
    }
    if is_valid_mut_ptr(lpn_fit) {
        let fit = if n_max_extent > 0 {
            cch_string.min(n_max_extent / DEFAULT_CHAR_WIDTH_PX)
        } else {
            0
        };
        unsafe { ptr::write_unaligned(lpn_fit, fit) };
    }
    if is_valid_mut_ptr(lpn_dx) {
        for i in 0..cch_string as usize {
            unsafe {
                ptr::write_unaligned(lpn_dx.add(i), ((i as i32) + 1) * DEFAULT_CHAR_WIDTH_PX)
            };
        }
    }
    let sz = WinSize {
        cx: cch_string.saturating_mul(DEFAULT_CHAR_WIDTH_PX),
        cy: DEFAULT_CHAR_HEIGHT_PX,
    };
    unsafe { ptr::write_unaligned(lp_size, sz) };
    1
});

hcb1_abi_fn!(pub hle_imm_escape_w(
    _hkl: *mut c_void,
    _himc: *mut c_void,
    _u_escape: u32,
    _lp_data: *mut c_void,
) -> isize {
    0
});

// ---- 5. user32.dll ----

hcb1_abi_fn!(pub hle_append_menu_a(
    h_menu: *mut c_void,
    u_flags: u32,
    u_id_new_item: usize,
    lp_new_item: *const u8,
) -> i32 {
    if h_menu.is_null() {
        return 0;
    }
    let os = default_os_ext();
    if os.godot_user32_final_a_m.has_menu(h_menu as usize) {
        const MF_POPUP: u32 = 0x0010;
        const MF_BITMAP: u32 = 0x0004;
        const MF_OWNERDRAW: u32 = 0x0100;
        const MF_SEPARATOR: u32 = 0x0800;
        let mut info = super::godot_user32_final_a_m::MenuItemInfoW {
            f_mask: super::godot_user32_final_a_m::MIIM_FTYPE
                | super::godot_user32_final_a_m::MIIM_STATE,
            ..Default::default()
        };
        let mut wide_buf: Vec<u16>;
        if (u_flags & MF_SEPARATOR) != 0 {
            info.f_type |= super::godot_user32_final_a_m::MFT_SEPARATOR;
        } else if (u_flags & MF_BITMAP) != 0 {
            info.f_type |= super::godot_user32_final_a_m::MFT_BITMAP;
        } else if (u_flags & MF_OWNERDRAW) != 0 {
            info.f_type |= super::godot_user32_final_a_m::MFT_OWNERDRAW;
        } else {
            info.f_type |= super::godot_user32_final_a_m::MFT_STRING;
            if is_valid_ptr(lp_new_item) {
                if let Some(s) = unsafe { read_cstr_bounded(lp_new_item, 1024) } {
                    wide_buf = s.encode_utf16().chain(std::iter::once(0)).collect();
                    info.f_mask |= super::godot_user32_final_a_m::MIIM_STRING;
                    info.dw_type_data = wide_buf.as_mut_ptr();
                }
            }
        }
        if (u_flags & MF_POPUP) != 0 {
            info.f_mask |= super::godot_user32_final_a_m::MIIM_SUBMENU;
            info.h_sub_menu = u_id_new_item as *mut c_void;
        } else {
            info.f_mask |= super::godot_user32_final_a_m::MIIM_ID;
            info.w_id = u_id_new_item as u32;
        }
        return unsafe {
            os.godot_user32_final_a_m
                .insert_menu_item_w(h_menu, u32::MAX, 1, &info)
        };
    }
    1
});

hcb1_abi_fn!(pub hle_insert_menu_a(
    h_menu: *mut c_void,
    _u_position: u32,
    _u_flags: u32,
    _u_id_new_item: usize,
    _lp_new_item: *const u8,
) -> i32 {
    if h_menu.is_null() { 0 } else { 1 }
});

hcb1_abi_fn!(pub hle_insert_menu_item_a(
    h_menu: *mut c_void,
    _item: u32,
    _f_by_position: i32,
    lpmi: *const c_void,
) -> i32 {
    if h_menu.is_null() || !is_valid_ptr(lpmi) { 0 } else { 1 }
});

hcb1_abi_fn!(pub hle_get_menu_item_info_a(
    h_menu: *mut c_void,
    _item: u32,
    _f_by_position: i32,
    lpmii: *mut c_void,
) -> i32 {
    if h_menu.is_null() || !is_valid_mut_ptr(lpmii) {
        set_last_error(ERROR_INVALID_PARAMETER);
    }
    0
});

hcb1_abi_fn!(pub hle_get_menu_default_item(
    _h_menu: *mut c_void,
    _f_by_pos: u32,
    _gmdi_flags: u32,
) -> u32 {
    u32::MAX
});

hcb1_abi_fn!(pub hle_get_menu_state(_h_menu: *mut c_void, _u_id: u32, _u_flags: u32) -> u32 {
    0
});

hcb1_abi_fn!(pub hle_check_menu_radio_item(
    h_menu: *mut c_void,
    _first: u32,
    _last: u32,
    _check: u32,
    _flags: u32,
) -> i32 {
    if h_menu.is_null() { 0 } else { 1 }
});

hcb1_abi_fn!(pub hle_check_dlg_button(h_dlg: *mut c_void, id_button: i32, u_check: u32) -> i32 {
    if h_dlg.is_null() {
        return 0;
    }
    dlg_check_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((h_dlg as usize, id_button), u_check);
    1
});

hcb1_abi_fn!(pub hle_check_radio_button(
    h_dlg: *mut c_void,
    id_first: i32,
    id_last: i32,
    id_check: i32,
) -> i32 {
    if h_dlg.is_null() || id_last < id_first {
        return 0;
    }
    let mut guard = dlg_check_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for id in id_first..=id_last {
        guard.insert((h_dlg as usize, id), u32::from(id == id_check));
    }
    1
});

hcb1_abi_fn!(pub hle_is_dlg_button_checked(h_dlg: *mut c_void, id_button: i32) -> u32 {
    if h_dlg.is_null() {
        return 0;
    }
    dlg_check_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_dlg as usize, id_button))
        .copied()
        .unwrap_or(0)
});

hcb1_abi_fn!(pub hle_set_dlg_item_text_a(
    h_dlg: *mut c_void,
    id_dlg_item: i32,
    lp_string: *const u8,
) -> i32 {
    if h_dlg.is_null() {
        return 0;
    }
    let text = unsafe { read_cstr_bounded(lp_string, 4096) }.unwrap_or_default();
    dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((h_dlg as usize, id_dlg_item), text.clone());
    let child = default_os_ext()
        .godot_user32_final_a_m
        .get_dlg_item(h_dlg, id_dlg_item);
    if !child.is_null() {
        default_os_ext()
            .godot_user32_batch6
            .note_window_text(child as usize as u64, &text);
    }
    1
});

hcb1_abi_fn!(pub hle_set_dlg_item_text_w(
    h_dlg: *mut c_void,
    id_dlg_item: i32,
    lp_string: *const u16,
) -> i32 {
    if h_dlg.is_null() {
        return 0;
    }
    let text = unsafe { read_utf16_z(lp_string, 4096) }.unwrap_or_default();
    dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((h_dlg as usize, id_dlg_item), text.clone());
    let child = default_os_ext()
        .godot_user32_final_a_m
        .get_dlg_item(h_dlg, id_dlg_item);
    if !child.is_null() {
        default_os_ext()
            .godot_user32_batch6
            .note_window_text(child as usize as u64, &text);
    }
    1
});

hcb1_abi_fn!(pub hle_get_dlg_item_text_a(
    h_dlg: *mut c_void,
    id_dlg_item: i32,
    lp_string: *mut u8,
    cch_max: i32,
) -> u32 {
    if h_dlg.is_null() || !is_valid_mut_ptr(lp_string) || cch_max <= 0 {
        return 0;
    }
    let text = dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_dlg as usize, id_dlg_item))
        .cloned()
        .or_else(|| {
            let child = default_os_ext()
                .godot_user32_final_a_m
                .get_dlg_item(h_dlg, id_dlg_item);
            if child.is_null() {
                None
            } else {
                default_os_ext()
                    .godot_user32_batch6
                    .window_title(child as usize as u64)
            }
        })
        .unwrap_or_default();
    unsafe { write_cstr_buf(lp_string, cch_max as usize, &text) as u32 }
});

hcb1_abi_fn!(pub hle_get_dlg_item_text_w(
    h_dlg: *mut c_void,
    id_dlg_item: i32,
    lp_string: *mut u16,
    cch_max: i32,
) -> u32 {
    if h_dlg.is_null() || !is_valid_mut_ptr(lp_string) || cch_max <= 0 {
        return 0;
    }
    let text = dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_dlg as usize, id_dlg_item))
        .cloned()
        .or_else(|| {
            let child = default_os_ext()
                .godot_user32_final_a_m
                .get_dlg_item(h_dlg, id_dlg_item);
            if child.is_null() {
                None
            } else {
                default_os_ext()
                    .godot_user32_batch6
                    .window_title(child as usize as u64)
            }
        })
        .unwrap_or_default();
    let units: Vec<u16> = text.encode_utf16().collect();
    let copy_len = units.len().min((cch_max as usize).saturating_sub(1));
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), lp_string, copy_len);
        ptr::write_unaligned(lp_string.add(copy_len), 0);
    }
    copy_len as u32
});

hcb1_abi_fn!(pub hle_set_dlg_item_int(
    h_dlg: *mut c_void,
    id_dlg_item: i32,
    u_value: u32,
    b_signed: i32,
) -> i32 {
    if h_dlg.is_null() {
        return 0;
    }
    let text = if b_signed != 0 {
        format!("{}", u_value as i32)
    } else {
        format!("{u_value}")
    };
    dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert((h_dlg as usize, id_dlg_item), text);
    1
});

hcb1_abi_fn!(pub hle_get_dlg_item_int(
    h_dlg: *mut c_void,
    id_dlg_item: i32,
    lp_translated: *mut i32,
    b_signed: i32,
) -> u32 {
    if h_dlg.is_null() {
        if is_valid_mut_ptr(lp_translated) {
            unsafe { ptr::write_unaligned(lp_translated, 0) };
        }
        return 0;
    }
    let text = dlg_text_state()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&(h_dlg as usize, id_dlg_item))
        .cloned()
        .unwrap_or_default();
    let trimmed = text.trim();
    let parsed = if b_signed != 0 {
        trimmed.parse::<i32>().ok().map(|v| v as u32)
    } else {
        trimmed.parse::<u32>().ok()
    };
    match parsed {
        Some(v) => {
            if is_valid_mut_ptr(lp_translated) {
                unsafe { ptr::write_unaligned(lp_translated, 1) };
            }
            v
        }
        None => {
            if is_valid_mut_ptr(lp_translated) {
                unsafe { ptr::write_unaligned(lp_translated, 0) };
            }
            0
        }
    }
});

hcb1_abi_fn!(pub hle_send_dlg_item_message_a(
    h_dlg: *mut c_void,
    id_dlg_item: i32,
    msg: u32,
    w_param: usize,
    l_param: isize,
) -> isize {
    if h_dlg.is_null() {
        return 0;
    }
    let d = h_dlg as usize;
    match msg {
        0x000C => {
            // WM_SETTEXT
            let text = unsafe { read_cstr_bounded(l_param as *const u8, 4096) }.unwrap_or_default();
            dlg_text_state()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert((d, id_dlg_item), text);
            1
        }
        0x000D => {
            // WM_GETTEXT
            unsafe {
                hle_get_dlg_item_text_a(h_dlg, id_dlg_item, l_param as *mut u8, w_param as i32)
                    as isize
            }
        }
        0x000E => {
            // WM_GETTEXTLENGTH
            query_dlg_item_text(d, id_dlg_item).map_or(0, |s| s.len() as isize)
        }
        0x00F0 => {
            // BM_GETCHECK
            query_dlg_check_state(d, id_dlg_item) as isize
        }
        0x00F1 => {
            // BM_SETCHECK
            dlg_check_state()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert((d, id_dlg_item), w_param as u32);
            0
        }
        0x0143 | 0x0180 => {
            // CB_ADDSTRING | LB_ADDSTRING
            let text = unsafe { read_cstr_bounded(l_param as *const u8, 1024) }.unwrap_or_default();
            let mut lists = dlg_list_items()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let vec = lists.entry((d, id_dlg_item)).or_default();
            let idx = vec.len() as isize;
            vec.push(text);
            idx
        }
        0x0146 | 0x018B => {
            // CB_GETCOUNT | LB_GETCOUNT
            dlg_list_items()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&(d, id_dlg_item))
                .map_or(0, |v| v.len() as isize)
        }
        0x0147 | 0x0188 => {
            // CB_GETCURSEL | LB_GETCURSEL
            query_dlg_cur_sel(d, id_dlg_item) as isize
        }
        0x014E | 0x0186 => {
            // CB_SETCURSEL | LB_SETCURSEL
            dlg_cur_sel()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert((d, id_dlg_item), w_param as i32);
            w_param as isize
        }
        0x014B | 0x0184 => {
            // CB_RESETCONTENT | LB_RESETCONTENT
            dlg_list_items()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&(d, id_dlg_item));
            0
        }
        _ => 0,
    }
});

hcb1_abi_fn!(pub hle_send_dlg_item_message_w(
    h_dlg: *mut c_void,
    id_dlg_item: i32,
    msg: u32,
    w_param: usize,
    l_param: isize,
) -> isize {
    if h_dlg.is_null() {
        return 0;
    }
    let d = h_dlg as usize;
    match msg {
        0x000C => {
            let text = unsafe { read_utf16_z(l_param as *const u16, 4096) }.unwrap_or_default();
            dlg_text_state()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert((d, id_dlg_item), text);
            1
        }
        0x000D => unsafe {
            hle_get_dlg_item_text_w(h_dlg, id_dlg_item, l_param as *mut u16, w_param as i32)
                as isize
        },
        0x000E => {
            query_dlg_item_text(d, id_dlg_item).map_or(0, |s| s.encode_utf16().count() as isize)
        }
        0x00F0 => query_dlg_check_state(d, id_dlg_item) as isize,
        0x00F1 => {
            dlg_check_state()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert((d, id_dlg_item), w_param as u32);
            0
        }
        0x0143 | 0x0180 => {
            let text = unsafe { read_utf16_z(l_param as *const u16, 1024) }.unwrap_or_default();
            let mut lists = dlg_list_items()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let vec = lists.entry((d, id_dlg_item)).or_default();
            let idx = vec.len() as isize;
            vec.push(text);
            idx
        }
        0x0146 | 0x018B => dlg_list_items()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(d, id_dlg_item))
            .map_or(0, |v| v.len() as isize),
        0x0147 | 0x0188 => query_dlg_cur_sel(d, id_dlg_item) as isize,
        0x014E | 0x0186 => {
            dlg_cur_sel()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert((d, id_dlg_item), w_param as i32);
            w_param as isize
        }
        0x014B | 0x0184 => {
            dlg_list_items()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&(d, id_dlg_item));
            0
        }
        _ => 0,
    }
});

hcb1_abi_fn!(pub hle_get_window_text_a(
    h_wnd: *mut c_void,
    lp_string: *mut u8,
    n_max_count: i32,
) -> i32 {
    if h_wnd.is_null() || !is_valid_mut_ptr(lp_string) || n_max_count <= 0 {
        return 0;
    }
    let text = default_os_ext()
        .godot_user32_batch6
        .window_title(h_wnd as usize as u64)
        .unwrap_or_default();
    unsafe { write_cstr_buf(lp_string, n_max_count as usize, &text) as i32 }
});

hcb1_abi_fn!(pub hle_get_window_text_length_a(h_wnd: *mut c_void) -> i32 {
    if h_wnd.is_null() {
        return 0;
    }
    default_os_ext()
        .godot_user32_batch6
        .window_title(h_wnd as usize as u64)
        .map_or(0, |t| t.len() as i32)
});

hcb1_abi_fn!(pub hle_load_string_a(
    h_instance: *mut c_void,
    u_id: u32,
    lp_buffer: *mut u8,
    cch_buffer_max: i32,
) -> i32 {
    if !is_valid_mut_ptr(lp_buffer) || cch_buffer_max <= 0 {
        return 0;
    }
    let Some(text) = default_os_ext()
        .kernel32_rsrc
        .load_string_resource(h_instance as usize, u_id)
    else {
        unsafe { ptr::write_unaligned(lp_buffer, 0) };
        return 0;
    };
    unsafe { write_cstr_buf(lp_buffer, cch_buffer_max as usize, &text) as i32 }
});

hcb1_abi_fn!(pub hle_load_menu_a(
    h_instance: *mut c_void,
    lp_menu_name: *const u8,
) -> *mut c_void {
    let Some(res_name) = (unsafe { parse_res_id_a(lp_menu_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let Some(menu) = default_os_ext()
        .kernel32_rsrc
        .load_menu_template(h_instance as usize, &res_name)
    else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return ptr::null_mut();
    };
    let handle = NEXT_MENU_HANDLE.fetch_add(1, Ordering::Relaxed);
    loaded_menus()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, menu);
    set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

hcb1_abi_fn!(pub hle_load_menu_w(
    h_instance: *mut c_void,
    lp_menu_name: *const u16,
) -> *mut c_void {
    let Some(res_name) = (unsafe { parse_res_id_w(lp_menu_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let Some(menu) = default_os_ext()
        .kernel32_rsrc
        .load_menu_template(h_instance as usize, &res_name)
    else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return ptr::null_mut();
    };
    let handle = NEXT_MENU_HANDLE.fetch_add(1, Ordering::Relaxed);
    loaded_menus()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(handle, menu);
    set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

hcb1_abi_fn!(pub hle_create_dialog_param_a(
    h_instance: *mut c_void,
    lp_template_name: *const u8,
    h_wnd_parent: *mut c_void,
    lp_dialog_func: *const c_void,
    dw_init_param: isize,
) -> *mut c_void {
    let Some(res_name) = (unsafe { parse_res_id_a(lp_template_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    if let Some(hooks) = active_dialog_hooks() {
        return (hooks.create_dialog_param)(
            h_instance as usize,
            res_name,
            h_wnd_parent as usize,
            lp_dialog_func as usize,
            dw_init_param,
            false,
        ) as *mut c_void;
    }
    let Some(tpl) = default_os_ext()
        .kernel32_rsrc
        .load_dialog_template(h_instance as usize, &res_name)
    else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return ptr::null_mut();
    };
    let _ = tpl;
    ptr::null_mut()
});

hcb1_abi_fn!(pub hle_create_dialog_param_w(
    h_instance: *mut c_void,
    lp_template_name: *const u16,
    h_wnd_parent: *mut c_void,
    lp_dialog_func: *const c_void,
    dw_init_param: isize,
) -> *mut c_void {
    let Some(res_name) = (unsafe { parse_res_id_w(lp_template_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    if let Some(hooks) = active_dialog_hooks() {
        return (hooks.create_dialog_param)(
            h_instance as usize,
            res_name,
            h_wnd_parent as usize,
            lp_dialog_func as usize,
            dw_init_param,
            true,
        ) as *mut c_void;
    }
    let Some(tpl) = default_os_ext()
        .kernel32_rsrc
        .load_dialog_template(h_instance as usize, &res_name)
    else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return ptr::null_mut();
    };
    let _ = tpl;
    ptr::null_mut()
});

hcb1_abi_fn!(pub hle_dialog_box_param_a(
    h_instance: *mut c_void,
    lp_template_name: *const u8,
    h_wnd_parent: *mut c_void,
    lp_dialog_func: *const c_void,
    dw_init_param: isize,
) -> isize {
    let Some(res_name) = (unsafe { parse_res_id_a(lp_template_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return -1;
    };
    if let Some(hooks) = active_dialog_hooks() {
        return (hooks.dialog_box_param)(
            h_instance as usize,
            res_name,
            h_wnd_parent as usize,
            lp_dialog_func as usize,
            dw_init_param,
            false,
        );
    }
    let Some(tpl) = default_os_ext()
        .kernel32_rsrc
        .load_dialog_template(h_instance as usize, &res_name)
    else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return -1;
    };
    let _ = tpl;
    -1
});

hcb1_abi_fn!(pub hle_dialog_box_param_w(
    h_instance: *mut c_void,
    lp_template_name: *const u16,
    h_wnd_parent: *mut c_void,
    lp_dialog_func: *const c_void,
    dw_init_param: isize,
) -> isize {
    let Some(res_name) = (unsafe { parse_res_id_w(lp_template_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return -1;
    };
    if let Some(hooks) = active_dialog_hooks() {
        return (hooks.dialog_box_param)(
            h_instance as usize,
            res_name,
            h_wnd_parent as usize,
            lp_dialog_func as usize,
            dw_init_param,
            true,
        );
    }
    let Some(tpl) = default_os_ext()
        .kernel32_rsrc
        .load_dialog_template(h_instance as usize, &res_name)
    else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return -1;
    };
    let _ = tpl;
    -1
});

hcb1_abi_fn!(pub hle_def_dlg_proc_a(
    _h_dlg: *mut c_void,
    _msg: u32,
    _w_param: usize,
    _l_param: isize,
) -> isize {
    0
});

hcb1_abi_fn!(pub hle_is_dialog_message_a(_h_dlg: *mut c_void, _lp_msg: *const c_void) -> i32 { 0 });

hcb1_abi_fn!(pub hle_get_next_dlg_tab_item(
    _h_dlg: *mut c_void,
    _h_ctl: *mut c_void,
    _b_previous: i32,
) -> *mut c_void {
    ptr::null_mut()
});

hcb1_abi_fn!(pub hle_map_dialog_rect(_h_dlg: *mut c_void, lp_rect: *mut WinRect) -> i32 {
    if !is_valid_mut_ptr(lp_rect) {
        return 0;
    }
    let mut r = unsafe { ptr::read_unaligned(lp_rect) };
    // Standard 96-DPI dialog unit conversion (baseUnitX=8 => /4, baseUnitY=16 => /8).
    r.left = (r.left * DEFAULT_CHAR_WIDTH_PX) / 4;
    r.right = (r.right * DEFAULT_CHAR_WIDTH_PX) / 4;
    r.top = (r.top * DEFAULT_CHAR_HEIGHT_PX) / 8;
    r.bottom = (r.bottom * DEFAULT_CHAR_HEIGHT_PX) / 8;
    unsafe { ptr::write_unaligned(lp_rect, r) };
    1
});

hcb1_abi_fn!(pub hle_draw_edge(
    hdc: *mut c_void,
    qrc: *mut WinRect,
    edge: u32,
    grf_flags: u32,
) -> i32 {
    if hdc.is_null() || !is_valid_mut_ptr(qrc) {
        return 0;
    }
    let mut r = unsafe { ptr::read_unaligned(qrc) };
    super::gdi_raster::draw_edge(
        super::gdi_framebuffer::GdiFramebufferStore::global(),
        hdc as usize,
        r.left,
        r.top,
        r.right,
        r.bottom,
        edge,
        grf_flags,
    );
    if (grf_flags & super::gdi_raster::BF_ADJUST) != 0 {
        let inset = i32::from((edge & 0x03) != 0) + i32::from((edge & 0x0C) != 0);
        if (grf_flags & super::gdi_raster::BF_LEFT) != 0 {
            r.left = r.left.saturating_add(inset);
        }
        if (grf_flags & super::gdi_raster::BF_TOP) != 0 {
            r.top = r.top.saturating_add(inset);
        }
        if (grf_flags & super::gdi_raster::BF_RIGHT) != 0 {
            r.right = r.right.saturating_sub(inset);
        }
        if (grf_flags & super::gdi_raster::BF_BOTTOM) != 0 {
            r.bottom = r.bottom.saturating_sub(inset);
        }
        unsafe { ptr::write_unaligned(qrc, r) };
    }
    1
});

hcb1_abi_fn!(pub hle_draw_focus_rect(hdc: *mut c_void, lprc: *const WinRect) -> i32 {
    if hdc.is_null() || !is_valid_ptr(lprc) {
        return 0;
    }
    let r = unsafe { ptr::read_unaligned(lprc) };
    super::gdi_raster::draw_focus_rect(
        super::gdi_framebuffer::GdiFramebufferStore::global(),
        hdc as usize,
        r.left,
        r.top,
        r.right,
        r.bottom,
    );
    1
});

hcb1_abi_fn!(pub hle_draw_frame_control(
    hdc: *mut c_void,
    lprc: *mut WinRect,
    u_type: u32,
    u_state: u32,
) -> i32 {
    if hdc.is_null() || !is_valid_mut_ptr(lprc) {
        return 0;
    }
    let r = unsafe { ptr::read_unaligned(lprc) };
    super::gdi_raster::draw_frame_control(
        super::gdi_framebuffer::GdiFramebufferStore::global(),
        hdc as usize,
        r.left,
        r.top,
        r.right,
        r.bottom,
        u_type,
        u_state,
    );
    1
});

hcb1_abi_fn!(pub hle_load_accelerators_a(
    h_instance: *mut c_void,
    lp_table_name: *const u8,
) -> *mut c_void {
    let Some(res_name) = (unsafe { parse_res_id_a(lp_table_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let Some(handle) = load_accelerators_from_rsrc(h_instance as usize, &res_name) else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return ptr::null_mut();
    };
    set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

hcb1_abi_fn!(pub hle_load_accelerators_w(
    h_instance: *mut c_void,
    lp_table_name: *const u16,
) -> *mut c_void {
    let Some(res_name) = (unsafe { parse_res_id_w(lp_table_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return ptr::null_mut();
    };
    let Some(handle) = load_accelerators_from_rsrc(h_instance as usize, &res_name) else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return ptr::null_mut();
    };
    set_last_error(ERROR_SUCCESS);
    handle as *mut c_void
});

hcb1_abi_fn!(pub hle_load_image_a(
    _h_inst: *mut c_void,
    _name: *const u8,
    _typ: u32,
    _cx: i32,
    _cy: i32,
    _fu_load: u32,
) -> *mut c_void {
    ptr::null_mut()
});

hcb1_abi_fn!(pub hle_message_box_indirect_w(_lpmbp: *const c_void) -> i32 {
    // Return IDOK (1) without blocking unattended execution.
    1
});

hcb1_abi_fn!(pub hle_set_class_long_ptr_a(
    _h_wnd: *mut c_void,
    _n_index: i32,
    _dw_new_long: isize,
) -> isize {
    0
});

hcb1_abi_fn!(pub hle_set_scroll_info(
    h_wnd: *mut c_void,
    n_bar: i32,
    lpsi: *const ScrollInfo,
    _redraw: i32,
) -> i32 {
    if !is_valid_ptr(lpsi) {
        return 0;
    }
    let incoming = unsafe { ptr::read_unaligned(lpsi) };
    store_scroll_info(h_wnd as usize, n_bar, incoming)
});

hcb1_abi_fn!(pub hle_show_caret(_h_wnd: *mut c_void) -> i32 { 1 });

hcb1_abi_fn!(pub hle_tabbed_text_out_a(
    hdc: *mut c_void,
    x: i32,
    y: i32,
    lp_string: *const u8,
    ch_count: i32,
    _n_tab_positions: i32,
    _lpn_tab_stop_positions: *const i32,
    _n_tab_origin: i32,
) -> i32 {
    if hdc.is_null() || ch_count < 0 || (ch_count > 0 && !is_valid_ptr(lp_string)) {
        return 0;
    }
    if ch_count > 0 {
        let len = (ch_count as usize).min(4096);
        let bytes = unsafe { std::slice::from_raw_parts(lp_string, len) };
        let text = String::from_utf8_lossy(bytes);
        let (fg, bg, bk_opaque) = super::godot_batch4::lookup_dc_text_attrs(hdc as usize);
        super::gdi_raster::draw_text_at(
            super::gdi_framebuffer::GdiFramebufferStore::global(),
            hdc as usize,
            x,
            y,
            &text,
            fg,
            bg,
            bk_opaque,
            None,
            None,
        );
    }
    let w = ch_count.saturating_mul(DEFAULT_CHAR_WIDTH_PX);
    w | (DEFAULT_CHAR_HEIGHT_PX << 16)
});

hcb1_abi_fn!(pub hle_to_ascii_ex(
    u_virt_key: u32,
    _u_scan_code: u32,
    _lp_key_state: *const u8,
    lp_char: *mut u16,
    _u_flags: u32,
    _dwhkl: *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(lp_char) {
        return 0;
    }
    if (0x20..=0x7E).contains(&u_virt_key) {
        unsafe { ptr::write_unaligned(lp_char, u_virt_key as u16) };
        1
    } else {
        0
    }
});

hcb1_abi_fn!(pub hle_begin_defer_window_pos(n_num_windows: i32) -> *mut c_void {
    let hdwp = NEXT_DWP_HANDLE.fetch_add(1, Ordering::Relaxed);
    let cap = n_num_windows.clamp(0, 256) as usize;
    deferred_win_pos()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(hdwp, Vec::with_capacity(cap));
    hdwp as *mut c_void
});

hcb1_abi_fn!(pub hle_defer_window_pos(
    h_win_pos_info: *mut c_void,
    h_wnd: *mut c_void,
    h_wnd_insert_after: *mut c_void,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    u_flags: u32,
) -> *mut c_void {
    let hdwp = h_win_pos_info as usize;
    if hdwp != 0 && !h_wnd.is_null() {
        let mut map = deferred_win_pos()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ops = map.entry(hdwp).or_default();
        if ops.len() < 512 {
            ops.push(DeferredWindowPosOp {
                hwnd: h_wnd as usize,
                insert_after: h_wnd_insert_after as usize,
                x,
                y,
                cx,
                cy,
                flags: u_flags,
            });
        }
    }
    h_win_pos_info
});

hcb1_abi_fn!(pub hle_end_defer_window_pos(h_win_pos_info: *mut c_void) -> i32 {
    let hdwp = h_win_pos_info as usize;
    let Some(ops) = deferred_win_pos()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(&hdwp)
    else {
        return i32::from(hdwp != 0);
    };
    let hook = *ACTIVE_DEFER_POS_HOOK
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(apply) = hook {
        for op in ops {
            apply(op.hwnd, op.insert_after, op.x, op.y, op.cx, op.cy, op.flags);
        }
    }
    1
});

hcb1_abi_fn!(pub hle_get_class_info_w(
    h_instance: *mut c_void,
    lp_class_name: *const u16,
    lp_wnd_class: *mut u8,
) -> i32 {
    if lp_class_name.is_null() || !is_valid_mut_ptr(lp_wnd_class) {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Delegate to `GetClassInfoExW` so built-in/Common Controls and runtime-registered
    // classes resolve uniformly, then translate `WNDCLASSEXW` -> Win64 `WNDCLASSW`.
    if let Some(addr) = super::lookup_win64_os_export("user32.dll", "GetClassInfoExW") {
        let mut wcx = [0u8; 80]; // sizeof(WNDCLASSEXW) on Win64
        // cbSize = 80
        wcx[0..4].copy_from_slice(&80u32.to_le_bytes());
        #[cfg(target_arch = "x86_64")]
        let atom = {
            let f: unsafe extern "win64" fn(*mut c_void, *const u16, *mut u8) -> i32 =
                unsafe { std::mem::transmute(addr as usize) };
            unsafe { f(h_instance, lp_class_name, wcx.as_mut_ptr()) }
        };
        #[cfg(not(target_arch = "x86_64"))]
        let atom = {
            let f: unsafe extern "C" fn(*mut c_void, *const u16, *mut u8) -> i32 =
                unsafe { std::mem::transmute(addr as usize) };
            unsafe { f(h_instance, lp_class_name, wcx.as_mut_ptr()) }
        };
        if atom != 0 {
            let style = u32::from_le_bytes([wcx[4], wcx[5], wcx[6], wcx[7]]);
            unsafe {
                ptr::write_bytes(lp_wnd_class, 0, 72);
                ptr::write_unaligned(lp_wnd_class.cast::<u32>(), style);
                // Offsets 0x08..0x48 match identically between WNDCLASSEXW and WNDCLASSW on Win64.
                ptr::copy_nonoverlapping(wcx.as_ptr().add(8), lp_wnd_class.add(8), 64);
            }
            set_last_error(ERROR_SUCCESS);
            return atom;
        }
    }
    set_last_error(ERROR_FILE_NOT_FOUND);
    0
});

hcb1_abi_fn!(pub hle_win_help_w(
    _h_wnd_main: *mut c_void,
    _lpsz_help: *const u16,
    _u_command: u32,
    _dw_data: usize,
) -> i32 {
    1
});

hcb1_abi_fn!(pub hle_get_update_rgn(
    _h_wnd: *mut c_void,
    _h_rgn: *mut c_void,
    _b_erase: i32,
) -> i32 {
    // NULLREGION (1)
    1
});

hcb1_abi_fn!(pub hle_inflate_rect(lprc: *mut WinRect, dx: i32, dy: i32) -> i32 {
    if !is_valid_mut_ptr(lprc) {
        return 0;
    }
    let mut r = unsafe { ptr::read_unaligned(lprc) };
    r.left = r.left.saturating_sub(dx);
    r.top = r.top.saturating_sub(dy);
    r.right = r.right.saturating_add(dx);
    r.bottom = r.bottom.saturating_add(dy);
    unsafe { ptr::write_unaligned(lprc, r) };
    1
});

hcb1_abi_fn!(pub hle_notify_win_event(
    _event: u32,
    _hwnd: *mut c_void,
    _id_object: i32,
    _id_child: i32,
) -> () {});

// ---- 6. uxtheme.dll ----

hcb1_abi_fn!(pub hle_draw_theme_background(
    h_theme: *mut c_void,
    hdc: *mut c_void,
    _i_part_id: i32,
    _i_state_id: i32,
    p_rect: *const WinRect,
    _p_clip_rect: *const WinRect,
) -> i32 {
    if h_theme.is_null() || hdc.is_null() || !is_valid_ptr(p_rect) {
        return E_POINTER;
    }
    S_OK
});

hcb1_abi_fn!(pub hle_draw_theme_parent_background(
    h_wnd: *mut c_void,
    hdc: *mut c_void,
    _prc: *const WinRect,
) -> i32 {
    if h_wnd.is_null() || hdc.is_null() {
        return E_POINTER;
    }
    S_OK
});

hcb1_abi_fn!(pub hle_get_theme_background_content_rect(
    _h_theme: *mut c_void,
    _hdc: *mut c_void,
    _i_part_id: i32,
    _i_state_id: i32,
    p_bounding_rect: *const WinRect,
    p_content_rect: *mut WinRect,
) -> i32 {
    if !is_valid_ptr(p_bounding_rect) || !is_valid_mut_ptr(p_content_rect) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(p_content_rect, ptr::read_unaligned(p_bounding_rect)) };
    S_OK
});

// ---- 7. ucrtbase.dll (CRT string, float, locale, time helpers) ----

hcb1_abi_fn!(pub hle_strtok_s(
    str_ptr: *mut u8,
    delimiters: *const u8,
    context: *mut *mut u8,
) -> *mut u8 {
    if !is_valid_ptr(delimiters) || !is_valid_mut_ptr(context) {
        return ptr::null_mut();
    }
    let mut cur = if !str_ptr.is_null() {
        if !is_valid_mut_ptr(str_ptr) {
            return ptr::null_mut();
        }
        str_ptr
    } else {
        unsafe { ptr::read_unaligned(context) }
    };
    if !is_valid_mut_ptr(cur) {
        return ptr::null_mut();
    }
    let delim_str = unsafe { read_cstr_bounded(delimiters, 256) }.unwrap_or_default();
    let delim_bytes = delim_str.as_bytes();
    // Skip leading delimiters.
    loop {
        let b = unsafe { ptr::read_unaligned(cur) };
        if b == 0 {
            unsafe { ptr::write_unaligned(context, cur) };
            return ptr::null_mut();
        }
        if !delim_bytes.contains(&b) {
            break;
        }
        cur = unsafe { cur.add(1) };
    }
    let token_start = cur;
    loop {
        let b = unsafe { ptr::read_unaligned(cur) };
        if b == 0 {
            unsafe { ptr::write_unaligned(context, cur) };
            break;
        }
        if delim_bytes.contains(&b) {
            unsafe {
                ptr::write_unaligned(cur, 0);
                ptr::write_unaligned(context, cur.add(1));
            }
            break;
        }
        cur = unsafe { cur.add(1) };
    }
    token_start
});

hcb1_abi_fn!(pub hle_asctime(_tm_ptr: *const c_void) -> *const u8 {
    static DEFAULT_ASCTIME: &[u8] = b"Sun Dec 20 12:00:00 2026\n\0";
    DEFAULT_ASCTIME.as_ptr()
});

hcb1_abi_fn!(pub hle_ecvt_s(
    buffer: *mut u8,
    size_in_bytes: usize,
    value: f64,
    count: i32,
    dec: *mut i32,
    sign: *mut i32,
) -> i32 {
    if !is_valid_mut_ptr(buffer)
        || size_in_bytes == 0
        || !is_valid_mut_ptr(dec)
        || !is_valid_mut_ptr(sign)
    {
        return 22; // EINVAL
    }
    let is_neg = value.is_sign_negative() && value != 0.0;
    unsafe { ptr::write_unaligned(sign, i32::from(is_neg)) };
    let abs_v = value.abs();
    let prec = count.clamp(0, (size_in_bytes.saturating_sub(1)).min(64) as i32) as usize;
    if abs_v == 0.0 {
        let zeros = "0".repeat(prec);
        unsafe {
            ptr::write_unaligned(dec, 0);
            write_cstr_buf(buffer, size_in_bytes, &zeros);
        }
        return 0;
    }
    let exp = abs_v.log10().floor() as i32;
    let formatted = format!("{abs_v:.prec$e}", prec = prec.saturating_sub(1));
    let digits: String = formatted
        .split('e')
        .next()
        .unwrap_or("0")
        .chars()
        .filter(|c| c.is_ascii_digit())
        .take(prec)
        .collect();
    unsafe {
        ptr::write_unaligned(dec, exp + 1);
        write_cstr_buf(buffer, size_in_bytes, &digits);
    }
    0
});

fn format_crt_gcvt(value: f64, digits: i32) -> String {
    if value.is_nan() {
        return "1.#QNAN".to_string();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-1.#INF".to_string()
        } else {
            "1.#INF".to_string()
        };
    }
    let sig = digits.clamp(1, 32) as usize;
    let neg = value.is_sign_negative();
    let abs_v = value.abs();
    if abs_v == 0.0 {
        return if neg {
            "-0.".to_string()
        } else {
            "0.".to_string()
        };
    }
    let exp = abs_v.log10().floor() as i32;
    let sign_str = if neg { "-" } else { "" };
    if exp >= -4 && exp < sig as i32 {
        let frac = (sig as i32 - 1 - exp).max(0) as usize;
        let mut s = format!("{abs_v:.frac$}");
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
        } else {
            s.push('.');
        }
        format!("{sign_str}{s}")
    } else {
        let frac = sig.saturating_sub(1);
        let raw = format!("{abs_v:.frac$e}");
        let (mant_raw, exp_raw) = raw.split_once('e').unwrap_or(("0", "0"));
        let mut mant = mant_raw.to_string();
        if mant.contains('.') {
            while mant.ends_with('0') {
                mant.pop();
            }
            if mant.ends_with('.') {
                mant.pop();
            }
        }
        let exp_val: i32 = exp_raw.parse().unwrap_or(0);
        let exp_sign = if exp_val < 0 { '-' } else { '+' };
        let exp_abs = exp_val.unsigned_abs();
        if exp_abs >= 100 {
            format!("{sign_str}{mant}e{exp_sign}{exp_abs:03}")
        } else {
            format!("{sign_str}{mant}e{exp_sign}{exp_abs:02}")
        }
    }
}

hcb1_abi_fn!(pub hle_gcvt_s(
    buffer: *mut u8,
    size_in_bytes: usize,
    value: f64,
    digits: i32,
) -> i32 {
    if !is_valid_mut_ptr(buffer) || size_in_bytes == 0 || digits < 0 {
        return 22; // EINVAL
    }
    let text = format_crt_gcvt(value, digits);
    if text.len() >= size_in_bytes {
        unsafe { *buffer = 0 };
        return 34; // ERANGE
    }
    unsafe { write_cstr_buf(buffer, size_in_bytes, &text) };
    0
});

hcb1_abi_fn!(pub hle_gcvt(value: f64, digits: i32, buffer: *mut u8) -> *mut u8 {
    if !is_valid_mut_ptr(buffer) || digits < 0 {
        return ptr::null_mut();
    }
    let text = format_crt_gcvt(value, digits);
    unsafe { write_cstr_buf(buffer, 349, &text) };
    buffer
});

hcb1_abi_fn!(pub hle_lc_collate_cp_func() -> u32 { CP_ACP });

hcb1_abi_fn!(pub hle_lc_locale_name_func() -> *const *const u16 {
    static EN_US: [u16; 6] = [b'e' as u16, b'n' as u16, b'-' as u16, b'U' as u16, b'S' as u16, 0];
    static LOCALE_NAMES: OnceLock<[usize; 6]> = OnceLock::new();
    let arr = LOCALE_NAMES.get_or_init(|| [EN_US.as_ptr() as usize; 6]);
    arr.as_ptr().cast::<*const u16>()
});

hcb1_abi_fn!(pub hle_finite(x: f64) -> i32 { i32::from(x.is_finite()) });
hcb1_abi_fn!(pub hle_isnan(x: f64) -> i32 { i32::from(x.is_nan()) });

hcb1_abi_fn!(pub hle_mbsnbcmp(s1: *const u8, s2: *const u8, max_count: usize) -> i32 {
    if max_count == 0 {
        return 0;
    }
    if !is_valid_ptr(s1) || !is_valid_ptr(s2) {
        return 0;
    }
    for i in 0..max_count {
        let a = unsafe { ptr::read_unaligned(s1.add(i)) };
        let b = unsafe { ptr::read_unaligned(s2.add(i)) };
        if a != b {
            return i32::from(a) - i32::from(b);
        }
        if a == 0 {
            return 0;
        }
    }
    0
});

// ---- 8. msvcp140_atomic_wait.dll (C++20 std::atomic::wait/notify ABI) ----

hcb1_abi_fn!(pub hle_std_atomic_wait_direct(
    storage: *const u8,
    comparand: *const u8,
    size: usize,
    timeout_ms: u32,
) -> i32 {
    if !is_valid_ptr(storage) || !is_valid_ptr(comparand) || size == 0 || size > 16 {
        return 0;
    }
    let matches = |a: *const u8, b: *const u8, n: usize| unsafe {
        std::slice::from_raw_parts(a, n) == std::slice::from_raw_parts(b, n)
    };
    if !matches(storage, comparand, size) {
        return 1;
    }
    let (mu, cv) = atomic_wait_lock();
    let guard = mu
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let epoch = *guard;
    let wait_dur = if timeout_ms == u32::MAX {
        Duration::from_millis(50)
    } else {
        Duration::from_millis(u64::from(timeout_ms))
    };
    let _ = cv.wait_timeout_while(guard, wait_dur, |g| {
        *g == epoch && matches(storage, comparand, size)
    });
    1
});

hcb1_abi_fn!(pub hle_std_atomic_notify_one_direct(_storage: *const u8) -> () {
    let (mu, cv) = atomic_wait_lock();
    let mut guard = mu
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = guard.wrapping_add(1);
    LAST_ATOMIC_NOTIFY_COUNT.fetch_add(1, Ordering::Relaxed);
    cv.notify_all();
});

hcb1_abi_fn!(pub hle_std_atomic_notify_all_direct(_storage: *const u8) -> () {
    unsafe { hle_std_atomic_notify_one_direct(_storage) };
});

// ---- Classification & Export Lookup ----

pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    let addr: usize = match (canonical.as_str(), sym_name) {
        // advapi32.dll
        ("advapi32.dll", "RegOpenKeyA") => hle_reg_open_key_a as *const () as usize,
        ("advapi32.dll", "RegDeleteKeyA") => hle_reg_delete_key_a as *const () as usize,
        ("advapi32.dll", "RegEnumKeyA") => hle_reg_enum_key_a as *const () as usize,
        // kernel32.dll / kernelbase.dll
        ("kernel32.dll" | "kernelbase.dll", "GlobalMemoryStatus") => {
            hle_global_memory_status as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "SetLocalTime") => {
            hle_set_local_time as *const () as usize
        }
        ("kernel32.dll" | "kernelbase.dll", "CreateTimerQueue") => {
            hle_create_timer_queue as *const () as usize
        }
        // shell32.dll
        ("shell32.dll", "Shell_NotifyIconA") => hle_shell_notify_icon_a as *const () as usize,
        ("shell32.dll", "SHGetMalloc") => hle_sh_get_malloc as *const () as usize,
        // gdi32.dll
        ("gdi32.dll", "CreateFontA") => hle_create_font_a as *const () as usize,
        ("gdi32.dll", "CreateFontIndirectA") => hle_create_font_indirect_a as *const () as usize,
        ("gdi32.dll", "CreatePalette") => hle_create_palette as *const () as usize,
        ("gdi32.dll", "SelectPalette") => hle_select_palette as *const () as usize,
        ("gdi32.dll", "RealizePalette") => hle_realize_palette as *const () as usize,
        ("gdi32.dll", "UnrealizeObject") => hle_unrealize_object as *const () as usize,
        ("gdi32.dll", "UpdateColors") => hle_update_colors as *const () as usize,
        ("gdi32.dll", "SetPaletteEntries") => hle_set_palette_entries as *const () as usize,
        ("gdi32.dll", "ExtTextOutA") => hle_ext_text_out_a as *const () as usize,
        ("gdi32.dll", "TextOutA") => hle_text_out_a as *const () as usize,
        ("gdi32.dll", "GetBkMode") => hle_get_bk_mode as *const () as usize,
        ("gdi32.dll", "GetTextMetricsA") => hle_get_text_metrics_a as *const () as usize,
        ("gdi32.dll", "GetOutlineTextMetricsA") => {
            hle_get_outline_text_metrics_a as *const () as usize
        }
        ("gdi32.dll", "GetCharWidth32A") => hle_get_char_width_32_a as *const () as usize,
        ("gdi32.dll", "GetCharWidth32W") => hle_get_char_width_32_w as *const () as usize,
        ("gdi32.dll", "GetCharWidthA") => hle_get_char_width_a as *const () as usize,
        ("gdi32.dll", "GetCharWidthW") => hle_get_char_width_w as *const () as usize,
        ("gdi32.dll", "GetCharABCWidthsFloatA") => {
            hle_get_char_abc_widths_float_a as *const () as usize
        }
        ("gdi32.dll", "GetCharacterPlacementW") => {
            hle_get_character_placement_w as *const () as usize
        }
        ("gdi32.dll", "GetTextExtentPointA") => hle_get_text_extent_point_a as *const () as usize,
        ("gdi32.dll", "GetTextExtentExPointA") => {
            hle_get_text_extent_ex_point_a as *const () as usize
        }
        ("gdi32.dll", "IntersectClipRect") => hle_intersect_clip_rect as *const () as usize,
        ("gdi32.dll", "Polyline") => hle_polyline as *const () as usize,
        ("gdi32.dll", "Polygon") => hle_polygon as *const () as usize,
        ("gdi32.dll", "SetMapMode") => hle_set_map_mode as *const () as usize,
        ("gdi32.dll", "DPtoLP") => hle_dp_to_lp as *const () as usize,
        ("gdi32.dll", "GdiTransparentBlt") => hle_gdi_transparent_blt as *const () as usize,
        ("gdi32.dll", "GetNearestColor") => hle_get_nearest_color as *const () as usize,
        ("gdi32.dll", "TranslateCharsetInfo") => hle_translate_charset_info as *const () as usize,
        ("gdi32.dll", "GetBitmapBits") => hle_get_bitmap_bits as *const () as usize,
        ("gdi32.dll", "CreatePatternBrush") => hle_create_pattern_brush as *const () as usize,
        ("gdi32.dll", "ExtCreatePen") => hle_ext_create_pen as *const () as usize,
        ("gdi32.dll", "GdiAlphaBlend") => hle_gdi_alpha_blend as *const () as usize,
        ("gdi32.dll", "GetTextExtentExPointW") => {
            hle_get_text_extent_ex_point_w as *const () as usize
        }
        // imm32.dll
        ("imm32.dll", "ImmEscapeW") => hle_imm_escape_w as *const () as usize,
        // user32.dll
        ("user32.dll", "AppendMenuA") => hle_append_menu_a as *const () as usize,
        ("user32.dll", "InsertMenuA") => hle_insert_menu_a as *const () as usize,
        ("user32.dll", "InsertMenuItemA") => hle_insert_menu_item_a as *const () as usize,
        ("user32.dll", "GetMenuItemInfoA") => hle_get_menu_item_info_a as *const () as usize,
        ("user32.dll", "GetMenuDefaultItem") => hle_get_menu_default_item as *const () as usize,
        ("user32.dll", "GetMenuState") => hle_get_menu_state as *const () as usize,
        ("user32.dll", "CheckMenuRadioItem") => hle_check_menu_radio_item as *const () as usize,
        ("user32.dll", "CheckDlgButton") => hle_check_dlg_button as *const () as usize,
        ("user32.dll", "CheckRadioButton") => hle_check_radio_button as *const () as usize,
        ("user32.dll", "IsDlgButtonChecked") => hle_is_dlg_button_checked as *const () as usize,
        ("user32.dll", "SetDlgItemTextA") => hle_set_dlg_item_text_a as *const () as usize,
        ("user32.dll", "SetDlgItemTextW") => hle_set_dlg_item_text_w as *const () as usize,
        ("user32.dll", "GetDlgItemTextA") => hle_get_dlg_item_text_a as *const () as usize,
        ("user32.dll", "GetDlgItemTextW") => hle_get_dlg_item_text_w as *const () as usize,
        ("user32.dll", "LoadStringA") => hle_load_string_a as *const () as usize,
        ("user32.dll", "LoadMenuA") => hle_load_menu_a as *const () as usize,
        ("user32.dll", "LoadMenuW") => hle_load_menu_w as *const () as usize,
        ("user32.dll", "SetDlgItemInt") => hle_set_dlg_item_int as *const () as usize,
        ("user32.dll", "GetDlgItemInt") => hle_get_dlg_item_int as *const () as usize,
        ("user32.dll", "SendDlgItemMessageA") => hle_send_dlg_item_message_a as *const () as usize,
        ("user32.dll", "SendDlgItemMessageW") => hle_send_dlg_item_message_w as *const () as usize,
        ("user32.dll", "GetWindowTextA") => hle_get_window_text_a as *const () as usize,
        ("user32.dll", "GetWindowTextLengthA") => {
            hle_get_window_text_length_a as *const () as usize
        }
        ("user32.dll", "CreateDialogParamA") => hle_create_dialog_param_a as *const () as usize,
        ("user32.dll", "CreateDialogParamW") => hle_create_dialog_param_w as *const () as usize,
        ("user32.dll", "DialogBoxParamA") => hle_dialog_box_param_a as *const () as usize,
        ("user32.dll", "DialogBoxParamW") => hle_dialog_box_param_w as *const () as usize,
        ("user32.dll", "DefDlgProcA") => hle_def_dlg_proc_a as *const () as usize,
        ("user32.dll", "IsDialogMessageA") => hle_is_dialog_message_a as *const () as usize,
        ("user32.dll", "GetNextDlgTabItem") => hle_get_next_dlg_tab_item as *const () as usize,
        ("user32.dll", "MapDialogRect") => hle_map_dialog_rect as *const () as usize,
        ("user32.dll", "DrawEdge") => hle_draw_edge as *const () as usize,
        ("user32.dll", "DrawFocusRect") => hle_draw_focus_rect as *const () as usize,
        ("user32.dll", "DrawFrameControl") => hle_draw_frame_control as *const () as usize,
        ("user32.dll", "LoadAcceleratorsA") => hle_load_accelerators_a as *const () as usize,
        ("user32.dll", "LoadAcceleratorsW") => hle_load_accelerators_w as *const () as usize,
        ("user32.dll", "LoadImageA") => hle_load_image_a as *const () as usize,
        ("user32.dll", "MessageBoxIndirectW") => hle_message_box_indirect_w as *const () as usize,
        ("user32.dll", "SetClassLongPtrA") => hle_set_class_long_ptr_a as *const () as usize,
        ("user32.dll", "SetScrollInfo") => hle_set_scroll_info as *const () as usize,
        ("user32.dll", "ShowCaret") => hle_show_caret as *const () as usize,
        ("user32.dll", "TabbedTextOutA") => hle_tabbed_text_out_a as *const () as usize,
        ("user32.dll", "ToAsciiEx") => hle_to_ascii_ex as *const () as usize,
        ("user32.dll", "BeginDeferWindowPos") => hle_begin_defer_window_pos as *const () as usize,
        ("user32.dll", "DeferWindowPos") => hle_defer_window_pos as *const () as usize,
        ("user32.dll", "EndDeferWindowPos") => hle_end_defer_window_pos as *const () as usize,
        ("user32.dll", "GetClassInfoW") => hle_get_class_info_w as *const () as usize,
        ("user32.dll", "WinHelpW") => hle_win_help_w as *const () as usize,
        ("user32.dll", "GetUpdateRgn") => hle_get_update_rgn as *const () as usize,
        ("user32.dll", "InflateRect") => hle_inflate_rect as *const () as usize,
        ("user32.dll", "NotifyWinEvent") => hle_notify_win_event as *const () as usize,
        // uxtheme.dll
        ("uxtheme.dll", "DrawThemeBackground") => hle_draw_theme_background as *const () as usize,
        ("uxtheme.dll", "DrawThemeParentBackground") => {
            hle_draw_theme_parent_background as *const () as usize
        }
        ("uxtheme.dll", "GetThemeBackgroundContentRect") => {
            hle_get_theme_background_content_rect as *const () as usize
        }
        // ucrtbase.dll / msvcrt.dll
        ("ucrtbase.dll" | "msvcrt.dll", "strtok_s") => hle_strtok_s as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "asctime") => hle_asctime as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_ecvt_s") => hle_ecvt_s as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_gcvt") => hle_gcvt as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_gcvt_s") => hle_gcvt_s as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "___lc_collate_cp_func") => {
            hle_lc_collate_cp_func as *const () as usize
        }
        ("ucrtbase.dll" | "msvcrt.dll", "___lc_locale_name_func") => {
            hle_lc_locale_name_func as *const () as usize
        }
        ("ucrtbase.dll" | "msvcrt.dll", "_finite") => hle_finite as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_isnan") => hle_isnan as *const () as usize,
        ("ucrtbase.dll" | "msvcrt.dll", "_mbsnbcmp") => hle_mbsnbcmp as *const () as usize,
        // msvcp140_atomic_wait.dll
        ("msvcp140_atomic_wait.dll", "__std_atomic_wait_direct") => {
            hle_std_atomic_wait_direct as *const () as usize
        }
        ("msvcp140_atomic_wait.dll", "__std_atomic_notify_one_direct") => {
            hle_std_atomic_notify_one_direct as *const () as usize
        }
        ("msvcp140_atomic_wait.dll", "__std_atomic_notify_all_direct") => {
            hle_std_atomic_notify_all_direct as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_and_lookup_cover_expected_exports() {
        let samples = [
            ("advapi32.dll", "RegOpenKeyA"),
            ("kernel32.dll", "GlobalMemoryStatus"),
            ("kernel32.dll", "SetLocalTime"),
            ("shell32.dll", "SHGetMalloc"),
            ("gdi32.dll", "CreateFontA"),
            ("gdi32.dll", "GetTextExtentPointA"),
            ("user32.dll", "AppendMenuA"),
            ("user32.dll", "MapDialogRect"),
            ("uxtheme.dll", "DrawThemeBackground"),
            ("ucrtbase.dll", "strtok_s"),
            ("ucrtbase.dll", "_ecvt_s"),
            ("ucrtbase.dll", "_gcvt"),
            ("ucrtbase.dll", "_gcvt_s"),
            ("api-ms-win-crt-convert-l1-1-0.dll", "_gcvt"),
            ("api-ms-win-crt-convert-l1-1-0.dll", "_gcvt_s"),
            ("msvcp140_atomic_wait.dll", "__std_atomic_wait_direct"),
        ];
        for (dll, sym) in samples {
            assert_eq!(
                classify_export(dll, sym),
                Some(ImportResolution::HleImplemented)
            );
            assert!(lookup_export(dll, sym).is_some());
        }
        assert!(lookup_export("kernel32.dll", "DefinitelyMissingExport").is_none());
    }

    #[test]
    fn strtok_s_splits_tokens_in_place() {
        let mut buf = *b"alpha,beta;gamma\0";
        let delim = b",;\0";
        let mut ctx: *mut u8 = ptr::null_mut();
        unsafe {
            let t1 = hle_strtok_s(buf.as_mut_ptr(), delim.as_ptr(), &mut ctx);
            assert_eq!(read_cstr_bounded(t1, 32).as_deref(), Some("alpha"));
            let t2 = hle_strtok_s(ptr::null_mut(), delim.as_ptr(), &mut ctx);
            assert_eq!(read_cstr_bounded(t2, 32).as_deref(), Some("beta"));
            let t3 = hle_strtok_s(ptr::null_mut(), delim.as_ptr(), &mut ctx);
            assert_eq!(read_cstr_bounded(t3, 32).as_deref(), Some("gamma"));
            let t4 = hle_strtok_s(ptr::null_mut(), delim.as_ptr(), &mut ctx);
            assert!(t4.is_null());
        }
    }

    #[test]
    fn ecvt_s_and_float_helpers_work() {
        let mut buf = [0u8; 32];
        let mut dec = 0i32;
        let mut sign = 0i32;
        unsafe {
            assert_eq!(
                hle_ecvt_s(buf.as_mut_ptr(), buf.len(), -12.34, 4, &mut dec, &mut sign),
                0
            );
            assert_eq!(sign, 1);
            assert_eq!(dec, 2);
            assert_eq!(read_cstr_bounded(buf.as_ptr(), 32).as_deref(), Some("1234"));
            assert_eq!(hle_finite(1.0), 1);
            assert_eq!(hle_finite(f64::INFINITY), 0);
            assert_eq!(hle_isnan(f64::NAN), 1);
            assert_eq!(hle_isnan(3.5), 0);
        }
    }

    #[test]
    fn entry523_gcvt_and_gcvt_s_format_values() {
        let mut buf = [0u8; 64];
        unsafe {
            let ret = hle_gcvt(12.345, 4, buf.as_mut_ptr());
            assert_eq!(ret, buf.as_mut_ptr());
            assert_eq!(
                read_cstr_bounded(buf.as_ptr(), 64).as_deref(),
                Some("12.35")
            );

            assert_eq!(hle_gcvt_s(buf.as_mut_ptr(), buf.len(), 0.0, 4), 0);
            assert_eq!(read_cstr_bounded(buf.as_ptr(), 64).as_deref(), Some("0."));

            assert_eq!(hle_gcvt_s(buf.as_mut_ptr(), buf.len(), -12345.0, 3), 0);
            assert_eq!(
                read_cstr_bounded(buf.as_ptr(), 64).as_deref(),
                Some("-1.23e+04")
            );

            assert_eq!(hle_gcvt_s(buf.as_mut_ptr(), buf.len(), 42.0, 4), 0);
            assert_eq!(read_cstr_bounded(buf.as_ptr(), 64).as_deref(), Some("42."));

            assert_eq!(hle_gcvt_s(buf.as_mut_ptr(), 3, 12345.0, 4), 34);
            assert_eq!(hle_gcvt_s(ptr::null_mut(), 16, 1.0, 4), 22);
            assert!(hle_gcvt(1.0, -1, buf.as_mut_ptr()).is_null());
        }
    }

    #[test]
    fn mbsnbcmp_and_dialog_state_roundtrip() {
        let a = b"abcXYZ\0";
        let b = b"abc123\0";
        unsafe {
            assert_eq!(hle_mbsnbcmp(a.as_ptr(), b.as_ptr(), 3), 0);
            assert!(hle_mbsnbcmp(a.as_ptr(), b.as_ptr(), 4) > 0);
        }
        let dlg = 0x5555_0001usize as *mut c_void;
        unsafe {
            assert_eq!(hle_check_radio_button(dlg, 10, 12, 11), 1);
            assert_eq!(hle_is_dlg_button_checked(dlg, 10), 0);
            assert_eq!(hle_is_dlg_button_checked(dlg, 11), 1);
            assert_eq!(hle_set_dlg_item_int(dlg, 20, 42, 0), 1);
            let mut ok = 0i32;
            assert_eq!(hle_get_dlg_item_int(dlg, 20, &mut ok, 0), 42);
            assert_eq!(ok, 1);
        }
    }

    #[test]
    fn gdi_metrics_map_dialog_rect_and_atomic_notify() {
        let mut sz = WinSize::default();
        let mut r = WinRect {
            left: 4,
            top: 8,
            right: 40,
            bottom: 24,
        };
        unsafe {
            assert_eq!(
                hle_get_text_extent_point_a(ptr::null_mut(), b"hello".as_ptr(), 5, &mut sz),
                1
            );
            assert_eq!(sz.cx, 40);
            assert_eq!(sz.cy, 16);
            assert_eq!(hle_map_dialog_rect(ptr::null_mut(), &mut r), 1);
            assert_eq!((r.left, r.top, r.right, r.bottom), (8, 16, 80, 48));
            assert_eq!(hle_inflate_rect(&mut r, 2, 4), 1);
            assert_eq!((r.left, r.top, r.right, r.bottom), (6, 12, 82, 52));
            assert!(!hle_create_timer_queue().is_null());
            assert_eq!(hle_set_local_time(ptr::null()), 1);
            let before = LAST_ATOMIC_NOTIFY_COUNT.load(Ordering::Relaxed);
            hle_std_atomic_notify_all_direct(ptr::null());
            assert!(LAST_ATOMIC_NOTIFY_COUNT.load(Ordering::Relaxed) > before);
            let mut ms = std::mem::zeroed::<MemoryStatus>();
            hle_global_memory_status(&mut ms);
            assert!(ms.dw_total_phys > 0);
        }
    }

    #[test]
    fn resource_decoders_wire_load_string_menu_icon_and_dlg_messages() {
        use super::super::gui_apps_batch2::hle_load_string_w;
        use super::super::kernel32_rsrc::{ResourceDirectory, ResourceDirectoryItem};
        use al_loader::resources::{LANG_NEUTRAL, RT_GROUP_ICON, RT_ICON, RT_MENU, RT_STRING};

        // Build RT_STRING block #1 (IDs 0..=15), putting "Hello PuTTY" at index 5 (uID = 5).
        let mut str_block = Vec::new();
        for i in 0..16 {
            if i == 5 {
                let text: Vec<u16> = "Hello PuTTY".encode_utf16().collect();
                str_block.extend_from_slice(&(text.len() as u16).to_le_bytes());
                for u in text {
                    str_block.extend_from_slice(&u.to_le_bytes());
                }
            } else {
                str_block.extend_from_slice(&0u16.to_le_bytes());
            }
        }

        // Build standard RT_MENU with one item ("&File", id=101, MF_END).
        let mut menu_buf = Vec::new();
        menu_buf.extend_from_slice(&0u16.to_le_bytes()); // version=0
        menu_buf.extend_from_slice(&0u16.to_le_bytes()); // offset=0
        menu_buf.extend_from_slice(&0x0080u16.to_le_bytes()); // MF_END
        menu_buf.extend_from_slice(&101u16.to_le_bytes()); // menu ID
        for u in "&File".encode_utf16().chain(std::iter::once(0u16)) {
            menu_buf.extend_from_slice(&u.to_le_bytes());
        }

        // Build RT_GROUP_ICON pointing at RT_ICON #7 (32x32 PNG icon).
        let mut grp_icon = Vec::new();
        grp_icon.extend_from_slice(&0u16.to_le_bytes()); // reserved
        grp_icon.extend_from_slice(&1u16.to_le_bytes()); // type = icon
        grp_icon.extend_from_slice(&1u16.to_le_bytes()); // count = 1
        grp_icon.extend_from_slice(&[32, 32, 0, 0]); // w, h, colors, res
        grp_icon.extend_from_slice(&1u16.to_le_bytes()); // planes
        grp_icon.extend_from_slice(&32u16.to_le_bytes()); // bpp
        grp_icon.extend_from_slice(&24u32.to_le_bytes()); // bytes_in_res
        grp_icon.extend_from_slice(&7u16.to_le_bytes()); // icon_id

        // Minimal PNG header payload (24 bytes: 8-byte sig + IHDR len/type/w/h).
        let mut png_icon = Vec::new();
        png_icon.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        png_icon.extend_from_slice(&13u32.to_be_bytes());
        png_icon.extend_from_slice(b"IHDR");
        png_icon.extend_from_slice(&32u32.to_be_bytes());
        png_icon.extend_from_slice(&32u32.to_be_bytes());

        let hmod = 0x5555_3780usize;
        let dir = ResourceDirectory::from_entries(vec![
            ResourceDirectoryItem {
                res_type: ResourceId::Id(RT_STRING),
                res_name: ResourceId::Id(1),
                language: LANG_NEUTRAL,
                code_page: 0,
                data: str_block,
            },
            ResourceDirectoryItem {
                res_type: ResourceId::Id(RT_MENU),
                res_name: ResourceId::Id(20),
                language: LANG_NEUTRAL,
                code_page: 0,
                data: menu_buf,
            },
            ResourceDirectoryItem {
                res_type: ResourceId::Id(RT_GROUP_ICON),
                res_name: ResourceId::Id(10),
                language: LANG_NEUTRAL,
                code_page: 0,
                data: grp_icon,
            },
            ResourceDirectoryItem {
                res_type: ResourceId::Id(RT_ICON),
                res_name: ResourceId::Id(7),
                language: LANG_NEUTRAL,
                code_page: 0,
                data: png_icon,
            },
        ]);

        let rsrc = &default_os_ext().kernel32_rsrc;
        rsrc.register_directory(hmod, dir);
        unsafe {
            let mut a_buf = [0u8; 32];
            let a_len = hle_load_string_a(hmod as *mut c_void, 5, a_buf.as_mut_ptr(), 32);
            assert_eq!(a_len, 11);
            assert_eq!(
                read_cstr_bounded(a_buf.as_ptr(), 32).as_deref(),
                Some("Hello PuTTY")
            );

            let mut w_buf = [0u16; 32];
            let w_len = hle_load_string_w(hmod as *mut c_void, 5, w_buf.as_mut_ptr(), 32);
            assert_eq!(w_len, 11);
            assert_eq!(
                read_utf16_z(w_buf.as_ptr(), 32).as_deref(),
                Some("Hello PuTTY")
            );

            let mut str_ptr: *const u16 = ptr::null();
            let ptr_len =
                hle_load_string_w(hmod as *mut c_void, 5, (&raw mut str_ptr).cast::<u16>(), 0);
            assert_eq!(ptr_len, 11);
            assert_eq!(read_utf16_z(str_ptr, 32).as_deref(), Some("Hello PuTTY"));

            let hmenu = hle_load_menu_a(hmod as *mut c_void, 20usize as *const u8);
            assert!(!hmenu.is_null());
            let decoded = lookup_loaded_menu(hmenu as usize).expect("menu decoded");
            assert_eq!(decoded.items.len(), 1);
            assert_eq!(decoded.items[0].text, "&File");

            let hicon = load_icon_from_rsrc(hmod, &ResourceId::Id(10)).expect("icon decoded");
            assert_eq!(lookup_loaded_icon_size(hicon), Some((32, 32)));

            // Dialog item list/check/text roundtrip.
            let dlg = 0x5555_0378usize as *mut c_void;
            let idx = hle_send_dlg_item_message_a(
                dlg,
                1008,
                0x0180,
                0,
                c"Default Settings".as_ptr() as isize,
            );
            assert_eq!(idx, 0);
            assert_eq!(
                query_dlg_list_items(dlg as usize, 1008),
                vec!["Default Settings"]
            );
            hle_send_dlg_item_message_a(dlg, 1049, 0x00F1, 1, 0);
            assert_eq!(query_dlg_check_state(dlg as usize, 1049), 1);
            clear_dlg_state(dlg as usize);
        }
        rsrc.unregister_module(hmod);
    }

    #[test]
    fn accelerator_decode_and_translate_dispatch_wm_command() {
        let _os_ext_guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        use super::super::kernel32_rsrc::{ResourceDirectory, ResourceDirectoryItem};
        use al_loader::resources::{LANG_NEUTRAL, RT_ACCELERATOR};
        use std::sync::atomic::AtomicU16;

        static LAST_CMD: AtomicU16 = AtomicU16::new(0);
        fn test_key_state(vk: i32) -> i16 {
            if vk == 0x11 {
                -32768i16 // VK_CONTROL down
            } else {
                0
            }
        }
        fn test_send_cmd(_hwnd: usize, cmd_id: u16, _wide: bool) -> isize {
            LAST_CMD.store(cmd_id, Ordering::Release);
            1
        }

        // Entry 0: FCONTROL | FVIRTKEY, key='S' (0x53), id=1001
        // Entry 1: FEND | FVIRTKEY | FSHIFT, key=0x70 (VK_F1), id=1002
        let mut accel_raw = Vec::with_capacity(16);
        for (flags, key, id) in [
            (0x0008u16 | 0x0001u16, 0x53u16, 1001u16),
            (0x0080 | 0x0001 | 0x0004, 0x70, 1002),
        ] {
            accel_raw.extend_from_slice(&flags.to_le_bytes());
            accel_raw.extend_from_slice(&key.to_le_bytes());
            accel_raw.extend_from_slice(&id.to_le_bytes());
            accel_raw.extend_from_slice(&0u16.to_le_bytes());
        }

        let hmod = 0x7F39_8002usize;
        let rsrc = &default_os_ext().kernel32_rsrc;
        rsrc.register_directory(
            hmod,
            ResourceDirectory {
                has_rsrc: true,
                entries: vec![ResourceDirectoryItem {
                    res_type: ResourceId::Id(RT_ACCELERATOR),
                    res_name: ResourceId::Id(101),
                    language: LANG_NEUTRAL,
                    code_page: 0,
                    data: accel_raw,
                }],
            },
        );

        LAST_CMD.store(0, Ordering::Release);
        set_accelerator_hooks(Some(AcceleratorRuntimeHooks {
            get_key_state: test_key_state,
            send_command: test_send_cmd,
        }));

        unsafe {
            let hacc = hle_load_accelerators_w(hmod as *mut c_void, 101usize as *const u16);
            assert!(!hacc.is_null());
            let mut msg = [0u8; 48];
            msg[8..12].copy_from_slice(&0x0100u32.to_le_bytes()); // WM_KEYDOWN
            msg[16..24].copy_from_slice(&0x53u64.to_le_bytes()); // 'S'
            assert_eq!(
                translate_accelerator_msg(
                    0x1001usize as *mut c_void,
                    hacc,
                    msg.as_ptr().cast(),
                    true
                ),
                1
            );
            assert_eq!(LAST_CMD.load(Ordering::Acquire), 1001);

            // Missing resource returns null.
            assert!(hle_load_accelerators_a(hmod as *mut c_void, 999usize as *const u8).is_null());
        }

        set_accelerator_hooks(None);
        rsrc.unregister_module(hmod);
    }

    #[test]
    fn manifest_dpi_awareness_updates_and_resets_queries() {
        use al_loader::resources::DpiAwareness;

        let ext = super::super::Win64OsExtContext::new();
        ext.reset_manifest_dpi_awareness();
        ext.apply_manifest_dpi_awareness(DpiAwareness::System);
        assert_eq!(ext.godot_user32_batch6.is_process_dpi_aware(), 1);
        assert_eq!(ext.engine_ui.dpi_awareness(), 1);
        assert_eq!(ext.engine_ui.dpi_awareness_context(), -2);

        ext.apply_manifest_dpi_awareness(DpiAwareness::PerMonitorV2);
        assert_eq!(ext.godot_user32_batch6.is_process_dpi_aware(), 1);
        assert_eq!(ext.engine_ui.dpi_awareness(), 2);
        assert_eq!(ext.engine_ui.dpi_awareness_context(), -4);

        ext.apply_manifest_dpi_awareness(DpiAwareness::Unaware);
        assert_eq!(ext.godot_user32_batch6.is_process_dpi_aware(), 0);
        assert_eq!(ext.engine_ui.dpi_awareness(), 0);
        assert_eq!(ext.engine_ui.dpi_awareness_context(), -1);

        ext.reset_manifest_dpi_awareness();
        assert_eq!(ext.engine_ui.dpi_awareness(), -1);
        assert_eq!(ext.engine_ui.dpi_awareness_context(), -4);
    }

    #[test]
    fn entry486_scroll_info_roundtrip_respects_mask_and_clamps() {
        let hwnd = 0x4860_1122usize;
        let incoming = ScrollInfo {
            cb_size: std::mem::size_of::<ScrollInfo>() as u32,
            f_mask: SIF_RANGE | SIF_PAGE | SIF_POS,
            n_min: 10,
            n_max: 110,
            n_page: 20,
            n_pos: 38,
            n_track_pos: 0,
        };
        assert_eq!(store_scroll_info(hwnd, 2, incoming), 38);
        let mut out = ScrollInfo {
            cb_size: std::mem::size_of::<ScrollInfo>() as u32,
            f_mask: SIF_RANGE | SIF_PAGE | SIF_POS,
            ..Default::default()
        };
        assert!(load_scroll_info(hwnd, 2, &mut out));
        assert_eq!(
            (out.n_min, out.n_max, out.n_page, out.n_pos),
            (10, 110, 20, 38)
        );

        // Out-of-range pos clamps to [n_min, n_max].
        let clamp_in = ScrollInfo {
            cb_size: std::mem::size_of::<ScrollInfo>() as u32,
            f_mask: SIF_POS,
            n_pos: 999,
            ..Default::default()
        };
        assert_eq!(store_scroll_info(hwnd, 2, clamp_in), 110);
    }

    #[test]
    fn polygon_clips_to_existing_surface_bounds_when_unclipped() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let store = super::super::gdi_framebuffer::GdiFramebufferStore::global();
        let hdc = 0x5830_0042usize;
        store.clear_dc(hdc);
        store.ensure_surface_size(hdc, 64, 48);
        store.fill_rect(hdc, 0, 0, 64, 48, 0x00F6_F3EC);
        super::super::godot_batch4::set_dc_clip_rect(hdc, None);
        super::super::godot_batch4::set_dc_brush_color(hdc, 0x00CC_6699);
        super::super::godot_batch4::set_dc_pen_color(hdc, 0x0044_2266);

        let pts = [
            WinPoint { x: 40, y: 20 },
            WinPoint { x: 140, y: 20 },
            WinPoint { x: 140, y: 120 },
            WinPoint { x: 40, y: 120 },
        ];
        let ok = unsafe { hle_polygon(hdc as *mut c_void, pts.as_ptr(), pts.len() as i32) };
        assert_eq!(ok, 1);
        assert_eq!(store.surface_size(hdc), Some((64, 48)));
        store.clear_dc(hdc);
    }
}
