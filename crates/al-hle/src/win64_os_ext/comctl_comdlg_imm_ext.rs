//! Pure-Rust Win64 ABI HLE implementations for desktop GUI controls (`comctl32.dll`),
//! sandboxed common dialogs (`comdlg32.dll`), IME context lifecycle (`imm32.dll`), and
//! sandboxed multi-format clipboard extensions (`user32.dll`).
//!
//! Authored strictly from public Microsoft Win32 SDK documentation (`commctrl.h`,
//! `commdlg.h`, `imm.h`, `winuser.h`). Zero external crates and zero host OS clipboard
//! or native dialog side effects.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/commctrl/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/commdlg/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/imm/
// Spec: https://learn.microsoft.com/en-us/windows/win32/dataxchg/clipboard

use super::{
    default_os_ext, read_cstr_bounded, read_wstr_bounded, ERROR_INVALID_PARAMETER, ERROR_SUCCESS,
    E_INVALIDARG, S_OK,
};
use al_core::HleCallDisposition;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;

const COMCTL32_DLL: &str = "comctl32.dll";
const COMDLG32_DLL: &str = "comdlg32.dll";
const IMM32_DLL: &str = "imm32.dll";
const USER32_DLL: &str = "user32.dll";

const MIN_GUEST_PTR: usize = 0x10000;
const MAX_SUBCLASSES_PER_HWND: usize = 64;
const MAX_SUBCLASSED_HWNDS: usize = 4_096;
const MAX_SUBCLASS_DISPATCH_DEPTH: usize = 64;

// ---- comctl32.dll constants ----

const INITCOMMONCONTROLSEX_SIZE: u32 = 8;
const IMAGELIST_HANDLE_BASE: usize = 0x494C_0001; // "IL"
const MAX_IMAGELIST_COUNT: u32 = 65_536;
const CLR_NONE: u32 = 0xFFFF_FFFF;
const SYNTHETIC_ICON_BASE: usize = 0x4943_0001; // "IC"

const LIM_SMALL: i32 = 0;
const LIM_LARGE: i32 = 1;

const DLLVERSIONINFO_SIZE: u32 = 20;
const DLLVERSIONINFO2_SIZE: u32 = 32;
const DLLVER_PLATFORM_NT: u32 = 2;
const COMCTL32_MAJOR: u32 = 6;
const COMCTL32_MINOR: u32 = 16;
const COMCTL32_BUILD: u32 = 22621;

const IDOK: i32 = 1;
const IDCANCEL: i32 = 2;
const IDRETRY: i32 = 4;
const IDYES: i32 = 6;
const IDNO: i32 = 7;
const IDCLOSE: i32 = 8;

const TDCBF_OK_BUTTON: u32 = 0x0001;
const TDCBF_YES_BUTTON: u32 = 0x0002;
const TDCBF_NO_BUTTON: u32 = 0x0004;
const TDCBF_CANCEL_BUTTON: u32 = 0x0008;
const TDCBF_RETRY_BUTTON: u32 = 0x0010;
const TDCBF_CLOSE_BUTTON: u32 = 0x0020;

const TDF_VERIFICATION_FLAG_CHECKED: u32 = 0x0100;
const DT_SINGLELINE: u32 = 0x0020;

// ---- comdlg32.dll constants ----

pub const CDERR_STRUCTSIZE: u32 = 0x0001;
pub const CDERR_INITIALIZATION: u32 = 0x0002;
pub const FNERR_BUFFERTOOSMALL: u32 = 0x3003;

const OPENFILENAME_SIZE_V400_X64: u32 = 136;
const OPENFILENAME_SIZE_X64: u32 = 152;
const CHOOSECOLOR_SIZE_X64: u32 = 72;
const CHOOSEFONT_SIZE_X64: u32 = 104;
const FINDREPLACE_SIZE_X64: u32 = 80;
const PRINTDLG_SIZE_X64: u32 = 120;
const PRINTDLGEX_SIZE_X64: u32 = 136;
const PAGESETUPDLG_SIZE_X64: u32 = 128;

const PD_RESULT_CANCEL: u32 = 0;

// ---- imm32.dll constants ----

pub const DEFAULT_HIMC: usize = 0x494D_0001;
const HIMC_ALLOC_BASE: usize = 0x494D_0002;
const DEFAULT_IME_WND_BASE: usize = 0x494D_E000;

pub const GCS_COMPATTR: u32 = 0x0010;
pub const GCS_COMPCLAUSE: u32 = 0x0020;
pub const GCS_COMPSTR: u32 = 0x0008;
pub const GCS_CURSORPOS: u32 = 0x0080;
pub const GCS_DELTASTART: u32 = 0x0100;
pub const GCS_RESULTSTR: u32 = 0x0800;

pub const SCS_SETSTR: u32 = 0x0009;

pub const NI_OPENCANDIDATE: u32 = 0x0010;
pub const NI_CLOSECANDIDATE: u32 = 0x0011;
pub const NI_SELECTCANDIDATESTR: u32 = 0x0012;
pub const NI_CHANGECANDIDATELIST: u32 = 0x0013;
pub const NI_COMPOSITIONSTR: u32 = 0x0015;
pub const NI_SETCANDIDATE_PAGESTART: u32 = 0x0016;
pub const NI_SETCANDIDATE_PAGESIZE: u32 = 0x0017;
pub const NI_IMEMENUSELECTED: u32 = 0x0018;

pub const CPS_COMPLETE: u32 = 0x0001;
pub const CPS_CONVERT: u32 = 0x0002;
pub const CPS_REVERT: u32 = 0x0003;
pub const CPS_CANCEL: u32 = 0x0004;

pub const IMM_ERROR_NODATA: i32 = -1;
pub const IMM_ERROR_GENERAL: i32 = -2;

const IACE_DEFAULT: u32 = 0x0010;

// ---- ABI structs ----

/// Win32 `INITCOMMONCONTROLSEX` (`commctrl.h`, 8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InitCommonControlsEx {
    pub dw_size: u32,
    pub dw_icc: u32,
}

/// Win32 `DLLVERSIONINFO` (`shlwapi.h` / `commctrl.h`, 20 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DllVersionInfo {
    pub cb_size: u32,
    pub dw_major_version: u32,
    pub dw_minor_version: u32,
    pub dw_build_number: u32,
    pub dw_platform_id: u32,
}

/// Win32 `DLLVERSIONINFO2` (`shlwapi.h` / `commctrl.h`, 32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DllVersionInfo2 {
    pub info1: DllVersionInfo,
    pub dw_flags: u32,
    pub ull_version: u64,
}

/// Win32 `RECT` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// Win32 `TASKDIALOG_BUTTON` (`commctrl.h`, `pshpack1`, 12 bytes on x64).
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TaskDialogButton {
    pub n_button_id: i32,
    pub psz_button_text: *const u16,
}

/// Win32 `TASKDIALOGCONFIG` (`commctrl.h`, `pshpack1`, 160 bytes on x64).
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct TaskDialogConfig {
    pub cb_size: u32,
    pub hwnd_parent: *mut c_void,
    pub h_instance: *mut c_void,
    pub dw_flags: u32,
    pub dw_common_buttons: u32,
    pub psz_window_title: *const u16,
    pub main_icon: usize,
    pub psz_main_instruction: *const u16,
    pub psz_content: *const u16,
    pub c_buttons: u32,
    pub p_buttons: *const TaskDialogButton,
    pub n_default_button: i32,
    pub c_radio_buttons: u32,
    pub p_radio_buttons: *const TaskDialogButton,
    pub n_default_radio_button: i32,
    pub psz_verification_text: *const u16,
    pub psz_expanded_information: *const u16,
    pub psz_expanded_control_text: *const u16,
    pub psz_collapsed_control_text: *const u16,
    pub footer_icon: usize,
    pub psz_footer: *const u16,
    pub pf_callback: usize,
    pub lp_callback_data: isize,
    pub cx_width: u32,
}

/// Win32 `COMPOSITIONFORM` (`imm.h`, 28 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompositionForm {
    pub dw_style: u32,
    pub pt_current_pos: [i32; 2],
    pub rc_area: Rect,
}

/// Win32 `CANDIDATEFORM` (`imm.h`, 32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CandidateForm {
    pub dw_index: u32,
    pub dw_style: u32,
    pub pt_current_pos: [i32; 2],
    pub rc_area: Rect,
}

const LOGFONTW_SIZE: usize = 92;
const LOGFONTA_SIZE: usize = 60;

// Compile-time Win64 ABI struct layout checks.
const _: () = assert!(std::mem::size_of::<InitCommonControlsEx>() == 8);
const _: () = assert!(std::mem::size_of::<DllVersionInfo>() == 20);
const _: () = assert!(std::mem::size_of::<DllVersionInfo2>() == 32);
const _: () = assert!(std::mem::size_of::<TaskDialogButton>() == 12);
const _: () = assert!(std::mem::size_of::<TaskDialogConfig>() == 160);
const _: () = assert!(std::mem::size_of::<CompositionForm>() == 28);
const _: () = assert!(std::mem::size_of::<CandidateForm>() == 32);

// ---- Thread-local state ----

thread_local! {
    static COMMDLG_EXTENDED_ERROR: Cell<u32> = const { Cell::new(0) };
    static SUBCLASS_STACK_FRAMES: RefCell<Vec<SubclassDispatchFrame>> = const { RefCell::new(Vec::new()) };
}

#[derive(Clone, Copy)]
struct SubclassDispatchFrame {
    hwnd: usize,
    next_index: usize,
}

struct SubclassFrameGuard;

impl Drop for SubclassFrameGuard {
    fn drop(&mut self) {
        SUBCLASS_STACK_FRAMES.with(|frames| {
            let _ = frames.borrow_mut().pop();
        });
    }
}

#[cfg(target_arch = "x86_64")]
type SubclassProcFn = unsafe extern "win64" fn(
    hwnd: *mut c_void,
    u_msg: u32,
    w_param: usize,
    l_param: isize,
    u_id_subclass: usize,
    dw_ref_data: usize,
) -> isize;

#[cfg(not(target_arch = "x86_64"))]
type SubclassProcFn = unsafe extern "system" fn(
    hwnd: *mut c_void,
    u_msg: u32,
    w_param: usize,
    l_param: isize,
    u_id_subclass: usize,
    dw_ref_data: usize,
) -> isize;

/// Sets the calling thread's `CommDlgExtendedError` value.
pub fn set_commdlg_extended_error(code: u32) {
    COMMDLG_EXTENDED_ERROR.with(|err| err.set(code));
}

/// Returns the calling thread's `CommDlgExtendedError` value.
#[must_use]
pub fn get_commdlg_extended_error() -> u32 {
    COMMDLG_EXTENDED_ERROR.with(Cell::get)
}

// ---- Sandboxed Common Dialog Test Provider ----

/// Optional programmatic response provider for sandboxed `comdlg32.dll` dialogs.
///
/// When `None`, dialogs perform headless clean cancellation (`FALSE` with
/// `CommDlgExtendedError() == 0`).
#[derive(Debug, Clone, Default)]
pub struct ComDlgTestResponse {
    pub open_file_path: Option<String>,
    pub save_file_path: Option<String>,
    pub chosen_color: Option<u32>,
    pub choose_font_ok: bool,
    pub print_ok: bool,
    pub page_setup_ok: bool,
}

// ---- Internal State Types ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SubclassEntry {
    pfn_subclass: usize,
    u_id_subclass: usize,
    dw_ref_data: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImageSlot {
    Bitmap { hbm_image: usize, hbm_mask: usize },
    MaskedBitmap { hbm_image: usize, cr_mask: u32 },
    Icon { hicon: usize },
    Empty,
}

#[derive(Debug)]
struct ImageListEntry {
    cx: i32,
    cy: i32,
    #[allow(dead_code)]
    flags: u32,
    #[allow(dead_code)]
    grow: i32,
    bk_color: u32,
    images: Vec<ImageSlot>,
}

/// Internal per-`HIMC` state for `imm32.dll`.
#[derive(Debug, Clone)]
pub struct ImmContextEntry {
    pub is_default: bool,
    pub open_status: bool,
    pub conversion_mode: u32,
    pub sentence_mode: u32,
    pub comp_form: CompositionForm,
    pub cand_forms: BTreeMap<u32, CandidateForm>,
    pub comp_font_w: [u8; LOGFONTW_SIZE],
    pub comp_str: Vec<u16>,
    pub result_str: Vec<u16>,
    pub cursor_pos: u32,
}

impl ImmContextEntry {
    fn new(is_default: bool) -> Self {
        let mut lf = [0u8; LOGFONTW_SIZE];
        lf[0..4].copy_from_slice(&(-16i32).to_le_bytes()); // lfHeight
        lf[16..20].copy_from_slice(&400i32.to_le_bytes()); // lfWeight = FW_NORMAL
        lf[23] = 1; // DEFAULT_CHARSET
        for (i, u) in "Segoe UI".encode_utf16().enumerate() {
            let off = 28 + i * 2;
            lf[off..off + 2].copy_from_slice(&u.to_le_bytes());
        }
        Self {
            is_default,
            open_status: false,
            conversion_mode: 0,
            sentence_mode: 0,
            comp_form: CompositionForm::default(),
            cand_forms: BTreeMap::new(),
            comp_font_w: lf,
            comp_str: Vec::new(),
            result_str: Vec::new(),
            cursor_pos: 0,
        }
    }
}

/// Unified thread-safe state for `comctl32.dll`, `comdlg32.dll`, and `imm32.dll`.
#[derive(Debug)]
pub struct ComctlComdlgImmState {
    initialized_icc: AtomicU32,
    subclasses: Mutex<BTreeMap<usize, Vec<SubclassEntry>>>,
    image_lists: Mutex<BTreeMap<usize, ImageListEntry>>,
    next_image_list_handle: AtomicUsize,
    next_icon_handle: AtomicUsize,
    comdlg_provider: Mutex<Option<ComDlgTestResponse>>,
    imm_contexts: Mutex<BTreeMap<usize, ImmContextEntry>>,
    imm_hwnd_assoc: Mutex<BTreeMap<usize, usize>>,
    next_himc: AtomicUsize,
}

impl Default for ComctlComdlgImmState {
    fn default() -> Self {
        Self::new()
    }
}

impl ComctlComdlgImmState {
    /// Creates an isolated state instance with the default `HIMC` pre-populated.
    #[must_use]
    pub fn new() -> Self {
        let mut imm_contexts = BTreeMap::new();
        imm_contexts.insert(DEFAULT_HIMC, ImmContextEntry::new(true));
        Self {
            initialized_icc: AtomicU32::new(0),
            subclasses: Mutex::new(BTreeMap::new()),
            image_lists: Mutex::new(BTreeMap::new()),
            next_image_list_handle: AtomicUsize::new(IMAGELIST_HANDLE_BASE),
            next_icon_handle: AtomicUsize::new(SYNTHETIC_ICON_BASE),
            comdlg_provider: Mutex::new(None),
            imm_contexts: Mutex::new(imm_contexts),
            imm_hwnd_assoc: Mutex::new(BTreeMap::new()),
            next_himc: AtomicUsize::new(HIMC_ALLOC_BASE),
        }
    }

    /// Resets all tracked state back to a clean initial state (for isolated unit tests).
    pub fn reset(&self) {
        self.initialized_icc.store(0, Ordering::Release);
        self.subclasses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.image_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.next_image_list_handle
            .store(IMAGELIST_HANDLE_BASE, Ordering::Release);
        self.next_icon_handle
            .store(SYNTHETIC_ICON_BASE, Ordering::Release);
        *self
            .comdlg_provider
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        let mut ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ctxs.clear();
        ctxs.insert(DEFAULT_HIMC, ImmContextEntry::new(true));
        self.imm_hwnd_assoc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.next_himc.store(HIMC_ALLOC_BASE, Ordering::Release);
        set_commdlg_extended_error(0);
    }

    /// Records initialized common control class flags.
    pub fn initialized_icc_flags(&self) -> u32 {
        self.initialized_icc.load(Ordering::Acquire)
    }

    /// Returns the number of live `HIMAGELIST` handles.
    #[must_use]
    pub fn active_image_list_count(&self) -> usize {
        self.image_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the number of live `HIMC` contexts (including the protected default context).
    #[must_use]
    pub fn active_himc_count(&self) -> usize {
        self.imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Installs or clears a sandboxed response provider for `comdlg32.dll` dialogs.
    pub fn set_comdlg_provider(&self, provider: Option<ComDlgTestResponse>) {
        *self
            .comdlg_provider
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = provider;
    }

    /// Sets the composition string, result string, and cursor position on a valid `HIMC`
    /// (for deterministic IME testing).
    pub fn set_imm_composition_state(
        &self,
        himc: usize,
        comp_str: Option<&str>,
        result_str: Option<&str>,
        cursor_pos: Option<u32>,
    ) -> bool {
        let mut ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get_mut(&himc) else {
            return false;
        };
        if let Some(s) = comp_str {
            entry.comp_str = s.encode_utf16().collect();
        }
        if let Some(s) = result_str {
            entry.result_str = s.encode_utf16().collect();
        }
        if let Some(pos) = cursor_pos {
            entry.cursor_pos = pos;
        }
        true
    }

    // ---- Helper methods for shared module dispatch ----

    fn record_call(&self, dll: &str, sym: &str, disp: HleCallDisposition) {
        default_os_ext().godot_batch2.record_call(dll, sym, disp);
    }

    fn set_last_error(&self, err: u32) {
        default_os_ext().godot_batch2.set_last_error(err);
    }

    // ---- comctl32.dll implementations ----

    pub fn init_common_controls(&self) {
        self.record_call(
            COMCTL32_DLL,
            "InitCommonControls",
            HleCallDisposition::Handled,
        );
        // Classic InitCommonControls registers standard v5 controls (ICC_WIN95_CLASSES = 0xFF).
        self.initialized_icc.fetch_or(0x00FF, Ordering::AcqRel);
        self.set_last_error(ERROR_SUCCESS);
    }

    /// # Safety
    /// Caller must provide a valid `INITCOMMONCONTROLSEX` pointer or NULL.
    pub unsafe fn init_common_controls_ex(&self, picce: *const InitCommonControlsEx) -> i32 {
        self.record_call(
            COMCTL32_DLL,
            "InitCommonControlsEx",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_ptr(picce) {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: Validated non-null guest pointer.
        let info = unsafe { ptr::read_unaligned(picce) };
        if info.dw_size != INITCOMMONCONTROLSEX_SIZE {
            self.set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        self.initialized_icc.fetch_or(info.dw_icc, Ordering::AcqRel);
        self.set_last_error(ERROR_SUCCESS);
        1
    }

    pub fn set_window_subclass(
        &self,
        hwnd: *mut c_void,
        pfn_subclass: usize,
        u_id_subclass: usize,
        dw_ref_data: usize,
    ) -> i32 {
        self.record_call(
            COMCTL32_DLL,
            "SetWindowSubclass",
            HleCallDisposition::Handled,
        );
        if hwnd.is_null() || pfn_subclass == 0 {
            return 0;
        }
        let mut map = self
            .subclasses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let hwnd_key = hwnd as usize;
        if !map.contains_key(&hwnd_key) && map.len() >= MAX_SUBCLASSED_HWNDS {
            return 0;
        }
        let stack = map.entry(hwnd_key).or_default();
        if let Some(existing) = stack
            .iter_mut()
            .find(|e| e.pfn_subclass == pfn_subclass && e.u_id_subclass == u_id_subclass)
        {
            existing.dw_ref_data = dw_ref_data;
        } else {
            if stack.len() >= MAX_SUBCLASSES_PER_HWND {
                return 0;
            }
            stack.push(SubclassEntry {
                pfn_subclass,
                u_id_subclass,
                dw_ref_data,
            });
        }
        1
    }

    /// # Safety
    /// If `pdw_ref_data` is non-null, it must point to a writable `usize`.
    pub unsafe fn get_window_subclass(
        &self,
        hwnd: *mut c_void,
        pfn_subclass: usize,
        u_id_subclass: usize,
        pdw_ref_data: *mut usize,
    ) -> i32 {
        self.record_call(
            COMCTL32_DLL,
            "GetWindowSubclass",
            HleCallDisposition::Handled,
        );
        if hwnd.is_null() || pfn_subclass == 0 {
            return 0;
        }
        let map = self
            .subclasses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(stack) = map.get(&(hwnd as usize)) else {
            return 0;
        };
        let Some(entry) = stack
            .iter()
            .find(|e| e.pfn_subclass == pfn_subclass && e.u_id_subclass == u_id_subclass)
        else {
            return 0;
        };
        if !pdw_ref_data.is_null() {
            if !is_valid_guest_mut_ptr(pdw_ref_data) {
                return 0;
            }
            // SAFETY: Validated writable guest pointer.
            unsafe { ptr::write_unaligned(pdw_ref_data, entry.dw_ref_data) };
        }
        1
    }

    pub fn remove_window_subclass(
        &self,
        hwnd: *mut c_void,
        pfn_subclass: usize,
        u_id_subclass: usize,
    ) -> i32 {
        self.record_call(
            COMCTL32_DLL,
            "RemoveWindowSubclass",
            HleCallDisposition::Handled,
        );
        if hwnd.is_null() || pfn_subclass == 0 {
            return 0;
        }
        let mut map = self
            .subclasses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = hwnd as usize;
        let Some(stack) = map.get_mut(&key) else {
            return 0;
        };
        let Some(pos) = stack
            .iter()
            .position(|e| e.pfn_subclass == pfn_subclass && e.u_id_subclass == u_id_subclass)
        else {
            return 0;
        };
        stack.remove(pos);
        if stack.is_empty() {
            map.remove(&key);
        }
        drop(map);
        // Adjust active dispatch frames on this thread so removing an earlier
        // subclass during `DefSubclassProc` never re-invokes an already-running
        // subclass in an infinite loop.
        SUBCLASS_STACK_FRAMES.with(|frames| {
            for frame in frames.borrow_mut().iter_mut() {
                if frame.hwnd == key && frame.next_index != usize::MAX && pos <= frame.next_index {
                    frame.next_index = if frame.next_index == 0 {
                        usize::MAX
                    } else {
                        frame.next_index - 1
                    };
                }
            }
        });
        1
    }

    /// Returns `true` if `hwnd` currently has at least one `SetWindowSubclass` handler registered.
    pub fn has_subclass(&self, hwnd: u64) -> bool {
        if hwnd == 0 {
            return false;
        }
        self.subclasses
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(hwnd as usize))
            .is_some_and(|s| !s.is_empty())
    }

    /// Returns `true` if the current thread is already inside a subclass dispatch for `hwnd`.
    pub fn in_subclass_dispatch(&self, hwnd: u64) -> bool {
        let key = hwnd as usize;
        SUBCLASS_STACK_FRAMES.with(|frames| frames.borrow().iter().any(|f| f.hwnd == key))
    }

    /// Dispatches a message to the next subclass procedure on `hwnd`.
    ///
    /// # Safety
    /// Subclass callbacks registered via `SetWindowSubclass` must be valid callable
    /// Win64 ABI function pointers.
    pub unsafe fn def_subclass_proc(
        &self,
        hwnd: *mut c_void,
        u_msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        self.record_call(COMCTL32_DLL, "DefSubclassProc", HleCallDisposition::Handled);
        if hwnd.is_null() {
            return 0;
        }
        let depth_exceeded = SUBCLASS_STACK_FRAMES
            .with(|frames| frames.borrow().len() >= MAX_SUBCLASS_DISPATCH_DEPTH);
        if depth_exceeded {
            return 0;
        }
        let hwnd_key = hwnd as usize;
        let next_entry = {
            let map = self
                .subclasses
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(stack) = map.get(&hwnd_key) else {
                return 0;
            };
            let current_idx = SUBCLASS_STACK_FRAMES.with(|frames| {
                frames
                    .borrow()
                    .iter()
                    .rev()
                    .find(|f| f.hwnd == hwnd_key)
                    .map(|f| f.next_index)
            });
            let idx = match current_idx {
                Some(i) => i,
                None => {
                    if stack.is_empty() {
                        return 0;
                    }
                    stack.len() - 1
                }
            };
            if idx >= stack.len() {
                return 0;
            }
            (stack[idx], idx)
        };
        let (entry, idx) = next_entry;
        let next_frame_idx = if idx == 0 { usize::MAX } else { idx - 1 };
        SUBCLASS_STACK_FRAMES.with(|frames| {
            frames.borrow_mut().push(SubclassDispatchFrame {
                hwnd: hwnd_key,
                next_index: next_frame_idx,
            });
        });
        let _guard = SubclassFrameGuard;
        // SAFETY: Caller registered a valid Win64 ABI `SUBCLASSPROC`.
        let proc_fn: SubclassProcFn = unsafe { std::mem::transmute(entry.pfn_subclass) };
        unsafe {
            proc_fn(
                hwnd,
                u_msg,
                w_param,
                l_param,
                entry.u_id_subclass,
                entry.dw_ref_data,
            )
        }
    }

    pub fn image_list_create(
        &self,
        cx: i32,
        cy: i32,
        flags: u32,
        c_initial: i32,
        c_grow: i32,
    ) -> *mut c_void {
        self.record_call(
            COMCTL32_DLL,
            "ImageList_Create",
            HleCallDisposition::Handled,
        );
        if cx <= 0 || cy <= 0 || c_initial < 0 {
            return ptr::null_mut();
        }
        let reserve = (c_initial as usize).min(MAX_IMAGELIST_COUNT as usize);
        let handle = self.next_image_list_handle.fetch_add(1, Ordering::Relaxed);
        let entry = ImageListEntry {
            cx,
            cy,
            flags,
            grow: c_grow.max(1),
            bk_color: CLR_NONE,
            images: Vec::with_capacity(reserve),
        };
        self.image_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle, entry);
        handle as *mut c_void
    }

    pub fn image_list_destroy(&self, himl: *mut c_void) -> i32 {
        self.record_call(
            COMCTL32_DLL,
            "ImageList_Destroy",
            HleCallDisposition::Handled,
        );
        if himl.is_null() {
            return 0;
        }
        i32::from(
            self.image_lists
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&(himl as usize))
                .is_some(),
        )
    }

    pub fn image_list_get_image_count(&self, himl: *mut c_void) -> i32 {
        self.record_call(
            COMCTL32_DLL,
            "ImageList_GetImageCount",
            HleCallDisposition::Handled,
        );
        let lists = self
            .image_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        lists
            .get(&(himl as usize))
            .map_or(0, |e| e.images.len() as i32)
    }

    pub fn image_list_set_image_count(&self, himl: *mut c_void, u_new_count: u32) -> i32 {
        self.record_call(
            COMCTL32_DLL,
            "ImageList_SetImageCount",
            HleCallDisposition::Handled,
        );
        if u_new_count > MAX_IMAGELIST_COUNT {
            return 0;
        }
        let mut lists = self
            .image_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = lists.get_mut(&(himl as usize)) else {
            return 0;
        };
        entry.images.resize(u_new_count as usize, ImageSlot::Empty);
        1
    }

    /// # Safety
    /// `cx` and `cy` must be valid writable `i32` pointers.
    pub unsafe fn image_list_get_icon_size(
        &self,
        himl: *mut c_void,
        cx: *mut i32,
        cy: *mut i32,
    ) -> i32 {
        self.record_call(
            COMCTL32_DLL,
            "ImageList_GetIconSize",
            HleCallDisposition::Handled,
        );
        if !is_valid_guest_mut_ptr(cx) || !is_valid_guest_mut_ptr(cy) {
            return 0;
        }
        let lists = self
            .image_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = lists.get(&(himl as usize)) else {
            return 0;
        };
        // SAFETY: Validated writable guest pointers.
        unsafe {
            ptr::write_unaligned(cx, entry.cx);
            ptr::write_unaligned(cy, entry.cy);
        }
        1
    }

    pub fn image_list_set_icon_size(&self, himl: *mut c_void, cx: i32, cy: i32) -> i32 {
        self.record_call(
            COMCTL32_DLL,
            "ImageList_SetIconSize",
            HleCallDisposition::Handled,
        );
        if cx <= 0 || cy <= 0 {
            return 0;
        }
        let mut lists = self
            .image_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = lists.get_mut(&(himl as usize)) else {
            return 0;
        };
        entry.cx = cx;
        entry.cy = cy;
        // Per Win32 SDK, changing icon size removes all existing images.
        entry.images.clear();
        1
    }

    pub fn image_list_add(
        &self,
        himl: *mut c_void,
        hbm_image: *mut c_void,
        hbm_mask: *mut c_void,
    ) -> i32 {
        self.record_call(COMCTL32_DLL, "ImageList_Add", HleCallDisposition::Handled);
        let mut lists = self
            .image_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = lists.get_mut(&(himl as usize)) else {
            return -1;
        };
        if entry.images.len() >= MAX_IMAGELIST_COUNT as usize {
            return -1;
        }
        let idx = entry.images.len() as i32;
        entry.images.push(ImageSlot::Bitmap {
            hbm_image: hbm_image as usize,
            hbm_mask: hbm_mask as usize,
        });
        idx
    }

    pub fn image_list_add_masked(
        &self,
        himl: *mut c_void,
        hbm_image: *mut c_void,
        cr_mask: u32,
    ) -> i32 {
        self.record_call(
            COMCTL32_DLL,
            "ImageList_AddMasked",
            HleCallDisposition::Handled,
        );
        let mut lists = self
            .image_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = lists.get_mut(&(himl as usize)) else {
            return -1;
        };
        if entry.images.len() >= MAX_IMAGELIST_COUNT as usize {
            return -1;
        }
        let idx = entry.images.len() as i32;
        entry.images.push(ImageSlot::MaskedBitmap {
            hbm_image: hbm_image as usize,
            cr_mask,
        });
        idx
    }

    pub fn image_list_replace_icon(&self, himl: *mut c_void, i: i32, hicon: *mut c_void) -> i32 {
        self.record_call(
            COMCTL32_DLL,
            "ImageList_ReplaceIcon",
            HleCallDisposition::Handled,
        );
        let mut lists = self
            .image_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = lists.get_mut(&(himl as usize)) else {
            return -1;
        };
        let slot = ImageSlot::Icon {
            hicon: hicon as usize,
        };
        if i == -1 {
            if entry.images.len() >= MAX_IMAGELIST_COUNT as usize {
                return -1;
            }
            let idx = entry.images.len() as i32;
            entry.images.push(slot);
            idx
        } else if i >= 0 && (i as usize) < entry.images.len() {
            entry.images[i as usize] = slot;
            i
        } else {
            -1
        }
    }

    pub fn image_list_remove(&self, himl: *mut c_void, i: i32) -> i32 {
        self.record_call(
            COMCTL32_DLL,
            "ImageList_Remove",
            HleCallDisposition::Handled,
        );
        let mut lists = self
            .image_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = lists.get_mut(&(himl as usize)) else {
            return 0;
        };
        if i == -1 {
            entry.images.clear();
            1
        } else if i >= 0 && (i as usize) < entry.images.len() {
            entry.images.remove(i as usize);
            1
        } else {
            0
        }
    }

    pub fn image_list_set_bk_color(&self, himl: *mut c_void, clr_bk: u32) -> u32 {
        self.record_call(
            COMCTL32_DLL,
            "ImageList_SetBkColor",
            HleCallDisposition::Handled,
        );
        let mut lists = self
            .image_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = lists.get_mut(&(himl as usize)) else {
            return CLR_NONE;
        };
        let prev = entry.bk_color;
        entry.bk_color = clr_bk;
        prev
    }

    pub fn image_list_get_bk_color(&self, himl: *mut c_void) -> u32 {
        self.record_call(
            COMCTL32_DLL,
            "ImageList_GetBkColor",
            HleCallDisposition::Handled,
        );
        let lists = self
            .image_lists
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        lists.get(&(himl as usize)).map_or(CLR_NONE, |e| e.bk_color)
    }

    fn alloc_icon_handle(&self) -> *mut c_void {
        let h = self.next_icon_handle.fetch_add(1, Ordering::Relaxed);
        h as *mut c_void
    }

    // ---- imm32.dll implementations ----

    pub fn imm_create_context(&self) -> *mut c_void {
        self.record_call(IMM32_DLL, "ImmCreateContext", HleCallDisposition::Handled);
        let himc = self.next_himc.fetch_add(1, Ordering::Relaxed);
        self.imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(himc, ImmContextEntry::new(false));
        himc as *mut c_void
    }

    pub fn imm_destroy_context(&self, himc: *mut c_void) -> i32 {
        self.record_call(IMM32_DLL, "ImmDestroyContext", HleCallDisposition::Handled);
        if himc.is_null() {
            return 0;
        }
        let key = himc as usize;
        let mut ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get(&key) else {
            return 0;
        };
        if entry.is_default {
            return 0;
        }
        ctxs.remove(&key);
        drop(ctxs);
        // Clean up any HWND associations pointing at the destroyed context.
        self.imm_hwnd_assoc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .retain(|_, v| *v != key);
        1
    }

    pub fn imm_get_context(&self, hwnd: *mut c_void) -> *mut c_void {
        self.record_call(IMM32_DLL, "ImmGetContext", HleCallDisposition::Handled);
        if hwnd.is_null() {
            return ptr::null_mut();
        }
        let assoc = self
            .imm_hwnd_assoc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let himc = assoc.get(&(hwnd as usize)).copied().unwrap_or(DEFAULT_HIMC);
        himc as *mut c_void
    }

    pub fn imm_release_context(&self, hwnd: *mut c_void, himc: *mut c_void) -> i32 {
        self.record_call(IMM32_DLL, "ImmReleaseContext", HleCallDisposition::Handled);
        i32::from(!hwnd.is_null() && !himc.is_null())
    }

    pub fn imm_associate_context(&self, hwnd: *mut c_void, himc: *mut c_void) -> *mut c_void {
        self.record_call(
            IMM32_DLL,
            "ImmAssociateContext",
            HleCallDisposition::Handled,
        );
        if hwnd.is_null() {
            return ptr::null_mut();
        }
        let mut assoc = self
            .imm_hwnd_assoc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = assoc
            .insert(hwnd as usize, himc as usize)
            .unwrap_or(DEFAULT_HIMC);
        prev as *mut c_void
    }

    pub fn imm_associate_context_ex(
        &self,
        hwnd: *mut c_void,
        himc: *mut c_void,
        dw_flags: u32,
    ) -> i32 {
        self.record_call(
            IMM32_DLL,
            "ImmAssociateContextEx",
            HleCallDisposition::Handled,
        );
        if hwnd.is_null() {
            return 0;
        }
        let target = if (dw_flags & IACE_DEFAULT) != 0 && himc.is_null() {
            DEFAULT_HIMC
        } else {
            himc as usize
        };
        self.imm_hwnd_assoc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd as usize, target);
        1
    }

    pub fn imm_get_open_status(&self, himc: *mut c_void) -> i32 {
        self.record_call(IMM32_DLL, "ImmGetOpenStatus", HleCallDisposition::Handled);
        let ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ctxs.get(&(himc as usize))
            .map_or(0, |e| i32::from(e.open_status))
    }

    pub fn imm_set_open_status(&self, himc: *mut c_void, f_open: i32) -> i32 {
        self.record_call(IMM32_DLL, "ImmSetOpenStatus", HleCallDisposition::Handled);
        let mut ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get_mut(&(himc as usize)) else {
            return 0;
        };
        entry.open_status = f_open != 0;
        1
    }

    /// # Safety
    /// Non-null output pointers must reference writable `u32` storage.
    pub unsafe fn imm_get_conversion_status(
        &self,
        himc: *mut c_void,
        lpfdw_conversion: *mut u32,
        lpfdw_sentence: *mut u32,
    ) -> i32 {
        self.record_call(
            IMM32_DLL,
            "ImmGetConversionStatus",
            HleCallDisposition::Handled,
        );
        let ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get(&(himc as usize)) else {
            return 0;
        };
        if is_valid_guest_mut_ptr(lpfdw_conversion) {
            // SAFETY: Validated writable guest pointer.
            unsafe { ptr::write_unaligned(lpfdw_conversion, entry.conversion_mode) };
        }
        if is_valid_guest_mut_ptr(lpfdw_sentence) {
            // SAFETY: Validated writable guest pointer.
            unsafe { ptr::write_unaligned(lpfdw_sentence, entry.sentence_mode) };
        }
        1
    }

    pub fn imm_set_conversion_status(
        &self,
        himc: *mut c_void,
        fdw_conversion: u32,
        fdw_sentence: u32,
    ) -> i32 {
        self.record_call(
            IMM32_DLL,
            "ImmSetConversionStatus",
            HleCallDisposition::Handled,
        );
        let mut ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get_mut(&(himc as usize)) else {
            return 0;
        };
        entry.conversion_mode = fdw_conversion;
        entry.sentence_mode = fdw_sentence;
        1
    }

    /// # Safety
    /// `lp_comp_form` must point to a writable 28-byte `COMPOSITIONFORM`.
    pub unsafe fn imm_get_composition_window(
        &self,
        himc: *mut c_void,
        lp_comp_form: *mut CompositionForm,
    ) -> i32 {
        self.record_call(
            IMM32_DLL,
            "ImmGetCompositionWindow",
            HleCallDisposition::Handled,
        );
        if himc.is_null() || !is_valid_guest_mut_ptr(lp_comp_form) {
            return 0;
        }
        let ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get(&(himc as usize)) else {
            return 0;
        };
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(lp_comp_form, entry.comp_form) };
        1
    }

    /// # Safety
    /// `lp_comp_form` must point to a readable 28-byte `COMPOSITIONFORM`.
    pub unsafe fn imm_set_composition_window(
        &self,
        himc: *mut c_void,
        lp_comp_form: *const CompositionForm,
    ) -> i32 {
        self.record_call(
            IMM32_DLL,
            "ImmSetCompositionWindow",
            HleCallDisposition::Handled,
        );
        if himc.is_null() || !is_valid_guest_ptr(lp_comp_form) {
            return 0;
        }
        // SAFETY: Validated readable guest pointer.
        let form = unsafe { ptr::read_unaligned(lp_comp_form) };
        let mut ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get_mut(&(himc as usize)) else {
            return 0;
        };
        entry.comp_form = form;
        1
    }

    /// # Safety
    /// `lp_candidate` must point to a writable 32-byte `CANDIDATEFORM`.
    pub unsafe fn imm_get_candidate_window(
        &self,
        himc: *mut c_void,
        dw_index: u32,
        lp_candidate: *mut CandidateForm,
    ) -> i32 {
        self.record_call(
            IMM32_DLL,
            "ImmGetCandidateWindow",
            HleCallDisposition::Handled,
        );
        if himc.is_null() || dw_index > 3 || !is_valid_guest_mut_ptr(lp_candidate) {
            return 0;
        }
        let ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get(&(himc as usize)) else {
            return 0;
        };
        let Some(&form) = entry.cand_forms.get(&dw_index) else {
            return 0;
        };
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(lp_candidate, form) };
        1
    }

    /// # Safety
    /// `lp_candidate` must point to a readable 32-byte `CANDIDATEFORM`.
    pub unsafe fn imm_set_candidate_window(
        &self,
        himc: *mut c_void,
        lp_candidate: *const CandidateForm,
    ) -> i32 {
        self.record_call(
            IMM32_DLL,
            "ImmSetCandidateWindow",
            HleCallDisposition::Handled,
        );
        if himc.is_null() || !is_valid_guest_ptr(lp_candidate) {
            return 0;
        }
        // SAFETY: Validated readable guest pointer.
        let form = unsafe { ptr::read_unaligned(lp_candidate) };
        if form.dw_index > 3 {
            return 0;
        }
        let mut ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get_mut(&(himc as usize)) else {
            return 0;
        };
        entry.cand_forms.insert(form.dw_index, form);
        1
    }

    /// # Safety
    /// `lplf` must point to a writable 92-byte `LOGFONTW`.
    pub unsafe fn imm_get_composition_font_w(&self, himc: *mut c_void, lplf: *mut u8) -> i32 {
        self.record_call(
            IMM32_DLL,
            "ImmGetCompositionFontW",
            HleCallDisposition::Handled,
        );
        if himc.is_null() || !is_valid_guest_mut_ptr(lplf) {
            return 0;
        }
        let ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get(&(himc as usize)) else {
            return 0;
        };
        // SAFETY: Validated writable 92-byte guest buffer.
        unsafe { ptr::copy_nonoverlapping(entry.comp_font_w.as_ptr(), lplf, LOGFONTW_SIZE) };
        1
    }

    /// # Safety
    /// `lplf` must point to a readable 92-byte `LOGFONTW`.
    pub unsafe fn imm_set_composition_font_w(&self, himc: *mut c_void, lplf: *const u8) -> i32 {
        self.record_call(
            IMM32_DLL,
            "ImmSetCompositionFontW",
            HleCallDisposition::Handled,
        );
        if himc.is_null() || !is_valid_guest_ptr(lplf) {
            return 0;
        }
        let mut lf = [0u8; LOGFONTW_SIZE];
        // SAFETY: Validated readable 92-byte guest buffer.
        unsafe { ptr::copy_nonoverlapping(lplf, lf.as_mut_ptr(), LOGFONTW_SIZE) };
        let mut ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get_mut(&(himc as usize)) else {
            return 0;
        };
        entry.comp_font_w = lf;
        1
    }

    /// # Safety
    /// `lplf` must point to a readable 60-byte `LOGFONTA`.
    pub unsafe fn imm_set_composition_font_a(&self, himc: *mut c_void, lplf: *const u8) -> i32 {
        self.record_call(
            IMM32_DLL,
            "ImmSetCompositionFontA",
            HleCallDisposition::Handled,
        );
        if himc.is_null() || !is_valid_guest_ptr(lplf) {
            return 0;
        }
        let mut lfa = [0u8; LOGFONTA_SIZE];
        // SAFETY: Validated readable 60-byte guest buffer.
        unsafe { ptr::copy_nonoverlapping(lplf, lfa.as_mut_ptr(), LOGFONTA_SIZE) };
        let mut lfw = [0u8; LOGFONTW_SIZE];
        // First 28 bytes of LOGFONTA and LOGFONTW share identical binary layout.
        lfw[0..28].copy_from_slice(&lfa[0..28]);
        let face_bytes = &lfa[28..LOGFONTA_SIZE];
        let nul_pos = face_bytes.iter().position(|&b| b == 0).unwrap_or(32);
        let face = String::from_utf8_lossy(&face_bytes[..nul_pos]);
        for (i, u) in face.encode_utf16().take(31).enumerate() {
            let off = 28 + i * 2;
            lfw[off..off + 2].copy_from_slice(&u.to_le_bytes());
        }
        let mut ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get_mut(&(himc as usize)) else {
            return 0;
        };
        entry.comp_font_w = lfw;
        1
    }

    /// # Safety
    /// If `lp_comp` is non-null, it must be readable for `dw_comp_len` bytes.
    pub unsafe fn imm_set_composition_string_w(
        &self,
        himc: *mut c_void,
        dw_index: u32,
        lp_comp: *const c_void,
        dw_comp_len: u32,
        _lp_read: *const c_void,
        _dw_read_len: u32,
    ) -> i32 {
        self.record_call(
            IMM32_DLL,
            "ImmSetCompositionStringW",
            HleCallDisposition::Handled,
        );
        if himc.is_null() {
            return 0;
        }
        let mut ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get_mut(&(himc as usize)) else {
            return 0;
        };
        match dw_index {
            SCS_SETSTR => {
                if lp_comp.is_null() || dw_comp_len == 0 {
                    entry.comp_str.clear();
                    entry.cursor_pos = 0;
                    return 1;
                }
                if !is_valid_guest_ptr(lp_comp) {
                    return 0;
                }
                let unit_count = (dw_comp_len as usize) / 2;
                let mut units = Vec::with_capacity(unit_count);
                let src = lp_comp.cast::<u16>();
                for i in 0..unit_count {
                    // SAFETY: Validated guest buffer of `dw_comp_len` bytes.
                    let u = unsafe { ptr::read_unaligned(src.add(i)) };
                    if u == 0 {
                        break;
                    }
                    units.push(u);
                }
                entry.cursor_pos = units.len() as u32;
                entry.comp_str = units;
                1
            }
            GCS_RESULTSTR => {
                if lp_comp.is_null() || dw_comp_len == 0 {
                    entry.result_str.clear();
                    return 1;
                }
                if !is_valid_guest_ptr(lp_comp) {
                    return 0;
                }
                let unit_count = (dw_comp_len as usize) / 2;
                let mut units = Vec::with_capacity(unit_count);
                let src = lp_comp.cast::<u16>();
                for i in 0..unit_count {
                    // SAFETY: Validated guest buffer of `dw_comp_len` bytes.
                    let u = unsafe { ptr::read_unaligned(src.add(i)) };
                    if u == 0 {
                        break;
                    }
                    units.push(u);
                }
                entry.result_str = units;
                1
            }
            _ => 1,
        }
    }

    /// # Safety
    /// If `lp_buf` is non-null and `dw_buf_len > 0`, it must be writable for `dw_buf_len` bytes.
    pub unsafe fn imm_get_composition_string_w(
        &self,
        himc: *mut c_void,
        dw_index: u32,
        lp_buf: *mut c_void,
        dw_buf_len: u32,
    ) -> i32 {
        self.record_call(
            IMM32_DLL,
            "ImmGetCompositionStringW",
            HleCallDisposition::Handled,
        );
        if himc.is_null() {
            return IMM_ERROR_GENERAL;
        }
        let ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get(&(himc as usize)) else {
            return IMM_ERROR_GENERAL;
        };
        match dw_index {
            GCS_CURSORPOS => entry.cursor_pos as i32,
            GCS_DELTASTART => 0,
            GCS_COMPSTR | GCS_RESULTSTR => {
                let units = if dw_index == GCS_COMPSTR {
                    &entry.comp_str
                } else {
                    &entry.result_str
                };
                let total_bytes = units.len().saturating_mul(2);
                if lp_buf.is_null() || dw_buf_len == 0 {
                    return total_bytes as i32;
                }
                if !is_valid_guest_mut_ptr(lp_buf) {
                    return IMM_ERROR_GENERAL;
                }
                let mut bytes = Vec::with_capacity(total_bytes);
                for &u in units {
                    bytes.extend_from_slice(&u.to_le_bytes());
                }
                let copy_len = bytes.len().min(dw_buf_len as usize);
                // SAFETY: Validated writable guest buffer with `dw_buf_len >= copy_len`.
                unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), lp_buf.cast::<u8>(), copy_len) };
                copy_len as i32
            }
            GCS_COMPATTR => {
                let len = entry.comp_str.len();
                if lp_buf.is_null() || dw_buf_len == 0 {
                    return len as i32;
                }
                if !is_valid_guest_mut_ptr(lp_buf) {
                    return IMM_ERROR_GENERAL;
                }
                let copy_len = len.min(dw_buf_len as usize);
                // ATTR_INPUT (0x00) for each composition character.
                unsafe { ptr::write_bytes(lp_buf.cast::<u8>(), 0, copy_len) };
                copy_len as i32
            }
            GCS_COMPCLAUSE => {
                let len = entry.comp_str.len() as u32;
                let clauses: [u32; 2] = [0, len];
                let total_bytes = 8usize;
                if lp_buf.is_null() || dw_buf_len == 0 {
                    return total_bytes as i32;
                }
                if !is_valid_guest_mut_ptr(lp_buf) {
                    return IMM_ERROR_GENERAL;
                }
                let mut bytes = [0u8; 8];
                bytes[0..4].copy_from_slice(&clauses[0].to_le_bytes());
                bytes[4..8].copy_from_slice(&clauses[1].to_le_bytes());
                let copy_len = total_bytes.min(dw_buf_len as usize);
                unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), lp_buf.cast::<u8>(), copy_len) };
                copy_len as i32
            }
            _ => IMM_ERROR_NODATA,
        }
    }

    /// # Safety
    /// If `lp_buf` is non-null and `dw_buf_len > 0`, it must be writable for `dw_buf_len` bytes.
    pub unsafe fn imm_get_composition_string_a(
        &self,
        himc: *mut c_void,
        dw_index: u32,
        lp_buf: *mut c_void,
        dw_buf_len: u32,
    ) -> i32 {
        self.record_call(
            IMM32_DLL,
            "ImmGetCompositionStringA",
            HleCallDisposition::Handled,
        );
        if himc.is_null() {
            return IMM_ERROR_GENERAL;
        }
        let ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get(&(himc as usize)) else {
            return IMM_ERROR_GENERAL;
        };
        match dw_index {
            GCS_CURSORPOS => entry.cursor_pos as i32,
            GCS_DELTASTART => 0,
            GCS_COMPSTR | GCS_RESULTSTR => {
                let units = if dw_index == GCS_COMPSTR {
                    &entry.comp_str
                } else {
                    &entry.result_str
                };
                let text = String::from_utf16_lossy(units);
                let bytes = text.as_bytes();
                if lp_buf.is_null() || dw_buf_len == 0 {
                    return bytes.len() as i32;
                }
                if !is_valid_guest_mut_ptr(lp_buf) {
                    return IMM_ERROR_GENERAL;
                }
                let copy_len = bytes.len().min(dw_buf_len as usize);
                unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), lp_buf.cast::<u8>(), copy_len) };
                copy_len as i32
            }
            GCS_COMPATTR => {
                let len = entry.comp_str.len();
                if lp_buf.is_null() || dw_buf_len == 0 {
                    return len as i32;
                }
                if !is_valid_guest_mut_ptr(lp_buf) {
                    return IMM_ERROR_GENERAL;
                }
                let copy_len = len.min(dw_buf_len as usize);
                unsafe { ptr::write_bytes(lp_buf.cast::<u8>(), 0, copy_len) };
                copy_len as i32
            }
            GCS_COMPCLAUSE => {
                let len = entry.comp_str.len() as u32;
                let total_bytes = 8usize;
                if lp_buf.is_null() || dw_buf_len == 0 {
                    return total_bytes as i32;
                }
                if !is_valid_guest_mut_ptr(lp_buf) {
                    return IMM_ERROR_GENERAL;
                }
                let mut bytes = [0u8; 8];
                bytes[0..4].copy_from_slice(&0u32.to_le_bytes());
                bytes[4..8].copy_from_slice(&len.to_le_bytes());
                let copy_len = total_bytes.min(dw_buf_len as usize);
                unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), lp_buf.cast::<u8>(), copy_len) };
                copy_len as i32
            }
            _ => IMM_ERROR_NODATA,
        }
    }

    pub fn imm_notify_ime(
        &self,
        himc: *mut c_void,
        dw_action: u32,
        dw_index: u32,
        _dw_value: u32,
    ) -> i32 {
        self.record_call(IMM32_DLL, "ImmNotifyIME", HleCallDisposition::Handled);
        if himc.is_null() {
            return 0;
        }
        let mut ctxs = self
            .imm_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = ctxs.get_mut(&(himc as usize)) else {
            return 0;
        };
        match dw_action {
            NI_COMPOSITIONSTR => match dw_index {
                CPS_COMPLETE | CPS_CONVERT => {
                    if !entry.comp_str.is_empty() {
                        entry.result_str = std::mem::take(&mut entry.comp_str);
                        entry.cursor_pos = 0;
                    }
                    1
                }
                CPS_CANCEL | CPS_REVERT => {
                    entry.comp_str.clear();
                    entry.cursor_pos = 0;
                    1
                }
                _ => 1,
            },
            NI_OPENCANDIDATE
            | NI_CLOSECANDIDATE
            | NI_SELECTCANDIDATESTR
            | NI_CHANGECANDIDATELIST
            | NI_SETCANDIDATE_PAGESTART
            | NI_SETCANDIDATE_PAGESIZE
            | NI_IMEMENUSELECTED => 1,
            _ => 0,
        }
    }

    pub fn imm_get_default_ime_wnd(&self, hwnd: *mut c_void) -> *mut c_void {
        self.record_call(
            IMM32_DLL,
            "ImmGetDefaultIMEWnd",
            HleCallDisposition::Handled,
        );
        if hwnd.is_null() {
            return ptr::null_mut();
        }
        let mixed = ((hwnd as usize) & 0x0FFF) | DEFAULT_IME_WND_BASE;
        mixed as *mut c_void
    }

    pub fn imm_is_ime(&self, hkl: *mut c_void) -> i32 {
        self.record_call(IMM32_DLL, "ImmIsIME", HleCallDisposition::Handled);
        let raw = hkl as usize as u64;
        if raw == 0 {
            return 0;
        }
        // Standard IME KLIDs have high nibble 0xE in the layout ID, or CJK primary lang IDs.
        let primary_lang = (raw & 0x3FF) as u16;
        let is_ime_klid = (raw & 0xF000_0000) == 0xE000_0000;
        let is_cjk = matches!(primary_lang, 0x0004 | 0x0011 | 0x0012);
        i32::from(is_ime_klid || is_cjk)
    }
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && super::is_canonical_user_ptr(ptr as usize) && (ptr as usize) >= MIN_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && super::is_canonical_user_ptr(ptr as usize) && (ptr as usize) >= MIN_GUEST_PTR
}

fn default_common_button_id(dw_common_buttons: u32) -> i32 {
    if (dw_common_buttons & TDCBF_OK_BUTTON) != 0 {
        IDOK
    } else if (dw_common_buttons & TDCBF_YES_BUTTON) != 0 {
        IDYES
    } else if (dw_common_buttons & TDCBF_RETRY_BUTTON) != 0 {
        IDRETRY
    } else if (dw_common_buttons & TDCBF_NO_BUTTON) != 0 {
        IDNO
    } else if (dw_common_buttons & TDCBF_CANCEL_BUTTON) != 0 {
        IDCANCEL
    } else if (dw_common_buttons & TDCBF_CLOSE_BUTTON) != 0 {
        IDCLOSE
    } else {
        IDOK
    }
}

/// Validates `lStructSize` at offset 0 of a `comdlg32` parameter structure.
unsafe fn validate_comdlg_struct_size(ptr: *const c_void, valid_sizes: &[u32]) -> bool {
    if !is_valid_guest_ptr(ptr) {
        set_commdlg_extended_error(CDERR_INITIALIZATION);
        return false;
    }
    // SAFETY: Validated non-null guest pointer; caller supplies a struct whose first field is `u32 lStructSize`.
    let sz = unsafe { ptr::read_unaligned(ptr.cast::<u32>()) };
    if !valid_sizes.contains(&sz) {
        set_commdlg_extended_error(CDERR_STRUCTSIZE);
        return false;
    }
    true
}

/// Writes a sandboxed selected file path into an `OPENFILENAMEA` or `OPENFILENAMEW` buffer.
unsafe fn write_openfilename_selection(lpofn: *mut u8, path: &str, wide: bool) -> i32 {
    // OPENFILENAMEA/W x64 offsets: lpstrFile @ 48, nMaxFile @ 56, nFileOffset @ 100, nFileExtension @ 102.
    let lpstr_file = unsafe { ptr::read_unaligned(lpofn.add(48).cast::<usize>()) };
    let n_max_file = unsafe { ptr::read_unaligned(lpofn.add(56).cast::<u32>()) } as usize;
    if lpstr_file < MIN_GUEST_PTR || n_max_file == 0 {
        set_commdlg_extended_error(FNERR_BUFFERTOOSMALL);
        return 0;
    }
    let file_offset = path.rfind(['\\', '/']).map_or(0usize, |pos| pos + 1);
    let ext_offset = path[file_offset..]
        .rfind('.')
        .map_or(0usize, |pos| file_offset + pos + 1);
    if wide {
        let units: Vec<u16> = path.encode_utf16().collect();
        if units.len() + 1 > n_max_file {
            set_commdlg_extended_error(FNERR_BUFFERTOOSMALL);
            return 0;
        }
        let dst = lpstr_file as *mut u16;
        for (i, u) in units.iter().enumerate() {
            unsafe { ptr::write_unaligned(dst.add(i), *u) };
        }
        unsafe { ptr::write_unaligned(dst.add(units.len()), 0) };
        let file_off_u16 = path[..file_offset].encode_utf16().count() as u16;
        let ext_off_u16 = path[..ext_offset].encode_utf16().count() as u16;
        unsafe {
            ptr::write_unaligned(lpofn.add(100).cast::<u16>(), file_off_u16);
            ptr::write_unaligned(lpofn.add(102).cast::<u16>(), ext_off_u16);
        }
    } else {
        let bytes = path.as_bytes();
        if bytes.len() + 1 > n_max_file {
            set_commdlg_extended_error(FNERR_BUFFERTOOSMALL);
            return 0;
        }
        let dst = lpstr_file as *mut u8;
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            ptr::write_unaligned(dst.add(bytes.len()), 0);
            ptr::write_unaligned(lpofn.add(100).cast::<u16>(), file_offset as u16);
            ptr::write_unaligned(lpofn.add(102).cast::<u16>(), ext_offset as u16);
        }
    }
    set_commdlg_extended_error(0);
    1
}

// ---- Win64 ABI Exports: comctl32.dll ----

win64_abi_fn!(hle_init_common_controls() -> () {
    default_os_ext().comctl_comdlg_imm.init_common_controls();
});

win64_abi_fn!(hle_init_common_controls_ex(picce: *const InitCommonControlsEx) -> i32 {
    unsafe { default_os_ext().comctl_comdlg_imm.init_common_controls_ex(picce) }
});

win64_abi_fn!(hle_set_window_subclass(
    hwnd: *mut c_void,
    pfn_subclass: usize,
    u_id_subclass: usize,
    dw_ref_data: usize,
) -> i32 {
    default_os_ext()
        .comctl_comdlg_imm
        .set_window_subclass(hwnd, pfn_subclass, u_id_subclass, dw_ref_data)
});

win64_abi_fn!(hle_get_window_subclass(
    hwnd: *mut c_void,
    pfn_subclass: usize,
    u_id_subclass: usize,
    pdw_ref_data: *mut usize,
) -> i32 {
    unsafe {
        default_os_ext()
            .comctl_comdlg_imm
            .get_window_subclass(hwnd, pfn_subclass, u_id_subclass, pdw_ref_data)
    }
});

win64_abi_fn!(hle_remove_window_subclass(
    hwnd: *mut c_void,
    pfn_subclass: usize,
    u_id_subclass: usize,
) -> i32 {
    default_os_ext()
        .comctl_comdlg_imm
        .remove_window_subclass(hwnd, pfn_subclass, u_id_subclass)
});

win64_abi_fn!(hle_def_subclass_proc(
    hwnd: *mut c_void,
    u_msg: u32,
    w_param: usize,
    l_param: isize,
) -> isize {
    unsafe {
        default_os_ext()
            .comctl_comdlg_imm
            .def_subclass_proc(hwnd, u_msg, w_param, l_param)
    }
});

win64_abi_fn!(hle_image_list_create(
    cx: i32,
    cy: i32,
    flags: u32,
    c_initial: i32,
    c_grow: i32,
) -> *mut c_void {
    default_os_ext()
        .comctl_comdlg_imm
        .image_list_create(cx, cy, flags, c_initial, c_grow)
});

win64_abi_fn!(hle_image_list_destroy(himl: *mut c_void) -> i32 {
    default_os_ext().comctl_comdlg_imm.image_list_destroy(himl)
});

win64_abi_fn!(hle_image_list_get_image_count(himl: *mut c_void) -> i32 {
    default_os_ext()
        .comctl_comdlg_imm
        .image_list_get_image_count(himl)
});

win64_abi_fn!(hle_image_list_set_image_count(himl: *mut c_void, u_new_count: u32) -> i32 {
    default_os_ext()
        .comctl_comdlg_imm
        .image_list_set_image_count(himl, u_new_count)
});

win64_abi_fn!(hle_image_list_get_icon_size(
    himl: *mut c_void,
    cx: *mut i32,
    cy: *mut i32,
) -> i32 {
    unsafe {
        default_os_ext()
            .comctl_comdlg_imm
            .image_list_get_icon_size(himl, cx, cy)
    }
});

win64_abi_fn!(hle_image_list_set_icon_size(himl: *mut c_void, cx: i32, cy: i32) -> i32 {
    default_os_ext()
        .comctl_comdlg_imm
        .image_list_set_icon_size(himl, cx, cy)
});

win64_abi_fn!(hle_image_list_add(
    himl: *mut c_void,
    hbm_image: *mut c_void,
    hbm_mask: *mut c_void,
) -> i32 {
    default_os_ext()
        .comctl_comdlg_imm
        .image_list_add(himl, hbm_image, hbm_mask)
});

win64_abi_fn!(hle_image_list_add_masked(
    himl: *mut c_void,
    hbm_image: *mut c_void,
    cr_mask: u32,
) -> i32 {
    default_os_ext()
        .comctl_comdlg_imm
        .image_list_add_masked(himl, hbm_image, cr_mask)
});

win64_abi_fn!(hle_image_list_replace_icon(
    himl: *mut c_void,
    i: i32,
    hicon: *mut c_void,
) -> i32 {
    default_os_ext()
        .comctl_comdlg_imm
        .image_list_replace_icon(himl, i, hicon)
});

win64_abi_fn!(hle_image_list_remove(himl: *mut c_void, i: i32) -> i32 {
    default_os_ext()
        .comctl_comdlg_imm
        .image_list_remove(himl, i)
});

win64_abi_fn!(hle_image_list_set_bk_color(himl: *mut c_void, clr_bk: u32) -> u32 {
    default_os_ext()
        .comctl_comdlg_imm
        .image_list_set_bk_color(himl, clr_bk)
});

win64_abi_fn!(hle_image_list_get_bk_color(himl: *mut c_void) -> u32 {
    default_os_ext()
        .comctl_comdlg_imm
        .image_list_get_bk_color(himl)
});

win64_abi_fn!(hle_task_dialog(
    _hwnd_owner: *mut c_void,
    _h_instance: *mut c_void,
    _psz_window_title: *const u16,
    _psz_main_instruction: *const u16,
    _psz_content: *const u16,
    dw_common_buttons: u32,
    _psz_icon: *const u16,
    pn_button: *mut i32,
) -> i32 {
    default_os_ext().comctl_comdlg_imm.record_call(
        COMCTL32_DLL,
        "TaskDialog",
        HleCallDisposition::Handled,
    );
    let chosen = default_common_button_id(dw_common_buttons);
    if is_valid_guest_mut_ptr(pn_button) {
        // SAFETY: Validated writable guest pointer.
        unsafe { ptr::write_unaligned(pn_button, chosen) };
    }
    S_OK
});

win64_abi_fn!(hle_task_dialog_indirect(
    p_task_config: *const TaskDialogConfig,
    pn_button: *mut i32,
    pn_radio_button: *mut i32,
    pf_verification_flag_checked: *mut i32,
) -> i32 {
    default_os_ext().comctl_comdlg_imm.record_call(
        COMCTL32_DLL,
        "TaskDialogIndirect",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_ptr(p_task_config) {
        return E_INVALIDARG;
    }
    // SAFETY: Validated guest pointer for 160-byte packed `TASKDIALOGCONFIG`.
    let cfg = unsafe { ptr::read_unaligned(p_task_config) };
    if cfg.cb_size != std::mem::size_of::<TaskDialogConfig>() as u32 {
        return E_INVALIDARG;
    }
    let chosen_button = if cfg.n_default_button != 0 {
        cfg.n_default_button
    } else if cfg.c_buttons > 0 && is_valid_guest_ptr(cfg.p_buttons) {
        // SAFETY: Validated non-null custom button array with at least one item.
        unsafe { ptr::read_unaligned(cfg.p_buttons).n_button_id }
    } else {
        default_common_button_id(cfg.dw_common_buttons)
    };
    let chosen_radio = if cfg.n_default_radio_button != 0 {
        cfg.n_default_radio_button
    } else if cfg.c_radio_buttons > 0 && is_valid_guest_ptr(cfg.p_radio_buttons) {
        // SAFETY: Validated non-null radio button array with at least one item.
        unsafe { ptr::read_unaligned(cfg.p_radio_buttons).n_button_id }
    } else {
        0
    };
    let verified = i32::from((cfg.dw_flags & TDF_VERIFICATION_FLAG_CHECKED) != 0);
    if is_valid_guest_mut_ptr(pn_button) {
        unsafe { ptr::write_unaligned(pn_button, chosen_button) };
    }
    if is_valid_guest_mut_ptr(pn_radio_button) {
        unsafe { ptr::write_unaligned(pn_radio_button, chosen_radio) };
    }
    if is_valid_guest_mut_ptr(pf_verification_flag_checked) {
        unsafe { ptr::write_unaligned(pf_verification_flag_checked, verified) };
    }
    S_OK
});

win64_abi_fn!(hle_load_icon_metric(
    _hinst: *mut c_void,
    _psz_name: *const u16,
    lims: i32,
    phico: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().comctl_comdlg_imm;
    st.record_call(COMCTL32_DLL, "LoadIconMetric", HleCallDisposition::Handled);
    if !is_valid_guest_mut_ptr(phico) || (lims != LIM_SMALL && lims != LIM_LARGE) {
        return E_INVALIDARG;
    }
    let handle = st.alloc_icon_handle();
    unsafe { ptr::write_unaligned(phico, handle) };
    S_OK
});

win64_abi_fn!(hle_load_icon_with_scale_down(
    _hinst: *mut c_void,
    _psz_name: *const u16,
    cx: i32,
    cy: i32,
    phico: *mut *mut c_void,
) -> i32 {
    let st = &default_os_ext().comctl_comdlg_imm;
    st.record_call(
        COMCTL32_DLL,
        "LoadIconWithScaleDown",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(phico) || cx <= 0 || cy <= 0 {
        return E_INVALIDARG;
    }
    let handle = st.alloc_icon_handle();
    unsafe { ptr::write_unaligned(phico, handle) };
    S_OK
});

win64_abi_fn!(hle_draw_shadow_text(
    hdc: *mut c_void,
    psz_text: *const u16,
    cch: u32,
    prc: *const Rect,
    dw_flags: u32,
    _cr_text: u32,
    _cr_shadow: u32,
    _ix_offset: i32,
    _iy_offset: i32,
) -> i32 {
    default_os_ext().comctl_comdlg_imm.record_call(
        COMCTL32_DLL,
        "DrawShadowText",
        HleCallDisposition::Handled,
    );
    if hdc.is_null() || !is_valid_guest_ptr(psz_text) || !is_valid_guest_ptr(prc) {
        return 0;
    }
    let line_count = if (dw_flags & DT_SINGLELINE) != 0 {
        1i32
    } else {
        let max_units = if cch == u32::MAX || cch == 0 {
            1024
        } else {
            (cch as usize).min(1024)
        };
        let text = unsafe { read_wstr_bounded(psz_text, max_units) }.unwrap_or_default();
        if text.is_empty() {
            return 0;
        }
        (text.matches('\n').count() + 1) as i32
    };
    let rect = unsafe { ptr::read_unaligned(prc) };
    let rect_h = rect.bottom.saturating_sub(rect.top);
    let est = line_count.saturating_mul(16);
    if rect_h > 0 { est.min(rect_h) } else { est }
});

win64_abi_fn!(hle_comctl32_track_mouse_event(
    lp_event_track: *mut super::godot_user32_batch6::TrackMouseEventData,
) -> i32 {
    default_os_ext().comctl_comdlg_imm.record_call(
        COMCTL32_DLL,
        "_TrackMouseEvent",
        HleCallDisposition::Handled,
    );
    unsafe {
        default_os_ext()
            .godot_user32_batch6
            .track_mouse_event(lp_event_track)
    }
});

win64_abi_fn!(hle_comctl32_dll_get_version(pdvi: *mut DllVersionInfo) -> i32 {
    default_os_ext().comctl_comdlg_imm.record_call(
        COMCTL32_DLL,
        "DllGetVersion",
        HleCallDisposition::Handled,
    );
    if !is_valid_guest_mut_ptr(pdvi) {
        return E_INVALIDARG;
    }
    let cb_size = unsafe { ptr::read_unaligned(pdvi.cast::<u32>()) };
    if cb_size != DLLVERSIONINFO_SIZE && cb_size != DLLVERSIONINFO2_SIZE {
        return E_INVALIDARG;
    }
    let info1 = DllVersionInfo {
        cb_size,
        dw_major_version: COMCTL32_MAJOR,
        dw_minor_version: COMCTL32_MINOR,
        dw_build_number: COMCTL32_BUILD,
        dw_platform_id: DLLVER_PLATFORM_NT,
    };
    if cb_size == DLLVERSIONINFO2_SIZE {
        let info2 = DllVersionInfo2 {
            info1,
            dw_flags: 0,
            ull_version: (u64::from(COMCTL32_MAJOR) << 48)
                | (u64::from(COMCTL32_MINOR) << 32)
                | (u64::from(COMCTL32_BUILD) << 16),
        };
        unsafe { ptr::write_unaligned(pdvi.cast::<DllVersionInfo2>(), info2) };
    } else {
        unsafe { ptr::write_unaligned(pdvi, info1) };
    }
    S_OK
});

// ---- Win64 ABI Exports: comdlg32.dll ----

fn handle_file_dialog(lpofn: *mut c_void, sym: &str, is_save: bool, wide: bool) -> i32 {
    let st = &default_os_ext().comctl_comdlg_imm;
    st.record_call(COMDLG32_DLL, sym, HleCallDisposition::Handled);
    let ok = unsafe {
        validate_comdlg_struct_size(lpofn, &[OPENFILENAME_SIZE_V400_X64, OPENFILENAME_SIZE_X64])
    };
    if !ok {
        return 0;
    }
    let selected = st
        .comdlg_provider
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .and_then(|p| {
            if is_save {
                p.save_file_path.clone()
            } else {
                p.open_file_path.clone()
            }
        });
    if let Some(path) = selected {
        return unsafe { write_openfilename_selection(lpofn.cast::<u8>(), &path, wide) };
    }
    set_commdlg_extended_error(0);
    0
}

win64_abi_fn!(hle_get_open_file_name_a(lpofn: *mut c_void) -> i32 {
    handle_file_dialog(lpofn, "GetOpenFileNameA", false, false)
});

win64_abi_fn!(hle_get_open_file_name_w(lpofn: *mut c_void) -> i32 {
    handle_file_dialog(lpofn, "GetOpenFileNameW", false, true)
});

win64_abi_fn!(hle_get_save_file_name_a(lpofn: *mut c_void) -> i32 {
    handle_file_dialog(lpofn, "GetSaveFileNameA", true, false)
});

win64_abi_fn!(hle_get_save_file_name_w(lpofn: *mut c_void) -> i32 {
    handle_file_dialog(lpofn, "GetSaveFileNameW", true, true)
});

fn handle_choose_color(lpcc: *mut c_void, sym: &str) -> i32 {
    let st = &default_os_ext().comctl_comdlg_imm;
    st.record_call(COMDLG32_DLL, sym, HleCallDisposition::Handled);
    if !unsafe { validate_comdlg_struct_size(lpcc, &[CHOOSECOLOR_SIZE_X64]) } {
        return 0;
    }
    let color = st
        .comdlg_provider
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .and_then(|p| p.chosen_color);
    if let Some(rgb) = color {
        // CHOOSECOLORA/W x64 offset 24: rgbResult (COLORREF u32).
        unsafe { ptr::write_unaligned(lpcc.cast::<u8>().add(24).cast::<u32>(), rgb) };
        set_commdlg_extended_error(0);
        return 1;
    }
    set_commdlg_extended_error(0);
    0
}

win64_abi_fn!(hle_choose_color_a(lpcc: *mut c_void) -> i32 {
    handle_choose_color(lpcc, "ChooseColorA")
});

win64_abi_fn!(hle_choose_color_w(lpcc: *mut c_void) -> i32 {
    handle_choose_color(lpcc, "ChooseColorW")
});

fn handle_choose_font(lpcf: *mut c_void, sym: &str) -> i32 {
    let st = &default_os_ext().comctl_comdlg_imm;
    st.record_call(COMDLG32_DLL, sym, HleCallDisposition::Handled);
    if !unsafe { validate_comdlg_struct_size(lpcf, &[CHOOSEFONT_SIZE_X64]) } {
        return 0;
    }
    let ok = st
        .comdlg_provider
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .is_some_and(|p| p.choose_font_ok);
    set_commdlg_extended_error(0);
    i32::from(ok)
}

win64_abi_fn!(hle_choose_font_a(lpcf: *mut c_void) -> i32 {
    handle_choose_font(lpcf, "ChooseFontA")
});

win64_abi_fn!(hle_choose_font_w(lpcf: *mut c_void) -> i32 {
    handle_choose_font(lpcf, "ChooseFontW")
});

fn handle_find_replace(lpfr: *mut c_void, sym: &str) -> *mut c_void {
    let st = &default_os_ext().comctl_comdlg_imm;
    st.record_call(COMDLG32_DLL, sym, HleCallDisposition::Handled);
    if !unsafe { validate_comdlg_struct_size(lpfr, &[FINDREPLACE_SIZE_X64]) } {
        return ptr::null_mut();
    }
    set_commdlg_extended_error(0);
    ptr::null_mut()
}

win64_abi_fn!(hle_find_text_a(lpfr: *mut c_void) -> *mut c_void {
    handle_find_replace(lpfr, "FindTextA")
});

win64_abi_fn!(hle_find_text_w(lpfr: *mut c_void) -> *mut c_void {
    handle_find_replace(lpfr, "FindTextW")
});

win64_abi_fn!(hle_replace_text_a(lpfr: *mut c_void) -> *mut c_void {
    handle_find_replace(lpfr, "ReplaceTextA")
});

win64_abi_fn!(hle_replace_text_w(lpfr: *mut c_void) -> *mut c_void {
    handle_find_replace(lpfr, "ReplaceTextW")
});

fn handle_print_dlg(lppd: *mut c_void, sym: &str) -> i32 {
    let st = &default_os_ext().comctl_comdlg_imm;
    st.record_call(COMDLG32_DLL, sym, HleCallDisposition::Handled);
    if !unsafe { validate_comdlg_struct_size(lppd, &[PRINTDLG_SIZE_X64]) } {
        return 0;
    }
    let ok = st
        .comdlg_provider
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .is_some_and(|p| p.print_ok);
    set_commdlg_extended_error(0);
    i32::from(ok)
}

win64_abi_fn!(hle_print_dlg_a(lppd: *mut c_void) -> i32 {
    handle_print_dlg(lppd, "PrintDlgA")
});

win64_abi_fn!(hle_print_dlg_w(lppd: *mut c_void) -> i32 {
    handle_print_dlg(lppd, "PrintDlgW")
});

win64_abi_fn!(hle_print_dlg_ex_w(lppd: *mut c_void) -> i32 {
    let st = &default_os_ext().comctl_comdlg_imm;
    st.record_call(COMDLG32_DLL, "PrintDlgExW", HleCallDisposition::Handled);
    if !unsafe { validate_comdlg_struct_size(lppd, &[PRINTDLGEX_SIZE_X64]) } {
        return E_INVALIDARG;
    }
    let ok = st
        .comdlg_provider
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .is_some_and(|p| p.print_ok);
    // PRINTDLGEXW x64 offset 132: dwResultAction (PD_RESULT_CANCEL = 0, PD_RESULT_PRINT = 1).
    let action = if ok { 1u32 } else { PD_RESULT_CANCEL };
    unsafe { ptr::write_unaligned(lppd.cast::<u8>().add(132).cast::<u32>(), action) };
    set_commdlg_extended_error(0);
    S_OK
});

win64_abi_fn!(hle_page_setup_dlg_w(lppsd: *mut c_void) -> i32 {
    let st = &default_os_ext().comctl_comdlg_imm;
    st.record_call(COMDLG32_DLL, "PageSetupDlgW", HleCallDisposition::Handled);
    if !unsafe { validate_comdlg_struct_size(lppsd, &[PAGESETUPDLG_SIZE_X64]) } {
        return 0;
    }
    let ok = st
        .comdlg_provider
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .is_some_and(|p| p.page_setup_ok);
    set_commdlg_extended_error(0);
    i32::from(ok)
});

win64_abi_fn!(hle_comm_dlg_extended_error() -> u32 {
    default_os_ext().comctl_comdlg_imm.record_call(
        COMDLG32_DLL,
        "CommDlgExtendedError",
        HleCallDisposition::Handled,
    );
    get_commdlg_extended_error()
});

// ---- Win64 ABI Exports: imm32.dll ----

win64_abi_fn!(hle_imm_create_context() -> *mut c_void {
    default_os_ext().comctl_comdlg_imm.imm_create_context()
});

win64_abi_fn!(hle_imm_destroy_context(himc: *mut c_void) -> i32 {
    default_os_ext()
        .comctl_comdlg_imm
        .imm_destroy_context(himc)
});

win64_abi_fn!(hle_imm_get_open_status(himc: *mut c_void) -> i32 {
    default_os_ext()
        .comctl_comdlg_imm
        .imm_get_open_status(himc)
});

win64_abi_fn!(hle_imm_set_open_status(himc: *mut c_void, f_open: i32) -> i32 {
    default_os_ext()
        .comctl_comdlg_imm
        .imm_set_open_status(himc, f_open)
});

win64_abi_fn!(hle_imm_get_conversion_status(
    himc: *mut c_void,
    lpfdw_conversion: *mut u32,
    lpfdw_sentence: *mut u32,
) -> i32 {
    unsafe {
        default_os_ext().comctl_comdlg_imm.imm_get_conversion_status(
            himc,
            lpfdw_conversion,
            lpfdw_sentence,
        )
    }
});

win64_abi_fn!(hle_imm_set_conversion_status(
    himc: *mut c_void,
    fdw_conversion: u32,
    fdw_sentence: u32,
) -> i32 {
    default_os_ext()
        .comctl_comdlg_imm
        .imm_set_conversion_status(himc, fdw_conversion, fdw_sentence)
});

win64_abi_fn!(hle_imm_get_composition_window(
    himc: *mut c_void,
    lp_comp_form: *mut CompositionForm,
) -> i32 {
    unsafe {
        default_os_ext()
            .comctl_comdlg_imm
            .imm_get_composition_window(himc, lp_comp_form)
    }
});

win64_abi_fn!(hle_imm_get_candidate_window(
    himc: *mut c_void,
    dw_index: u32,
    lp_candidate: *mut CandidateForm,
) -> i32 {
    unsafe {
        default_os_ext()
            .comctl_comdlg_imm
            .imm_get_candidate_window(himc, dw_index, lp_candidate)
    }
});

win64_abi_fn!(hle_imm_get_composition_string_a(
    himc: *mut c_void,
    dw_index: u32,
    lp_buf: *mut c_void,
    dw_buf_len: u32,
) -> i32 {
    unsafe {
        default_os_ext()
            .comctl_comdlg_imm
            .imm_get_composition_string_a(himc, dw_index, lp_buf, dw_buf_len)
    }
});

win64_abi_fn!(hle_imm_get_default_ime_wnd(hwnd: *mut c_void) -> *mut c_void {
    default_os_ext()
        .comctl_comdlg_imm
        .imm_get_default_ime_wnd(hwnd)
});

win64_abi_fn!(hle_imm_is_ime(hkl: *mut c_void) -> i32 {
    default_os_ext().comctl_comdlg_imm.imm_is_ime(hkl)
});

// ---- Win64 ABI Exports: user32.dll clipboard extensions ----

win64_abi_fn!(hle_get_clipboard_owner() -> *mut c_void {
    default_os_ext().godot_batch3.get_clipboard_owner()
});

win64_abi_fn!(hle_get_open_clipboard_window() -> *mut c_void {
    default_os_ext().godot_batch3.get_open_clipboard_window()
});

win64_abi_fn!(hle_get_clipboard_format_name_w(
    format: u32,
    lpsz_format_name: *mut u16,
    cch_max_count: i32,
) -> i32 {
    let st = &default_os_ext().comctl_comdlg_imm;
    st.record_call(
        USER32_DLL,
        "GetClipboardFormatNameW",
        HleCallDisposition::Handled,
    );
    if cch_max_count <= 0 || !is_valid_guest_mut_ptr(lpsz_format_name) {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(name) = default_os_ext()
        .godot_user32_final_n_z
        .registered_clipboard_format_name(format)
    else {
        st.set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let units: Vec<u16> = name.encode_utf16().collect();
    let copy_len = units.len().min((cch_max_count as usize).saturating_sub(1));
    // SAFETY: Validated writable buffer with room for `copy_len + 1` UTF-16 code units.
    unsafe {
        for (i, u) in units.iter().take(copy_len).enumerate() {
            ptr::write_unaligned(lpsz_format_name.add(i), *u);
        }
        ptr::write_unaligned(lpsz_format_name.add(copy_len), 0);
    }
    st.set_last_error(ERROR_SUCCESS);
    copy_len as i32
});

win64_abi_fn!(hle_count_clipboard_formats() -> i32 {
    let mut all: BTreeSet<u32> = default_os_ext()
        .godot_batch3
        .clipboard_available_formats()
        .into_iter()
        .collect();
    for fmt in default_os_ext()
        .godot_user32_final_a_m
        .clipboard_available_format_flags()
    {
        all.insert(fmt);
    }
    default_os_ext().comctl_comdlg_imm.record_call(
        USER32_DLL,
        "CountClipboardFormats",
        HleCallDisposition::Handled,
    );
    all.len() as i32
});

win64_abi_fn!(hle_get_priority_clipboard_format(
    pa_format_priority_list: *const u32,
    c_formats: i32,
) -> i32 {
    let st = &default_os_ext().comctl_comdlg_imm;
    st.record_call(
        USER32_DLL,
        "GetPriorityClipboardFormat",
        HleCallDisposition::Handled,
    );
    let mut all: BTreeSet<u32> = default_os_ext()
        .godot_batch3
        .clipboard_available_formats()
        .into_iter()
        .collect();
    for fmt in default_os_ext()
        .godot_user32_final_a_m
        .clipboard_available_format_flags()
    {
        all.insert(fmt);
    }
    if all.is_empty() {
        return 0;
    }
    if c_formats <= 0 || !is_valid_guest_ptr(pa_format_priority_list) {
        return -1;
    }
    let count = (c_formats as usize).min(1024);
    for i in 0..count {
        // SAFETY: Validated guest array of `u32` format IDs.
        let fmt = unsafe { ptr::read_unaligned(pa_format_priority_list.add(i)) };
        if all.contains(&fmt) {
            return fmt as i32;
        }
    }
    -1
});

win64_abi_fn!(hle_add_clipboard_format_listener(hwnd: *mut c_void) -> i32 {
    default_os_ext()
        .godot_batch3
        .add_clipboard_format_listener(hwnd)
});

win64_abi_fn!(hle_remove_clipboard_format_listener(hwnd: *mut c_void) -> i32 {
    default_os_ext()
        .godot_batch3
        .remove_clipboard_format_listener(hwnd)
});

/// Resolves Win64 ABI exports owned by `comctl_comdlg_imm_ext`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr: usize = match (canonical_dll, sym_name) {
        // comctl32.dll (24)
        (COMCTL32_DLL, "InitCommonControls") => hle_init_common_controls as *const () as usize,
        (COMCTL32_DLL, "InitCommonControlsEx") => hle_init_common_controls_ex as *const () as usize,
        (COMCTL32_DLL, "SetWindowSubclass") => hle_set_window_subclass as *const () as usize,
        (COMCTL32_DLL, "GetWindowSubclass") => hle_get_window_subclass as *const () as usize,
        (COMCTL32_DLL, "RemoveWindowSubclass") => hle_remove_window_subclass as *const () as usize,
        (COMCTL32_DLL, "DefSubclassProc") => hle_def_subclass_proc as *const () as usize,
        (COMCTL32_DLL, "ImageList_Create") => hle_image_list_create as *const () as usize,
        (COMCTL32_DLL, "ImageList_Destroy") => hle_image_list_destroy as *const () as usize,
        (COMCTL32_DLL, "ImageList_GetImageCount") => {
            hle_image_list_get_image_count as *const () as usize
        }
        (COMCTL32_DLL, "ImageList_SetImageCount") => {
            hle_image_list_set_image_count as *const () as usize
        }
        (COMCTL32_DLL, "ImageList_GetIconSize") => {
            hle_image_list_get_icon_size as *const () as usize
        }
        (COMCTL32_DLL, "ImageList_SetIconSize") => {
            hle_image_list_set_icon_size as *const () as usize
        }
        (COMCTL32_DLL, "ImageList_Add") => hle_image_list_add as *const () as usize,
        (COMCTL32_DLL, "ImageList_AddMasked") => hle_image_list_add_masked as *const () as usize,
        (COMCTL32_DLL, "ImageList_ReplaceIcon") => {
            hle_image_list_replace_icon as *const () as usize
        }
        (COMCTL32_DLL, "ImageList_Remove") => hle_image_list_remove as *const () as usize,
        (COMCTL32_DLL, "ImageList_SetBkColor") => hle_image_list_set_bk_color as *const () as usize,
        (COMCTL32_DLL, "ImageList_GetBkColor") => hle_image_list_get_bk_color as *const () as usize,
        (COMCTL32_DLL, "TaskDialog") => hle_task_dialog as *const () as usize,
        (COMCTL32_DLL, "TaskDialogIndirect") => hle_task_dialog_indirect as *const () as usize,
        (COMCTL32_DLL, "LoadIconMetric") => hle_load_icon_metric as *const () as usize,
        (COMCTL32_DLL, "LoadIconWithScaleDown") => {
            hle_load_icon_with_scale_down as *const () as usize
        }
        (COMCTL32_DLL, "DrawShadowText") => hle_draw_shadow_text as *const () as usize,
        (COMCTL32_DLL, "DllGetVersion") => hle_comctl32_dll_get_version as *const () as usize,
        (COMCTL32_DLL, "_TrackMouseEvent") => hle_comctl32_track_mouse_event as *const () as usize,
        // comdlg32.dll (17: 15 new + 2 upgraded)
        (COMDLG32_DLL, "GetOpenFileNameA") => hle_get_open_file_name_a as *const () as usize,
        (COMDLG32_DLL, "GetOpenFileNameW") => hle_get_open_file_name_w as *const () as usize,
        (COMDLG32_DLL, "GetSaveFileNameA") => hle_get_save_file_name_a as *const () as usize,
        (COMDLG32_DLL, "GetSaveFileNameW") => hle_get_save_file_name_w as *const () as usize,
        (COMDLG32_DLL, "ChooseColorA") => hle_choose_color_a as *const () as usize,
        (COMDLG32_DLL, "ChooseColorW") => hle_choose_color_w as *const () as usize,
        (COMDLG32_DLL, "ChooseFontA") => hle_choose_font_a as *const () as usize,
        (COMDLG32_DLL, "ChooseFontW") => hle_choose_font_w as *const () as usize,
        (COMDLG32_DLL, "FindTextA") => hle_find_text_a as *const () as usize,
        (COMDLG32_DLL, "FindTextW") => hle_find_text_w as *const () as usize,
        (COMDLG32_DLL, "ReplaceTextA") => hle_replace_text_a as *const () as usize,
        (COMDLG32_DLL, "ReplaceTextW") => hle_replace_text_w as *const () as usize,
        (COMDLG32_DLL, "PrintDlgA") => hle_print_dlg_a as *const () as usize,
        (COMDLG32_DLL, "PrintDlgW") => hle_print_dlg_w as *const () as usize,
        (COMDLG32_DLL, "PrintDlgExW") => hle_print_dlg_ex_w as *const () as usize,
        (COMDLG32_DLL, "PageSetupDlgW") => hle_page_setup_dlg_w as *const () as usize,
        (COMDLG32_DLL, "CommDlgExtendedError") => hle_comm_dlg_extended_error as *const () as usize,
        // imm32.dll (11 new)
        (IMM32_DLL, "ImmCreateContext") => hle_imm_create_context as *const () as usize,
        (IMM32_DLL, "ImmDestroyContext") => hle_imm_destroy_context as *const () as usize,
        (IMM32_DLL, "ImmGetOpenStatus") => hle_imm_get_open_status as *const () as usize,
        (IMM32_DLL, "ImmSetOpenStatus") => hle_imm_set_open_status as *const () as usize,
        (IMM32_DLL, "ImmGetConversionStatus") => {
            hle_imm_get_conversion_status as *const () as usize
        }
        (IMM32_DLL, "ImmSetConversionStatus") => {
            hle_imm_set_conversion_status as *const () as usize
        }
        (IMM32_DLL, "ImmGetCompositionWindow") => {
            hle_imm_get_composition_window as *const () as usize
        }
        (IMM32_DLL, "ImmGetCandidateWindow") => hle_imm_get_candidate_window as *const () as usize,
        (IMM32_DLL, "ImmGetCompositionStringA") => {
            hle_imm_get_composition_string_a as *const () as usize
        }
        (IMM32_DLL, "ImmGetDefaultIMEWnd") => hle_imm_get_default_ime_wnd as *const () as usize,
        (IMM32_DLL, "ImmIsIME") => hle_imm_is_ime as *const () as usize,
        // user32.dll clipboard extensions (7 new)
        (USER32_DLL, "GetClipboardOwner") => hle_get_clipboard_owner as *const () as usize,
        (USER32_DLL, "GetOpenClipboardWindow") => {
            hle_get_open_clipboard_window as *const () as usize
        }
        (USER32_DLL, "GetClipboardFormatNameW") => {
            hle_get_clipboard_format_name_w as *const () as usize
        }
        (USER32_DLL, "CountClipboardFormats") => hle_count_clipboard_formats as *const () as usize,
        (USER32_DLL, "GetPriorityClipboardFormat") => {
            hle_get_priority_clipboard_format as *const () as usize
        }
        (USER32_DLL, "AddClipboardFormatListener") => {
            hle_add_clipboard_format_listener as *const () as usize
        }
        (USER32_DLL, "RemoveClipboardFormatListener") => {
            hle_remove_clipboard_format_listener as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[allow(dead_code)]
fn _keep_read_cstr_used() {
    let _ = read_cstr_bounded;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::classify_import;
    use crate::win64_os_ext::godot_batch3::{CF_TEXT, CF_UNICODETEXT};
    use crate::win64_os_ext::{lock_global_os_ext_for_test, lookup_win64_os_export};
    use crate::ImportResolution;
    use al_loader::ImportSymbol;

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
        (fn($($t:ty),* $(,)?)) => { unsafe extern "win64" fn($($t),*) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
        (fn($($t:ty),* $(,)?)) => { unsafe extern "system" fn($($t),*) };
    }

    struct StateResetGuard;

    impl Drop for StateResetGuard {
        fn drop(&mut self) {
            default_os_ext().comctl_comdlg_imm.reset();
            default_os_ext().godot_batch3.reset_clipboard_for_test();
            default_os_ext()
                .godot_user32_final_a_m
                .clear_clipboard_format_flags_for_test();
            default_os_ext()
                .godot_user32_final_n_z
                .clear_clipboard_formats_for_test();
            set_commdlg_extended_error(0);
        }
    }

    fn acquire_clean_guard() -> (std::sync::MutexGuard<'static, ()>, StateResetGuard) {
        let lock = lock_global_os_ext_for_test();
        default_os_ext().comctl_comdlg_imm.reset();
        default_os_ext().godot_batch3.reset_clipboard_for_test();
        default_os_ext()
            .godot_user32_final_a_m
            .clear_clipboard_format_flags_for_test();
        default_os_ext()
            .godot_user32_final_n_z
            .clear_clipboard_formats_for_test();
        set_commdlg_extended_error(0);
        (lock, StateResetGuard)
    }

    #[cfg(target_arch = "x86_64")]
    extern "win64" fn test_subclass_base(
        hwnd: *mut c_void,
        u_msg: u32,
        w_param: usize,
        l_param: isize,
        u_id: usize,
        ref_data: usize,
    ) -> isize {
        let _ = (hwnd, u_msg, l_param);
        (w_param + u_id + ref_data) as isize
    }

    #[cfg(not(target_arch = "x86_64"))]
    extern "system" fn test_subclass_base(
        hwnd: *mut c_void,
        u_msg: u32,
        w_param: usize,
        l_param: isize,
        u_id: usize,
        ref_data: usize,
    ) -> isize {
        let _ = (hwnd, u_msg, l_param);
        (w_param + u_id + ref_data) as isize
    }

    #[cfg(target_arch = "x86_64")]
    extern "win64" fn test_subclass_outer(
        hwnd: *mut c_void,
        u_msg: u32,
        w_param: usize,
        l_param: isize,
        _u_id: usize,
        ref_data: usize,
    ) -> isize {
        unsafe { hle_def_subclass_proc(hwnd, u_msg, w_param + ref_data, l_param) * 2 }
    }

    #[cfg(not(target_arch = "x86_64"))]
    extern "system" fn test_subclass_outer(
        hwnd: *mut c_void,
        u_msg: u32,
        w_param: usize,
        l_param: isize,
        _u_id: usize,
        ref_data: usize,
    ) -> isize {
        unsafe { hle_def_subclass_proc(hwnd, u_msg, w_param + ref_data, l_param) * 2 }
    }

    #[test]
    fn comctl32_init_subclass_imagelist_taskdialog_and_version() {
        let (_lock, _reset) = acquire_clean_guard();

        let init_cc: abi_fn!(fn()) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("comctl32.dll", "InitCommonControls").unwrap() as usize,
            )
        };
        let init_cc_ex: abi_fn!(fn(*const InitCommonControlsEx) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("comctl32.dll", "InitCommonControlsEx").unwrap() as usize,
            )
        };
        let dll_ver: abi_fn!(fn(*mut DllVersionInfo) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("comctl32.dll", "DllGetVersion").unwrap() as usize,
            )
        };

        unsafe {
            init_cc();
            assert_ne!(
                default_os_ext().comctl_comdlg_imm.initialized_icc_flags() & 0x00FF,
                0
            );
            let bad_icce = InitCommonControlsEx {
                dw_size: 4,
                dw_icc: 0x1000,
            };
            assert_eq!(init_cc_ex(&bad_icce), 0);
            let good_icce = InitCommonControlsEx {
                dw_size: 8,
                dw_icc: 0x4000,
            };
            assert_eq!(init_cc_ex(&good_icce), 1);
            assert_ne!(
                default_os_ext().comctl_comdlg_imm.initialized_icc_flags() & 0x4000,
                0
            );

            // DllGetVersion reports ComCtl32 v6.16 (both v1 and v2 structs).
            let mut dvi1 = DllVersionInfo {
                cb_size: 20,
                ..Default::default()
            };
            assert_eq!(dll_ver(&mut dvi1), S_OK);
            assert_eq!(dvi1.dw_major_version, 6);
            assert_eq!(dvi1.dw_minor_version, 16);
            assert_eq!(dvi1.dw_platform_id, DLLVER_PLATFORM_NT);

            let mut dvi2 = DllVersionInfo2 {
                info1: DllVersionInfo {
                    cb_size: 32,
                    ..Default::default()
                },
                ..Default::default()
            };
            assert_eq!(dll_ver((&mut dvi2 as *mut DllVersionInfo2).cast()), S_OK);
            assert_eq!(dvi2.info1.dw_major_version, 6);
            assert_eq!(dvi2.info1.dw_minor_version, 16);
            assert_eq!(dvi2.ull_version >> 48, 6);
            assert_eq!((dvi2.ull_version >> 32) & 0xFFFF, 16);

            let mut bad_dvi = DllVersionInfo {
                cb_size: 12,
                ..Default::default()
            };
            assert_eq!(dll_ver(&mut bad_dvi), E_INVALIDARG);
        }

        // Window subclass stack + dwRefData round-trip + DefSubclassProc chaining.
        let hwnd = 0x00AA_1001usize as *mut c_void;
        let base_fn = test_subclass_base as *const () as usize;
        let outer_fn = test_subclass_outer as *const () as usize;
        let st = &default_os_ext().comctl_comdlg_imm;

        assert_eq!(st.set_window_subclass(hwnd, base_fn, 1, 100), 1);
        assert_eq!(st.set_window_subclass(hwnd, outer_fn, 2, 10), 1);
        let mut ref_out = 0usize;
        assert_eq!(
            unsafe { st.get_window_subclass(hwnd, base_fn, 1, &mut ref_out) },
            1
        );
        assert_eq!(ref_out, 100);
        // Updating existing (pfn, id) replaces dwRefData in place.
        assert_eq!(st.set_window_subclass(hwnd, base_fn, 1, 200), 1);
        assert_eq!(
            unsafe { st.get_window_subclass(hwnd, base_fn, 1, &mut ref_out) },
            1
        );
        assert_eq!(ref_out, 200);
        // Outer adds 10 to wParam (5 -> 15), base adds uId(1) + ref(200) -> 216, outer * 2 -> 432.
        assert_eq!(unsafe { st.def_subclass_proc(hwnd, 0x0400, 5, 0) }, 432);
        assert_eq!(st.remove_window_subclass(hwnd, outer_fn, 2), 1);
        assert_eq!(st.remove_window_subclass(hwnd, outer_fn, 2), 0);
        assert_eq!(st.remove_window_subclass(hwnd, base_fn, 1), 1);
        assert_eq!(
            unsafe { st.get_window_subclass(hwnd, base_fn, 1, &mut ref_out) },
            0
        );

        // ImageList lifecycle (create, add, add_masked, replace_icon, set/get bkcolor, size, remove, destroy).
        let himl = st.image_list_create(32, 32, 0x0021, 4, 2);
        assert!(!himl.is_null());
        assert_eq!(st.active_image_list_count(), 1);
        assert_eq!(st.image_list_get_image_count(himl), 0);
        let (mut cx, mut cy) = (0i32, 0i32);
        assert_eq!(
            unsafe { st.image_list_get_icon_size(himl, &mut cx, &mut cy) },
            1
        );
        assert_eq!((cx, cy), (32, 32));
        assert_eq!(
            st.image_list_add(himl, 0x101 as *mut c_void, ptr::null_mut()),
            0
        );
        assert_eq!(
            st.image_list_add_masked(himl, 0x102 as *mut c_void, 0x00FF_00FF),
            1
        );
        assert_eq!(
            st.image_list_replace_icon(himl, -1, 0x201 as *mut c_void),
            2
        );
        assert_eq!(st.image_list_replace_icon(himl, 1, 0x202 as *mut c_void), 1);
        assert_eq!(st.image_list_get_image_count(himl), 3);
        assert_eq!(st.image_list_remove(himl, 0), 1);
        assert_eq!(st.image_list_get_image_count(himl), 2);
        assert_eq!(st.image_list_set_image_count(himl, 5), 1);
        assert_eq!(st.image_list_get_image_count(himl), 5);
        assert_eq!(st.image_list_get_bk_color(himl), CLR_NONE);
        assert_eq!(st.image_list_set_bk_color(himl, 0x0011_2233), CLR_NONE);
        assert_eq!(st.image_list_get_bk_color(himl), 0x0011_2233);
        assert_eq!(st.image_list_set_icon_size(himl, 48, 48), 1);
        assert_eq!(st.image_list_get_image_count(himl), 0);
        assert_eq!(st.image_list_destroy(himl), 1);
        assert_eq!(st.image_list_destroy(himl), 0);
        assert_eq!(st.active_image_list_count(), 0);

        // TaskDialog, TaskDialogIndirect, LoadIconMetric, LoadIconWithScaleDown, DrawShadowText.
        let mut btn = 0i32;
        assert_eq!(
            unsafe {
                hle_task_dialog(
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    TDCBF_YES_BUTTON | TDCBF_NO_BUTTON,
                    ptr::null(),
                    &mut btn,
                )
            },
            S_OK
        );
        assert_eq!(btn, IDYES);

        let custom_btns = [TaskDialogButton {
            n_button_id: 1001,
            psz_button_text: ptr::null(),
        }];
        let tdc = TaskDialogConfig {
            cb_size: std::mem::size_of::<TaskDialogConfig>() as u32,
            hwnd_parent: ptr::null_mut(),
            h_instance: ptr::null_mut(),
            dw_flags: TDF_VERIFICATION_FLAG_CHECKED,
            dw_common_buttons: TDCBF_CANCEL_BUTTON,
            psz_window_title: ptr::null(),
            main_icon: 0,
            psz_main_instruction: ptr::null(),
            psz_content: ptr::null(),
            c_buttons: 1,
            p_buttons: custom_btns.as_ptr(),
            n_default_button: 0,
            c_radio_buttons: 0,
            p_radio_buttons: ptr::null(),
            n_default_radio_button: 0,
            psz_verification_text: ptr::null(),
            psz_expanded_information: ptr::null(),
            psz_expanded_control_text: ptr::null(),
            psz_collapsed_control_text: ptr::null(),
            footer_icon: 0,
            psz_footer: ptr::null(),
            pf_callback: 0,
            lp_callback_data: 0,
            cx_width: 0,
        };
        let (mut td_btn, mut td_radio, mut td_ver) = (0i32, 0i32, 0i32);
        assert_eq!(
            unsafe { hle_task_dialog_indirect(&tdc, &mut td_btn, &mut td_radio, &mut td_ver) },
            S_OK
        );
        assert_eq!(td_btn, 1001);
        assert_eq!(td_ver, 1);

        let mut hico = ptr::null_mut();
        assert_eq!(
            unsafe { hle_load_icon_metric(ptr::null_mut(), ptr::null(), LIM_LARGE, &mut hico) },
            S_OK
        );
        assert!(!hico.is_null());
        let mut hico2 = ptr::null_mut();
        assert_eq!(
            unsafe {
                hle_load_icon_with_scale_down(ptr::null_mut(), ptr::null(), 24, 24, &mut hico2)
            },
            S_OK
        );
        assert!(!hico2.is_null());
        assert_ne!(hico, hico2);

        let text_w: Vec<u16> = "Hello\nWorld\0".encode_utf16().collect();
        let rc = Rect {
            left: 0,
            top: 0,
            right: 200,
            bottom: 64,
        };
        assert_eq!(
            unsafe {
                hle_draw_shadow_text(
                    0x1234 as *mut c_void,
                    text_w.as_ptr(),
                    u32::MAX,
                    &rc,
                    0,
                    0x00FF_FFFF,
                    0,
                    1,
                    1,
                )
            },
            32
        );
    }

    #[test]
    fn comdlg32_struct_size_validation_cancel_and_test_provider() {
        let (_lock, _reset) = acquire_clean_guard();

        // Invalid struct size returns FALSE and sets CDERR_STRUCTSIZE (0x0001).
        let mut bad_ofn = [0u8; OPENFILENAME_SIZE_X64 as usize];
        bad_ofn[0..4].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(
            unsafe { hle_get_open_file_name_w(bad_ofn.as_mut_ptr().cast()) },
            0
        );
        assert_eq!(unsafe { hle_comm_dlg_extended_error() }, CDERR_STRUCTSIZE);

        // Valid struct size in headless mode cleanly cancels (FALSE, error == 0).
        let mut ofn = [0u8; OPENFILENAME_SIZE_X64 as usize];
        ofn[0..4].copy_from_slice(&OPENFILENAME_SIZE_X64.to_le_bytes());
        let mut file_buf = [0u16; 64];
        ofn[48..56].copy_from_slice(&(file_buf.as_mut_ptr() as usize).to_le_bytes());
        ofn[56..60].copy_from_slice(&(file_buf.len() as u32).to_le_bytes());
        assert_eq!(
            unsafe { hle_get_open_file_name_w(ofn.as_mut_ptr().cast()) },
            0
        );
        assert_eq!(unsafe { hle_comm_dlg_extended_error() }, 0);

        // With sandboxed test provider attached, returns selected path & updates offsets.
        default_os_ext()
            .comctl_comdlg_imm
            .set_comdlg_provider(Some(ComDlgTestResponse {
                open_file_path: Some(r"C:\sandbox\scene.toml".to_owned()),
                save_file_path: Some(r"C:\sandbox\out.png".to_owned()),
                chosen_color: Some(0x0033_6699),
                choose_font_ok: true,
                print_ok: true,
                page_setup_ok: true,
            }));

        assert_eq!(
            unsafe { hle_get_open_file_name_w(ofn.as_mut_ptr().cast()) },
            1
        );
        assert_eq!(unsafe { hle_comm_dlg_extended_error() }, 0);
        let selected = unsafe { read_wstr_bounded(file_buf.as_ptr(), file_buf.len()) }.unwrap();
        assert_eq!(selected, r"C:\sandbox\scene.toml");
        let file_off = u16::from_le_bytes([ofn[100], ofn[101]]);
        let ext_off = u16::from_le_bytes([ofn[102], ofn[103]]);
        assert_eq!(file_off, 11);
        assert_eq!(ext_off, 17);

        let mut cc = [0u8; CHOOSECOLOR_SIZE_X64 as usize];
        cc[0..4].copy_from_slice(&CHOOSECOLOR_SIZE_X64.to_le_bytes());
        assert_eq!(unsafe { hle_choose_color_w(cc.as_mut_ptr().cast()) }, 1);
        assert_eq!(
            u32::from_le_bytes([cc[24], cc[25], cc[26], cc[27]]),
            0x0033_6699
        );

        let mut cf = [0u8; CHOOSEFONT_SIZE_X64 as usize];
        cf[0..4].copy_from_slice(&CHOOSEFONT_SIZE_X64.to_le_bytes());
        assert_eq!(unsafe { hle_choose_font_a(cf.as_mut_ptr().cast()) }, 1);

        let mut fr = [0u8; FINDREPLACE_SIZE_X64 as usize];
        fr[0..4].copy_from_slice(&FINDREPLACE_SIZE_X64.to_le_bytes());
        assert!(unsafe { hle_find_text_w(fr.as_mut_ptr().cast()) }.is_null());
        assert_eq!(unsafe { hle_comm_dlg_extended_error() }, 0);
        assert!(unsafe { hle_replace_text_a(fr.as_mut_ptr().cast()) }.is_null());

        let mut pd = [0u8; PRINTDLG_SIZE_X64 as usize];
        pd[0..4].copy_from_slice(&PRINTDLG_SIZE_X64.to_le_bytes());
        assert_eq!(unsafe { hle_print_dlg_w(pd.as_mut_ptr().cast()) }, 1);

        let mut pdex = [0u8; PRINTDLGEX_SIZE_X64 as usize];
        pdex[0..4].copy_from_slice(&PRINTDLGEX_SIZE_X64.to_le_bytes());
        assert_eq!(
            unsafe { hle_print_dlg_ex_w(pdex.as_mut_ptr().cast()) },
            S_OK
        );
        assert_eq!(
            u32::from_le_bytes([pdex[132], pdex[133], pdex[134], pdex[135]]),
            1
        );

        let mut psd = [0u8; PAGESETUPDLG_SIZE_X64 as usize];
        psd[0..4].copy_from_slice(&PAGESETUPDLG_SIZE_X64.to_le_bytes());
        assert_eq!(unsafe { hle_page_setup_dlg_w(psd.as_mut_ptr().cast()) }, 1);

        // Wrong size on PrintDlgExW yields E_INVALIDARG + CDERR_STRUCTSIZE.
        let mut bad_pdex = [0u8; PRINTDLGEX_SIZE_X64 as usize];
        assert_eq!(
            unsafe { hle_print_dlg_ex_w(bad_pdex.as_mut_ptr().cast()) },
            E_INVALIDARG
        );
        assert_eq!(unsafe { hle_comm_dlg_extended_error() }, CDERR_STRUCTSIZE);
    }

    #[test]
    fn imm32_lifecycle_windows_font_and_composition_two_pass_sizing() {
        let (_lock, _reset) = acquire_clean_guard();
        let st = &default_os_ext().comctl_comdlg_imm;

        let hwnd = 0x00BB_2001usize as *mut c_void;
        let himc = st.imm_create_context();
        assert!(!himc.is_null());
        assert_ne!(himc as usize, DEFAULT_HIMC);
        assert_eq!(st.active_himc_count(), 2);

        let prev = st.imm_associate_context(hwnd, himc);
        assert_eq!(prev as usize, DEFAULT_HIMC);
        assert_eq!(st.imm_get_context(hwnd), himc);

        assert_eq!(st.imm_get_open_status(himc), 0);
        assert_eq!(st.imm_set_open_status(himc, 1), 1);
        assert_eq!(st.imm_get_open_status(himc), 1);

        assert_eq!(st.imm_set_conversion_status(himc, 0x0009, 0x0008), 1);
        let (mut conv, mut sent) = (0u32, 0u32);
        assert_eq!(
            unsafe { st.imm_get_conversion_status(himc, &mut conv, &mut sent) },
            1
        );
        assert_eq!((conv, sent), (0x0009, 0x0008));

        let comp_in = CompositionForm {
            dw_style: 0x0002,
            pt_current_pos: [120, 240],
            rc_area: Rect {
                left: 10,
                top: 20,
                right: 300,
                bottom: 400,
            },
        };
        assert_eq!(unsafe { st.imm_set_composition_window(himc, &comp_in) }, 1);
        let mut comp_out = CompositionForm::default();
        assert_eq!(
            unsafe { st.imm_get_composition_window(himc, &mut comp_out) },
            1
        );
        assert_eq!(comp_out, comp_in);

        let cand_in = CandidateForm {
            dw_index: 1,
            dw_style: 0x0040,
            pt_current_pos: [50, 60],
            rc_area: Rect::default(),
        };
        assert_eq!(unsafe { st.imm_set_candidate_window(himc, &cand_in) }, 1);
        let mut cand_out = CandidateForm::default();
        assert_eq!(
            unsafe { st.imm_get_candidate_window(himc, 1, &mut cand_out) },
            1
        );
        assert_eq!(cand_out, cand_in);

        // Two-pass composition buffer sizing (UTF-16 and UTF-8/ANSI).
        let text = "nihongo";
        let units: Vec<u16> = text.encode_utf16().collect();
        assert_eq!(
            unsafe {
                st.imm_set_composition_string_w(
                    himc,
                    SCS_SETSTR,
                    units.as_ptr().cast(),
                    (units.len() * 2) as u32,
                    ptr::null(),
                    0,
                )
            },
            1
        );
        let needed_w =
            unsafe { st.imm_get_composition_string_w(himc, GCS_COMPSTR, ptr::null_mut(), 0) };
        assert_eq!(needed_w, (units.len() * 2) as i32);
        let mut buf_w = vec![0u16; units.len()];
        let copied_w = unsafe {
            st.imm_get_composition_string_w(
                himc,
                GCS_COMPSTR,
                buf_w.as_mut_ptr().cast(),
                needed_w as u32,
            )
        };
        assert_eq!(copied_w, needed_w);
        assert_eq!(String::from_utf16_lossy(&buf_w), text);
        assert_eq!(
            unsafe { st.imm_get_composition_string_w(himc, GCS_CURSORPOS, ptr::null_mut(), 0) },
            units.len() as i32
        );

        let needed_a =
            unsafe { st.imm_get_composition_string_a(himc, GCS_COMPSTR, ptr::null_mut(), 0) };
        assert_eq!(needed_a, text.len() as i32);
        let mut buf_a = vec![0u8; text.len()];
        let copied_a = unsafe {
            st.imm_get_composition_string_a(
                himc,
                GCS_COMPSTR,
                buf_a.as_mut_ptr().cast(),
                needed_a as u32,
            )
        };
        assert_eq!(copied_a, needed_a);
        assert_eq!(&buf_a, text.as_bytes());

        // CPS_COMPLETE moves composition string into result string.
        assert_eq!(
            st.imm_notify_ime(himc, NI_COMPOSITIONSTR, CPS_COMPLETE, 0),
            1
        );
        assert_eq!(
            unsafe { st.imm_get_composition_string_w(himc, GCS_COMPSTR, ptr::null_mut(), 0) },
            0
        );
        assert_eq!(
            unsafe { st.imm_get_composition_string_w(himc, GCS_RESULTSTR, ptr::null_mut(), 0) },
            needed_w
        );

        // LOGFONTW round-trip.
        let mut lf = [0u8; LOGFONTW_SIZE];
        lf[0..4].copy_from_slice(&(-24i32).to_le_bytes());
        assert_eq!(
            unsafe { st.imm_set_composition_font_w(himc, lf.as_ptr()) },
            1
        );
        let mut lf_out = [0u8; LOGFONTW_SIZE];
        assert_eq!(
            unsafe { st.imm_get_composition_font_w(himc, lf_out.as_mut_ptr()) },
            1
        );
        assert_eq!(&lf_out[0..4], &(-24i32).to_le_bytes());

        assert!(!st.imm_get_default_ime_wnd(hwnd).is_null());
        assert_eq!(st.imm_is_ime(0x0409 as *mut c_void), 0);
        assert_eq!(st.imm_is_ime(0x0411 as *mut c_void), 1);
        assert_eq!(st.imm_is_ime(0xE001_0409usize as *mut c_void), 1);

        assert_eq!(st.imm_release_context(hwnd, himc), 1);
        assert_eq!(st.imm_destroy_context(DEFAULT_HIMC as *mut c_void), 0);
        assert_eq!(st.imm_destroy_context(himc), 1);
        assert_eq!(st.active_himc_count(), 1);
    }

    #[test]
    fn user32_clipboard_synthesis_formats_sequence_and_listeners() {
        let (_lock, _reset) = acquire_clean_guard();
        let cb = &default_os_ext().godot_batch3;

        let owner = 0x00CC_3001usize as *mut c_void;
        let listener = 0x00CC_3002usize as *mut c_void;
        let seq0 = cb.clipboard_sequence_number();
        assert_eq!(unsafe { hle_add_clipboard_format_listener(listener) }, 1);
        assert_eq!(unsafe { hle_add_clipboard_format_listener(listener) }, 0);

        // RegisterClipboardFormatW case-insensitive dedup + GetClipboardFormatNameW.
        let reg_w: abi_fn!(fn(*const u16) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "RegisterClipboardFormatW").unwrap() as usize,
            )
        };
        let enum_fmt: abi_fn!(fn(u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "EnumClipboardFormats").unwrap() as usize,
            )
        };
        let get_seq: abi_fn!(fn() -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "GetClipboardSequenceNumber").unwrap()
                    as usize,
            )
        };
        let is_avail: abi_fn!(fn(u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("user32.dll", "IsClipboardFormatAvailable").unwrap()
                    as usize,
            )
        };

        let html_w: Vec<u16> = "HTML Format\0".encode_utf16().collect();
        let html_lower_w: Vec<u16> = "html format\0".encode_utf16().collect();
        let fmt_html = unsafe { reg_w(html_w.as_ptr()) };
        let fmt_html_ci = unsafe { reg_w(html_lower_w.as_ptr()) };
        assert!((0xC000..=0xFFFF).contains(&fmt_html));
        assert_eq!(fmt_html, fmt_html_ci);

        let mut name_buf = [0u16; 64];
        let nlen = unsafe {
            hle_get_clipboard_format_name_w(fmt_html, name_buf.as_mut_ptr(), name_buf.len() as i32)
        };
        assert_eq!(nlen, "HTML Format".len() as i32);
        assert_eq!(
            unsafe { read_wstr_bounded(name_buf.as_ptr(), name_buf.len()) }.as_deref(),
            Some("HTML Format")
        );

        assert_eq!(cb.open_clipboard(owner), 1);
        assert_eq!(unsafe { hle_get_open_clipboard_window() }, owner);
        assert_eq!(unsafe { hle_get_clipboard_owner() }, owner);
        assert_eq!(cb.empty_clipboard(), 1);
        let seq1 = unsafe { get_seq() };
        assert!(seq1 > seq0);

        // Set CF_UNICODETEXT only -> CF_TEXT is synthesized automatically!
        let sample_w: Vec<u16> = "AnotherLayer\0".encode_utf16().collect();
        assert!(!unsafe {
            cb.set_clipboard_data(CF_UNICODETEXT, sample_w.as_ptr() as *mut c_void)
        }
        .is_null());
        assert_eq!(unsafe { is_avail(CF_UNICODETEXT) }, 1);
        assert_eq!(unsafe { is_avail(CF_TEXT) }, 1);
        let synth_a = cb.get_clipboard_data(CF_TEXT);
        assert!(!synth_a.is_null());
        assert_eq!(
            unsafe { read_cstr_bounded(synth_a.cast::<u8>(), 64) }.as_deref(),
            Some("AnotherLayer")
        );

        // Also store custom HTML Format payload.
        let html_payload = b"<b>hi</b>\0";
        assert!(
            !unsafe { cb.set_clipboard_data(fmt_html, html_payload.as_ptr() as *mut c_void) }
                .is_null()
        );
        assert_eq!(unsafe { hle_count_clipboard_formats() }, 3);
        assert_eq!(unsafe { enum_fmt(0) }, CF_TEXT);
        assert_eq!(unsafe { enum_fmt(CF_TEXT) }, CF_UNICODETEXT);
        assert_eq!(unsafe { enum_fmt(CF_UNICODETEXT) }, fmt_html);
        assert_eq!(unsafe { enum_fmt(fmt_html) }, 0);

        let prio = [999u32, fmt_html, CF_TEXT];
        assert_eq!(
            unsafe { hle_get_priority_clipboard_format(prio.as_ptr(), prio.len() as i32) },
            fmt_html as i32
        );

        // Reverse direction: empty, set CF_TEXT only -> CF_UNICODETEXT synthesized automatically!
        assert_eq!(cb.empty_clipboard(), 1);
        let sample_a = b"HelloAnsi\0";
        assert!(
            !unsafe { cb.set_clipboard_data(CF_TEXT, sample_a.as_ptr() as *mut c_void) }.is_null()
        );
        let synth_w = cb.get_clipboard_data(CF_UNICODETEXT);
        assert!(!synth_w.is_null());
        assert_eq!(
            unsafe { read_wstr_bounded(synth_w.cast::<u16>(), 64) }.as_deref(),
            Some("HelloAnsi")
        );

        assert_eq!(cb.close_clipboard(), 1);
        assert!(unsafe { hle_get_open_clipboard_window() }.is_null());
        assert_eq!(unsafe { hle_remove_clipboard_format_listener(listener) }, 1);
        assert_eq!(unsafe { hle_remove_clipboard_format_listener(listener) }, 0);
        assert!(cb.clipboard_listener_updates() >= 3);
    }

    #[test]
    fn resolver_classifies_all_entry227_symbols_as_implemented() {
        let symbols: &[(&str, &str)] = &[
            // comctl32.dll
            ("comctl32.dll", "InitCommonControls"),
            ("comctl32.dll", "InitCommonControlsEx"),
            ("comctl32.dll", "SetWindowSubclass"),
            ("comctl32.dll", "GetWindowSubclass"),
            ("comctl32.dll", "RemoveWindowSubclass"),
            ("comctl32.dll", "DefSubclassProc"),
            ("comctl32.dll", "ImageList_Create"),
            ("comctl32.dll", "ImageList_Destroy"),
            ("comctl32.dll", "ImageList_GetImageCount"),
            ("comctl32.dll", "ImageList_SetImageCount"),
            ("comctl32.dll", "ImageList_GetIconSize"),
            ("comctl32.dll", "ImageList_SetIconSize"),
            ("comctl32.dll", "ImageList_Add"),
            ("comctl32.dll", "ImageList_AddMasked"),
            ("comctl32.dll", "ImageList_ReplaceIcon"),
            ("comctl32.dll", "ImageList_Remove"),
            ("comctl32.dll", "ImageList_SetBkColor"),
            ("comctl32.dll", "ImageList_GetBkColor"),
            ("comctl32.dll", "TaskDialog"),
            ("comctl32.dll", "TaskDialogIndirect"),
            ("comctl32.dll", "LoadIconMetric"),
            ("comctl32.dll", "LoadIconWithScaleDown"),
            ("comctl32.dll", "DrawShadowText"),
            ("comctl32.dll", "DllGetVersion"),
            // comdlg32.dll
            ("comdlg32.dll", "GetOpenFileNameA"),
            ("comdlg32.dll", "GetOpenFileNameW"),
            ("comdlg32.dll", "GetSaveFileNameA"),
            ("comdlg32.dll", "GetSaveFileNameW"),
            ("comdlg32.dll", "ChooseColorA"),
            ("comdlg32.dll", "ChooseColorW"),
            ("comdlg32.dll", "ChooseFontA"),
            ("comdlg32.dll", "ChooseFontW"),
            ("comdlg32.dll", "FindTextA"),
            ("comdlg32.dll", "FindTextW"),
            ("comdlg32.dll", "ReplaceTextA"),
            ("comdlg32.dll", "ReplaceTextW"),
            ("comdlg32.dll", "PrintDlgA"),
            ("comdlg32.dll", "PrintDlgW"),
            ("comdlg32.dll", "PrintDlgExW"),
            ("comdlg32.dll", "PageSetupDlgW"),
            ("comdlg32.dll", "CommDlgExtendedError"),
            // imm32.dll
            ("imm32.dll", "ImmCreateContext"),
            ("imm32.dll", "ImmDestroyContext"),
            ("imm32.dll", "ImmGetContext"),
            ("imm32.dll", "ImmReleaseContext"),
            ("imm32.dll", "ImmAssociateContext"),
            ("imm32.dll", "ImmAssociateContextEx"),
            ("imm32.dll", "ImmGetOpenStatus"),
            ("imm32.dll", "ImmSetOpenStatus"),
            ("imm32.dll", "ImmGetConversionStatus"),
            ("imm32.dll", "ImmSetConversionStatus"),
            ("imm32.dll", "ImmGetCompositionWindow"),
            ("imm32.dll", "ImmSetCompositionWindow"),
            ("imm32.dll", "ImmGetCandidateWindow"),
            ("imm32.dll", "ImmSetCandidateWindow"),
            ("imm32.dll", "ImmGetCompositionFontW"),
            ("imm32.dll", "ImmSetCompositionFontW"),
            ("imm32.dll", "ImmSetCompositionFontA"),
            ("imm32.dll", "ImmGetCompositionStringA"),
            ("imm32.dll", "ImmGetCompositionStringW"),
            ("imm32.dll", "ImmSetCompositionStringW"),
            ("imm32.dll", "ImmNotifyIME"),
            ("imm32.dll", "ImmGetDefaultIMEWnd"),
            ("imm32.dll", "ImmIsIME"),
            // user32.dll clipboard
            ("user32.dll", "GetClipboardOwner"),
            ("user32.dll", "GetOpenClipboardWindow"),
            ("user32.dll", "GetClipboardFormatNameW"),
            ("user32.dll", "CountClipboardFormats"),
            ("user32.dll", "GetPriorityClipboardFormat"),
            ("user32.dll", "AddClipboardFormatListener"),
            ("user32.dll", "RemoveClipboardFormatListener"),
        ];
        for &(dll, sym) in symbols {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                ImportResolution::HleImplemented,
                "expected HleImplemented for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing export for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn has_subclass_tracks_registration_and_removal() {
        let st = ComctlComdlgImmState::new();
        let hwnd = 0x1234_usize as *mut c_void;
        assert!(!st.has_subclass(0));
        assert!(!st.has_subclass(hwnd as u64));
        assert!(!st.in_subclass_dispatch(hwnd as u64));
        assert_eq!(st.set_window_subclass(hwnd, 0xDEAD_BEEF, 1, 42), 1);
        assert!(st.has_subclass(hwnd as u64));
        assert_eq!(st.remove_window_subclass(hwnd, 0xDEAD_BEEF, 1), 1);
        assert!(!st.has_subclass(hwnd as u64));
    }
}
