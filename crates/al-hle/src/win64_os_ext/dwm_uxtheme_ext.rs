//! Pure-Rust Win64 ABI HLE state and exports for modern desktop `dwmapi.dll` and `uxtheme.dll`
//! APIs, authored strictly from public Windows SDK `dwmapi.h` and `uxtheme.h` documentation.
//! Zero external crates.
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/dwmapi/
// Spec: https://learn.microsoft.com/en-us/windows/win32/api/uxtheme/

use super::{default_os_ext, read_wstr_bounded, E_INVALIDARG, S_OK};
use al_core::HleCallDisposition;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::Mutex;

const E_HANDLE: i32 = 0x8007_0006u32 as i32;

const DWMAPI_DLL: &str = "dwmapi.dll";
const UXTHEME_DLL: &str = "uxtheme.dll";
const MIN_GUEST_PTR: usize = 0x10000;
const THEME_HANDLE_BASE: usize = 0x5448_0001;

// Default Windows accent color (ARGB): semi-opaque Windows blue.
const DEFAULT_COLORIZATION_ARGB: u32 = 0xC400_78D4;

// PreferredAppMode values (uxtheme.dll ordinal #135).
pub const PREFERRED_APP_MODE_DEFAULT: i32 = 0;
pub const PREFERRED_APP_MODE_ALLOW_DARK: i32 = 1;
pub const PREFERRED_APP_MODE_FORCE_DARK: i32 = 2;
pub const PREFERRED_APP_MODE_FORCE_LIGHT: i32 = 3;

// Win32 COLOR_* indices for GetThemeSysColor.
const COLOR_SCROLLBAR: i32 = 0;
const COLOR_BACKGROUND: i32 = 1;
const COLOR_ACTIVECAPTION: i32 = 2;
const COLOR_INACTIVECAPTION: i32 = 3;
const COLOR_MENU: i32 = 4;
const COLOR_WINDOW: i32 = 5;
const COLOR_WINDOWFRAME: i32 = 6;
const COLOR_MENUTEXT: i32 = 7;
const COLOR_WINDOWTEXT: i32 = 8;
const COLOR_CAPTIONTEXT: i32 = 9;
const COLOR_HIGHLIGHT: i32 = 13;
const COLOR_HIGHLIGHTTEXT: i32 = 14;
const COLOR_BTNFACE: i32 = 15;
const COLOR_BTNSHADOW: i32 = 16;
const COLOR_GRAYTEXT: i32 = 17;
const COLOR_BTNTEXT: i32 = 18;
const COLOR_BTNHIGHLIGHT: i32 = 20;

// THEMESIZE enum values (uxtheme.h).
const TS_MIN: i32 = 0;
const TS_TRUE: i32 = 1;
const TS_DRAW: i32 = 2;

/// Win32 `MARGINS` struct (`uxtheme.h` / `dwmapi.h`, 16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Margins {
    pub cx_left_width: i32,
    pub cx_right_width: i32,
    pub cy_top_height: i32,
    pub cy_bottom_height: i32,
}

/// Win32 `SIZE` struct (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Size {
    pub cx: i32,
    pub cy: i32,
}

/// Tracked open `HTHEME` entry with refcount, class list name, and DPI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThemeHandleEntry {
    pub class_name: String,
    pub dpi: u32,
    pub ref_count: u32,
}

/// Tracked per-HWND `SetWindowTheme` override.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowThemeOverride {
    pub sub_app_name: Option<String>,
    pub sub_id_list: Option<String>,
}

/// Thread-safe state backing `dwmapi.dll` extensions and `uxtheme.dll`.
#[derive(Debug)]
pub struct DwmUxThemeState {
    frame_margins: Mutex<BTreeMap<u64, Margins>>,
    theme_handles: Mutex<BTreeMap<usize, ThemeHandleEntry>>,
    next_theme_handle: AtomicUsize,
    window_themes: Mutex<BTreeMap<u64, WindowThemeOverride>>,
    dark_mode_windows: Mutex<BTreeMap<u64, bool>>,
    preferred_app_mode: AtomicI32,
    flush_count: AtomicUsize,
}

impl Default for DwmUxThemeState {
    fn default() -> Self {
        Self::new()
    }
}

impl DwmUxThemeState {
    /// Creates an isolated DWM + UxTheme state container.
    #[must_use]
    pub fn new() -> Self {
        Self {
            frame_margins: Mutex::new(BTreeMap::new()),
            theme_handles: Mutex::new(BTreeMap::new()),
            next_theme_handle: AtomicUsize::new(THEME_HANDLE_BASE),
            window_themes: Mutex::new(BTreeMap::new()),
            dark_mode_windows: Mutex::new(BTreeMap::new()),
            preferred_app_mode: AtomicI32::new(PREFERRED_APP_MODE_DEFAULT),
            flush_count: AtomicUsize::new(0),
        }
    }

    /// Returns the number of currently open `HTHEME` handles.
    #[must_use]
    pub fn open_theme_handle_count(&self) -> usize {
        self.theme_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Returns the stored `MARGINS` for an `HWND`, if `DwmExtendFrameIntoClientArea` was called.
    #[must_use]
    pub fn window_frame_margins(&self, hwnd: u64) -> Option<Margins> {
        self.frame_margins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .copied()
    }

    /// Returns the stored `SetWindowTheme` override for an `HWND`.
    #[must_use]
    pub fn window_theme(&self, hwnd: u64) -> Option<WindowThemeOverride> {
        self.window_themes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .cloned()
    }

    /// Returns whether dark mode is currently active according to `SetPreferredAppMode`.
    #[must_use]
    pub fn apps_use_dark_mode(&self) -> bool {
        self.preferred_app_mode.load(Ordering::Relaxed) == PREFERRED_APP_MODE_FORCE_DARK
    }

    /// Returns whether dark mode is allowed for a specific `HWND`.
    #[must_use]
    pub fn is_dark_mode_allowed_for_window(&self, hwnd: u64) -> bool {
        self.dark_mode_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .copied()
            .unwrap_or(false)
    }

    /// Returns the theme handle entry metadata for a given `HTHEME` handle value.
    #[must_use]
    pub fn theme_entry(&self, h_theme: usize) -> Option<ThemeHandleEntry> {
        self.theme_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&h_theme)
            .cloned()
    }

    /// Opens a refcounted theme handle for `class_name` and `dpi`.
    pub fn open_theme(&self, class_name: String, dpi: u32) -> usize {
        let handle = self.next_theme_handle.fetch_add(1, Ordering::Relaxed);
        self.theme_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                handle,
                ThemeHandleEntry {
                    class_name,
                    dpi: dpi.max(96),
                    ref_count: 1,
                },
            );
        handle
    }

    /// Decrements refcount and removes the theme handle when it reaches zero.
    pub fn close_theme(&self, h_theme: usize) -> bool {
        let mut map = self
            .theme_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(entry) = map.get_mut(&h_theme) else {
            return false;
        };
        if entry.ref_count <= 1 {
            map.remove(&h_theme);
        } else {
            entry.ref_count -= 1;
        }
        true
    }

    /// Returns `DwmFlush` call count.
    #[must_use]
    pub fn flush_count(&self) -> usize {
        self.flush_count.load(Ordering::Relaxed)
    }

    /// Computes a Win32 `COLORREF` (`0x00BBGGRR`) for `GetThemeSysColor`.
    #[must_use]
    pub fn sys_color(&self, color_index: i32) -> u32 {
        let dark = self.apps_use_dark_mode();
        match (color_index, dark) {
            (COLOR_SCROLLBAR, false) => 0x00C8_C8C8,
            (COLOR_SCROLLBAR, true) => 0x002B_2B2B,
            (COLOR_BACKGROUND, false) => 0x0000_0000,
            (COLOR_BACKGROUND, true) => 0x001E_1E1E,
            (COLOR_ACTIVECAPTION, false) => 0x00D4_7800,
            (COLOR_ACTIVECAPTION, true) => 0x002D_2D2D,
            (COLOR_INACTIVECAPTION, false) => 0x00DB_CDBE,
            (COLOR_INACTIVECAPTION, true) => 0x0020_2020,
            (COLOR_MENU, false) => 0x00F0_F0F0,
            (COLOR_MENU, true) => 0x0025_2526,
            (COLOR_WINDOW, false) => 0x00FF_FFFF,
            (COLOR_WINDOW, true) => 0x001E_1E1E,
            (COLOR_WINDOWFRAME, false) => 0x0064_6464,
            (COLOR_WINDOWFRAME, true) => 0x003F_3F46,
            (COLOR_MENUTEXT | COLOR_WINDOWTEXT | COLOR_BTNTEXT, false) => 0x0000_0000,
            (COLOR_MENUTEXT | COLOR_WINDOWTEXT | COLOR_BTNTEXT, true) => 0x00F1_F1F1,
            (COLOR_CAPTIONTEXT, _) => 0x00FF_FFFF,
            (COLOR_HIGHLIGHT, _) => 0x00D7_7800,
            (COLOR_HIGHLIGHTTEXT, _) => 0x00FF_FFFF,
            (COLOR_BTNFACE, false) => 0x00F0_F0F0,
            (COLOR_BTNFACE, true) => 0x0033_3337,
            (COLOR_BTNSHADOW, false) => 0x00A0_A0A0,
            (COLOR_BTNSHADOW, true) => 0x001C_1C1C,
            (COLOR_GRAYTEXT, false) => 0x006D_6D6D,
            (COLOR_GRAYTEXT, true) => 0x0080_8080,
            (COLOR_BTNHIGHLIGHT, false) => 0x00FF_FFFF,
            (COLOR_BTNHIGHLIGHT, true) => 0x0046_464A,
            _ if dark => 0x001E_1E1E,
            _ => 0x00F0_F0F0,
        }
    }

    pub(super) fn set_window_theme(
        &self,
        hwnd: u64,
        sub_app_name: Option<String>,
        sub_id_list: Option<String>,
    ) {
        self.window_themes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                hwnd,
                WindowThemeOverride {
                    sub_app_name,
                    sub_id_list,
                },
            );
    }

    pub(super) fn allow_dark_mode_for_window(&self, hwnd: u64, allow: bool) -> bool {
        let mut map = self
            .dark_mode_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        map.insert(hwnd, allow);
        allow
    }

    pub(super) fn set_preferred_app_mode(&self, mode: i32) -> i32 {
        self.preferred_app_mode.swap(mode, Ordering::Relaxed)
    }

    /// Resets all tracked DWM & UxTheme state.
    pub fn reset(&self) {
        self.frame_margins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.theme_handles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.window_themes
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.dark_mode_windows
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.preferred_app_mode
            .store(PREFERRED_APP_MODE_DEFAULT, Ordering::Relaxed);
        self.flush_count.store(0, Ordering::Relaxed);
    }
}

#[inline]
fn valid_mut<T>(p: *mut T) -> bool {
    !p.is_null() && (p as usize) >= MIN_GUEST_PTR
}

#[inline]
fn valid_const<T>(p: *const T) -> bool {
    !p.is_null() && (p as usize) >= MIN_GUEST_PTR
}

#[inline]
fn record(dll: &str, sym: &str) {
    if let Some(rec) = default_os_ext().recorder() {
        rec.record_hle_call(dll, sym, HleCallDisposition::Handled);
    }
}

// ---- Win64 ABI Exports: dwmapi.dll ----

win64_abi_fn!(hle_dwm_is_composition_enabled(pf_enabled: *mut i32) -> i32 {
    record(DWMAPI_DLL, "DwmIsCompositionEnabled");
    if !valid_mut(pf_enabled) {
        return E_INVALIDARG;
    }
    unsafe { ptr::write_unaligned(pf_enabled, 1) };
    S_OK
});

win64_abi_fn!(hle_dwm_extend_frame_into_client_area(
    hwnd: *mut c_void,
    p_mar_inset: *const Margins,
) -> i32 {
    record(DWMAPI_DLL, "DwmExtendFrameIntoClientArea");
    if hwnd.is_null() {
        return E_HANDLE;
    }
    if !valid_const(p_mar_inset) {
        return E_INVALIDARG;
    }
    let margins = unsafe { ptr::read_unaligned(p_mar_inset) };
    default_os_ext()
        .dwm_uxtheme
        .frame_margins
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(hwnd as usize as u64, margins);
    S_OK
});

win64_abi_fn!(hle_dwm_flush() -> i32 {
    record(DWMAPI_DLL, "DwmFlush");
    default_os_ext()
        .dwm_uxtheme
        .flush_count
        .fetch_add(1, Ordering::Relaxed);
    S_OK
});

win64_abi_fn!(hle_dwm_get_colorization_color(
    pcr_colorization: *mut u32,
    pf_opaque_blend: *mut i32,
) -> i32 {
    record(DWMAPI_DLL, "DwmGetColorizationColor");
    if !valid_mut(pcr_colorization) || !valid_mut(pf_opaque_blend) {
        return E_INVALIDARG;
    }
    unsafe {
        ptr::write_unaligned(pcr_colorization, DEFAULT_COLORIZATION_ARGB);
        ptr::write_unaligned(pf_opaque_blend, 0);
    }
    S_OK
});

// ---- Win64 ABI Exports: uxtheme.dll ----

win64_abi_fn!(hle_open_theme_data_for_dpi(
    _hwnd: *mut c_void,
    psz_class_list: *const u16,
    dpi: u32,
) -> *mut c_void {
    record(UXTHEME_DLL, "OpenThemeDataForDpi");
    let Some(class_name) = (unsafe { read_wstr_bounded(psz_class_list, 128) }) else {
        return ptr::null_mut();
    };
    if class_name.is_empty() {
        return ptr::null_mut();
    }
    let handle = default_os_ext().dwm_uxtheme.open_theme(class_name, dpi);
    handle as *mut c_void
});

win64_abi_fn!(hle_get_theme_part_size(
    h_theme: *mut c_void,
    _hdc: *mut c_void,
    _i_part_id: i32,
    _i_state_id: i32,
    _prc: *const c_void,
    e_size: i32,
    psz: *mut Size,
) -> i32 {
    record(UXTHEME_DLL, "GetThemePartSize");
    if !valid_mut(psz) {
        return E_INVALIDARG;
    }
    let st = &default_os_ext().dwm_uxtheme;
    let Some(entry) = st.theme_entry(h_theme as usize) else {
        return E_HANDLE;
    };
    let scale = entry.dpi.max(96) as f32 / 96.0;
    let lower = entry.class_name.to_ascii_lowercase();
    let (base_w, base_h) = if lower.contains("scrollbar") {
        (17, 17)
    } else if lower.contains("button") {
        (13, 13)
    } else if lower.contains("window") {
        (32, 24)
    } else {
        (16, 16)
    };
    let mult = match e_size {
        TS_MIN => 1.0,
        TS_TRUE | TS_DRAW => scale,
        _ => scale,
    };
    unsafe {
        ptr::write_unaligned(
            psz,
            Size {
                cx: (base_w as f32 * mult).round() as i32,
                cy: (base_h as f32 * mult).round() as i32,
            },
        );
    }
    S_OK
});

win64_abi_fn!(hle_get_theme_color(
    h_theme: *mut c_void,
    _i_part_id: i32,
    _i_state_id: i32,
    i_prop_id: i32,
    p_color: *mut u32,
) -> i32 {
    record(UXTHEME_DLL, "GetThemeColor");
    if !valid_mut(p_color) {
        return E_INVALIDARG;
    }
    let st = &default_os_ext().dwm_uxtheme;
    if st.theme_entry(h_theme as usize).is_none() {
        return E_HANDLE;
    }
    // Common TMT_* color property IDs: TMT_TEXTCOLOR=3803, TMT_FILLCOLOR=3802, TMT_BORDERCOLOR=3801.
    let color = match i_prop_id {
        3803 => st.sys_color(COLOR_WINDOWTEXT),
        3802 => st.sys_color(COLOR_WINDOW),
        3801 => st.sys_color(COLOR_WINDOWFRAME),
        _ => st.sys_color(COLOR_BTNFACE),
    };
    unsafe { ptr::write_unaligned(p_color, color) };
    S_OK
});

win64_abi_fn!(hle_get_theme_sys_color(_h_theme: *mut c_void, i_color_id: i32) -> u32 {
    record(UXTHEME_DLL, "GetThemeSysColor");
    default_os_ext().dwm_uxtheme.sys_color(i_color_id)
});

win64_abi_fn!(hle_get_theme_int(
    h_theme: *mut c_void,
    _i_part_id: i32,
    _i_state_id: i32,
    _i_prop_id: i32,
    pi_val: *mut i32,
) -> i32 {
    record(UXTHEME_DLL, "GetThemeInt");
    if !valid_mut(pi_val) {
        return E_INVALIDARG;
    }
    if default_os_ext()
        .dwm_uxtheme
        .theme_entry(h_theme as usize)
        .is_none()
    {
        return E_HANDLE;
    }
    unsafe { ptr::write_unaligned(pi_val, 0) };
    S_OK
});

win64_abi_fn!(hle_get_theme_margins(
    h_theme: *mut c_void,
    _hdc: *mut c_void,
    _i_part_id: i32,
    _i_state_id: i32,
    _i_prop_id: i32,
    _prc: *const c_void,
    p_margins: *mut Margins,
) -> i32 {
    record(UXTHEME_DLL, "GetThemeMargins");
    if !valid_mut(p_margins) {
        return E_INVALIDARG;
    }
    if default_os_ext()
        .dwm_uxtheme
        .theme_entry(h_theme as usize)
        .is_none()
    {
        return E_HANDLE;
    }
    unsafe {
        ptr::write_unaligned(
            p_margins,
            Margins {
                cx_left_width: 2,
                cx_right_width: 2,
                cy_top_height: 2,
                cy_bottom_height: 2,
            },
        );
    }
    S_OK
});

win64_abi_fn!(hle_enable_theme_dialog_texture(hwnd: *mut c_void, _dw_flags: u32) -> i32 {
    record(UXTHEME_DLL, "EnableThemeDialogTexture");
    if hwnd.is_null() {
        return E_INVALIDARG;
    }
    S_OK
});

pub(super) fn lookup_export(dll: &str, sym: &str) -> Option<u64> {
    let addr: usize = match (dll, sym) {
        (DWMAPI_DLL, "DwmIsCompositionEnabled") => {
            hle_dwm_is_composition_enabled as *const () as usize
        }
        (DWMAPI_DLL, "DwmExtendFrameIntoClientArea") => {
            hle_dwm_extend_frame_into_client_area as *const () as usize
        }
        (DWMAPI_DLL, "DwmFlush") => hle_dwm_flush as *const () as usize,
        (DWMAPI_DLL, "DwmGetColorizationColor") => {
            hle_dwm_get_colorization_color as *const () as usize
        }
        (UXTHEME_DLL, "OpenThemeDataForDpi") => hle_open_theme_data_for_dpi as *const () as usize,
        (UXTHEME_DLL, "GetThemePartSize") => hle_get_theme_part_size as *const () as usize,
        (UXTHEME_DLL, "GetThemeColor") => hle_get_theme_color as *const () as usize,
        (UXTHEME_DLL, "GetThemeSysColor") => hle_get_theme_sys_color as *const () as usize,
        (UXTHEME_DLL, "GetThemeInt") => hle_get_theme_int as *const () as usize,
        (UXTHEME_DLL, "GetThemeMargins") => hle_get_theme_margins as *const () as usize,
        (UXTHEME_DLL, "EnableThemeDialogTexture") => {
            hle_enable_theme_dialog_texture as *const () as usize
        }
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn dwm_composition_margins_flush_and_colorization() {
        let mut enabled = 0i32;
        assert_eq!(
            unsafe { hle_dwm_is_composition_enabled(&mut enabled) },
            S_OK
        );
        assert_eq!(enabled, 1);

        let hwnd = 0x0040_1234usize as *mut c_void;
        let margins = Margins {
            cx_left_width: 0,
            cx_right_width: 0,
            cy_top_height: 32,
            cy_bottom_height: 0,
        };
        assert_eq!(
            unsafe { hle_dwm_extend_frame_into_client_area(hwnd, &margins) },
            S_OK
        );
        assert_eq!(
            default_os_ext()
                .dwm_uxtheme
                .window_frame_margins(hwnd as usize as u64),
            Some(margins)
        );
        assert_eq!(
            unsafe { hle_dwm_extend_frame_into_client_area(ptr::null_mut(), &margins) },
            E_HANDLE
        );

        let before = default_os_ext().dwm_uxtheme.flush_count();
        assert_eq!(unsafe { hle_dwm_flush() }, S_OK);
        assert_eq!(default_os_ext().dwm_uxtheme.flush_count(), before + 1);

        let mut argb = 0u32;
        let mut opaque = 1i32;
        assert_eq!(
            unsafe { hle_dwm_get_colorization_color(&mut argb, &mut opaque) },
            S_OK
        );
        assert_eq!(argb, DEFAULT_COLORIZATION_ARGB);
        assert_eq!(opaque, 0);
    }

    #[test]
    fn uxtheme_dpi_handles_metrics_and_colors() {
        let cls = wide_z("ScrollBar");
        let h_theme = unsafe { hle_open_theme_data_for_dpi(ptr::null_mut(), cls.as_ptr(), 192) };
        assert!(!h_theme.is_null());

        let mut sz = Size::default();
        assert_eq!(
            unsafe {
                hle_get_theme_part_size(
                    h_theme,
                    ptr::null_mut(),
                    1,
                    1,
                    ptr::null(),
                    TS_TRUE,
                    &mut sz,
                )
            },
            S_OK
        );
        assert_eq!(sz, Size { cx: 34, cy: 34 });

        let mut color = 0u32;
        assert_eq!(
            unsafe { hle_get_theme_color(h_theme, 1, 1, 3802, &mut color) },
            S_OK
        );
        let light_win = unsafe { hle_get_theme_sys_color(h_theme, COLOR_WINDOW) };
        assert_eq!(color, light_win);

        let mut val = -1i32;
        assert_eq!(
            unsafe { hle_get_theme_int(h_theme, 1, 1, 1, &mut val) },
            S_OK
        );
        assert_eq!(val, 0);

        let mut m = Margins::default();
        assert_eq!(
            unsafe {
                hle_get_theme_margins(h_theme, ptr::null_mut(), 1, 1, 1, ptr::null(), &mut m)
            },
            S_OK
        );
        assert_eq!(m.cx_left_width, 2);

        assert!(default_os_ext().dwm_uxtheme.close_theme(h_theme as usize));
        assert_eq!(
            unsafe { hle_get_theme_int(h_theme, 1, 1, 1, &mut val) },
            E_HANDLE
        );
        assert_eq!(
            unsafe { hle_enable_theme_dialog_texture(ptr::null_mut(), 0x06) },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe { hle_enable_theme_dialog_texture(0x1001usize as *mut c_void, 0x06) },
            S_OK
        );
    }
}
