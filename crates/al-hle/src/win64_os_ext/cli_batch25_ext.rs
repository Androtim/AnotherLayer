//! Sandboxed pure-Rust Win64 HLE extensions (`cli_batch25_ext`):
//! closes the 18 missing Linux HLE exports blocking Graphviz 16.1.3
//! `gvplugin_pango.dll` (`cairo-2.dll`, `gio-2.0-0.dll`) and `gvplugin_gd.dll`
//! (`libgd.dll`) from loading:
//! - `gdi32.dll` (11 exports for `cairo-2.dll`):
//!   - `ExtEscape`, `SetPolyFillMode`, `BeginPath`, `CloseFigure`, `EndPath`,
//!     `FillPath`, `SelectClipPath`, `SetMiterLimit`, `StrokePath`, `WidenPath`,
//!     `PolyBezierTo`
//! - `ucrtbase.dll` / `msvcrt.dll` (4 exports for `gio-2.0-0.dll`, `libgd.dll`, & `libtcc.dll`/`tcc.exe`):
//!   - `_rmtmp`, `__stdio_common_vswscanf`, `_snprintf`, `_vsnprintf`
//! - `msvcrt.dll` (1 forwarding export for TinyCC-compiled Win64 executables):
//!   - `_controlfp` (forwarding to `gui_apps_batch7`'s `ucrtbase.dll!_controlfp`)
//! - `msvcrt.dll` (7 legacy CRT data symbol exports for TinyCC `-run` in-memory execution):
//!   - `__argc`, `__argv`, `__wargv`, `_environ`, `_wenviron`, `_pgmptr`, `_wpgmptr`
//! - `shlwapi.dll` (1 ordinal export for `gio-2.0-0.dll`):
//!   - `#487` (`SHLoadIndirectString`, forwarding to `godot_batch5`)
//! - `msvcp140.dll` (4 exports for `libgd.dll`):
//!   - `?bad@ios_base@std@@QEBA_NXZ`
//!   - `?gcount@?$basic_istream@DU?$char_traits@D@std@@@std@@QEBA_JXZ`
//!   - `?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@V?$fpos@U_Mbstatet@@@2@@Z`
//!   - `?seekp@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@V?$fpos@U_Mbstatet@@@2@@Z`
//!
//! Built with Rust `std` only: zero external crates, zero host leaks, and zero GPU dependencies.

use super::default_os_ext;
use crate::resolver::ImportResolution;
use al_loader::canonical_module_name;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicPtr};
use std::sync::{Mutex, OnceLock};

const GDI32_DLL: &str = "gdi32.dll";
const MSVCP140_DLL: &str = "msvcp140.dll";
const MSVCRT_DLL: &str = "msvcrt.dll";
const SHLWAPI_DLL: &str = "shlwapi.dll";
const UCRTBASE_DLL: &str = "ucrtbase.dll";

const MIN_VALID_GUEST_PTR: usize = 0x10000;
const EINVAL: i32 = 22;

const ALTERNATE: i32 = 1;
const WINDING: i32 = 2;
const DEFAULT_MITER_LIMIT: f32 = 10.0;
const MAX_BEZIER_POINTS: u32 = 65_536;
const MAX_PATH_POINTS: usize = 131_072;

// MSVC `ios_base::_Mystate` bitmask at offset +16.
const IOS_BADBIT: i32 = 0x04;
const IOS_BASE_STATE_OFFSET: usize = 16;
// MSVC `basic_istream::_Chcount` offset.
const ISTREAM_GCOUNT_OFFSET: usize = 0x08;

const SYM_IOS_BAD: &str = "?bad@ios_base@std@@QEBA_NXZ";
const SYM_ISTREAM_GCOUNT: &str = "?gcount@?$basic_istream@DU?$char_traits@D@std@@@std@@QEBA_JXZ";
const SYM_ISTREAM_SEEKG_FPOS: &str =
    "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@V?$fpos@U_Mbstatet@@@2@@Z";
const SYM_OSTREAM_SEEKP_FPOS: &str =
    "?seekp@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@V?$fpos@U_Mbstatet@@@2@@Z";

#[cfg(target_arch = "x86_64")]
macro_rules! b25_abi_fn {
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must obey the Win64 ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
    };
}

#[cfg(not(target_arch = "x86_64"))]
macro_rules! b25_abi_fn {
    ($vis:vis $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// System ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must obey the system ABI contract and pass valid guest pointers
        /// matching the documented Microsoft Win32 SDK signature.
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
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

// ---- Per-DC GDI32 path, fill mode, and miter limit state ----

#[derive(Debug, Clone)]
struct DcSubpath {
    points: Vec<(i32, i32)>,
    closed: bool,
}

#[derive(Debug, Clone)]
struct DcPathState {
    poly_fill_mode: i32,
    miter_limit: f32,
    is_open: bool,
    has_finished_path: bool,
    subpaths: Vec<DcSubpath>,
    total_points: usize,
    clip_bounds: Option<[i32; 4]>,
}

impl Default for DcPathState {
    fn default() -> Self {
        Self {
            poly_fill_mode: ALTERNATE,
            miter_limit: DEFAULT_MITER_LIMIT,
            is_open: false,
            has_finished_path: false,
            subpaths: Vec::new(),
            total_points: 0,
            clip_bounds: None,
        }
    }
}

impl DcPathState {
    fn append_points(&mut self, pts: &[(i32, i32)]) {
        if pts.is_empty() || self.total_points >= MAX_PATH_POINTS {
            return;
        }
        let room = MAX_PATH_POINTS - self.total_points;
        let slice = &pts[..pts.len().min(room)];
        if self
            .subpaths
            .last()
            .map_or(true, |sp| sp.closed || sp.points.is_empty())
        {
            self.subpaths.push(DcSubpath {
                points: slice.to_vec(),
                closed: false,
            });
        } else if let Some(sp) = self.subpaths.last_mut() {
            let start = usize::from(sp.points.last() == slice.first());
            sp.points.extend_from_slice(&slice[start..]);
        }
        self.total_points += slice.len();
    }

    fn bounds(&self) -> Option<[i32; 4]> {
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        let mut any = false;
        for sp in &self.subpaths {
            for &(x, y) in &sp.points {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                any = true;
            }
        }
        any.then_some([
            min_x,
            min_y,
            max_x.saturating_add(1),
            max_y.saturating_add(1),
        ])
    }
}

fn dc_states() -> &'static Mutex<BTreeMap<usize, DcPathState>> {
    static STATES: OnceLock<Mutex<BTreeMap<usize, DcPathState>>> = OnceLock::new();
    STATES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn flatten_cubic_bezier(
    p0: (i32, i32),
    p1: (i32, i32),
    p2: (i32, i32),
    p3: (i32, i32),
    steps: usize,
    out: &mut Vec<(i32, i32)>,
) {
    let (x0, y0) = (p0.0 as f32, p0.1 as f32);
    let (x1, y1) = (p1.0 as f32, p1.1 as f32);
    let (x2, y2) = (p2.0 as f32, p2.1 as f32);
    let (x3, y3) = (p3.0 as f32, p3.1 as f32);
    for s in 1..=steps {
        let t = s as f32 / steps as f32;
        let u = 1.0 - t;
        let b0 = u * u * u;
        let b1 = 3.0 * u * u * t;
        let b2 = 3.0 * u * t * t;
        let b3 = t * t * t;
        let nx = (b0 * x0 + b1 * x1 + b2 * x2 + b3 * x3).round() as i32;
        let ny = (b0 * y0 + b1 * y1 + b2 * y2 + b3 * y3).round() as i32;
        out.push((nx, ny));
    }
}

// ---- gdi32.dll exports (cairo-2.dll) ----

b25_abi_fn!(pub hle_gdi_ext_escape(
    hdc: usize,
    _i_escape: i32,
    cj_input: i32,
    _lp_in_data: *const u8,
    cj_output: i32,
    _lp_out_data: *mut u8,
) -> i32 {
    if hdc == 0 || cj_input < 0 || cj_output < 0 {
        return -1;
    }
    // 0 honestly reports "escape not implemented" per Win32 SDK so callers like Cairo
    // fall back to standard GDI drawing paths instead of reading uninitialized output.
    0
});

b25_abi_fn!(pub hle_gdi_set_poly_fill_mode(hdc: usize, mode: i32) -> i32 {
    if hdc == 0 || (mode != ALTERNATE && mode != WINDING) {
        return 0;
    }
    let mut map = dc_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let st = map.entry(hdc).or_default();
    let prev = st.poly_fill_mode;
    st.poly_fill_mode = mode;
    prev
});

b25_abi_fn!(pub hle_gdi_begin_path(hdc: usize) -> i32 {
    if hdc == 0 {
        return 0;
    }
    let mut map = dc_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let st = map.entry(hdc).or_default();
    st.is_open = true;
    st.has_finished_path = false;
    st.subpaths.clear();
    st.total_points = 0;
    1
});

b25_abi_fn!(pub hle_gdi_close_figure(hdc: usize) -> i32 {
    if hdc == 0 {
        return 0;
    }
    let mut map = dc_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(st) = map.get_mut(&hdc) else {
        return 0;
    };
    if !st.is_open {
        return 0;
    }
    if let Some(sp) = st.subpaths.last_mut() {
        sp.closed = true;
    }
    1
});

b25_abi_fn!(pub hle_gdi_end_path(hdc: usize) -> i32 {
    if hdc == 0 {
        return 0;
    }
    let mut map = dc_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(st) = map.get_mut(&hdc) else {
        return 0;
    };
    if !st.is_open {
        return 0;
    }
    st.is_open = false;
    st.has_finished_path = true;
    1
});

b25_abi_fn!(pub hle_gdi_fill_path(hdc: usize) -> i32 {
    if hdc == 0 {
        return 0;
    }
    let (subpaths, had_path) = {
        let mut map = dc_states()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let st = map.entry(hdc).or_default();
        if st.is_open {
            return 0;
        }
        let had = st.has_finished_path;
        st.has_finished_path = false;
        st.total_points = 0;
        (std::mem::take(&mut st.subpaths), had)
    };
    if !had_path {
        return 0;
    }
    if let Some(brush) = super::godot_batch4::resolve_dc_brush(hdc) {
        let clip = super::godot_batch4::lookup_dc_clip_rect(hdc);
        let store = super::gdi_framebuffer::GdiFramebufferStore::global();
        for sp in &subpaths {
            if sp.points.len() >= 3 {
                super::gdi_raster::draw_polygon(store, hdc, &sp.points, Some(brush), None, clip);
            }
        }
    }
    1
});

b25_abi_fn!(pub hle_gdi_stroke_path(hdc: usize) -> i32 {
    if hdc == 0 {
        return 0;
    }
    let (subpaths, had_path) = {
        let mut map = dc_states()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let st = map.entry(hdc).or_default();
        if st.is_open {
            return 0;
        }
        let had = st.has_finished_path;
        st.has_finished_path = false;
        st.total_points = 0;
        (std::mem::take(&mut st.subpaths), had)
    };
    if !had_path {
        return 0;
    }
    if let Some(pen) = super::godot_batch4::resolve_dc_pen(hdc) {
        let clip = super::godot_batch4::lookup_dc_clip_rect(hdc);
        let store = super::gdi_framebuffer::GdiFramebufferStore::global();
        for sp in &subpaths {
            if sp.points.len() >= 2 {
                super::gdi_raster::draw_polyline(store, hdc, &sp.points, pen, clip);
                if sp.closed {
                    let first = sp.points[0];
                    let last = sp.points[sp.points.len() - 1];
                    super::gdi_raster::draw_line_thick(
                        store, hdc, last.0, last.1, first.0, first.1, pen.0, pen.1, clip,
                    );
                }
            }
        }
    }
    1
});

b25_abi_fn!(pub hle_gdi_widen_path(hdc: usize) -> i32 {
    if hdc == 0 {
        return 0;
    }
    let map = dc_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(st) = map.get(&hdc) else {
        return 0;
    };
    i32::from(!st.is_open && st.has_finished_path)
});

b25_abi_fn!(pub hle_gdi_select_clip_path(hdc: usize, mode: i32) -> i32 {
    if hdc == 0 || !(1..=5).contains(&mode) {
        return 0;
    }
    let mut map = dc_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let st = map.entry(hdc).or_default();
    if st.is_open || !st.has_finished_path {
        return 0;
    }
    if let Some(path_bounds) = st.bounds() {
        st.clip_bounds = match (mode, st.clip_bounds) {
            (5, _) | (_, None) => Some(path_bounds), // RGN_COPY
            (1, Some(prev)) => Some([
                prev[0].max(path_bounds[0]),
                prev[1].max(path_bounds[1]),
                prev[2].min(path_bounds[2]),
                prev[3].min(path_bounds[3]),
            ]), // RGN_AND
            (2, Some(prev)) => Some([
                prev[0].min(path_bounds[0]),
                prev[1].min(path_bounds[1]),
                prev[2].max(path_bounds[2]),
                prev[3].max(path_bounds[3]),
            ]), // RGN_OR
            (_, Some(prev)) => Some(prev),
        };
    }
    st.has_finished_path = false;
    st.subpaths.clear();
    st.total_points = 0;
    1
});

b25_abi_fn!(pub hle_gdi_set_miter_limit(hdc: usize, limit: f32, old: *mut f32) -> i32 {
    if hdc == 0 {
        return 0;
    }
    let mut map = dc_states()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let st = map.entry(hdc).or_default();
    let prev = st.miter_limit;
    if is_valid_mut_ptr(old) {
        // SAFETY: `old` passed guest writable pointer check.
        unsafe { ptr::write_unaligned(old, prev) };
    }
    st.miter_limit = if limit.is_finite() && limit >= 1.0 {
        limit
    } else {
        DEFAULT_MITER_LIMIT
    };
    1
});

b25_abi_fn!(pub hle_gdi_poly_bezier_to(hdc: usize, apt: *const i32, cpt: u32) -> i32 {
    if hdc == 0 || !is_valid_ptr(apt) || cpt < 3 || cpt % 3 != 0 || cpt > MAX_BEZIER_POINTS {
        return 0;
    }
    let count = cpt as usize;
    let mut pts = Vec::with_capacity(count + 1);
    let last_x = unsafe { ptr::read_unaligned(apt.add((count - 1) * 2)) };
    let last_y = unsafe { ptr::read_unaligned(apt.add((count - 1) * 2 + 1)) };
    let (start_x, start_y) = super::godot_batch4::move_dc_cursor(hdc, last_x, last_y);
    pts.push((start_x, start_y));
    for i in 0..count {
        // SAFETY: `apt` holds `count` Win32 `POINT` structs (`2 * i32` each).
        let x = unsafe { ptr::read_unaligned(apt.add(i * 2)) };
        let y = unsafe { ptr::read_unaligned(apt.add(i * 2 + 1)) };
        pts.push((x, y));
    }

    let path_is_open = {
        let mut map = dc_states()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(st) = map.get_mut(&hdc) {
            if st.is_open {
                let mut flat = Vec::with_capacity((count / 3) * 16 + 1);
                flat.push(pts[0]);
                let mut i = 0;
                while i + 3 < pts.len() {
                    flatten_cubic_bezier(pts[i], pts[i + 1], pts[i + 2], pts[i + 3], 16, &mut flat);
                    i += 3;
                }
                st.append_points(&flat);
                true
            } else {
                false
            }
        } else {
            false
        }
    };

    if !path_is_open {
        if let Some(pen) = super::godot_batch4::resolve_dc_pen(hdc) {
            let clip = super::godot_batch4::lookup_dc_clip_rect(hdc);
            super::gdi_raster::draw_poly_bezier(
                super::gdi_framebuffer::GdiFramebufferStore::global(),
                hdc,
                &pts,
                pen,
                clip,
            );
        }
    }
    1
});

// ---- ucrtbase.dll / msvcrt.dll exports (gio-2.0-0.dll & libgd.dll) ----

b25_abi_fn!(pub hle_crt_rmtmp() -> i32 {
    // No persistent OS-backed tmpfile table is tracked; returning 0 honestly matches
    // MSVC CRT `_rmtmp` when zero open temporary streams exist.
    0
});

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanLen {
    Default,
    Char,
    Short,
    Long,
    LongLong,
}

unsafe fn read_utf16_bounded(ptr_w: *const u16, max_units: usize) -> Option<String> {
    if !is_valid_ptr(ptr_w) {
        return None;
    }
    let mut units = Vec::new();
    let cap = max_units.min(65_536);
    for i in 0..cap {
        // SAFETY: bounded read from validated guest pointer.
        let u = unsafe { ptr::read_unaligned(ptr_w.add(i)) };
        if u == 0 {
            break;
        }
        units.push(u);
    }
    Some(String::from_utf16_lossy(&units))
}

unsafe fn vswscanf_impl(
    buffer: *const u16,
    buffer_count: usize,
    format: *const u16,
    arglist: *const u64,
) -> i32 {
    let (Some(src_str), Some(fmt_str)) = (
        unsafe { read_utf16_bounded(buffer, buffer_count) },
        unsafe { read_utf16_bounded(format, 8_192) },
    ) else {
        default_os_ext().cli_batch2_ext.set_errno(EINVAL);
        return -1;
    };

    let s: Vec<char> = src_str.chars().collect();
    let f: Vec<char> = fmt_str.chars().collect();
    let mut si = 0usize;
    let mut fi = 0usize;
    let mut arg_idx = 0usize;
    let mut assigned = 0i32;
    let mut any_conversion = false;

    let mut next_ptr = || -> Option<*mut c_void> {
        if !is_valid_ptr(arglist) {
            return None;
        }
        let val = unsafe { ptr::read_unaligned(arglist.add(arg_idx)) };
        arg_idx += 1;
        Some(val as usize as *mut c_void)
    };

    while fi < f.len() {
        if f[fi].is_whitespace() {
            while fi < f.len() && f[fi].is_whitespace() {
                fi += 1;
            }
            while si < s.len() && s[si].is_whitespace() {
                si += 1;
            }
            continue;
        }
        if f[fi] != '%' {
            if si >= s.len() {
                return if assigned == 0 && !any_conversion {
                    -1
                } else {
                    assigned
                };
            }
            if s[si] != f[fi] {
                return assigned;
            }
            si += 1;
            fi += 1;
            continue;
        }

        fi += 1;
        if fi >= f.len() {
            break;
        }
        if f[fi] == '%' {
            if si >= s.len() {
                return if assigned == 0 && !any_conversion {
                    -1
                } else {
                    assigned
                };
            }
            if s[si] != '%' {
                return assigned;
            }
            si += 1;
            fi += 1;
            continue;
        }

        let mut suppress = false;
        if f[fi] == '*' {
            suppress = true;
            fi += 1;
        }

        let mut width: Option<usize> = None;
        while fi < f.len() && f[fi].is_ascii_digit() {
            let cur = width.unwrap_or(0);
            width = Some(
                cur.saturating_mul(10)
                    .saturating_add((f[fi] as u8 - b'0') as usize),
            );
            fi += 1;
        }

        let mut len_mod = ScanLen::Default;
        if fi + 2 < f.len() && f[fi] == 'I' && f[fi + 1] == '6' && f[fi + 2] == '4' {
            len_mod = ScanLen::LongLong;
            fi += 3;
        } else if fi + 1 < f.len() && f[fi] == 'h' && f[fi + 1] == 'h' {
            len_mod = ScanLen::Char;
            fi += 2;
        } else if fi + 1 < f.len() && f[fi] == 'l' && f[fi + 1] == 'l' {
            len_mod = ScanLen::LongLong;
            fi += 2;
        } else if fi < f.len() {
            match f[fi] {
                'h' => {
                    len_mod = ScanLen::Short;
                    fi += 1;
                }
                'l' => {
                    len_mod = ScanLen::Long;
                    fi += 1;
                }
                'L' | 'z' | 't' => {
                    len_mod = ScanLen::LongLong;
                    fi += 1;
                }
                _ => {}
            }
        }

        if fi >= f.len() {
            break;
        }
        let spec = f[fi];
        fi += 1;
        any_conversion = true;

        if spec == 'n' {
            if !suppress {
                if let Some(p) = next_ptr() {
                    if is_valid_mut_ptr(p) {
                        unsafe { write_signed_int(p, si as i128, len_mod) };
                    }
                }
            }
            continue;
        }

        if spec != 'c' && spec != '[' {
            while si < s.len() && s[si].is_whitespace() {
                si += 1;
            }
        }

        if si >= s.len() {
            return if assigned == 0 { -1 } else { assigned };
        }

        let max_w = width.unwrap_or(usize::MAX);
        match spec {
            'd' | 'i' | 'u' | 'o' | 'x' | 'X' | 'p' => {
                let start = si;
                let mut tok = String::new();
                while si < s.len() && tok.len() < max_w {
                    let ch = s[si];
                    if (tok.is_empty() && (ch == '+' || ch == '-')) || ch.is_ascii_alphanumeric() {
                        tok.push(ch);
                        si += 1;
                    } else {
                        break;
                    }
                }
                let parsed_u: Option<u128> =
                    if spec == 'u' || spec == 'o' || spec == 'x' || spec == 'X' || spec == 'p' {
                        let base = match spec {
                            'o' => 8,
                            'x' | 'X' | 'p' => 16,
                            _ => 10,
                        };
                        let body = if base == 16 {
                            tok.strip_prefix("0x")
                                .or_else(|| tok.strip_prefix("0X"))
                                .unwrap_or(&tok)
                        } else {
                            &tok
                        };
                        u128::from_str_radix(body, base).ok()
                    } else {
                        None
                    };
                let parsed_s: Option<i128> = if spec == 'd' || spec == 'i' {
                    let (neg, rest) = if let Some(r) = tok.strip_prefix('-') {
                        (true, r)
                    } else if let Some(r) = tok.strip_prefix('+') {
                        (false, r)
                    } else {
                        (false, tok.as_str())
                    };
                    let (base, digits) = if spec == 'i' {
                        if let Some(h) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X"))
                        {
                            (16, h)
                        } else if rest.starts_with('0') && rest.len() > 1 {
                            (8, &rest[1..])
                        } else {
                            (10, rest)
                        }
                    } else {
                        (10, rest)
                    };
                    i128::from_str_radix(digits, base)
                        .ok()
                        .map(|v| if neg { -v } else { v })
                } else {
                    None
                };

                if si == start || (parsed_s.is_none() && parsed_u.is_none()) {
                    return assigned;
                }
                if !suppress {
                    let Some(p) = next_ptr() else {
                        return assigned;
                    };
                    if !is_valid_mut_ptr(p) {
                        return assigned;
                    }
                    if spec == 'p' {
                        let v = parsed_u.unwrap_or(0) as usize;
                        unsafe { ptr::write_unaligned(p.cast::<usize>(), v) };
                    } else if let Some(v) = parsed_s {
                        unsafe { write_signed_int(p, v, len_mod) };
                    } else if let Some(v) = parsed_u {
                        unsafe { write_unsigned_int(p, v, len_mod) };
                    }
                    assigned += 1;
                }
            }
            'f' | 'e' | 'E' | 'g' | 'G' => {
                let mut tok = String::new();
                while si < s.len() && tok.len() < max_w {
                    let ch = s[si];
                    if ch.is_ascii_digit() || matches!(ch, '+' | '-' | '.' | 'e' | 'E') {
                        tok.push(ch);
                        si += 1;
                    } else {
                        break;
                    }
                }
                let Ok(val) = tok.parse::<f64>() else {
                    return assigned;
                };
                if !suppress {
                    let Some(p) = next_ptr() else {
                        return assigned;
                    };
                    if !is_valid_mut_ptr(p) {
                        return assigned;
                    }
                    if len_mod == ScanLen::Long || len_mod == ScanLen::LongLong {
                        unsafe { ptr::write_unaligned(p.cast::<f64>(), val) };
                    } else {
                        unsafe { ptr::write_unaligned(p.cast::<f32>(), val as f32) };
                    }
                    assigned += 1;
                }
            }
            's' => {
                let mut out = String::new();
                while si < s.len() && !s[si].is_whitespace() && out.chars().count() < max_w {
                    out.push(s[si]);
                    si += 1;
                }
                if out.is_empty() {
                    return assigned;
                }
                if !suppress {
                    let Some(p) = next_ptr() else {
                        return assigned;
                    };
                    if !is_valid_mut_ptr(p) {
                        return assigned;
                    }
                    if len_mod == ScanLen::Short {
                        let bytes = out.as_bytes();
                        unsafe {
                            ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
                            *p.cast::<u8>().add(bytes.len()) = 0;
                        }
                    } else {
                        let mut wide: Vec<u16> = out.encode_utf16().collect();
                        wide.push(0);
                        unsafe {
                            ptr::copy_nonoverlapping(wide.as_ptr(), p.cast::<u16>(), wide.len());
                        }
                    }
                    assigned += 1;
                }
            }
            'c' => {
                let count = width.unwrap_or(1);
                if si + count > s.len() {
                    return assigned;
                }
                let slice = &s[si..si + count];
                si += count;
                if !suppress {
                    let Some(p) = next_ptr() else {
                        return assigned;
                    };
                    if !is_valid_mut_ptr(p) {
                        return assigned;
                    }
                    if len_mod == ScanLen::Short {
                        for (i, &ch) in slice.iter().enumerate() {
                            unsafe { ptr::write_unaligned(p.cast::<u8>().add(i), ch as u8) };
                        }
                    } else {
                        let mut woff = 0usize;
                        for &ch in slice {
                            let mut enc = [0u16; 2];
                            for u in ch.encode_utf16(&mut enc) {
                                unsafe { ptr::write_unaligned(p.cast::<u16>().add(woff), *u) };
                                woff += 1;
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            '[' => {
                let negate = if fi < f.len() && f[fi] == '^' {
                    fi += 1;
                    true
                } else {
                    false
                };
                let mut set = Vec::new();
                if fi < f.len() && f[fi] == ']' {
                    set.push(']');
                    fi += 1;
                }
                while fi < f.len() && f[fi] != ']' {
                    set.push(f[fi]);
                    fi += 1;
                }
                if fi < f.len() && f[fi] == ']' {
                    fi += 1;
                }
                let mut out = String::new();
                while si < s.len() && out.chars().count() < max_w {
                    let ch = s[si];
                    let in_set = set.contains(&ch);
                    if in_set == negate {
                        break;
                    }
                    out.push(ch);
                    si += 1;
                }
                if out.is_empty() {
                    return assigned;
                }
                if !suppress {
                    let Some(p) = next_ptr() else {
                        return assigned;
                    };
                    if !is_valid_mut_ptr(p) {
                        return assigned;
                    }
                    if len_mod == ScanLen::Short {
                        let bytes = out.as_bytes();
                        unsafe {
                            ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
                            *p.cast::<u8>().add(bytes.len()) = 0;
                        }
                    } else {
                        let mut wide: Vec<u16> = out.encode_utf16().collect();
                        wide.push(0);
                        unsafe {
                            ptr::copy_nonoverlapping(wide.as_ptr(), p.cast::<u16>(), wide.len());
                        }
                    }
                    assigned += 1;
                }
            }
            _ => return assigned,
        }
    }

    assigned
}

unsafe fn write_signed_int(p: *mut c_void, v: i128, len_mod: ScanLen) {
    match len_mod {
        ScanLen::Char => unsafe { ptr::write_unaligned(p.cast::<i8>(), v as i8) },
        ScanLen::Short => unsafe { ptr::write_unaligned(p.cast::<i16>(), v as i16) },
        ScanLen::LongLong => unsafe { ptr::write_unaligned(p.cast::<i64>(), v as i64) },
        ScanLen::Default | ScanLen::Long => unsafe {
            ptr::write_unaligned(p.cast::<i32>(), v as i32)
        },
    }
}

unsafe fn write_unsigned_int(p: *mut c_void, v: u128, len_mod: ScanLen) {
    match len_mod {
        ScanLen::Char => unsafe { ptr::write_unaligned(p.cast::<u8>(), v as u8) },
        ScanLen::Short => unsafe { ptr::write_unaligned(p.cast::<u16>(), v as u16) },
        ScanLen::LongLong => unsafe { ptr::write_unaligned(p.cast::<u64>(), v as u64) },
        ScanLen::Default | ScanLen::Long => unsafe {
            ptr::write_unaligned(p.cast::<u32>(), v as u32)
        },
    }
}

b25_abi_fn!(pub hle_crt_stdio_common_vswscanf(
    _options: u64,
    buffer: *const u16,
    buffer_count: usize,
    format: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    unsafe { vswscanf_impl(buffer, buffer_count, format, arglist) }
});

const MAX_CSTR_LEN: usize = 65_536;

unsafe fn read_cstr_bounded(p: *const u8, max_len: usize) -> Option<String> {
    if !is_valid_ptr(p) {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..max_len {
        let b = unsafe { *p.add(i) };
        if b == 0 {
            return Some(String::from_utf8_lossy(&bytes).into_owned());
        }
        bytes.push(b);
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

/// Legacy MSVCRT `_vsnprintf` / `_snprintf` writer.
///
/// Matches Microsoft's legacy `_snprintf` contract:
/// - If `len < count`, writes `len` bytes plus a NUL terminator and returns `len`.
/// - If `len == count`, writes `count` bytes (no room for NUL terminator) and returns `count`.
/// - If `len > count`, writes `count` bytes (no room for NUL terminator) and returns `-1`.
/// - If `count == 0`, does not dereference `buffer`; returns `0` for empty output or `-1` otherwise.
unsafe fn legacy_vsnprintf_impl(
    buffer: *mut u8,
    count: usize,
    format: *const u8,
    arglist: *const u64,
) -> i32 {
    if count > 0 && !is_valid_mut_ptr(buffer) {
        default_os_ext().cli_batch2_ext.set_errno(EINVAL);
        return -1;
    }
    let Some(fmt) = (unsafe { read_cstr_bounded(format, MAX_CSTR_LEN) }) else {
        default_os_ext().cli_batch2_ext.set_errno(EINVAL);
        return -1;
    };
    let formatted = unsafe { super::ucrt_cli_ext::format_ucrt_printf(&fmt, arglist) };
    let bytes = formatted.as_bytes();
    if count > 0 {
        let copy_n = bytes.len().min(count);
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, copy_n);
            if copy_n < count {
                ptr::write_unaligned(buffer.add(copy_n), 0);
            }
        }
    }
    if bytes.len() <= count {
        i32::try_from(bytes.len()).unwrap_or(-1)
    } else {
        -1
    }
}

b25_abi_fn!(pub hle_crt_vsnprintf(
    buffer: *mut u8,
    count: usize,
    format: *const u8,
    arglist: *const u64,
) -> i32 {
    unsafe { legacy_vsnprintf_impl(buffer, count, format, arglist) }
});

b25_abi_fn!(pub hle_crt_snprintf(
    buffer: *mut u8,
    count: usize,
    format: *const u8,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    a9: u64,
) -> i32 {
    let args = [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9];
    unsafe { legacy_vsnprintf_impl(buffer, count, format, args.as_ptr()) }
});

// ---- msvcp140.dll exports (libgd.dll) ----

b25_abi_fn!(pub hle_ios_base_bad(this: *const u8) -> u8 {
    if !is_valid_ptr(this) {
        return 1;
    }
    // SAFETY: `ios_base::_Mystate` sits at offset +16 on MSVC x64 (matching `gui_apps_batch3`).
    let state = unsafe { ptr::read_unaligned(this.add(IOS_BASE_STATE_OFFSET).cast::<i32>()) };
    u8::from((state & IOS_BADBIT) != 0)
});

b25_abi_fn!(pub hle_istream_gcount(this: *const u8) -> i64 {
    if !is_valid_ptr(this) {
        return 0;
    }
    // SAFETY: `basic_istream::_Chcount` sits at offset +0x08 on MSVC x64 (matching `msvcp140_ext`).
    unsafe { ptr::read_unaligned(this.add(ISTREAM_GCOUNT_OFFSET).cast::<i64>()) }
});

b25_abi_fn!(pub hle_istream_seekg_fpos(
    this: *mut c_void,
    _pos: *const [i64; 3],
) -> *mut c_void {
    this
});

b25_abi_fn!(pub hle_ostream_seekp_fpos(
    this: *mut c_void,
    _pos: *const [i64; 3],
) -> *mut c_void {
    this
});

/// Returns a pointer to a stable writable `msvcrt.dll` legacy CRT data symbol.
///
/// `_environ` and `_wenviron` delegate directly to `ucrt_cli_ext::hle_crt_p_environ`
/// and `hle_crt_p_wenviron` so `GetProcAddress(msvcrt, "_environ")` points at the
/// exact live environment slot installed by `al-runtime`. `_pgmptr` reuses
/// `gui_apps_batch8::hle_p_pgmptr`. `__argc`, `__argv`, `__wargv`, and `_wpgmptr`
/// provide safe, initialized, writable pointer slots with valid NUL-terminated defaults.
#[repr(transparent)]
struct SyncPtrArray<T, const N: usize>([*const T; N]);
// SAFETY: Arrays only hold immutable pointers to `'static` NUL-terminated literals or null.
unsafe impl<T, const N: usize> Sync for SyncPtrArray<T, N> {}

static DEFAULT_PROG_A: &[u8] = b"app.exe\0";
static DEFAULT_PROG_W: &[u16] = &[
    b'a' as u16,
    b'p' as u16,
    b'p' as u16,
    b'.' as u16,
    b'e' as u16,
    b'x' as u16,
    b'e' as u16,
    0,
];
static DEFAULT_ARGV_PTRS: SyncPtrArray<u8, 2> =
    SyncPtrArray([DEFAULT_PROG_A.as_ptr(), ptr::null()]);
static DEFAULT_WARGV_PTRS: SyncPtrArray<u16, 2> =
    SyncPtrArray([DEFAULT_PROG_W.as_ptr(), ptr::null()]);

static MSVCRT_ARGC_CELL: AtomicI32 = AtomicI32::new(1);
static MSVCRT_ARGV_CELL: AtomicPtr<*const u8> =
    AtomicPtr::new(DEFAULT_ARGV_PTRS.0.as_ptr().cast_mut());
static MSVCRT_WARGV_CELL: AtomicPtr<*const u16> =
    AtomicPtr::new(DEFAULT_WARGV_PTRS.0.as_ptr().cast_mut());
static MSVCRT_WPGMPTR_CELL: AtomicPtr<u16> = AtomicPtr::new(DEFAULT_PROG_W.as_ptr().cast_mut());

/// Classifies symbols implemented by `cli_batch25_ext`.
#[must_use]
pub fn classify_export(module_stem: &str, name: &str) -> Option<ImportResolution> {
    let canonical = canonical_module_name(module_stem);
    match (canonical.as_str(), name) {
        (
            GDI32_DLL,
            "ExtEscape" | "SetPolyFillMode" | "BeginPath" | "CloseFigure" | "EndPath" | "FillPath"
            | "SelectClipPath" | "SetMiterLimit" | "StrokePath" | "WidenPath" | "PolyBezierTo",
        )
        | (
            UCRTBASE_DLL | MSVCRT_DLL,
            "_rmtmp" | "__stdio_common_vswscanf" | "_snprintf" | "_vsnprintf",
        )
        | (
            MSVCRT_DLL,
            "_controlfp" | "__argc" | "__argv" | "__wargv" | "_environ" | "_wenviron" | "_pgmptr"
            | "_wpgmptr",
        )
        | (SHLWAPI_DLL, "#487")
        | (
            MSVCP140_DLL,
            SYM_IOS_BAD | SYM_ISTREAM_GCOUNT | SYM_ISTREAM_SEEKG_FPOS | SYM_OSTREAM_SEEKP_FPOS,
        ) => Some(ImportResolution::HleImplemented),
        _ => None,
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let addr = match (canonical_dll, sym_name) {
        (GDI32_DLL, "ExtEscape") => hle_gdi_ext_escape as *const () as usize,
        (GDI32_DLL, "SetPolyFillMode") => hle_gdi_set_poly_fill_mode as *const () as usize,
        (GDI32_DLL, "BeginPath") => hle_gdi_begin_path as *const () as usize,
        (GDI32_DLL, "CloseFigure") => hle_gdi_close_figure as *const () as usize,
        (GDI32_DLL, "EndPath") => hle_gdi_end_path as *const () as usize,
        (GDI32_DLL, "FillPath") => hle_gdi_fill_path as *const () as usize,
        (GDI32_DLL, "SelectClipPath") => hle_gdi_select_clip_path as *const () as usize,
        (GDI32_DLL, "SetMiterLimit") => hle_gdi_set_miter_limit as *const () as usize,
        (GDI32_DLL, "StrokePath") => hle_gdi_stroke_path as *const () as usize,
        (GDI32_DLL, "WidenPath") => hle_gdi_widen_path as *const () as usize,
        (GDI32_DLL, "PolyBezierTo") => hle_gdi_poly_bezier_to as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_rmtmp") => hle_crt_rmtmp as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "__stdio_common_vswscanf") => {
            hle_crt_stdio_common_vswscanf as *const () as usize
        }
        (UCRTBASE_DLL | MSVCRT_DLL, "_snprintf") => hle_crt_snprintf as *const () as usize,
        (UCRTBASE_DLL | MSVCRT_DLL, "_vsnprintf") => hle_crt_vsnprintf as *const () as usize,
        (MSVCRT_DLL, "_controlfp") => {
            return super::gui_apps_batch7::lookup_export(UCRTBASE_DLL, "_controlfp");
        }
        (MSVCRT_DLL, "__argc") => MSVCRT_ARGC_CELL.as_ptr() as usize,
        (MSVCRT_DLL, "__argv") => MSVCRT_ARGV_CELL.as_ptr() as usize,
        (MSVCRT_DLL, "__wargv") => MSVCRT_WARGV_CELL.as_ptr() as usize,
        (MSVCRT_DLL, "_environ") => unsafe { super::ucrt_cli_ext::hle_crt_p_environ() as usize },
        (MSVCRT_DLL, "_wenviron") => unsafe { super::ucrt_cli_ext::hle_crt_p_wenviron() as usize },
        (MSVCRT_DLL, "_pgmptr") => unsafe { super::gui_apps_batch8::hle_p_pgmptr() as usize },
        (MSVCRT_DLL, "_wpgmptr") => MSVCRT_WPGMPTR_CELL.as_ptr() as usize,
        (SHLWAPI_DLL, "#487") => {
            return super::godot_batch5::lookup_export(SHLWAPI_DLL, "SHLoadIndirectString");
        }
        (MSVCP140_DLL, SYM_IOS_BAD) => hle_ios_base_bad as *const () as usize,
        (MSVCP140_DLL, SYM_ISTREAM_GCOUNT) => hle_istream_gcount as *const () as usize,
        (MSVCP140_DLL, SYM_ISTREAM_SEEKG_FPOS) => hle_istream_seekg_fpos as *const () as usize,
        (MSVCP140_DLL, SYM_OSTREAM_SEEKP_FPOS) => hle_ostream_seekp_fpos as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::{classify_win64_os_symbol, lookup_win64_os_export};

    #[test]
    fn all_18_exports_resolve_via_win64_os_ext() {
        let syms = [
            ("gdi32.dll", "ExtEscape"),
            ("gdi32.dll", "SetPolyFillMode"),
            ("gdi32.dll", "BeginPath"),
            ("gdi32.dll", "CloseFigure"),
            ("gdi32.dll", "EndPath"),
            ("gdi32.dll", "FillPath"),
            ("gdi32.dll", "SelectClipPath"),
            ("gdi32.dll", "SetMiterLimit"),
            ("gdi32.dll", "StrokePath"),
            ("gdi32.dll", "WidenPath"),
            ("gdi32.dll", "PolyBezierTo"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "_rmtmp"),
            ("api-ms-win-crt-stdio-l1-1-0.dll", "__stdio_common_vswscanf"),
            ("msvcrt.dll", "_snprintf"),
            ("msvcrt.dll", "_vsnprintf"),
            ("msvcrt.dll", "_controlfp"),
            ("msvcrt.dll", "__argc"),
            ("msvcrt.dll", "__argv"),
            ("msvcrt.dll", "__wargv"),
            ("msvcrt.dll", "_environ"),
            ("msvcrt.dll", "_wenviron"),
            ("msvcrt.dll", "_pgmptr"),
            ("msvcrt.dll", "_wpgmptr"),
            ("ucrtbase.dll", "_snprintf"),
            ("ucrtbase.dll", "_vsnprintf"),
            ("shlwapi.dll", "#487"),
            ("msvcp140.dll", SYM_IOS_BAD),
            ("msvcp140.dll", SYM_ISTREAM_GCOUNT),
            ("msvcp140.dll", SYM_ISTREAM_SEEKG_FPOS),
            ("msvcp140.dll", SYM_OSTREAM_SEEKP_FPOS),
        ];
        for (dll, sym) in syms {
            assert_eq!(
                classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classify failed for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "lookup failed for {dll}!{sym}"
            );
        }
        assert_eq!(
            lookup_win64_os_export("shlwapi.dll", "#487"),
            lookup_win64_os_export("shlwapi.dll", "SHLoadIndirectString")
        );
        assert_eq!(
            lookup_win64_os_export("msvcrt.dll", "_controlfp"),
            lookup_win64_os_export("ucrtbase.dll", "_controlfp")
        );
    }

    #[test]
    fn gdi32_path_and_state_roundtrip() {
        let hdc = 0xCAFE_0646usize;
        unsafe {
            assert_eq!(
                hle_gdi_ext_escape(0, 8, 0, ptr::null(), 0, ptr::null_mut()),
                -1
            );
            assert_eq!(
                hle_gdi_ext_escape(hdc, 8, -1, ptr::null(), 0, ptr::null_mut()),
                -1
            );
            assert_eq!(
                hle_gdi_ext_escape(hdc, 8, 0, ptr::null(), 0, ptr::null_mut()),
                0
            );

            assert_eq!(hle_gdi_set_poly_fill_mode(hdc, 99), 0);
            assert_eq!(hle_gdi_set_poly_fill_mode(hdc, WINDING), ALTERNATE);
            assert_eq!(hle_gdi_set_poly_fill_mode(hdc, ALTERNATE), WINDING);

            let mut old_miter = 0.0f32;
            assert_eq!(hle_gdi_set_miter_limit(hdc, 4.5, &mut old_miter), 1);
            assert!((old_miter - DEFAULT_MITER_LIMIT).abs() < 1e-6);
            assert_eq!(hle_gdi_set_miter_limit(hdc, 0.25, &mut old_miter), 1);
            assert!((old_miter - 4.5).abs() < 1e-6);
            assert_eq!(hle_gdi_set_miter_limit(hdc, 2.0, &mut old_miter), 1);
            assert!((old_miter - DEFAULT_MITER_LIMIT).abs() < 1e-6);

            assert_eq!(hle_gdi_end_path(hdc), 0);
            assert_eq!(hle_gdi_widen_path(hdc), 0);
            assert_eq!(hle_gdi_fill_path(hdc), 0);
            assert_eq!(hle_gdi_stroke_path(hdc), 0);
            assert_eq!(hle_gdi_select_clip_path(hdc, 5), 0);

            assert_eq!(hle_gdi_begin_path(hdc), 1);
            let pts = [10i32, 0, 20, 30, 30, 30];
            assert_eq!(hle_gdi_poly_bezier_to(hdc, pts.as_ptr(), 2), 0);
            assert_eq!(hle_gdi_poly_bezier_to(hdc, pts.as_ptr(), 3), 1);
            assert_eq!(hle_gdi_close_figure(hdc), 1);
            assert_eq!(hle_gdi_end_path(hdc), 1);
            assert_eq!(hle_gdi_widen_path(hdc), 1);
            assert_eq!(hle_gdi_stroke_path(hdc), 1);
            assert_eq!(hle_gdi_widen_path(hdc), 0);

            assert_eq!(hle_gdi_begin_path(hdc), 1);
            assert_eq!(hle_gdi_poly_bezier_to(hdc, pts.as_ptr(), 3), 1);
            assert_eq!(hle_gdi_end_path(hdc), 1);
            assert_eq!(hle_gdi_fill_path(hdc), 1);

            assert_eq!(hle_gdi_begin_path(hdc), 1);
            assert_eq!(hle_gdi_poly_bezier_to(hdc, pts.as_ptr(), 3), 1);
            assert_eq!(hle_gdi_end_path(hdc), 1);
            assert_eq!(hle_gdi_select_clip_path(hdc, 5), 1);
            assert_eq!(hle_gdi_select_clip_path(hdc, 9), 0);
        }
        // Clean up test DC entry.
        dc_states()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hdc);
    }

    #[test]
    fn crt_rmtmp_and_vswscanf_roundtrip() {
        unsafe {
            assert_eq!(hle_crt_rmtmp(), 0);
            assert_eq!(
                hle_crt_stdio_common_vswscanf(
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                    ptr::null()
                ),
                -1
            );

            let input: Vec<u16> = "42 0x1f 3.25 hello\0".encode_utf16().collect();
            let fmt: Vec<u16> = "%d %x %lf %ls\0".encode_utf16().collect();
            let mut iv = 0i32;
            let mut hv = 0u32;
            let mut fv = 0.0f64;
            let mut sv = [0u16; 32];
            let args = [
                &raw mut iv as usize as u64,
                &raw mut hv as usize as u64,
                &raw mut fv as usize as u64,
                sv.as_mut_ptr() as usize as u64,
            ];
            let got = hle_crt_stdio_common_vswscanf(
                0,
                input.as_ptr(),
                input.len(),
                fmt.as_ptr(),
                ptr::null_mut(),
                args.as_ptr(),
            );
            assert_eq!(got, 4);
            assert_eq!(iv, 42);
            assert_eq!(hv, 0x1f);
            assert!((fv - 3.25).abs() < 1e-9);
            let nul = sv.iter().position(|&u| u == 0).unwrap();
            assert_eq!(String::from_utf16_lossy(&sv[..nul]), "hello");

            let input_n: Vec<u16> = "abc\0".encode_utf16().collect();
            let fmt_n: Vec<u16> = "%2c%n\0".encode_utf16().collect();
            let mut chars = [0u16; 4];
            let mut pos = 0i32;
            let args_n = [
                chars.as_mut_ptr() as usize as u64,
                &raw mut pos as usize as u64,
            ];
            let got_n = hle_crt_stdio_common_vswscanf(
                0,
                input_n.as_ptr(),
                input_n.len(),
                fmt_n.as_ptr(),
                ptr::null_mut(),
                args_n.as_ptr(),
            );
            assert_eq!(got_n, 1);
            assert_eq!(&chars[..2], &[b'a' as u16, b'b' as u16]);
            assert_eq!(pos, 2);
        }
    }

    #[test]
    fn msvcp140_ios_helpers_roundtrip() {
        let mut fake = [0u8; 64];
        unsafe {
            assert_eq!(hle_ios_base_bad(ptr::null()), 1);
            assert_eq!(hle_ios_base_bad(fake.as_ptr()), 0);
            ptr::write_unaligned(
                fake.as_mut_ptr().add(IOS_BASE_STATE_OFFSET).cast::<i32>(),
                IOS_BADBIT,
            );
            assert_eq!(hle_ios_base_bad(fake.as_ptr()), 1);

            assert_eq!(hle_istream_gcount(ptr::null()), 0);
            ptr::write_unaligned(
                fake.as_mut_ptr().add(ISTREAM_GCOUNT_OFFSET).cast::<i64>(),
                123,
            );
            assert_eq!(hle_istream_gcount(fake.as_ptr()), 123);

            let fpos = [7i64, 0, 0];
            assert_eq!(
                hle_istream_seekg_fpos(fake.as_mut_ptr().cast(), &fpos),
                fake.as_mut_ptr().cast()
            );
            assert_eq!(
                hle_ostream_seekp_fpos(fake.as_mut_ptr().cast(), &fpos),
                fake.as_mut_ptr().cast()
            );
        }
    }

    #[test]
    fn msvcrt_snprintf_and_vsnprintf_legacy_semantics() {
        unsafe {
            // Invalid args.
            assert_eq!(
                hle_crt_snprintf(
                    ptr::null_mut(),
                    8,
                    c"hi".as_ptr().cast(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0
                ),
                -1
            );
            let mut small = [0xAAu8; 16];
            assert_eq!(
                hle_crt_snprintf(
                    small.as_mut_ptr(),
                    8,
                    ptr::null(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0
                ),
                -1
            );

            // count == 0 with NULL buffer: empty -> 0, non-empty -> -1.
            assert_eq!(
                hle_crt_snprintf(
                    ptr::null_mut(),
                    0,
                    c"".as_ptr().cast(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0
                ),
                0
            );
            assert_eq!(
                hle_crt_snprintf(
                    ptr::null_mut(),
                    0,
                    c"abc".as_ptr().cast(),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0
                ),
                -1
            );

            // Normal fit: NUL-terminated and returns formatted length.
            let mut buf = [0xCCu8; 64];
            let s = b"tcc\0";
            let n = hle_crt_snprintf(
                buf.as_mut_ptr(),
                buf.len(),
                c"%s %d 0x%x".as_ptr().cast(),
                s.as_ptr() as usize as u64,
                927,
                0x2a,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            );
            assert_eq!(n, 12);
            assert_eq!(&buf[..13], b"tcc 927 0x2a\0");

            // Exact fit (len == count): writes count bytes, returns count, no NUL written past end.
            let mut exact = [0xEEu8; 8];
            let ne = hle_crt_snprintf(
                exact.as_mut_ptr(),
                5,
                c"hello".as_ptr().cast(),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            );
            assert_eq!(ne, 5);
            assert_eq!(&exact[..6], b"hello\xEE");

            // Truncation (len > count): writes count bytes, returns -1.
            let mut trunc = [0xDDu8; 8];
            let nt = hle_crt_snprintf(
                trunc.as_mut_ptr(),
                4,
                c"abcdef".as_ptr().cast(),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            );
            assert_eq!(nt, -1);
            assert_eq!(&trunc[..5], b"abcd\xDD");

            // _vsnprintf roundtrip with va_list slots.
            let name = b"fib\0";
            let va = [name.as_ptr() as usize as u64, 55u64];
            let nv = hle_crt_vsnprintf(
                buf.as_mut_ptr(),
                buf.len(),
                c"%s=%u".as_ptr().cast(),
                va.as_ptr(),
            );
            assert_eq!(nv, 6);
            assert_eq!(&buf[..7], b"fib=55\0");
        }
    }

    #[test]
    fn msvcrt_legacy_data_symbols_resolve_to_valid_pointers() {
        let p_argc = lookup_win64_os_export("msvcrt.dll", "__argc").unwrap() as usize as *const i32;
        let p_argv = lookup_win64_os_export("msvcrt.dll", "__argv").unwrap() as usize
            as *const *const *const u8;
        let p_wargv = lookup_win64_os_export("msvcrt.dll", "__wargv").unwrap() as usize
            as *const *const *const u16;
        let p_environ = lookup_win64_os_export("msvcrt.dll", "_environ").unwrap() as usize
            as *const *const *const u8;
        let p_wenviron = lookup_win64_os_export("msvcrt.dll", "_wenviron").unwrap() as usize
            as *const *const *const u16;
        let p_pgmptr =
            lookup_win64_os_export("msvcrt.dll", "_pgmptr").unwrap() as usize as *const *const u8;
        let p_wpgmptr =
            lookup_win64_os_export("msvcrt.dll", "_wpgmptr").unwrap() as usize as *const *const u16;

        assert!(!p_argc.is_null());
        assert!(!p_argv.is_null());
        assert!(!p_wargv.is_null());
        assert!(!p_environ.is_null());
        assert!(!p_wenviron.is_null());
        assert!(!p_pgmptr.is_null());
        assert!(!p_wpgmptr.is_null());

        unsafe {
            assert_eq!(*p_argc, 1);
            let argv = *p_argv;
            assert!(!argv.is_null());
            assert!(!(*argv).is_null());
            assert!((*argv.add(1)).is_null());
            assert_eq!(
                std::ffi::CStr::from_ptr((*argv).cast()).to_bytes(),
                b"app.exe"
            );

            let wargv = *p_wargv;
            assert!(!wargv.is_null());
            assert!(!(*wargv).is_null());
            assert!((*wargv.add(1)).is_null());
            assert_eq!(*(*wargv), b'a' as u16);

            // `_environ` and `_wenviron` share the exact slot returned by `ucrt_cli_ext`.
            assert_eq!(
                p_environ,
                super::super::ucrt_cli_ext::hle_crt_p_environ().cast_const()
            );
            assert_eq!(
                p_wenviron,
                super::super::ucrt_cli_ext::hle_crt_p_wenviron().cast_const()
            );
            assert!(!(*p_environ).is_null());
            assert!(!(*p_wenviron).is_null());

            // `_pgmptr` reuses `gui_apps_batch8::hle_p_pgmptr`.
            assert_eq!(
                p_pgmptr,
                super::super::gui_apps_batch8::hle_p_pgmptr().cast_const() as *const *const u8
            );
            assert!(!(*p_pgmptr).is_null());
            assert!(!(*p_wpgmptr).is_null());
            assert_eq!(*(*p_wpgmptr), b'a' as u16);
        }
    }
}
