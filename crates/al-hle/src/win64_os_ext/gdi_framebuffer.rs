//! Shared pure-Rust GDI32 software framebuffer backing store, DIB blitter,
//! pure-`std` PNG/PPM frame capture (`AL_GDI_CAPTURE_PATH`), and Linux X11
//! `XPutImage` presentation hook.
//!
//! Zero external crates (`std` only). Allows unmodified GDI32 software-rendered
//! Win64 GUI applications (such as `lite-xl.exe`) to render into a real pixel
//! surface through `CreateDIBSection`, `BitBlt`, `SetDIBitsToDevice`,
//! `StretchDIBits`, `FillRect`, and `EndPaint`, inspect frames visually via
//! `AL_GDI_CAPTURE_PATH`, and present live on X11 when not headless.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

const MIN_VALID_GUEST_PTR: usize = 0x10000;
#[cfg(target_arch = "x86_64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_arch = "x86_64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX;
const MAX_FB_DIM: u32 = 4096;
const MAX_CAPTURE_DIM: u32 = 8192;
const MAX_DIB_BYTES: u64 = 256 * 1024 * 1024;
const MAX_CAPTURE_BYTES: usize = 256 * 1024 * 1024;
const MAX_BITMAP_HEADER_SIZE: u32 = 4096;
const DEFAULT_MAX_AUTO_CAPTURES: u64 = 16;

#[inline]
fn is_valid_guest_byte_range(ptr: *const u8, len: usize) -> bool {
    let addr = ptr as usize;
    if !(MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr) {
        return false;
    }
    if len == 0 {
        return true;
    }
    if len > isize::MAX as usize {
        return false;
    }
    addr.checked_add(len - 1)
        .is_some_and(|last| last <= MAX_VALID_GUEST_PTR)
}

fn checked_capture_pixel_count(width: u32, height: u32) -> Option<usize> {
    if width == 0 || height == 0 || width > MAX_CAPTURE_DIM || height > MAX_CAPTURE_DIM {
        return None;
    }
    let count = (width as usize).checked_mul(height as usize)?;
    let bytes = count.checked_mul(4)?;
    (bytes <= MAX_CAPTURE_BYTES).then_some(count)
}

/// Converts a Win32 `COLORREF` (`0x00BB_GGRR`) to packed `0x00RR_GGBB`.
#[inline]
#[must_use]
pub const fn colorref_to_xrgb(colorref: u32) -> u32 {
    let r = colorref & 0xFF;
    let g = (colorref >> 8) & 0xFF;
    let b = (colorref >> 16) & 0xFF;
    (r << 16) | (g << 8) | b
}

/// Converts packed `0x00RR_GGBB` to a Win32 `COLORREF` (`0x00BB_GGRR`).
#[inline]
#[must_use]
pub const fn xrgb_to_colorref(xrgb: u32) -> u32 {
    let r = (xrgb >> 16) & 0xFF;
    let g = (xrgb >> 8) & 0xFF;
    let b = xrgb & 0xFF;
    (b << 16) | (g << 8) | r
}

#[derive(Debug, Clone)]
struct GdiSurface {
    width: u32,
    height: u32,
    /// Pixels stored as `0x00RR_GGBB` (top-down row order).
    pixels: Vec<u32>,
    dirty: bool,
    present_count: u64,
}

impl GdiSurface {
    fn new(width: u32, height: u32) -> Self {
        let w = width.clamp(1, MAX_FB_DIM);
        let h = height.clamp(1, MAX_FB_DIM);
        Self {
            width: w,
            height: h,
            pixels: vec![0; (w as usize) * (h as usize)],
            dirty: false,
            present_count: 0,
        }
    }

    fn ensure_size(&mut self, min_w: u32, min_h: u32) {
        let target_w = min_w.clamp(1, MAX_FB_DIM);
        let target_h = min_h.clamp(1, MAX_FB_DIM);
        if self.width >= target_w && self.height >= target_h {
            return;
        }
        let new_w = self.width.max(target_w);
        let new_h = self.height.max(target_h);
        let mut resized = vec![0u32; (new_w as usize) * (new_h as usize)];
        let old_w = self.width as usize;
        let nw = new_w as usize;
        for ry in 0..(self.height as usize) {
            let src_off = ry * old_w;
            let dst_off = ry * nw;
            resized[dst_off..dst_off + old_w]
                .copy_from_slice(&self.pixels[src_off..src_off + old_w]);
        }
        self.width = new_w;
        self.height = new_h;
        self.pixels = resized;
    }
}

type CapturedFrame = (u32, u32, Vec<u32>);

/// Client-area geometry inside a top-level GDI framebuffer surface so external
/// render targets (such as Direct2D `ID2D1HwndRenderTarget`) composite inside
/// the client area without overwriting the titlebar, menu bar, or StatusBar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HwndClientLayout {
    pub hdc: usize,
    pub origin_x: i32,
    pub origin_y: i32,
    pub width: u32,
    pub height: u32,
    pub bottom_reserved: u32,
}

/// Thread-safe global backing store for GDI32 software window/DC framebuffers.
#[derive(Debug, Default)]
pub struct GdiFramebufferStore {
    surfaces: Mutex<BTreeMap<usize, GdiSurface>>,
    child_hwnds: Mutex<std::collections::BTreeSet<u64>>,
    last_frame: Mutex<Option<CapturedFrame>>,
    hwnd_guest_frames: Mutex<BTreeMap<u64, CapturedFrame>>,
    hwnd_client_layouts: Mutex<BTreeMap<u64, HwndClientLayout>>,
    total_presents: AtomicU64,
    session_presents: AtomicU64,
    session_captured_any: AtomicBool,
    session_captured_non_uniform: AtomicBool,
    session_close_sent: AtomicBool,
}

/// Resets per-session GDI capture and auto-close tracking state.
pub(super) fn reset_session_capture() {
    let store = GdiFramebufferStore::global();
    store.session_presents.store(0, Ordering::Relaxed);
    store.session_captured_any.store(false, Ordering::Relaxed);
    store
        .session_captured_non_uniform
        .store(false, Ordering::Relaxed);
    store.session_close_sent.store(false, Ordering::Relaxed);
}

#[must_use]
fn should_capture_gdi_session(
    session_frame: u64,
    target: u64,
    non_zero: bool,
    prev_any: bool,
    prev_non_uniform: bool,
) -> bool {
    non_zero
        && (session_frame == 1
            || (target > 0 && session_frame == target)
            || !prev_any
            || !prev_non_uniform)
}

impl GdiFramebufferStore {
    /// Returns the process-wide GDI software framebuffer store.
    #[must_use]
    pub fn global() -> &'static Self {
        static STORE: OnceLock<GdiFramebufferStore> = OnceLock::new();
        STORE.get_or_init(GdiFramebufferStore::default)
    }

    /// Removes any tracked surface for `hdc` (used on cleanup or test isolation).
    pub fn clear_dc(&self, hdc: usize) {
        self.surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hdc);
    }

    /// Writes a single Win32 `COLORREF` pixel into the framebuffer for `hdc`.
    pub fn set_pixel_colorref(&self, hdc: usize, x: i32, y: i32, colorref: u32) {
        if hdc == 0 || x < 0 || y < 0 {
            return;
        }
        let ux = x as u32;
        let uy = y as u32;
        if ux >= MAX_FB_DIM || uy >= MAX_FB_DIM {
            return;
        }
        let mut guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let surf = guard
            .entry(hdc)
            .or_insert_with(|| GdiSurface::new(ux + 1, uy + 1));
        surf.ensure_size(ux + 1, uy + 1);
        let idx = (uy as usize) * (surf.width as usize) + (ux as usize);
        if let Some(px) = surf.pixels.get_mut(idx) {
            *px = colorref_to_xrgb(colorref);
            surf.dirty = true;
        }
    }

    /// Reads a single Win32 `COLORREF` pixel from the framebuffer for `hdc`.
    #[must_use]
    pub fn get_pixel_colorref(&self, hdc: usize, x: i32, y: i32) -> Option<u32> {
        if hdc == 0 || x < 0 || y < 0 {
            return None;
        }
        let guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let surf = guard.get(&hdc)?;
        if (x as u32) >= surf.width || (y as u32) >= surf.height {
            return None;
        }
        let idx = (y as usize) * (surf.width as usize) + (x as usize);
        surf.pixels.get(idx).copied().map(xrgb_to_colorref)
    }

    /// Fills `[left..right, top..bottom)` on `hdc` with a solid Win32 `COLORREF`.
    pub fn fill_rect(
        &self,
        hdc: usize,
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
        colorref: u32,
    ) -> bool {
        if hdc == 0 || right <= left || bottom <= top {
            return false;
        }
        let x0 = left.max(0) as u32;
        let y0 = top.max(0) as u32;
        let x1 = (right.max(0) as u32).min(MAX_FB_DIM);
        let y1 = (bottom.max(0) as u32).min(MAX_FB_DIM);
        if x1 <= x0 || y1 <= y0 {
            return false;
        }
        let xrgb = colorref_to_xrgb(colorref);
        let mut guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let surf = guard.entry(hdc).or_insert_with(|| GdiSurface::new(x1, y1));
        surf.ensure_size(x1, y1);
        let sw = surf.width as usize;
        for py in y0..y1 {
            let row_off = (py as usize) * sw;
            let row_end = row_off + (x1 as usize);
            let row_start = row_off + (x0 as usize);
            if row_end <= surf.pixels.len() {
                surf.pixels[row_start..row_end].fill(xrgb);
            }
        }
        surf.dirty = true;
        true
    }

    /// Copies pixels from a raw DIB bitmap slice (top-down or bottom-up, 1/8/16/24/32 bpp)
    /// into `hdc`, supporting nearest-neighbor scaling when destination and source extents differ.
    #[allow(clippy::too_many_arguments)]
    pub fn blit_dib_bits(
        &self,
        hdc: usize,
        x_dest: i32,
        y_dest: i32,
        dest_w: i32,
        dest_h: i32,
        x_src: i32,
        y_src: i32,
        src_w: u32,
        src_h: u32,
        eff_bpp: u16,
        top_down: bool,
        src_stride: usize,
        start_scan: u32,
        band_lines: u32,
        src_bytes: &[u8],
        palette: &[(u8, u8, u8)],
        bit_masks: Option<(u32, u32, u32)>,
        copy_src_w: i32,
        copy_src_h: i32,
    ) -> i32 {
        if hdc == 0 || dest_w == 0 || dest_h == 0 || src_w == 0 || src_h == 0 || band_lines == 0 {
            return 0;
        }
        let dw_abs = dest_w.unsigned_abs();
        let dh_abs = dest_h.unsigned_abs();
        let sw_abs = copy_src_w.unsigned_abs().max(1);
        let sh_abs = copy_src_h.unsigned_abs().max(1);
        let target_w = ((x_dest.max(0) as u32).saturating_add(dw_abs)).min(MAX_FB_DIM);
        let target_h = ((y_dest.max(0) as u32).saturating_add(dh_abs)).min(MAX_FB_DIM);
        if target_w == 0 || target_h == 0 {
            return 0;
        }

        let flip_x = (dest_w < 0) ^ (copy_src_w < 0);
        let flip_y = (dest_h < 0) ^ (copy_src_h < 0);
        let src_x0 = x_src.max(0) as u32;
        let src_y0 = y_src.max(0) as u32;

        let mut guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let surf = guard
            .entry(hdc)
            .or_insert_with(|| GdiSurface::new(target_w, target_h));
        surf.ensure_size(target_w, target_h);

        let fb_w = surf.width;
        let fb_h = surf.height;
        let mut lines_written = 0i32;

        // Clip destination iteration range directly against [0, fb_w) x [0, fb_h) so
        // extreme guest extents (such as i32::MAX / i32::MIN) never wrap or hang.
        let y_dest_64 = i64::from(y_dest);
        let x_dest_64 = i64::from(x_dest);
        let row_start = (0i64 - y_dest_64).max(0).min(i64::from(dh_abs)) as u32;
        let row_end = (i64::from(fb_h) - y_dest_64).max(0).min(i64::from(dh_abs)) as u32;
        let col_start = (0i64 - x_dest_64).max(0).min(i64::from(dw_abs)) as u32;
        let col_end = (i64::from(fb_w) - x_dest_64).max(0).min(i64::from(dw_abs)) as u32;

        for row in row_start..row_end {
            let dy_i = y_dest_64 + i64::from(row);
            if dy_i < 0 || dy_i >= i64::from(fb_h) {
                continue;
            }
            let sy_rel = if flip_y {
                (u64::from(dh_abs - 1 - row) * u64::from(sh_abs)) / u64::from(dh_abs)
            } else {
                (u64::from(row) * u64::from(sh_abs)) / u64::from(dh_abs)
            };
            let src_row_logical = src_y0.saturating_add(sy_rel as u32);
            if src_row_logical >= src_h {
                continue;
            }
            let dib_scan = if top_down {
                src_row_logical
            } else {
                src_h - 1 - src_row_logical
            };
            if dib_scan < start_scan || dib_scan >= start_scan.saturating_add(band_lines) {
                continue;
            }
            let band_row = (dib_scan - start_scan) as usize;
            let Some(s_off) = band_row.checked_mul(src_stride) else {
                continue;
            };
            let Some(s_end) = s_off.checked_add(src_stride) else {
                continue;
            };
            if s_end > src_bytes.len() {
                continue;
            }
            let s_row = &src_bytes[s_off..s_end];
            let d_row_off = (dy_i as usize) * (fb_w as usize);
            let mut row_touched = false;

            for col in col_start..col_end {
                let dx_i = x_dest_64 + i64::from(col);
                if dx_i < 0 || dx_i >= i64::from(fb_w) {
                    continue;
                }
                let sx_rel = if flip_x {
                    (u64::from(dw_abs - 1 - col) * u64::from(sw_abs)) / u64::from(dw_abs)
                } else {
                    (u64::from(col) * u64::from(sw_abs)) / u64::from(dw_abs)
                };
                let sx = src_x0.saturating_add(sx_rel as u32);
                if sx >= src_w {
                    continue;
                }
                let xrgb = read_dib_pixel_xrgb(s_row, eff_bpp, sx as usize, palette, bit_masks);
                surf.pixels[d_row_off + (dx_i as usize)] = xrgb;
                row_touched = true;
            }
            if row_touched {
                lines_written = lines_written.saturating_add(1);
            }
        }
        if lines_written > 0 {
            surf.dirty = true;
        }
        lines_written.max(band_lines.min(dh_abs).min(MAX_FB_DIM) as i32)
    }

    /// Blits a top-down or bottom-up memory bitmap (from `CreateDIBSection` /
    /// `CreateCompatibleBitmap`) directly onto `dst_hdc`'s software framebuffer.
    #[allow(clippy::too_many_arguments)]
    pub fn blit_bitmap_to_hdc(
        &self,
        dst_hdc: usize,
        dst_x: i32,
        dst_y: i32,
        cx: i32,
        cy: i32,
        src_w: u32,
        src_h: u32,
        src_bpp: u16,
        src_stride: usize,
        top_down: bool,
        src_pixels: &[u8],
        src_x: i32,
        src_y: i32,
    ) -> bool {
        if dst_hdc == 0 || cx <= 0 || cy <= 0 || src_w == 0 || src_h == 0 {
            return false;
        }
        let written = self.blit_dib_bits(
            dst_hdc,
            dst_x,
            dst_y,
            cx,
            cy,
            src_x,
            src_y,
            src_w,
            src_h,
            src_bpp,
            top_down,
            src_stride,
            0,
            src_h,
            src_pixels,
            &[],
            None,
            cx,
            cy,
        );
        written > 0
    }

    /// Returns a cloned `(width, height, xrgb_pixels)` snapshot of `hdc`'s framebuffer.
    #[must_use]
    pub fn snapshot(&self, hdc: usize) -> Option<(u32, u32, Vec<u32>)> {
        let guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let surf = guard.get(&hdc)?;
        Some((surf.width, surf.height, surf.pixels.clone()))
    }

    /// Returns how many times `hdc` has been presented via `present_and_capture_hdc`.
    #[must_use]
    pub fn present_count(&self, hdc: usize) -> u64 {
        let guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(&hdc).map_or(0, |s| s.present_count)
    }

    /// Returns the most recently presented non-zero non-child GDI framebuffer, if any.
    #[must_use]
    pub fn last_presented_frame(&self) -> Option<(u32, u32, Vec<u32>)> {
        self.last_frame
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Stores the most recently presented client-area frame painted by a guest window proc.
    pub fn record_hwnd_guest_frame(&self, hwnd: u64, width: u32, height: u32, xrgb: &[u32]) {
        if hwnd == 0 || width == 0 || height == 0 {
            return;
        }
        let expected = (width as usize).saturating_mul(height as usize);
        if xrgb.len() < expected {
            return;
        }
        self.hwnd_guest_frames
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd, (width, height, xrgb[..expected].to_vec()));
    }

    /// Returns the last guest-painted client-area frame recorded for `hwnd`, if any.
    #[must_use]
    pub fn last_hwnd_guest_frame(&self, hwnd: u64) -> Option<(u32, u32, Vec<u32>)> {
        if hwnd == 0 {
            return None;
        }
        self.hwnd_guest_frames
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .cloned()
    }

    /// Records the composed window client-area layout for `hwnd`.
    pub fn record_hwnd_client_layout(&self, hwnd: u64, layout: HwndClientLayout) {
        if hwnd == 0 || layout.hdc == 0 || layout.width == 0 || layout.height == 0 {
            return;
        }
        self.hwnd_client_layouts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(hwnd, layout);
    }

    /// Clears any recorded client-area layout for a destroyed `hwnd`.
    pub fn clear_hwnd_client_layout(&self, hwnd: u64) {
        if hwnd == 0 {
            return;
        }
        self.hwnd_client_layouts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&hwnd);
    }

    /// Returns the recorded client-area layout for `hwnd`, if any.
    #[must_use]
    pub fn hwnd_client_layout(&self, hwnd: u64) -> Option<HwndClientLayout> {
        if hwnd == 0 {
            return None;
        }
        self.hwnd_client_layouts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&hwnd)
            .copied()
    }

    /// Composites an `0x00RR_GGBB` client-area frame (for example from Direct2D
    /// `ID2D1HwndRenderTarget`) into `hwnd`'s composed GDI framebuffer surface,
    /// preserving the titlebar, menu bar, and any bottom-docked reserved strip
    /// such as a `StatusBar`. Returns the target `hdc` if composited.
    pub fn composite_hwnd_client_frame(
        &self,
        hwnd: u64,
        width: u32,
        height: u32,
        xrgb: &[u32],
    ) -> Option<usize> {
        let layout = self.hwnd_client_layout(hwnd)?;
        let clip_h = layout.height.saturating_sub(layout.bottom_reserved);
        if clip_h == 0 || layout.width == 0 {
            return None;
        }
        if !self.has_surface(layout.hdc) {
            return None;
        }
        self.blit_xrgb_clipped_to_hdc(
            layout.hdc,
            layout.origin_x,
            layout.origin_y,
            width,
            height,
            layout.width,
            clip_h,
            xrgb,
        );
        Some(layout.hdc)
    }

    /// Blits an `0x00RR_GGBB` pixel buffer directly onto `hdc` at `(x_dest, y_dest)`,
    /// clipped to `(max_w, max_h)`.
    #[allow(clippy::too_many_arguments)]
    pub fn blit_xrgb_clipped_to_hdc(
        &self,
        hdc: usize,
        x_dest: i32,
        y_dest: i32,
        width: u32,
        height: u32,
        max_w: u32,
        max_h: u32,
        xrgb: &[u32],
    ) {
        if hdc == 0 || width == 0 || height == 0 || max_w == 0 || max_h == 0 {
            return;
        }
        let expected = (width as usize).saturating_mul(height as usize);
        if xrgb.len() < expected {
            return;
        }
        let mut guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(surf) = guard.get_mut(&hdc) else {
            return;
        };
        let fw = i64::from(surf.width);
        let fh = i64::from(surf.height);
        let w = u64::from(width.min(max_w));
        let h = u64::from(height.min(max_h));
        let x_dest_64 = i64::from(x_dest);
        let y_dest_64 = i64::from(y_dest);
        let row_start = (0i64 - y_dest_64).max(0).min(h as i64) as usize;
        let row_end = (fh - y_dest_64).max(0).min(h as i64) as usize;
        let col_start = (0i64 - x_dest_64).max(0).min(w as i64) as usize;
        let col_end = (fw - x_dest_64).max(0).min(w as i64) as usize;
        let mut touched = false;
        for row in row_start..row_end {
            let dy = (y_dest_64 + row as i64) as usize;
            let d_off = dy * (surf.width as usize);
            let s_off = row * (width as usize);
            for col in col_start..col_end {
                let dx = (x_dest_64 + col as i64) as usize;
                surf.pixels[d_off + dx] = xrgb[s_off + col] & 0x00FF_FFFF;
                touched = true;
            }
        }
        if touched {
            surf.dirty = true;
        }
    }

    /// Returns total presents across all DCs.
    #[must_use]
    pub fn total_presents(&self) -> u64 {
        self.total_presents.load(Ordering::Relaxed)
    }

    /// Ensures the surface for `hdc` is at least `width x height` and marked dirty.
    pub fn ensure_surface_size(&self, hdc: usize, width: u32, height: u32) {
        if hdc == 0 || width == 0 || height == 0 {
            return;
        }
        let w = width.clamp(1, MAX_FB_DIM);
        let h = height.clamp(1, MAX_FB_DIM);
        let mut guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let surf = guard.entry(hdc).or_insert_with(|| GdiSurface::new(w, h));
        surf.ensure_size(w, h);
        surf.dirty = true;
    }

    /// Returns the current `(width, height)` of `hdc`'s software surface if allocated.
    #[must_use]
    pub fn surface_size(&self, hdc: usize) -> Option<(u32, u32)> {
        if hdc == 0 {
            return None;
        }
        let guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(&hdc).map(|s| (s.width, s.height))
    }

    /// Mutates `hdc`'s software surface pixels in place, ensuring at least `min_w x min_h`.
    pub fn with_surface_pixels_mut<R>(
        &self,
        hdc: usize,
        min_w: u32,
        min_h: u32,
        f: impl FnOnce(u32, u32, &mut [u32]) -> R,
    ) -> Option<R> {
        if hdc == 0 {
            return None;
        }
        let mut guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let surf = if min_w > 0 && min_h > 0 {
            let cw = min_w.clamp(1, MAX_FB_DIM);
            let ch = min_h.clamp(1, MAX_FB_DIM);
            let s = guard.entry(hdc).or_insert_with(|| GdiSurface::new(cw, ch));
            s.ensure_size(cw, ch);
            s
        } else {
            guard.get_mut(&hdc)?
        };
        let result = f(surf.width, surf.height, &mut surf.pixels);
        surf.dirty = true;
        Some(result)
    }

    /// Marks `hdc`'s surface dirty so the next `present_and_capture_hdc` flushes it.
    pub fn mark_dirty(&self, hdc: usize) {
        if hdc == 0 {
            return;
        }
        let mut guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(surf) = guard.get_mut(&hdc) {
            surf.dirty = true;
        }
    }

    /// Copies a rectangular region from `src_hdc`'s software surface to `dst_hdc`.
    #[allow(clippy::too_many_arguments)]
    pub fn blit_hdc_to_hdc(
        &self,
        dst_hdc: usize,
        dst_x: i32,
        dst_y: i32,
        cx: i32,
        cy: i32,
        src_hdc: usize,
        src_x: i32,
        src_y: i32,
    ) -> bool {
        if dst_hdc == 0 || src_hdc == 0 || cx <= 0 || cy <= 0 {
            return false;
        }
        let Some((sw, sh, src_pixels)) = self.snapshot(src_hdc) else {
            return false;
        };
        let target_w = ((dst_x.max(0) as u32).saturating_add(cx as u32)).min(MAX_FB_DIM);
        let target_h = ((dst_y.max(0) as u32).saturating_add(cy as u32)).min(MAX_FB_DIM);
        if target_w == 0 || target_h == 0 {
            return false;
        }
        let mut guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dst = guard
            .entry(dst_hdc)
            .or_insert_with(|| GdiSurface::new(target_w, target_h));
        dst.ensure_size(target_w, target_h);
        let dw = i64::from(dst.width);
        let dh = i64::from(dst.height);
        let sw_64 = i64::from(sw);
        let sh_64 = i64::from(sh);
        let cx_64 = i64::from(cx);
        let cy_64 = i64::from(cy);
        let sx_64 = i64::from(src_x);
        let sy_64 = i64::from(src_y);
        let dx_64 = i64::from(dst_x);
        let dy_64 = i64::from(dst_y);
        let row_start = (0i64 - sy_64).max(0i64 - dy_64).max(0).min(cy_64);
        let row_end = (sh_64 - sy_64).min(dh - dy_64).max(0).min(cy_64);
        let col_start = (0i64 - sx_64).max(0i64 - dx_64).max(0).min(cx_64);
        let col_end = (sw_64 - sx_64).min(dw - dx_64).max(0).min(cx_64);
        let mut wrote = false;
        for row in row_start..row_end {
            let sy = (sy_64 + row) as usize;
            let dy = (dy_64 + row) as usize;
            let s_row = sy * (sw as usize);
            let d_row = dy * (dst.width as usize);
            for col in col_start..col_end {
                let sx = (sx_64 + col) as usize;
                let dx = (dx_64 + col) as usize;
                dst.pixels[d_row + dx] = src_pixels[s_row + sx];
                wrote = true;
            }
        }
        if wrote {
            dst.dirty = true;
        }
        wrote
    }

    /// Returns true if `hdc` already has a software framebuffer surface allocated.
    #[must_use]
    pub fn has_surface(&self, hdc: usize) -> bool {
        if hdc == 0 {
            return false;
        }
        self.surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&hdc)
    }

    /// Copies and nearest-neighbor scales a rectangular region from `src_hdc` to `dst_hdc`.
    #[allow(clippy::too_many_arguments)]
    pub fn blit_hdc_to_hdc_scaled(
        &self,
        dst_hdc: usize,
        dst_x: i32,
        dst_y: i32,
        dst_w: i32,
        dst_h: i32,
        src_hdc: usize,
        src_x: i32,
        src_y: i32,
        src_w: i32,
        src_h: i32,
    ) -> bool {
        if dst_hdc == 0 || src_hdc == 0 || dst_w == 0 || dst_h == 0 || src_w == 0 || src_h == 0 {
            return false;
        }
        let Some((sw, sh, src_pixels)) = self.snapshot(src_hdc) else {
            return false;
        };
        let dw_abs = dst_w.unsigned_abs();
        let dh_abs = dst_h.unsigned_abs();
        let sw_abs = src_w.unsigned_abs().max(1);
        let sh_abs = src_h.unsigned_abs().max(1);
        let flip_x = (dst_w < 0) ^ (src_w < 0);
        let flip_y = (dst_h < 0) ^ (src_h < 0);
        let target_w = ((dst_x.max(0) as u32).saturating_add(dw_abs)).min(MAX_FB_DIM);
        let target_h = ((dst_y.max(0) as u32).saturating_add(dh_abs)).min(MAX_FB_DIM);
        if target_w == 0 || target_h == 0 {
            return false;
        }
        let mut guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let dst = guard
            .entry(dst_hdc)
            .or_insert_with(|| GdiSurface::new(target_w, target_h));
        dst.ensure_size(target_w, target_h);
        let fb_w = i64::from(dst.width);
        let fb_h = i64::from(dst.height);
        let dx_64 = i64::from(dst_x);
        let dy_64 = i64::from(dst_y);
        let sx_64 = i64::from(src_x);
        let sy_64 = i64::from(src_y);
        let row_start = (0i64 - dy_64).max(0).min(i64::from(dh_abs)) as u32;
        let row_end = (fb_h - dy_64).max(0).min(i64::from(dh_abs)) as u32;
        let col_start = (0i64 - dx_64).max(0).min(i64::from(dw_abs)) as u32;
        let col_end = (fb_w - dx_64).max(0).min(i64::from(dw_abs)) as u32;
        let mut wrote = false;
        for row in row_start..row_end {
            let dy = dy_64 + i64::from(row);
            if dy < 0 || dy >= fb_h {
                continue;
            }
            let sy_rel = if flip_y {
                (u64::from(dh_abs - 1 - row) * u64::from(sh_abs)) / u64::from(dh_abs)
            } else {
                (u64::from(row) * u64::from(sh_abs)) / u64::from(dh_abs)
            };
            let sy = sy_64 + sy_rel as i64;
            if sy < 0 || sy >= i64::from(sh) {
                continue;
            }
            let s_row = (sy as usize) * (sw as usize);
            let d_row = (dy as usize) * (dst.width as usize);
            for col in col_start..col_end {
                let dx = dx_64 + i64::from(col);
                if dx < 0 || dx >= fb_w {
                    continue;
                }
                let sx_rel = if flip_x {
                    (u64::from(dw_abs - 1 - col) * u64::from(sw_abs)) / u64::from(dw_abs)
                } else {
                    (u64::from(col) * u64::from(sw_abs)) / u64::from(dw_abs)
                };
                let sx = sx_64 + sx_rel as i64;
                if sx < 0 || sx >= i64::from(sw) {
                    continue;
                }
                dst.pixels[d_row + dx as usize] = src_pixels[s_row + sx as usize];
                wrote = true;
            }
        }
        if wrote {
            dst.dirty = true;
        }
        wrote
    }

    /// Blits a packed 32-bit BGRA (`is_bgra = true`) or RGBA (`is_bgra = false`) surface
    /// (for example a Direct2D `ID2D1HwndRenderTarget`) into `hdc` at `(dst_x, dst_y)`,
    /// alpha-blending over existing destination pixels when alpha < 255.
    pub fn blit_packed32_to_hdc(
        &self,
        hdc: usize,
        dst_xy: [i32; 2],
        src_wh: [u32; 2],
        src: &[u8],
        is_bgra: bool,
    ) -> bool {
        let [dst_x, dst_y] = dst_xy;
        let [src_w, src_h] = src_wh;
        if src_w == 0 || src_h == 0 {
            return false;
        }
        let expected = (src_w as usize)
            .checked_mul(src_h as usize)
            .and_then(|n| n.checked_mul(4));
        if !matches!(expected, Some(n) if src.len() >= n) {
            return false;
        }
        let mut guard = self
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(dst) = guard.get_mut(&hdc) else {
            return false;
        };
        let fb_w = i64::from(dst.width);
        let fb_h = i64::from(dst.height);
        let dx_64 = i64::from(dst_x);
        let dy_64 = i64::from(dst_y);
        let row_start = (0i64 - dy_64).max(0).min(i64::from(src_h)) as usize;
        let row_end = (fb_h - dy_64).max(0).min(i64::from(src_h)) as usize;
        let col_start = (0i64 - dx_64).max(0).min(i64::from(src_w)) as usize;
        let col_end = (fb_w - dx_64).max(0).min(i64::from(src_w)) as usize;
        let mut wrote = false;
        for row in row_start..row_end {
            let dy = (dy_64 + row as i64) as usize;
            let s_off = row * (src_w as usize) * 4;
            let d_off = dy * (dst.width as usize);
            for col in col_start..col_end {
                let dx = (dx_64 + col as i64) as usize;
                let p = s_off + col * 4;
                let (r, g, b, a) = if is_bgra {
                    (src[p + 2], src[p + 1], src[p], src[p + 3])
                } else {
                    (src[p], src[p + 1], src[p + 2], src[p + 3])
                };
                if a == 0 {
                    continue;
                }
                let out_px = if a == 255 {
                    (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b)
                } else {
                    let existing = dst.pixels[d_off + dx];
                    let er = (existing >> 16) & 0xFF;
                    let eg = (existing >> 8) & 0xFF;
                    let eb = existing & 0xFF;
                    let inv = 255 - u32::from(a);
                    let nr = (u32::from(r) + (er * inv + 127) / 255).min(255);
                    let ng = (u32::from(g) + (eg * inv + 127) / 255).min(255);
                    let nb = (u32::from(b) + (eb * inv + 127) / 255).min(255);
                    (nr << 16) | (ng << 8) | nb
                };
                dst.pixels[d_off + dx] = out_px;
                wrote = true;
            }
        }
        if wrote {
            dst.dirty = true;
        }
        wrote
    }
}

/// Returns whether `AL_GDI_TRACE=1` diagnostics are enabled.
#[must_use]
pub fn gdi_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("AL_GDI_TRACE")
            .ok()
            .is_some_and(|v| !matches!(v.trim(), "" | "0" | "false" | "FALSE"))
    })
}

fn capture_path_env() -> Option<PathBuf> {
    std::env::var_os("AL_GDI_CAPTURE_PATH").map(PathBuf::from)
}

fn capture_target_frame_env() -> Option<u64> {
    std::env::var("AL_GDI_CAPTURE_FRAME")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
}

/// Parsed `BITMAPINFO` header metadata, palette entries, and optional `BI_BITFIELDS` masks.
#[derive(Debug, Clone)]
pub struct ParsedDibInfo {
    pub width: u32,
    pub height: u32,
    pub bit_count: u16,
    pub top_down: bool,
    pub stride: usize,
    pub palette: Vec<(u8, u8, u8)>,
    pub bit_masks: Option<(u32, u32, u32)>,
}

/// Reads a `BITMAPINFO` header (12-byte `BITMAPCOREHEADER` or >=40-byte
/// `BITMAPINFOHEADER` / V4 / V5) including optional palette and `BI_BITFIELDS` masks.
///
/// # Safety
/// `pbmi` must point to readable guest memory containing a valid `BITMAPINFO`.
pub unsafe fn parse_dib_info(pbmi: *const u8, color_use: u32) -> Option<ParsedDibInfo> {
    if !is_valid_guest_byte_range(pbmi, 4) {
        return None;
    }
    let bi_size = unsafe { ptr::read_unaligned(pbmi.cast::<u32>()) };
    let (w, h, bpp, compression, clr_used) = if bi_size == 12 {
        if !is_valid_guest_byte_range(pbmi, 12) {
            return None;
        }
        let w = i32::from(unsafe { ptr::read_unaligned(pbmi.add(4).cast::<u16>()) });
        let h = i32::from(unsafe { ptr::read_unaligned(pbmi.add(6).cast::<u16>()) });
        let bpp = unsafe { ptr::read_unaligned(pbmi.add(10).cast::<u16>()) };
        (w, h, bpp, 0u32, 0u32)
    } else if (40..=MAX_BITMAP_HEADER_SIZE).contains(&bi_size) {
        if !is_valid_guest_byte_range(pbmi, bi_size as usize) {
            return None;
        }
        let w = unsafe { ptr::read_unaligned(pbmi.add(4).cast::<i32>()) };
        let h = unsafe { ptr::read_unaligned(pbmi.add(8).cast::<i32>()) };
        let bpp = unsafe { ptr::read_unaligned(pbmi.add(14).cast::<u16>()) };
        let comp = unsafe { ptr::read_unaligned(pbmi.add(16).cast::<u32>()) };
        let used = unsafe { ptr::read_unaligned(pbmi.add(32).cast::<u32>()) };
        (w, h, bpp, comp, used)
    } else {
        return None;
    };
    if w <= 0 || h == 0 {
        return None;
    }
    let src_w = w as u32;
    let src_h = h.unsigned_abs();
    let eff_bpp = if bpp == 0 { 32 } else { bpp };
    let top_down = h < 0;
    let src_stride_u64 = (u64::from(src_w) * u64::from(eff_bpp)).div_ceil(32) * 4;
    if src_stride_u64 == 0
        || src_stride_u64 > MAX_DIB_BYTES
        || src_stride_u64
            .checked_mul(u64::from(src_h))
            .map_or(true, |total| total > MAX_DIB_BYTES)
    {
        return None;
    }
    let bit_masks = if compression == 3 && bi_size >= 40 && (eff_bpp == 16 || eff_bpp == 32) {
        if !is_valid_guest_byte_range(pbmi, 52) {
            return None;
        }
        // BI_BITFIELDS: three DWORD masks immediately follow BITMAPINFOHEADER.
        let r_mask = unsafe { ptr::read_unaligned(pbmi.add(40).cast::<u32>()) };
        let g_mask = unsafe { ptr::read_unaligned(pbmi.add(44).cast::<u32>()) };
        let b_mask = unsafe { ptr::read_unaligned(pbmi.add(48).cast::<u32>()) };
        Some((r_mask, g_mask, b_mask))
    } else {
        None
    };

    let mut palette = Vec::new();
    // DIB_RGB_COLORS == 0; skip palette lookup for DIB_PAL_COLORS (1).
    if color_use == 0 && eff_bpp <= 8 {
        let max_entries = 1usize << eff_bpp;
        let count = if clr_used > 0 {
            (clr_used as usize).min(max_entries)
        } else {
            max_entries
        };
        let entry_bytes = if bi_size == 12 { 3usize } else { 4usize };
        let pal_bytes = count.checked_mul(entry_bytes)?;
        let total_hdr = (bi_size as usize).checked_add(pal_bytes)?;
        if !is_valid_guest_byte_range(pbmi, total_hdr) {
            return None;
        }
        let pal_ptr = unsafe { pbmi.add(bi_size as usize) };
        palette.reserve(count);
        if bi_size == 12 {
            for i in 0..count {
                let b = unsafe { ptr::read_unaligned(pal_ptr.add(i * 3)) };
                let g = unsafe { ptr::read_unaligned(pal_ptr.add(i * 3 + 1)) };
                let r = unsafe { ptr::read_unaligned(pal_ptr.add(i * 3 + 2)) };
                palette.push((r, g, b));
            }
        } else {
            for i in 0..count {
                let b = unsafe { ptr::read_unaligned(pal_ptr.add(i * 4)) };
                let g = unsafe { ptr::read_unaligned(pal_ptr.add(i * 4 + 1)) };
                let r = unsafe { ptr::read_unaligned(pal_ptr.add(i * 4 + 2)) };
                palette.push((r, g, b));
            }
        }
    }

    Some(ParsedDibInfo {
        width: src_w,
        height: src_h,
        bit_count: eff_bpp,
        top_down,
        stride: src_stride_u64 as usize,
        palette,
        bit_masks,
    })
}

fn extract_channel(val: u32, mask: u32) -> u8 {
    if mask == 0 {
        return 0;
    }
    let shift = mask.trailing_zeros();
    let max_v = mask >> shift;
    let raw = (val & mask) >> shift;
    if max_v == 0 {
        0
    } else if max_v == 255 {
        raw as u8
    } else {
        ((u64::from(raw) * 255 + u64::from(max_v) / 2) / u64::from(max_v)).min(255) as u8
    }
}

fn read_dib_pixel_xrgb(
    src: &[u8],
    bpp: u16,
    x: usize,
    palette: &[(u8, u8, u8)],
    bit_masks: Option<(u32, u32, u32)>,
) -> u32 {
    match bpp {
        32 => {
            let Some(off) = x.checked_mul(4) else {
                return 0;
            };
            if off.checked_add(3).is_some_and(|e| e < src.len()) {
                if let Some((rm, gm, bm)) = bit_masks {
                    let v =
                        u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
                    let r = u32::from(extract_channel(v, rm));
                    let g = u32::from(extract_channel(v, gm));
                    let b = u32::from(extract_channel(v, bm));
                    (r << 16) | (g << 8) | b
                } else {
                    let b = u32::from(src[off]);
                    let g = u32::from(src[off + 1]);
                    let r = u32::from(src[off + 2]);
                    (r << 16) | (g << 8) | b
                }
            } else {
                0
            }
        }
        24 => {
            let Some(off) = x.checked_mul(3) else {
                return 0;
            };
            if off.checked_add(2).is_some_and(|e| e < src.len()) {
                let b = u32::from(src[off]);
                let g = u32::from(src[off + 1]);
                let r = u32::from(src[off + 2]);
                (r << 16) | (g << 8) | b
            } else {
                0
            }
        }
        16 => {
            let Some(off) = x.checked_mul(2) else {
                return 0;
            };
            if off.checked_add(1).is_some_and(|e| e < src.len()) {
                let v = u32::from(u16::from_le_bytes([src[off], src[off + 1]]));
                let (rm, gm, bm) = bit_masks.unwrap_or((0x7C00, 0x03E0, 0x001F));
                let r = u32::from(extract_channel(v, rm));
                let g = u32::from(extract_channel(v, gm));
                let b = u32::from(extract_channel(v, bm));
                (r << 16) | (g << 8) | b
            } else {
                0
            }
        }
        8 => {
            let idx = usize::from(src.get(x).copied().unwrap_or(0));
            if let Some(&(r, g, b)) = palette.get(idx) {
                (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b)
            } else {
                let g = idx as u32;
                (g << 16) | (g << 8) | g
            }
        }
        4 => {
            let byte = src.get(x / 2).copied().unwrap_or(0);
            let idx = usize::from(if x % 2 == 0 { byte >> 4 } else { byte & 0x0F });
            if let Some(&(r, g, b)) = palette.get(idx) {
                (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b)
            } else {
                let g = (idx as u32) * 17;
                (g << 16) | (g << 8) | g
            }
        }
        1 => {
            let byte = src.get(x / 8).copied().unwrap_or(0);
            let bit = (byte >> (7 - (x % 8))) & 1;
            if let Some(&(r, g, b)) = palette.get(usize::from(bit)) {
                (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b)
            } else if bit != 0 {
                0x00FF_FFFF
            } else {
                0
            }
        }
        _ => 0,
    }
}

/// Marks whether `hwnd` is a Win32 `WS_CHILD` window so its private DC paint
/// does not spawn a separate top-level Wayland surface or overwrite top-level captures.
pub fn set_child_hwnd(hwnd: u64, is_child: bool) {
    if hwnd == 0 {
        return;
    }
    let mut set = GdiFramebufferStore::global()
        .child_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if is_child {
        set.insert(hwnd);
    } else {
        set.remove(&hwnd);
    }
}

/// Returns whether `hwnd` is currently recorded as a Win32 child window.
#[must_use]
pub fn is_child_hwnd(hwnd: u64) -> bool {
    if hwnd == 0 {
        return false;
    }
    GdiFramebufferStore::global()
        .child_hwnds
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .contains(&hwnd)
}

/// Presents a dirty GDI32 software framebuffer for `hdc` to a live X11 window
/// (when available and not headless) and writes a PNG or PPM snapshot when
/// `AL_GDI_CAPTURE_PATH` is set.
pub fn present_and_capture_hdc(hdc: usize) {
    if hdc == 0 {
        return;
    }
    #[cfg(target_os = "linux")]
    if let Some(hwnd) = super::wgl_linux_bridge::hwnd_for_dc(hdc) {
        if is_child_hwnd(hwnd) {
            return;
        }
    }
    let store = GdiFramebufferStore::global();
    let frame_info = {
        let mut guard = store
            .surfaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(surf) = guard.get_mut(&hdc) else {
            return;
        };
        if !surf.dirty {
            return;
        }
        surf.dirty = false;
        surf.present_count = surf.present_count.saturating_add(1);
        let total = store.total_presents.fetch_add(1, Ordering::Relaxed) + 1;
        (
            surf.width,
            surf.height,
            surf.present_count,
            total,
            surf.pixels.clone(),
        )
    };
    let (w, h, dc_frame, total_frame, pixels) = frame_info;
    let non_zero = pixels.iter().any(|&p| (p & 0x00FF_FFFF) != 0);
    let non_uniform = pixels.first().is_some_and(|&f| {
        pixels
            .iter()
            .any(|&p| (p & 0x00FF_FFFF) != (f & 0x00FF_FFFF))
    });
    if non_zero {
        *store
            .last_frame
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((w, h, pixels.clone()));
    }

    if gdi_trace_enabled() {
        eprintln!(
            "[gdi] present hdc=0x{hdc:x} frame={dc_frame} total={total_frame} {w}x{h} non_zero={non_zero} non_uniform={non_uniform}"
        );
    }

    #[cfg(target_os = "linux")]
    {
        if !super::wgl_wsi_linux::env_prefers_headless() {
            if let Some(hwnd) = super::wgl_linux_bridge::hwnd_for_dc(hdc) {
                super::wgl_wsi_linux::imp::present_gdi_xrgb(hwnd, w, h, &pixels);
            }
        }
    }

    let (session_cap_path, session_auto_close) = super::wgl_linux_bridge::session_capture_config();
    let session_frame = store.session_presents.fetch_add(1, Ordering::Relaxed) + 1;

    if let Some(capture_path) = capture_path_env() {
        let target = capture_target_frame_env();
        let should_capture = match target {
            Some(n) => total_frame == n || dc_frame == n,
            None => non_zero && (total_frame <= DEFAULT_MAX_AUTO_CAPTURES || non_uniform),
        };
        if should_capture {
            if let Err(err) = write_capture_atomic(&capture_path, w, h, &pixels) {
                if gdi_trace_enabled() {
                    eprintln!("[gdi] capture failed ({}): {err}", capture_path.display());
                }
            } else if gdi_trace_enabled() {
                eprintln!(
                    "[gdi] captured frame #{total_frame} {w}x{h} non_zero={non_zero} non_uniform={non_uniform} -> {}",
                    capture_path.display()
                );
            }
        }
    } else if let Some(capture_path) = session_cap_path {
        let prev_any = store.session_captured_any.load(Ordering::Relaxed);
        let prev_non_uniform = store.session_captured_non_uniform.load(Ordering::Relaxed);
        if should_capture_gdi_session(
            session_frame,
            session_auto_close,
            non_zero,
            prev_any,
            prev_non_uniform,
        ) {
            if let Err(err) = write_capture_atomic(&capture_path, w, h, &pixels) {
                if gdi_trace_enabled() {
                    eprintln!("[gdi] capture failed ({}): {err}", capture_path.display());
                }
            } else {
                store.session_captured_any.store(true, Ordering::Relaxed);
                store
                    .session_captured_non_uniform
                    .store(non_uniform, Ordering::Relaxed);
                if gdi_trace_enabled() {
                    eprintln!(
                        "[gdi] captured session frame #{session_frame} {w}x{h} non_zero={non_zero} non_uniform={non_uniform} -> {}",
                        capture_path.display()
                    );
                }
            }
        }
    }

    if session_auto_close > 0 && session_frame >= session_auto_close {
        if let Some(hwnd) = super::wgl_linux_bridge::hwnd_for_dc(hdc) {
            if hwnd != 0
                && store
                    .session_close_sent
                    .compare_exchange(false, true, Ordering::SeqCst, Ordering::Relaxed)
                    .is_ok()
            {
                if gdi_trace_enabled() {
                    eprintln!(
                        "[gdi] auto-closing hwnd=0x{hwnd:x} at session frame #{session_frame} (limit={session_auto_close})"
                    );
                }
                super::wgl_linux_bridge::request_window_close(hwnd);
            }
        }
    }
}

/// Writes an `0x00RR_GGBB` framebuffer atomically as PNG (`.png`) or binary PPM (otherwise).
pub fn write_capture_atomic(
    path: &Path,
    width: u32,
    height: u32,
    xrgb: &[u32],
) -> std::io::Result<()> {
    if path.as_os_str().is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "capture path must not be empty",
        ));
    }
    if checked_capture_pixel_count(width, height).is_none() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "capture dimensions out of bounds",
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let is_png = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png"));
    let data = if is_png {
        encode_png_rgb_from_xrgb(width, height, xrgb)
    } else {
        encode_ppm_from_xrgb(width, height, xrgb)
    };
    let tmp_path = path.with_extension(format!(
        "{}.tmp",
        path.extension().and_then(|e| e.to_str()).unwrap_or("bin")
    ));
    {
        let mut f = std::fs::File::create(&tmp_path)?;
        f.write_all(&data)?;
        f.flush()?;
    }
    std::fs::rename(&tmp_path, path)
}

/// Encodes an `0x00RR_GGBB` pixel buffer as a binary `P6` PPM image.
#[must_use]
pub fn encode_ppm_from_xrgb(width: u32, height: u32, xrgb: &[u32]) -> Vec<u8> {
    let Some(count) = checked_capture_pixel_count(width, height) else {
        return Vec::new();
    };
    let Some(rgb_len) = count.checked_mul(3) else {
        return Vec::new();
    };
    let header = format!("P6\n{width} {height}\n255\n");
    let Some(total) = header.len().checked_add(rgb_len) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(header.as_bytes());
    for &px in xrgb.iter().take(count) {
        out.push(((px >> 16) & 0xFF) as u8);
        out.push(((px >> 8) & 0xFF) as u8);
        out.push((px & 0xFF) as u8);
    }
    out
}

/// Encodes an `0x00RR_GGBB` pixel buffer as a valid, uncompressed pure-`std` 24-bit RGB PNG.
#[must_use]
pub fn encode_png_rgb_from_xrgb(width: u32, height: u32, xrgb: &[u32]) -> Vec<u8> {
    if checked_capture_pixel_count(width, height).is_none() {
        return Vec::new();
    }
    let w = width as usize;
    let h = height as usize;
    let Some(raw_row_len) = w.checked_mul(3).and_then(|v| v.checked_add(1)) else {
        return Vec::new();
    };
    let Some(raw_len) = raw_row_len.checked_mul(h) else {
        return Vec::new();
    };
    let mut raw = Vec::with_capacity(raw_len);
    for y in 0..h {
        raw.push(0); // filter type 0 (None)
        let row_off = y * w;
        for x in 0..w {
            let px = xrgb.get(row_off + x).copied().unwrap_or(0);
            raw.push(((px >> 16) & 0xFF) as u8);
            raw.push(((px >> 8) & 0xFF) as u8);
            raw.push((px & 0xFF) as u8);
        }
    }

    // Wrap raw scanlines in a valid zlib stream using uncompressed DEFLATE stored blocks.
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    zlib.push(0x78); // CMF: deflate, 32 KiB window
    zlib.push(0x01); // FLG: no preset dict, fastest
    let mut pos = 0usize;
    while pos < raw.len() || pos == 0 {
        let remain = raw.len().saturating_sub(pos);
        let chunk_len = remain.min(65535);
        let is_final = pos + chunk_len >= raw.len();
        zlib.push(u8::from(is_final));
        let len_u16 = chunk_len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        if chunk_len > 0 {
            zlib.extend_from_slice(&raw[pos..pos + chunk_len]);
        }
        pos += chunk_len;
        if is_final {
            break;
        }
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out = Vec::with_capacity(zlib.len() + 64);
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]); // PNG signature

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type: truecolor RGB
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &zlib);
    write_png_chunk(&mut out, b"IEND", &[]);
    out
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_ieee(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + u32::from(b)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::lookup_win64_os_export;
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($arg:ty),* $(,)?) -> $ret:ty) => { unsafe extern "win64" fn($($arg),*) -> $ret };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($arg:ty),* $(,)?) -> $ret:ty) => { unsafe extern "system" fn($($arg),*) -> $ret };
    }

    #[test]
    fn gdi_dib_bitblt_stretch_fillrect_and_png_encoding() {
        let store = GdiFramebufferStore::global();
        let win_hdc_val = 0x7700_2361usize;
        let stretch_hdc_val = 0x7700_2362usize;
        store.clear_dc(win_hdc_val);
        store.clear_dc(stretch_hdc_val);

        unsafe {
            let create_dc: abi_fn!(fn(*mut c_void) -> *mut c_void) = std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "CreateCompatibleDC").unwrap() as usize,
            );
            let create_dib: abi_fn!(
                fn(
                    *mut c_void,
                    *const c_void,
                    u32,
                    *mut *mut c_void,
                    *mut c_void,
                    u32,
                ) -> *mut c_void
            ) = std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "CreateDIBSection").unwrap() as usize,
            );
            let select_obj: abi_fn!(fn(*mut c_void, *mut c_void) -> *mut c_void) =
                std::mem::transmute(
                    lookup_win64_os_export("gdi32.dll", "SelectObject").unwrap() as usize
                );
            let bit_blt: abi_fn!(
                fn(*mut c_void, i32, i32, i32, i32, *mut c_void, i32, i32, u32) -> i32
            ) = std::mem::transmute(lookup_win64_os_export("gdi32.dll", "BitBlt").unwrap() as usize);
            let stretch_dib: abi_fn!(
                fn(
                    *mut c_void,
                    i32,
                    i32,
                    i32,
                    i32,
                    i32,
                    i32,
                    i32,
                    i32,
                    *const c_void,
                    *const c_void,
                    u32,
                    u32,
                ) -> i32
            ) = std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "StretchDIBits").unwrap() as usize,
            );
            let get_pixel: abi_fn!(fn(*mut c_void, i32, i32) -> u32) = std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "GetPixel").unwrap() as usize,
            );
            let create_brush: abi_fn!(fn(u32) -> *mut c_void) = std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "CreateSolidBrush").unwrap() as usize,
            );
            let fill_rect: abi_fn!(fn(*mut c_void, *const [i32; 4], *mut c_void) -> i32) =
                std::mem::transmute(
                    lookup_win64_os_export("user32.dll", "FillRect").unwrap() as usize
                );
            let delete_obj: abi_fn!(fn(*mut c_void) -> i32) = std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "DeleteObject").unwrap() as usize,
            );
            let delete_dc: abi_fn!(fn(*mut c_void) -> i32) = std::mem::transmute(
                lookup_win64_os_export("gdi32.dll", "DeleteDC").unwrap() as usize,
            );

            // 1. CreateDIBSection (top-down 4x4 32bpp) -> SelectObject -> BitBlt to window DC.
            let mem_dc = create_dc(ptr::null_mut());
            assert!(!mem_dc.is_null());
            let bmi = BitmapInfoHeader {
                bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                bi_width: 4,
                bi_height: -4,
                bi_planes: 1,
                bi_bit_count: 32,
                bi_compression: 0,
                bi_size_image: 4 * 4 * 4,
                bi_x_pels_per_meter: 0,
                bi_y_pels_per_meter: 0,
                bi_clr_used: 0,
                bi_clr_important: 0,
            };
            let mut bits: *mut c_void = ptr::null_mut();
            let dib = create_dib(
                mem_dc,
                (&raw const bmi).cast(),
                0,
                &mut bits,
                ptr::null_mut(),
                0,
            );
            assert!(!dib.is_null() && !bits.is_null());
            let slice = std::slice::from_raw_parts_mut(bits.cast::<u8>(), 4 * 4 * 4);
            // (0,0) = red (BGRX: 00, 00, FF, FF) -> COLORREF 0x0000_00FF
            slice[0..4].copy_from_slice(&[0x00, 0x00, 0xFF, 0xFF]);
            // (3,3) = blue (BGRX: FF, 00, 00, FF) -> COLORREF 0x00FF_0000
            let last = (3 * 4 + 3) * 4;
            slice[last..last + 4].copy_from_slice(&[0xFF, 0x00, 0x00, 0xFF]);
            let _ = select_obj(mem_dc, dib);

            let win_hdc = win_hdc_val as *mut c_void;
            assert_eq!(bit_blt(win_hdc, 0, 0, 4, 4, mem_dc, 0, 0, 0x00CC_0020), 1);
            assert_eq!(get_pixel(win_hdc, 0, 0), 0x0000_00FF);
            assert_eq!(get_pixel(win_hdc, 3, 3), 0x00FF_0000);
            assert_eq!(store.present_count(win_hdc_val), 1);

            // 2. FillRect with CreateSolidBrush overrides [1..3, 1..3) with green (0x0000_FF00).
            let green_brush = create_brush(0x0000_FF00);
            let rect = [1i32, 1, 3, 3];
            assert_eq!(fill_rect(win_hdc, &rect, green_brush), 1);
            assert_eq!(get_pixel(win_hdc, 1, 1), 0x0000_FF00);
            assert_eq!(get_pixel(win_hdc, 2, 2), 0x0000_FF00);
            assert_eq!(get_pixel(win_hdc, 0, 0), 0x0000_00FF);

            let _ = delete_obj(dib);
            let _ = delete_dc(mem_dc);

            // 3. StretchDIBits (bottom-up 2x2 scaled to 4x4).
            let bmi_bu = BitmapInfoHeader {
                bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                bi_width: 2,
                bi_height: 2, // bottom-up
                bi_planes: 1,
                bi_bit_count: 32,
                bi_compression: 0,
                bi_size_image: 2 * 2 * 4,
                bi_x_pels_per_meter: 0,
                bi_y_pels_per_meter: 0,
                bi_clr_used: 0,
                bi_clr_important: 0,
            };
            // Bottom row (y_src=1): yellow (BGR: 00, FF, FF), cyan (FF, FF, 00)
            // Top row (y_src=0):    red    (00, 00, FF), green (00, FF, 00)
            let bu_bits: [u8; 16] = [
                0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0xFF, // bottom row
                0x00, 0x00, 0xFF, 0xFF, 0x00, 0xFF, 0x00, 0xFF, // top row
            ];
            let s_hdc = stretch_hdc_val as *mut c_void;
            let lines = stretch_dib(
                s_hdc,
                0,
                0,
                4,
                4,
                0,
                0,
                2,
                2,
                bu_bits.as_ptr().cast(),
                (&raw const bmi_bu).cast(),
                0,
                0x00CC_0020,
            );
            assert_eq!(lines, 4);
            assert_eq!(get_pixel(s_hdc, 0, 0), 0x0000_00FF); // red
            assert_eq!(get_pixel(s_hdc, 3, 0), 0x0000_FF00); // green
            assert_eq!(get_pixel(s_hdc, 0, 3), 0x0000_FFFF); // yellow
            assert_eq!(get_pixel(s_hdc, 3, 3), 0x00FF_FF00); // cyan
        }

        // 4. Verify PNG encoder output header and chunk framing.
        let (w, h, pixels) = store.snapshot(stretch_hdc_val).expect("snapshot");
        let png = encode_png_rgb_from_xrgb(w, h, &pixels);
        assert_eq!(&png[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(u32::from_be_bytes([png[16], png[17], png[18], png[19]]), 4);
        assert_eq!(u32::from_be_bytes([png[20], png[21], png[22], png[23]]), 4);
        assert!(png.windows(4).any(|w| w == b"IDAT"));
        assert!(png.ends_with(b"IEND\xAE\x42\x60\x82"));

        store.clear_dc(win_hdc_val);
        store.clear_dc(stretch_hdc_val);
    }

    #[test]
    fn blit_packed32_handles_bgra_rgba_and_alpha_blend() {
        let store = GdiFramebufferStore::global();
        let hdc = 0x7FFF_0420usize;
        store.clear_dc(hdc);
        store.ensure_surface_size(hdc, 4, 4);
        store.fill_rect(hdc, 0, 0, 4, 4, 0x0000_0000);
        // 2x1 BGRA: opaque red (B=0,G=0,R=255,A=255), transparent skip (A=0)
        let bgra = [0u8, 0, 255, 255, 10, 20, 30, 0];
        assert!(store.blit_packed32_to_hdc(hdc, [1, 1], [2, 1], &bgra, true));
        assert_eq!(store.get_pixel_colorref(hdc, 1, 1), Some(0x0000_00FF));
        assert_eq!(store.get_pixel_colorref(hdc, 2, 1), Some(0x0000_0000));
        // 1x1 RGBA: opaque green (R=0,G=255,B=0,A=255)
        let rgba = [0u8, 255, 0, 255];
        assert!(store.blit_packed32_to_hdc(hdc, [3, 2], [1, 1], &rgba, false));
        assert_eq!(store.get_pixel_colorref(hdc, 3, 2), Some(0x0000_FF00));
        store.clear_dc(hdc);
    }

    #[test]
    fn last_presented_frame_and_guest_bg_blit() {
        let store = GdiFramebufferStore::global();
        let hdc = 0x7FFF_0421usize;
        let dst = 0x7FFF_0422usize;
        store.clear_dc(hdc);
        store.clear_dc(dst);
        store.ensure_surface_size(hdc, 4, 4);
        store.fill_rect(hdc, 0, 0, 4, 4, 0x0011_2233);
        present_and_capture_hdc(hdc);
        let (lw, lh, lpx) = store
            .last_presented_frame()
            .expect("last presented frame recorded");
        assert!(lw >= 4 && lh >= 4);
        assert!(lpx.iter().any(|&p| (p & 0x00FF_FFFF) != 0));
        store.record_hwnd_guest_frame(0x9001, 2, 2, &[0x00FF_0000, 0x0000_FF00, 0, 0x0000_00FF]);
        let (_, _, gpx) = store.last_hwnd_guest_frame(0x9001).expect("guest frame");
        store.ensure_surface_size(dst, 4, 4);
        store.blit_xrgb_clipped_to_hdc(dst, 1, 1, 2, 2, 4, 4, &gpx);
        assert_eq!(store.get_pixel_colorref(dst, 1, 1), Some(0x0000_00FF));
        store.clear_dc(hdc);
        store.clear_dc(dst);
    }

    #[test]
    fn gdi_session_capture_trigger_retries_uniform_and_targets_final_frame() {
        assert!(!should_capture_gdi_session(1, 10, false, false, false));
        assert!(should_capture_gdi_session(1, 10, true, false, false));
        assert!(should_capture_gdi_session(2, 10, true, true, false));
        assert!(!should_capture_gdi_session(3, 10, true, true, true));
        assert!(should_capture_gdi_session(10, 10, true, true, true));
        assert!(!should_capture_gdi_session(5, 0, true, true, true));
        assert!(should_capture_gdi_session(5, 0, true, true, false));
    }
}
