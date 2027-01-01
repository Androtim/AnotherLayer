//! Pure-Rust Win64 `gdiplus.dll` vector graphics and composition HLE layer.
//!
//! Covers graphics context creation/state, 2D affine matrices, solid and linear
//! gradient brushes, pens (width, dash styles, caps, joins), `GraphicsPath`
//! geometry (lines, polygons, rectangles, ellipses, arcs, pies, cubic Beziers),
//! anti-aliased stroke/fill rasterization with SourceOver/SourceCopy alpha
//! compositing, clip rectangles, and SFNT TrueType vector text drawing via the
//! existing pure-Rust `dwrite_com` + `dwrite_glyph` modules.
//!
//! Built from the public Microsoft GDI+ Flat API specification with zero
//! external crates. Existing bitmap/startup exports in `gui_apps_batch2` and
//! `gui_apps_batch10` are reused without duplication.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use crate::dwrite_com::glyph::{fallback_glyph_outline, rasterize_outline_matrix, GlyphTransform};
use crate::dwrite_com::{parse_sfnt_font, SfntFont};
use crate::ImportResolution;

use super::canonical_module_name;
use super::gdi_framebuffer::GdiFramebufferStore;

macro_rules! gpv_abi_fn {
    ($vis:vis $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint for `gdiplus.dll`.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to GDI+ Flat API contracts.
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint for `gdiplus.dll`.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to GDI+ Flat API contracts.
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        $vis unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

const GP_OK: i32 = 0;
const GP_GENERIC_ERROR: i32 = 1;
const GP_INVALID_PARAMETER: i32 = 2;
const GP_OUT_OF_MEMORY: i32 = 3;
const GP_OBJECT_BUSY: i32 = 4;

// GDI+ handle type tags (stored inside our Mutex-guarded registry for safe validation).
const MAX_GDIPLUS_DIM: u32 = 4096;
const DEFAULT_CANVAS_W: u32 = 1024;
const DEFAULT_CANVAS_H: u32 = 768;
const MAX_GDIPLUS_OBJECTS_PER_KIND: usize = 8192;
const MAX_GDIPLUS_STATE_STACK: usize = 256;
const MAX_GDIPLUS_PATH_POINTS: usize = 4096;
const MAX_GDIPLUS_TOTAL_PATH_POINTS: usize = 65_536;
const MAX_GDIPLUS_PEN_WIDTH: f32 = 1024.0;
const MAX_GDIPLUS_FONT_EM_SIZE: f32 = 2048.0;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpPointF {
    pub x: f32,
    pub y: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpPointI {
    pub x: i32,
    pub y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpRectF {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GpRectI {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

#[derive(Clone, Copy, Debug)]
struct Matrix2D {
    m11: f32,
    m12: f32,
    m21: f32,
    m22: f32,
    dx: f32,
    dy: f32,
}

impl Matrix2D {
    const fn identity() -> Self {
        Self {
            m11: 1.0,
            m12: 0.0,
            m21: 0.0,
            m22: 1.0,
            dx: 0.0,
            dy: 0.0,
        }
    }

    fn transform_point(self, x: f32, y: f32) -> (f32, f32) {
        (
            x * self.m11 + y * self.m21 + self.dx,
            x * self.m12 + y * self.m22 + self.dy,
        )
    }

    fn multiply(self, other: Matrix2D) -> Matrix2D {
        // Row-vector convention matching GDI+: p' = p * self * other.
        Matrix2D {
            m11: self.m11 * other.m11 + self.m12 * other.m21,
            m12: self.m11 * other.m12 + self.m12 * other.m22,
            m21: self.m21 * other.m11 + self.m22 * other.m21,
            m22: self.m21 * other.m12 + self.m22 * other.m22,
            dx: self.dx * other.m11 + self.dy * other.m21 + other.dx,
            dy: self.dx * other.m12 + self.dy * other.m22 + other.dy,
        }
    }

    fn apply_order(self, op: Matrix2D, order: i32) -> Matrix2D {
        // MatrixOrderPrepend = 0: op * self; MatrixOrderAppend = 1: self * op.
        if order == 1 {
            self.multiply(op)
        } else {
            op.multiply(self)
        }
    }

    fn translate(tx: f32, ty: f32) -> Self {
        Self {
            dx: tx,
            dy: ty,
            ..Self::identity()
        }
    }

    fn scale(sx: f32, sy: f32) -> Self {
        Self {
            m11: sx,
            m22: sy,
            ..Self::identity()
        }
    }

    fn rotate_deg(angle_deg: f32) -> Self {
        let rad = angle_deg.to_radians();
        let (s, c) = rad.sin_cos();
        Self {
            m11: c,
            m12: s,
            m21: -s,
            m22: c,
            dx: 0.0,
            dy: 0.0,
        }
    }

    fn invert(self) -> Option<Self> {
        let det = self.m11 * self.m22 - self.m12 * self.m21;
        if det.abs() < 1e-7 {
            return None;
        }
        let inv = 1.0 / det;
        let m11 = self.m22 * inv;
        let m12 = -self.m12 * inv;
        let m21 = -self.m21 * inv;
        let m22 = self.m11 * inv;
        let dx = -(self.dx * m11 + self.dy * m21);
        let dy = -(self.dx * m12 + self.dy * m22);
        Some(Self {
            m11,
            m12,
            m21,
            m22,
            dx,
            dy,
        })
    }

    fn avg_scale(self) -> f32 {
        let sx = (self.m11 * self.m11 + self.m12 * self.m12).sqrt();
        let sy = (self.m21 * self.m21 + self.m22 * self.m22).sqrt();
        ((sx + sy) * 0.5).max(0.01)
    }
}

#[derive(Clone, Debug)]
enum BrushData {
    Solid {
        argb: u32,
    },
    LinearGradient {
        p1: (f32, f32),
        p2: (f32, f32),
        stops: Vec<(f32, u32)>,
        wrap_mode: i32,
    },
}

impl BrushData {
    fn sample_argb(&self, x: f32, y: f32) -> u32 {
        match self {
            BrushData::Solid { argb } => *argb,
            BrushData::LinearGradient {
                p1,
                p2,
                stops,
                wrap_mode,
            } => {
                if stops.is_empty() {
                    return 0xFF00_0000;
                }
                if stops.len() == 1 {
                    return stops[0].1;
                }
                let vx = p2.0 - p1.0;
                let vy = p2.1 - p1.1;
                let len_sq = vx * vx + vy * vy;
                let mut t = if len_sq > 1e-6 {
                    ((x - p1.0) * vx + (y - p1.1) * vy) / len_sq
                } else {
                    0.0
                };
                t = match *wrap_mode {
                    // WrapModeTile = 0
                    0 => t.rem_euclid(1.0),
                    // WrapModeTileFlipX / Y / XY = 1, 2, 3
                    1..=3 => {
                        let m = t.rem_euclid(2.0);
                        if m > 1.0 {
                            2.0 - m
                        } else {
                            m
                        }
                    }
                    // WrapModeClamp = 4 (or default)
                    _ => t.clamp(0.0, 1.0),
                };
                if t <= stops[0].0 {
                    return stops[0].1;
                }
                for pair in stops.windows(2) {
                    let (t0, c0) = pair[0];
                    let (t1, c1) = pair[1];
                    if t <= t1 {
                        let span = (t1 - t0).max(1e-6);
                        let u = ((t - t0) / span).clamp(0.0, 1.0);
                        return lerp_argb(c0, c1, u);
                    }
                }
                stops[stops.len() - 1].1
            }
        }
    }
}

fn lerp_argb(c0: u32, c1: u32, t: f32) -> u32 {
    let a0 = ((c0 >> 24) & 0xFF) as f32;
    let r0 = ((c0 >> 16) & 0xFF) as f32;
    let g0 = ((c0 >> 8) & 0xFF) as f32;
    let b0 = (c0 & 0xFF) as f32;
    let a1 = ((c1 >> 24) & 0xFF) as f32;
    let r1 = ((c1 >> 16) & 0xFF) as f32;
    let g1 = ((c1 >> 8) & 0xFF) as f32;
    let b1 = (c1 & 0xFF) as f32;
    let a = (a0 + (a1 - a0) * t).round().clamp(0.0, 255.0) as u32;
    let r = (r0 + (r1 - r0) * t).round().clamp(0.0, 255.0) as u32;
    let g = (g0 + (g1 - g0) * t).round().clamp(0.0, 255.0) as u32;
    let b = (b0 + (b1 - b0) * t).round().clamp(0.0, 255.0) as u32;
    (a << 24) | (r << 16) | (g << 8) | b
}

#[derive(Clone, Debug)]
struct PenData {
    brush: BrushData,
    width: f32,
    dash_style: i32,
    start_cap: i32,
    end_cap: i32,
    line_join: i32,
}

#[derive(Clone, Debug)]
struct PathSubpath {
    points: Vec<(f32, f32)>,
    closed: bool,
}

#[derive(Clone, Debug)]
struct PathData {
    fill_mode: i32, // 0 = Alternate (even-odd), 1 = Winding (non-zero)
    subpaths: Vec<PathSubpath>,
    need_new_figure: bool,
}

impl PathData {
    fn new(fill_mode: i32) -> Self {
        Self {
            fill_mode,
            subpaths: Vec::new(),
            need_new_figure: true,
        }
    }

    fn reset(&mut self) {
        self.subpaths.clear();
        self.need_new_figure = true;
    }

    fn start_figure(&mut self) {
        self.need_new_figure = true;
    }

    fn close_figure(&mut self) {
        if let Some(last) = self.subpaths.last_mut() {
            last.closed = true;
        }
        self.need_new_figure = true;
    }

    fn close_all_figures(&mut self) {
        for sp in &mut self.subpaths {
            sp.closed = true;
        }
        self.need_new_figure = true;
    }

    fn append_point(&mut self, x: f32, y: f32) {
        if !x.is_finite() || !y.is_finite() || self.point_count() >= MAX_GDIPLUS_TOTAL_PATH_POINTS {
            return;
        }
        if self.need_new_figure || self.subpaths.is_empty() {
            self.subpaths.push(PathSubpath {
                points: vec![(x, y)],
                closed: false,
            });
            self.need_new_figure = false;
        } else if let Some(last) = self.subpaths.last_mut() {
            if let Some(&(px, py)) = last.points.last() {
                if (px - x).abs() > 1e-4 || (py - y).abs() > 1e-4 {
                    last.points.push((x, y));
                }
            } else {
                last.points.push((x, y));
            }
        }
    }

    fn add_line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32) {
        self.append_point(x1, y1);
        self.append_point(x2, y2);
    }

    #[allow(clippy::too_many_arguments)]
    fn add_cubic(
        &mut self,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        x3: f32,
        y3: f32,
        x4: f32,
        y4: f32,
    ) {
        self.append_point(x1, y1);
        let d1 = ((x2 - x1).powi(2) + (y2 - y1).powi(2)).sqrt();
        let d2 = ((x3 - x2).powi(2) + (y3 - y2).powi(2)).sqrt();
        let d3 = ((x4 - x3).powi(2) + (y4 - y3).powi(2)).sqrt();
        let steps = ((d1 + d2 + d3) * 0.35).ceil().clamp(8.0, 96.0) as usize;
        for i in 1..=steps {
            let t = i as f32 / steps as f32;
            let mt = 1.0 - t;
            let x =
                mt * mt * mt * x1 + 3.0 * mt * mt * t * x2 + 3.0 * mt * t * t * x3 + t * t * t * x4;
            let y =
                mt * mt * mt * y1 + 3.0 * mt * mt * t * y2 + 3.0 * mt * t * t * y3 + t * t * t * y4;
            self.append_point(x, y);
        }
    }

    fn add_arc_points(&mut self, x: f32, y: f32, w: f32, h: f32, start_deg: f32, sweep_deg: f32) {
        if w <= 0.0 || h <= 0.0 || sweep_deg.abs() < 1e-4 {
            return;
        }
        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        let rx = w * 0.5;
        let ry = h * 0.5;
        let steps = ((sweep_deg.abs() / 360.0) * (rx.max(ry) * 1.4).max(16.0))
            .ceil()
            .clamp(8.0, 128.0) as usize;
        for i in 0..=steps {
            let deg = start_deg + sweep_deg * (i as f32 / steps as f32);
            let (s, c) = deg.to_radians().sin_cos();
            self.append_point(cx + rx * c, cy + ry * s);
        }
    }

    fn add_rect(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.start_figure();
        self.append_point(x, y);
        self.append_point(x + w, y);
        self.append_point(x + w, y + h);
        self.append_point(x, y + h);
        self.close_figure();
    }

    fn add_ellipse(&mut self, x: f32, y: f32, w: f32, h: f32) {
        self.start_figure();
        self.add_arc_points(x, y, w, h, 0.0, 360.0);
        self.close_figure();
    }

    fn add_pie(&mut self, x: f32, y: f32, w: f32, h: f32, start_deg: f32, sweep_deg: f32) {
        self.start_figure();
        self.append_point(x + w * 0.5, y + h * 0.5);
        self.add_arc_points(x, y, w, h, start_deg, sweep_deg);
        self.close_figure();
    }

    fn transformed(&self, m: Matrix2D) -> PathData {
        PathData {
            fill_mode: self.fill_mode,
            subpaths: self
                .subpaths
                .iter()
                .map(|sp| PathSubpath {
                    points: sp
                        .points
                        .iter()
                        .map(|&(px, py)| m.transform_point(px, py))
                        .collect(),
                    closed: sp.closed,
                })
                .collect(),
            need_new_figure: self.need_new_figure,
        }
    }

    fn point_count(&self) -> usize {
        self.subpaths.iter().map(|sp| sp.points.len()).sum()
    }

    fn bounds(&self) -> Option<GpRectF> {
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for sp in &self.subpaths {
            for &(px, py) in &sp.points {
                if !px.is_finite() || !py.is_finite() {
                    continue;
                }
                if px < min_x {
                    min_x = px;
                }
                if py < min_y {
                    min_y = py;
                }
                if px > max_x {
                    max_x = px;
                }
                if py > max_y {
                    max_y = py;
                }
            }
        }
        if min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite() {
            let width = (max_x - min_x).max(0.0);
            let height = (max_y - min_y).max(0.0);
            if !width.is_finite() || !height.is_finite() {
                return None;
            }
            Some(GpRectF {
                x: min_x,
                y: min_y,
                width,
                height,
            })
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
struct SavedGraphicsState {
    transform: Matrix2D,
    clip: Option<[i32; 4]>,
    smoothing_mode: i32,
    compositing_mode: i32,
    text_rendering_hint: i32,
    interpolation_mode: i32,
    pixel_offset_mode: i32,
}

#[derive(Clone, Debug)]
struct GraphicsData {
    hdc: usize,
    is_hwnd_surface: bool,
    transform: Matrix2D,
    clip: Option<[i32; 4]>,
    smoothing_mode: i32,
    compositing_mode: i32, // 0 = SourceOver, 1 = SourceCopy
    text_rendering_hint: i32,
    interpolation_mode: i32,
    pixel_offset_mode: i32,
    stack: Vec<(u32, SavedGraphicsState)>,
    next_state_id: u32,
}

#[derive(Clone, Debug)]
struct ImageData {
    hdc: usize,
    width: u32,
    height: u32,
}

#[derive(Clone, Debug, Default)]
struct PrivateFontCollectionData {
    family_ids: Vec<usize>,
}

#[derive(Clone, Debug)]
struct FontFamilyData {
    _name: String,
    generic_kind: u8, // 0 = custom/sans, 1 = serif, 2 = mono
}

#[derive(Clone, Debug)]
struct FontData {
    family: FontFamilyData,
    em_size: f32,
    style: i32, // 1 = bold, 2 = italic, 4 = underline, 8 = strikeout
    unit: i32,
}

#[derive(Clone, Debug, Default)]
struct StringFormatData {
    align: i32,      // 0 = near, 1 = center, 2 = far
    line_align: i32, // 0 = near, 1 = center, 2 = far
    flags: i32,
}

#[derive(Default)]
struct GdiplusRegistry {
    next_handle: usize,
    graphics: BTreeMap<usize, GraphicsData>,
    images: BTreeMap<usize, ImageData>,
    matrices: BTreeMap<usize, Matrix2D>,
    brushes: BTreeMap<usize, BrushData>,
    pens: BTreeMap<usize, PenData>,
    paths: BTreeMap<usize, PathData>,
    font_families: BTreeMap<usize, FontFamilyData>,
    font_collections: BTreeMap<usize, PrivateFontCollectionData>,
    fonts: BTreeMap<usize, FontData>,
    string_formats: BTreeMap<usize, StringFormatData>,
    generic_typographic_format: Option<usize>,
    disposed_guard: BTreeSet<usize>,
}

impl GdiplusRegistry {
    fn alloc_id(&mut self) -> usize {
        if self.next_handle == 0 {
            self.next_handle = 0x5000_1000;
        }
        let id = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(16);
        id
    }
}

fn registry() -> &'static Mutex<GdiplusRegistry> {
    static REG: OnceLock<Mutex<GdiplusRegistry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(GdiplusRegistry::default()))
}

const MIN_VALID_GUEST_PTR: usize = 0x10000;
#[cfg(target_arch = "x86_64")]
const MAX_VALID_GUEST_PTR: usize = 0x0000_7FFF_FFFF_FFFF;
#[cfg(not(target_arch = "x86_64"))]
const MAX_VALID_GUEST_PTR: usize = usize::MAX;

fn is_valid_slice_ptr<T>(p: *const T, count: usize) -> bool {
    let addr = p as usize;
    if !(MIN_VALID_GUEST_PTR..=MAX_VALID_GUEST_PTR).contains(&addr) {
        return false;
    }
    if count == 0 {
        return true;
    }
    let Some(bytes) = count.checked_mul(std::mem::size_of::<T>()) else {
        return false;
    };
    if bytes > isize::MAX as usize {
        return false;
    }
    addr.checked_add(bytes.saturating_sub(1))
        .is_some_and(|last| last <= MAX_VALID_GUEST_PTR)
}

fn is_valid_ptr<T>(p: *const T) -> bool {
    is_valid_slice_ptr(p, 1)
}

fn is_valid_mut_ptr<T>(p: *mut T) -> bool {
    is_valid_slice_ptr(p.cast_const(), 1)
}

unsafe fn read_utf16_str(p: *const u16, len: i32) -> String {
    if !is_valid_ptr(p) {
        return String::new();
    }
    let mut units = Vec::new();
    let cap = if len >= 0 {
        (len as usize).min(16_384)
    } else {
        16_384usize
    };
    for i in 0..cap {
        if !is_valid_slice_ptr(p, i + 1) {
            break;
        }
        let u = ptr::read_unaligned(p.add(i));
        if u == 0 {
            break;
        }
        units.push(u);
    }
    String::from_utf16_lossy(&units)
}

#[inline]
fn blend_pixel(dst_xrgb: u32, src_argb: u32, coverage: f32, compositing_mode: i32) -> u32 {
    let sa = (((src_argb >> 24) & 0xFF) as f32 / 255.0) * coverage.clamp(0.0, 1.0);
    if sa <= 0.0005 {
        return dst_xrgb;
    }
    let sr = ((src_argb >> 16) & 0xFF) as f32;
    let sg = ((src_argb >> 8) & 0xFF) as f32;
    let sb = (src_argb & 0xFF) as f32;
    if compositing_mode == 1 && coverage >= 0.999 {
        // SourceCopy
        let r = sr.round().clamp(0.0, 255.0) as u32;
        let g = sg.round().clamp(0.0, 255.0) as u32;
        let b = sb.round().clamp(0.0, 255.0) as u32;
        return (r << 16) | (g << 8) | b;
    }
    let dr = ((dst_xrgb >> 16) & 0xFF) as f32;
    let dg = ((dst_xrgb >> 8) & 0xFF) as f32;
    let db = (dst_xrgb & 0xFF) as f32;
    let inv = 1.0 - sa;
    let r = (sr * sa + dr * inv).round().clamp(0.0, 255.0) as u32;
    let g = (sg * sa + dg * inv).round().clamp(0.0, 255.0) as u32;
    let b = (sb * sa + db * inv).round().clamp(0.0, 255.0) as u32;
    (r << 16) | (g << 8) | b
}

#[inline]
fn clip_bounds(w: u32, h: u32, clip: Option<[i32; 4]>) -> (i32, i32, i32, i32) {
    let wi = w as i32;
    let hi = h as i32;
    match clip {
        Some([l, t, r, b]) => (
            l.clamp(0, wi),
            t.clamp(0, hi),
            r.clamp(0, wi),
            b.clamp(0, hi),
        ),
        None => (0, 0, wi, hi),
    }
}

fn fill_path_aa(gfx: &GraphicsData, path: &PathData, brush: &BrushData) {
    let xformed = path.transformed(gfx.transform);
    let Some(bounds) = xformed.bounds() else {
        return;
    };
    let min_x = (bounds.x.floor() as i32).max(0);
    let min_y = (bounds.y.floor() as i32).max(0);
    let max_x = ((bounds.x + bounds.width).ceil() as i32)
        .saturating_add(1)
        .clamp(0, MAX_GDIPLUS_DIM as i32);
    let max_y = ((bounds.y + bounds.height).ceil() as i32)
        .saturating_add(1)
        .clamp(0, MAX_GDIPLUS_DIM as i32);
    if min_x >= max_x || min_y >= max_y {
        return;
    }

    let mut edges: Vec<(f32, f32, f32, f32, i32)> = Vec::new();
    for sp in &xformed.subpaths {
        let n = sp.points.len();
        if n < 2 {
            continue;
        }
        let seg_count = if sp.closed { n } else { n - 1 };
        for i in 0..seg_count {
            let (mut x0, mut y0) = sp.points[i];
            let (mut x1, mut y1) = sp.points[(i + 1) % n];
            if (y1 - y0).abs() < 1e-5 {
                continue;
            }
            let dir = if y1 > y0 {
                1
            } else {
                std::mem::swap(&mut x0, &mut x1);
                std::mem::swap(&mut y0, &mut y1);
                -1
            };
            edges.push((x0, y0, x1, y1, dir));
        }
    }
    if edges.is_empty() {
        return;
    }

    let anti_alias = gfx.smoothing_mode == 2 || gfx.smoothing_mode == 4;
    let sub_rows: &[f32] = if anti_alias {
        &[0.125, 0.375, 0.625, 0.875]
    } else {
        &[0.5]
    };
    let sub_inv = 1.0 / sub_rows.len() as f32;
    let inv_tx = gfx.transform.invert();
    let is_winding = xformed.fill_mode == 1;
    let store = GdiFramebufferStore::global();
    let (cur_w, cur_h) = store
        .surface_size(gfx.hdc)
        .unwrap_or((DEFAULT_CANVAS_W, DEFAULT_CANVAS_H));

    let _ = store.with_surface_pixels_mut(gfx.hdc, cur_w, cur_h, |fw, fh, pixels| {
        let (cl, ct, cr, cb) = clip_bounds(fw, fh, gfx.clip);
        let y0 = min_y.max(ct);
        let y1 = max_y.min(cb);
        let x0 = min_x.max(cl);
        let x1 = max_x.min(cr);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let span_w = (x1 - x0) as usize;
        let mut cov = vec![0.0f32; span_w];
        let mut hits: Vec<(f32, i32)> = Vec::with_capacity(64);
        let stride = fw as usize;

        for py in y0..y1 {
            cov.fill(0.0);
            for &sy_off in sub_rows {
                let sy = py as f32 + sy_off;
                hits.clear();
                for &(ex0, ey0, ex1, ey1, dir) in &edges {
                    if sy >= ey0 && sy < ey1 {
                        let t = (sy - ey0) / (ey1 - ey0);
                        hits.push((ex0 + (ex1 - ex0) * t, dir));
                    }
                }
                if hits.is_empty() {
                    continue;
                }
                hits.sort_by(|a, b| a.0.total_cmp(&b.0));

                if is_winding {
                    let mut winding = 0i32;
                    let mut start_x = 0.0f32;
                    for &(hx, dir) in &hits {
                        let prev = winding;
                        winding += dir;
                        if prev == 0 && winding != 0 {
                            start_x = hx;
                        } else if prev != 0 && winding == 0 {
                            add_scan_coverage(&mut cov, x0, x1, start_x, hx, sub_inv);
                        }
                    }
                } else {
                    let mut i = 0usize;
                    while i + 1 < hits.len() {
                        add_scan_coverage(&mut cov, x0, x1, hits[i].0, hits[i + 1].0, sub_inv);
                        i += 2;
                    }
                }
            }

            let row_off = (py as usize) * stride;
            for (dx, &c) in cov.iter().enumerate() {
                if c <= 0.001 {
                    continue;
                }
                let px = x0 + dx as i32;
                let (bx, by) = if let Some(inv) = inv_tx {
                    inv.transform_point(px as f32 + 0.5, py as f32 + 0.5)
                } else {
                    (px as f32 + 0.5, py as f32 + 0.5)
                };
                let argb = brush.sample_argb(bx, by);
                let idx = row_off + px as usize;
                pixels[idx] = blend_pixel(pixels[idx], argb, c, gfx.compositing_mode);
            }
        }
    });
}

#[inline]
fn add_scan_coverage(cov: &mut [f32], x0: i32, x1: i32, sx: f32, ex: f32, weight: f32) {
    if !sx.is_finite() || !ex.is_finite() || !weight.is_finite() {
        return;
    }
    let lx = sx.max(x0 as f32);
    let rx = ex.min(x1 as f32);
    if rx <= lx {
        return;
    }
    let first = lx.floor() as i32;
    let last = (rx.ceil() as i32).saturating_sub(1).max(first);
    for px in first..=last {
        if px < x0 || px >= x1 {
            continue;
        }
        let ov = rx.min((px + 1) as f32) - lx.max(px as f32);
        if ov > 0.0 {
            cov[(px - x0) as usize] += ov * weight;
        }
    }
}

fn stroke_path_aa(gfx: &GraphicsData, path: &PathData, pen: &PenData) {
    let xformed = path.transformed(gfx.transform);
    let Some(bounds) = xformed.bounds() else {
        return;
    };
    let pen_w = if pen.width.is_finite() {
        pen.width.clamp(0.0, MAX_GDIPLUS_PEN_WIDTH)
    } else {
        1.0
    };
    let scale = gfx.transform.avg_scale();
    let eff_width = if scale.is_finite() {
        (pen_w * scale).clamp(0.75, MAX_GDIPLUS_PEN_WIDTH)
    } else {
        1.0
    };
    let half_w = eff_width * 0.5;
    let pad = (half_w + 2.0).ceil().clamp(1.0, MAX_GDIPLUS_PEN_WIDTH) as i32;
    let min_x = (bounds.x.floor() as i32).saturating_sub(pad).max(0);
    let min_y = (bounds.y.floor() as i32).saturating_sub(pad).max(0);
    let max_x = ((bounds.x + bounds.width).ceil() as i32)
        .saturating_add(pad)
        .clamp(0, MAX_GDIPLUS_DIM as i32);
    let max_y = ((bounds.y + bounds.height).ceil() as i32)
        .saturating_add(pad)
        .clamp(0, MAX_GDIPLUS_DIM as i32);
    if min_x >= max_x || min_y >= max_y {
        return;
    }

    let mut segs: Vec<((f32, f32), (f32, f32))> = Vec::new();
    let mut seg_dist: Vec<f32> = Vec::new();
    let mut running = 0.0f32;
    for sp in &xformed.subpaths {
        let n = sp.points.len();
        if n < 2 {
            continue;
        }
        let seg_count = if sp.closed { n } else { n - 1 };
        for i in 0..seg_count {
            let a = sp.points[i];
            let b = sp.points[(i + 1) % n];
            let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
            if len < 1e-4 {
                continue;
            }
            segs.push((a, b));
            seg_dist.push(running);
            running += len;
        }
    }
    if segs.is_empty() {
        return;
    }

    let pattern: &[f32] = match pen.dash_style {
        1 => &[3.0, 2.0],           // Dash
        2 => &[1.0, 2.0],           // Dot
        3 => &[3.0, 2.0, 1.0, 2.0], // DashDot
        4 => &[3.0, 2.0, 1.0, 2.0, 1.0, 2.0],
        _ => &[],
    };
    let dash_scale = eff_width.max(1.0);
    let pattern_len: f32 = pattern.iter().sum::<f32>() * dash_scale;

    let inv_tx = gfx.transform.invert();
    let aa_feather = if gfx.smoothing_mode == 2 || gfx.smoothing_mode == 4 {
        1.0
    } else {
        0.2
    };
    let store = GdiFramebufferStore::global();
    let (cur_w, cur_h) = store
        .surface_size(gfx.hdc)
        .unwrap_or((DEFAULT_CANVAS_W, DEFAULT_CANVAS_H));

    let _ = store.with_surface_pixels_mut(gfx.hdc, cur_w, cur_h, |fw, fh, pixels| {
        let (cl, ct, cr, cb) = clip_bounds(fw, fh, gfx.clip);
        let y0 = min_y.max(ct);
        let y1 = max_y.min(cb);
        let x0 = min_x.max(cl);
        let x1 = max_x.min(cr);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let stride = fw as usize;
        let round_cap = pen.start_cap == 2 || pen.end_cap == 2 || pen.line_join == 2;

        // Per-segment bbox rasterization avoids O(W*H*S) cost on complex paths.
        let mut best_cov = vec![0.0f32; ((x1 - x0) as usize) * ((y1 - y0) as usize)];
        let bw = (x1 - x0) as usize;
        for (si, &((ax, ay), (bx, by))) in segs.iter().enumerate() {
            let sx0 = (ax.min(bx).floor() as i32).saturating_sub(pad).max(x0);
            let sy0 = (ay.min(by).floor() as i32).saturating_sub(pad).max(y0);
            let sx1 = (ax.max(bx).ceil() as i32).saturating_add(pad).min(x1);
            let sy1 = (ay.max(by).ceil() as i32).saturating_add(pad).min(y1);
            let vx = bx - ax;
            let vy = by - ay;
            let len_sq = (vx * vx + vy * vy).max(1e-6);
            let seg_len = len_sq.sqrt();
            let dist_base = seg_dist[si];

            for py in sy0..sy1 {
                let fpy = py as f32 + 0.5;
                let row_local = ((py - y0) as usize) * bw;
                for px in sx0..sx1 {
                    let fpx = px as f32 + 0.5;
                    let raw_t = ((fpx - ax) * vx + (fpy - ay) * vy) / len_sq;
                    let t = raw_t.clamp(0.0, 1.0);
                    if !round_cap && (raw_t < -0.001 || raw_t > 1.001) {
                        continue;
                    }
                    if pattern_len > 0.0
                        && !dash_on(dist_base + t * seg_len, pattern, dash_scale, pattern_len)
                    {
                        continue;
                    }
                    let qx = ax + vx * t;
                    let qy = ay + vy * t;
                    let d = ((fpx - qx).powi(2) + (fpy - qy).powi(2)).sqrt();
                    let cov = ((half_w + aa_feather * 0.5 - d) / aa_feather).clamp(0.0, 1.0);
                    if cov > 0.001 {
                        let slot = &mut best_cov[row_local + (px - x0) as usize];
                        if cov > *slot {
                            *slot = cov;
                        }
                    }
                }
            }
        }

        for py in y0..y1 {
            let row_local = ((py - y0) as usize) * bw;
            let row_fb = (py as usize) * stride;
            for px in x0..x1 {
                let cov = best_cov[row_local + (px - x0) as usize];
                if cov <= 0.001 {
                    continue;
                }
                let (bx, by) = if let Some(inv) = inv_tx {
                    inv.transform_point(px as f32 + 0.5, py as f32 + 0.5)
                } else {
                    (px as f32 + 0.5, py as f32 + 0.5)
                };
                let argb = pen.brush.sample_argb(bx, by);
                let idx = row_fb + px as usize;
                pixels[idx] = blend_pixel(pixels[idx], argb, cov, gfx.compositing_mode);
            }
        }
    });
}

fn dash_on(dist: f32, pattern: &[f32], scale: f32, total_len: f32) -> bool {
    let mut m = dist.rem_euclid(total_len);
    for (idx, &p) in pattern.iter().enumerate() {
        let len = p * scale;
        if m < len {
            return idx % 2 == 0;
        }
        m -= len;
    }
    true
}

fn load_system_sfnt(kind: u8, bold: bool) -> Option<Arc<SfntFont>> {
    struct FontCache {
        sans: Option<Arc<SfntFont>>,
        sans_bold: Option<Arc<SfntFont>>,
        serif: Option<Arc<SfntFont>>,
        mono: Option<Arc<SfntFont>>,
    }
    static CACHE: OnceLock<FontCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| {
        let load_first = |paths: &[&str]| -> Option<Arc<SfntFont>> {
            for p in paths {
                if let Ok(bytes) = std::fs::read(p) {
                    if let Ok(font) = parse_sfnt_font(Arc::new(bytes), 0) {
                        return Some(Arc::new(font));
                    }
                }
            }
            None
        };
        FontCache {
            sans: load_first(&[
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "C:\\Windows\\Fonts\\segoeui.ttf",
                "C:\\Windows\\Fonts\\arial.ttf",
            ]),
            sans_bold: load_first(&[
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "C:\\Windows\\Fonts\\segoeuib.ttf",
                "C:\\Windows\\Fonts\\arialbd.ttf",
            ]),
            serif: load_first(&[
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                "C:\\Windows\\Fonts\\georgia.ttf",
                "C:\\Windows\\Fonts\\times.ttf",
            ]),
            mono: load_first(&[
                "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
                "C:\\Windows\\Fonts\\consola.ttf",
            ]),
        }
    });
    match (kind, bold) {
        (1, _) => cache.serif.clone().or_else(|| cache.sans.clone()),
        (2, _) => cache.mono.clone().or_else(|| cache.sans.clone()),
        (_, true) => cache.sans_bold.clone().or_else(|| cache.sans.clone()),
        _ => cache.sans.clone(),
    }
}

fn classify_family_name(name: &str) -> u8 {
    let low = name.to_ascii_lowercase();
    if low.contains("mono") || low.contains("consolas") || low.contains("courier") {
        2
    } else if low.contains("serif") || low.contains("georgia") || low.contains("times") {
        1
    } else {
        0
    }
}

fn draw_text_vector(
    gfx: &GraphicsData,
    text: &str,
    font: &FontData,
    rect: GpRectF,
    fmt: &StringFormatData,
    brush: &BrushData,
) {
    let bold = (font.style & 1) != 0;
    let italic = (font.style & 2) != 0;
    let em_px = match font.unit {
        // UnitPoint = 3 -> 96/72 = 1.3333
        3 => font.em_size * (96.0 / 72.0),
        _ => font.em_size,
    }
    .max(6.0);

    let sfnt = load_system_sfnt(font.family.generic_kind, bold);
    let upm = sfnt
        .as_ref()
        .map_or(1000.0f32, |f| f.units_per_em.max(100) as f32);
    let scale = em_px / upm;
    let shear = if italic { -0.22 * scale } else { 0.0 };

    let measure_char = |ch: char| -> f32 {
        if let Some(ref f) = sfnt {
            let gid = f.glyph_index(ch as u32);
            let adv = f.h_metric(gid).0;
            if adv > 0 {
                return adv as f32 * scale;
            }
        }
        em_px * 0.56
    };

    let lines: Vec<&str> = text.split('\n').collect();
    let line_h = em_px * 1.28;
    let total_h = line_h * lines.len().max(1) as f32;
    let base_y0 = if rect.height > 0.0 {
        match fmt.line_align {
            1 => rect.y + (rect.height - total_h) * 0.5,
            2 => rect.y + (rect.height - total_h),
            _ => rect.y,
        }
    } else {
        rect.y
    };

    let inv_tx = gfx.transform.invert();
    let store = GdiFramebufferStore::global();
    let (cur_w, cur_h) = store
        .surface_size(gfx.hdc)
        .unwrap_or((DEFAULT_CANVAS_W, DEFAULT_CANVAS_H));

    let _ = store.with_surface_pixels_mut(gfx.hdc, cur_w, cur_h, |fw, fh, pixels| {
        let (cl, ct, cr, cb) = clip_bounds(fw, fh, gfx.clip);
        let stride = fw as usize;

        for (li, line) in lines.iter().enumerate() {
            let line_clean = line.trim_end_matches('\r');
            let line_w: f32 = line_clean.chars().map(measure_char).sum();
            let mut pen_x = if rect.width > 0.0 {
                match fmt.align {
                    1 => rect.x + (rect.width - line_w) * 0.5,
                    2 => rect.x + (rect.width - line_w),
                    _ => rect.x,
                }
            } else {
                rect.x
            };
            let baseline_y = base_y0 + li as f32 * line_h + em_px * 0.92;

            for ch in line_clean.chars() {
                let adv = measure_char(ch);
                if ch != ' ' && ch != '\t' {
                    let outline = if let Some(ref f) = sfnt {
                        let gid = f.glyph_index(ch as u32);
                        f.glyph_outline(gid, Some(ch))
                    } else {
                        fallback_glyph_outline(ch, 1000)
                    };
                    if !outline.contours.is_empty() {
                        // Combine glyph flip-Y, optional italic shear, translation, and gfx world transform.
                        let gm = Matrix2D {
                            m11: scale,
                            m12: 0.0,
                            m21: shear,
                            m22: -scale,
                            dx: pen_x,
                            dy: baseline_y,
                        };
                        let world = gm.multiply(gfx.transform);
                        let bmp = rasterize_outline_matrix(
                            &outline,
                            GlyphTransform {
                                m11: world.m11,
                                m12: world.m12,
                                m21: world.m21,
                                m22: world.m22,
                                dx: world.dx,
                                dy: world.dy,
                            },
                        );
                        for row in 0..bmp.height {
                            let py = bmp.offset_y + row as i32;
                            if py < ct || py >= cb {
                                continue;
                            }
                            let row_fb = (py as usize) * stride;
                            let row_src = (row as usize) * (bmp.width as usize);
                            for col in 0..bmp.width {
                                let px = bmp.offset_x + col as i32;
                                if px < cl || px >= cr {
                                    continue;
                                }
                                let a = bmp.alpha[row_src + col as usize];
                                if a == 0 {
                                    continue;
                                }
                                let (bx, by) = if let Some(inv) = inv_tx {
                                    inv.transform_point(px as f32 + 0.5, py as f32 + 0.5)
                                } else {
                                    (px as f32 + 0.5, py as f32 + 0.5)
                                };
                                let argb = brush.sample_argb(bx, by);
                                let idx = row_fb + px as usize;
                                pixels[idx] = blend_pixel(
                                    pixels[idx],
                                    argb,
                                    a as f32 / 255.0,
                                    gfx.compositing_mode,
                                );
                            }
                        }
                    }
                }
                pen_x += adv;
            }
        }
    });
}

fn measure_text_vector(text: &str, font: &FontData, layout: GpRectF) -> (f32, f32, u32) {
    let bold = (font.style & 1) != 0;
    let em_px = match font.unit {
        3 => font.em_size * (96.0 / 72.0),
        _ => font.em_size,
    }
    .max(6.0);
    let sfnt = load_system_sfnt(font.family.generic_kind, bold);
    let upm = sfnt
        .as_ref()
        .map_or(1000.0f32, |f| f.units_per_em.max(100) as f32);
    let scale = em_px / upm;
    let lines: Vec<&str> = text.split('\n').collect();
    let mut max_w = 0.0f32;
    for line in &lines {
        let mut w = 0.0f32;
        for ch in line.trim_end_matches('\r').chars() {
            if let Some(ref f) = sfnt {
                let gid = f.glyph_index(ch as u32);
                let adv = f.h_metric(gid).0;
                if adv > 0 {
                    w += adv as f32 * scale;
                    continue;
                }
            }
            w += em_px * 0.56;
        }
        if w > max_w {
            max_w = w;
        }
    }
    let out_w = if layout.width > 0.0 {
        max_w.min(layout.width)
    } else {
        max_w
    };
    let out_h = lines.len().max(1) as f32 * em_px * 1.28;
    (out_w, out_h, lines.len().max(1) as u32)
}

fn get_gfx(handle: *mut c_void) -> Option<GraphicsData> {
    if handle.is_null() {
        return None;
    }
    registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .graphics
        .get(&(handle as usize))
        .cloned()
}

fn get_brush(handle: *mut c_void) -> Option<BrushData> {
    if handle.is_null() {
        return None;
    }
    registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .brushes
        .get(&(handle as usize))
        .cloned()
}

fn get_pen(handle: *mut c_void) -> Option<PenData> {
    if handle.is_null() {
        return None;
    }
    registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .pens
        .get(&(handle as usize))
        .cloned()
}

fn get_path(handle: *mut c_void) -> Option<PathData> {
    if handle.is_null() {
        return None;
    }
    registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .paths
        .get(&(handle as usize))
        .cloned()
}

fn get_matrix(handle: *mut c_void) -> Option<Matrix2D> {
    if handle.is_null() {
        return None;
    }
    registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .matrices
        .get(&(handle as usize))
        .copied()
}

fn with_path_mut<R>(handle: *mut c_void, f: impl FnOnce(&mut PathData) -> R) -> Option<R> {
    if handle.is_null() {
        return None;
    }
    let mut reg = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reg.paths.get_mut(&(handle as usize)).map(f)
}

fn with_gfx_mut<R>(handle: *mut c_void, f: impl FnOnce(&mut GraphicsData) -> R) -> Option<R> {
    if handle.is_null() {
        return None;
    }
    let mut reg = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reg.graphics.get_mut(&(handle as usize)).map(f)
}

// ============================================================================
// Graphics lifecycle & state
// ============================================================================

gpv_abi_fn!(pub hle_gdip_create_from_hdc(hdc: *mut c_void, graphics: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(graphics) {
        return GP_INVALID_PARAMETER;
    }
    *graphics = ptr::null_mut();
    if hdc.is_null() {
        return GP_INVALID_PARAMETER;
    }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.graphics.len() >= MAX_GDIPLUS_OBJECTS_PER_KIND {
        return GP_OUT_OF_MEMORY;
    }
    let id = reg.alloc_id();
    reg.graphics.insert(
        id,
        GraphicsData {
            hdc: hdc as usize,
            is_hwnd_surface: false,
            transform: Matrix2D::identity(),
            clip: None,
            smoothing_mode: 0,
            compositing_mode: 0,
            text_rendering_hint: 4,
            interpolation_mode: 0,
            pixel_offset_mode: 0,
            stack: Vec::new(),
            next_state_id: 1,
        },
    );
    *graphics = id as *mut c_void;
    GP_OK
});

gpv_abi_fn!(pub hle_gdip_create_from_hwnd(hwnd: *mut c_void, graphics: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(graphics) {
        return GP_INVALID_PARAMETER;
    }
    *graphics = ptr::null_mut();
    if hwnd.is_null() {
        return GP_INVALID_PARAMETER;
    }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    let hdc = reg.alloc_id();
    #[cfg(target_os = "linux")]
    super::wgl_linux_bridge::register_dc_hwnd(hdc, hwnd as usize as u64);
    reg.graphics.insert(
        id,
        GraphicsData {
            hdc,
            is_hwnd_surface: true,
            transform: Matrix2D::identity(),
            clip: None,
            smoothing_mode: 0,
            compositing_mode: 0,
            text_rendering_hint: 4,
            interpolation_mode: 0,
            pixel_offset_mode: 0,
            stack: Vec::new(),
            next_state_id: 1,
        },
    );
    *graphics = id as *mut c_void;
    GP_OK
});

/// Disposes an image allocated by `gdiplus_vec` (`GdipCreateBitmapFromGraphics`).
pub(crate) fn try_dispose_image(image: *mut c_void) -> bool {
    if image.is_null() {
        return false;
    }
    let removed = {
        let mut reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = reg.images.remove(&(image as usize));
        if entry.is_some() {
            reg.disposed_guard.insert(image as usize);
        }
        entry
    };
    if let Some(img) = removed {
        GdiFramebufferStore::global().clear_dc(img.hdc);
        true
    } else {
        false
    }
}

gpv_abi_fn!(pub hle_gdip_create_bitmap_from_graphics(
    width: i32,
    height: i32,
    target: *mut c_void,
    bitmap: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(bitmap) {
        return GP_INVALID_PARAMETER;
    }
    *bitmap = ptr::null_mut();
    if width <= 0 || height <= 0 || get_gfx(target).is_none() {
        return GP_INVALID_PARAMETER;
    }
    let w = (width as u32).min(MAX_GDIPLUS_DIM);
    let h = (height as u32).min(MAX_GDIPLUS_DIM);
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    let hdc = reg.alloc_id();
    reg.images.insert(id, ImageData { hdc, width: w, height: h });
    drop(reg);
    GdiFramebufferStore::global().ensure_surface_size(hdc, w, h);
    *bitmap = id as *mut c_void;
    GP_OK
});

gpv_abi_fn!(pub hle_gdip_get_image_graphics_context(
    image: *mut c_void,
    graphics: *mut *mut c_void,
) -> i32 {
    if !is_valid_mut_ptr(graphics) {
        return GP_INVALID_PARAMETER;
    }
    *graphics = ptr::null_mut();
    if image.is_null() {
        return GP_INVALID_PARAMETER;
    }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(img) = reg.images.get(&(image as usize)).cloned() else {
        return GP_INVALID_PARAMETER;
    };
    let id = reg.alloc_id();
    reg.graphics.insert(
        id,
        GraphicsData {
            hdc: img.hdc,
            is_hwnd_surface: false,
            transform: Matrix2D::identity(),
            clip: None,
            smoothing_mode: 0,
            compositing_mode: 0,
            text_rendering_hint: 4,
            interpolation_mode: 0,
            pixel_offset_mode: 0,
            stack: Vec::new(),
            next_state_id: 1,
        },
    );
    *graphics = id as *mut c_void;
    GP_OK
});

gpv_abi_fn!(pub hle_gdip_get_image_width(image: *mut c_void, width: *mut u32) -> i32 {
    if !is_valid_mut_ptr(width) || image.is_null() {
        return GP_INVALID_PARAMETER;
    }
    let reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(img) = reg.images.get(&(image as usize)) else {
        return GP_INVALID_PARAMETER;
    };
    *width = img.width;
    GP_OK
});

gpv_abi_fn!(pub hle_gdip_get_image_height(image: *mut c_void, height: *mut u32) -> i32 {
    if !is_valid_mut_ptr(height) || image.is_null() {
        return GP_INVALID_PARAMETER;
    }
    let reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(img) = reg.images.get(&(image as usize)) else {
        return GP_INVALID_PARAMETER;
    };
    *height = img.height;
    GP_OK
});

gpv_abi_fn!(pub hle_gdip_draw_image_rect_i(
    graphics: *mut c_void,
    image: *mut c_void,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
) -> i32 {
    let Some(dst) = get_gfx(graphics) else {
        return GP_INVALID_PARAMETER;
    };
    if image.is_null() || width <= 0 || height <= 0 {
        return GP_INVALID_PARAMETER;
    }
    let src_opt = {
        let reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        reg.images.get(&(image as usize)).cloned()
    };
    let Some(src) = src_opt else {
        return GP_INVALID_PARAMETER;
    };
    let store = GdiFramebufferStore::global();
    store.ensure_surface_size(
        dst.hdc,
        ((x.max(0) as u32).saturating_add(width as u32)).min(MAX_GDIPLUS_DIM),
        ((y.max(0) as u32).saturating_add(height as u32)).min(MAX_GDIPLUS_DIM),
    );
    let _ = store.blit_hdc_to_hdc_scaled(
        dst.hdc,
        x,
        y,
        width,
        height,
        src.hdc,
        0,
        0,
        src.width as i32,
        src.height as i32,
    );
    store.mark_dirty(dst.hdc);
    if dst.is_hwnd_surface {
        super::gdi_framebuffer::present_and_capture_hdc(dst.hdc);
    }
    GP_OK
});

gpv_abi_fn!(pub hle_gdip_draw_image_i(
    graphics: *mut c_void,
    image: *mut c_void,
    x: i32,
    y: i32,
) -> i32 {
    if image.is_null() {
        return GP_INVALID_PARAMETER;
    }
    let dims = {
        let reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        reg.images.get(&(image as usize)).map(|img| (img.width as i32, img.height as i32))
    };
    let Some((w, h)) = dims else {
        return GP_INVALID_PARAMETER;
    };
    hle_gdip_draw_image_rect_i(graphics, image, x, y, w, h)
});

gpv_abi_fn!(pub hle_gdip_load_image_from_file(
    _filename: *const u16,
    image: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(image) {
        *image = ptr::null_mut();
    }
    GP_GENERIC_ERROR
});

gpv_abi_fn!(pub hle_gdip_load_image_from_stream(
    _stream: *mut c_void,
    image: *mut *mut c_void,
) -> i32 {
    if is_valid_mut_ptr(image) {
        *image = ptr::null_mut();
    }
    10 // GpStatus::NotImplemented
});

gpv_abi_fn!(pub hle_gdip_delete_graphics(graphics: *mut c_void) -> i32 {
    if graphics.is_null() {
        return GP_INVALID_PARAMETER;
    }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.graphics.remove(&(graphics as usize)).is_some() {
        reg.disposed_guard.insert(graphics as usize);
        GP_OK
    } else {
        GP_INVALID_PARAMETER
    }
});

gpv_abi_fn!(pub hle_gdip_flush(graphics: *mut c_void, _intention: i32) -> i32 {
    let Some(gfx) = get_gfx(graphics) else {
        return GP_INVALID_PARAMETER;
    };
    GdiFramebufferStore::global().mark_dirty(gfx.hdc);
    GP_OK
});

gpv_abi_fn!(pub hle_gdip_graphics_clear(graphics: *mut c_void, color: u32) -> i32 {
    let Some(gfx) = get_gfx(graphics) else {
        return GP_INVALID_PARAMETER;
    };
    let store = GdiFramebufferStore::global();
    let (cur_w, cur_h) = store
        .surface_size(gfx.hdc)
        .unwrap_or((DEFAULT_CANVAS_W, DEFAULT_CANVAS_H));
    let xrgb = color & 0x00FF_FFFF;
    let _ = store.with_surface_pixels_mut(gfx.hdc, cur_w, cur_h, |fw, fh, pixels| {
        let (cl, ct, cr, cb) = clip_bounds(fw, fh, gfx.clip);
        let stride = fw as usize;
        for py in ct..cb {
            let row = (py as usize) * stride;
            for px in cl..cr {
                pixels[row + px as usize] = blend_pixel(pixels[row + px as usize], color, 1.0, if (color >> 24) == 0xFF { 1 } else { gfx.compositing_mode });
                if (color >> 24) == 0xFF {
                    pixels[row + px as usize] = xrgb;
                }
            }
        }
    });
    GP_OK
});

gpv_abi_fn!(pub hle_gdip_set_smoothing_mode(graphics: *mut c_void, mode: i32) -> i32 {
    if with_gfx_mut(graphics, |g| g.smoothing_mode = mode).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_get_smoothing_mode(graphics: *mut c_void, mode: *mut i32) -> i32 {
    if !is_valid_mut_ptr(mode) { return GP_INVALID_PARAMETER; }
    match get_gfx(graphics) { Some(g) => { ptr::write_unaligned(mode, g.smoothing_mode); GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_compositing_mode(graphics: *mut c_void, mode: i32) -> i32 {
    if with_gfx_mut(graphics, |g| g.compositing_mode = mode).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_get_compositing_mode(graphics: *mut c_void, mode: *mut i32) -> i32 {
    if !is_valid_mut_ptr(mode) { return GP_INVALID_PARAMETER; }
    match get_gfx(graphics) { Some(g) => { ptr::write_unaligned(mode, g.compositing_mode); GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_text_rendering_hint(graphics: *mut c_void, hint: i32) -> i32 {
    if with_gfx_mut(graphics, |g| g.text_rendering_hint = hint).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_get_text_rendering_hint(graphics: *mut c_void, hint: *mut i32) -> i32 {
    if !is_valid_mut_ptr(hint) { return GP_INVALID_PARAMETER; }
    match get_gfx(graphics) { Some(g) => { ptr::write_unaligned(hint, g.text_rendering_hint); GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_interpolation_mode(graphics: *mut c_void, mode: i32) -> i32 {
    if with_gfx_mut(graphics, |g| g.interpolation_mode = mode).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_pixel_offset_mode(graphics: *mut c_void, mode: i32) -> i32 {
    if with_gfx_mut(graphics, |g| g.pixel_offset_mode = mode).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});

gpv_abi_fn!(pub hle_gdip_save_graphics(graphics: *mut c_void, state: *mut u32) -> i32 {
    if !is_valid_mut_ptr(state) {
        return GP_INVALID_PARAMETER;
    }
    match with_gfx_mut(graphics, |g| {
        if g.stack.len() >= MAX_GDIPLUS_STATE_STACK {
            return None;
        }
        let sid = g.next_state_id;
        g.next_state_id = g.next_state_id.wrapping_add(1).max(1);
        g.stack.push((
            sid,
            SavedGraphicsState {
                transform: g.transform,
                clip: g.clip,
                smoothing_mode: g.smoothing_mode,
                compositing_mode: g.compositing_mode,
                text_rendering_hint: g.text_rendering_hint,
                interpolation_mode: g.interpolation_mode,
                pixel_offset_mode: g.pixel_offset_mode,
            },
        ));
        Some(sid)
    }) {
        Some(Some(sid)) => {
            ptr::write_unaligned(state, sid);
            GP_OK
        }
        Some(None) => GP_OUT_OF_MEMORY,
        None => GP_INVALID_PARAMETER,
    }
});

gpv_abi_fn!(pub hle_gdip_restore_graphics(graphics: *mut c_void, state: u32) -> i32 {
    match with_gfx_mut(graphics, |g| {
        if let Some(pos) = g.stack.iter().rposition(|&(sid, _)| sid == state) {
            let (_, saved) = g.stack.remove(pos);
            g.stack.truncate(pos);
            g.transform = saved.transform;
            g.clip = saved.clip;
            g.smoothing_mode = saved.smoothing_mode;
            g.compositing_mode = saved.compositing_mode;
            g.text_rendering_hint = saved.text_rendering_hint;
            g.interpolation_mode = saved.interpolation_mode;
            g.pixel_offset_mode = saved.pixel_offset_mode;
            true
        } else {
            false
        }
    }) {
        Some(true) => GP_OK,
        _ => GP_INVALID_PARAMETER,
    }
});

gpv_abi_fn!(pub hle_gdip_set_clip_rect(graphics: *mut c_void, x: f32, y: f32, w: f32, h: f32, mode: i32) -> i32 {
    if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() {
        return GP_INVALID_PARAMETER;
    }
    let rect = [
        x.floor() as i32,
        y.floor() as i32,
        (x + w).ceil() as i32,
        (y + h).ceil() as i32,
    ];
    match with_gfx_mut(graphics, |g| {
        g.clip = if mode == 1 {
            // CombineModeIntersect
            match g.clip {
                Some(cur) => Some([
                    cur[0].max(rect[0]),
                    cur[1].max(rect[1]),
                    cur[2].min(rect[2]),
                    cur[3].min(rect[3]),
                ]),
                None => Some(rect),
            }
        } else {
            Some(rect)
        };
    }) {
        Some(()) => GP_OK,
        None => GP_INVALID_PARAMETER,
    }
});

gpv_abi_fn!(pub hle_gdip_set_clip_rect_i(graphics: *mut c_void, x: i32, y: i32, w: i32, h: i32, mode: i32) -> i32 {
    hle_gdip_set_clip_rect(graphics, x as f32, y as f32, w as f32, h as f32, mode)
});

gpv_abi_fn!(pub hle_gdip_reset_clip(graphics: *mut c_void) -> i32 {
    if with_gfx_mut(graphics, |g| g.clip = None).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});

// ============================================================================
// World transforms & Matrix object
// ============================================================================

gpv_abi_fn!(pub hle_gdip_reset_world_transform(graphics: *mut c_void) -> i32 {
    if with_gfx_mut(graphics, |g| g.transform = Matrix2D::identity()).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_translate_world_transform(graphics: *mut c_void, dx: f32, dy: f32, order: i32) -> i32 {
    if !dx.is_finite() || !dy.is_finite() { return GP_INVALID_PARAMETER; }
    if with_gfx_mut(graphics, |g| g.transform = g.transform.apply_order(Matrix2D::translate(dx, dy), order)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_rotate_world_transform(graphics: *mut c_void, angle: f32, order: i32) -> i32 {
    if !angle.is_finite() { return GP_INVALID_PARAMETER; }
    if with_gfx_mut(graphics, |g| g.transform = g.transform.apply_order(Matrix2D::rotate_deg(angle), order)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_scale_world_transform(graphics: *mut c_void, sx: f32, sy: f32, order: i32) -> i32 {
    if !sx.is_finite() || !sy.is_finite() { return GP_INVALID_PARAMETER; }
    if with_gfx_mut(graphics, |g| g.transform = g.transform.apply_order(Matrix2D::scale(sx, sy), order)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_world_transform(graphics: *mut c_void, matrix: *mut c_void) -> i32 {
    let Some(m) = get_matrix(matrix) else { return GP_INVALID_PARAMETER; };
    if with_gfx_mut(graphics, |g| g.transform = m).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_get_world_transform(graphics: *mut c_void, matrix: *mut c_void) -> i32 {
    let Some(g) = get_gfx(graphics) else { return GP_INVALID_PARAMETER; };
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(m) = reg.matrices.get_mut(&(matrix as usize)) {
        *m = g.transform;
        GP_OK
    } else {
        GP_INVALID_PARAMETER
    }
});

gpv_abi_fn!(pub hle_gdip_create_matrix(matrix: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(matrix) { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    reg.matrices.insert(id, Matrix2D::identity());
    *matrix = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_create_matrix2(m11: f32, m12: f32, m21: f32, m22: f32, dx: f32, dy: f32, matrix: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(matrix)
        || !m11.is_finite()
        || !m12.is_finite()
        || !m21.is_finite()
        || !m22.is_finite()
        || !dx.is_finite()
        || !dy.is_finite()
    {
        return GP_INVALID_PARAMETER;
    }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.matrices.len() >= MAX_GDIPLUS_OBJECTS_PER_KIND {
        return GP_OUT_OF_MEMORY;
    }
    let id = reg.alloc_id();
    reg.matrices.insert(id, Matrix2D { m11, m12, m21, m22, dx, dy });
    *matrix = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_delete_matrix(matrix: *mut c_void) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.matrices.remove(&(matrix as usize)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_translate_matrix(matrix: *mut c_void, dx: f32, dy: f32, order: i32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.matrices.get_mut(&(matrix as usize)) { Some(m) => { *m = m.apply_order(Matrix2D::translate(dx, dy), order); GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_rotate_matrix(matrix: *mut c_void, angle: f32, order: i32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.matrices.get_mut(&(matrix as usize)) { Some(m) => { *m = m.apply_order(Matrix2D::rotate_deg(angle), order); GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_scale_matrix(matrix: *mut c_void, sx: f32, sy: f32, order: i32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.matrices.get_mut(&(matrix as usize)) { Some(m) => { *m = m.apply_order(Matrix2D::scale(sx, sy), order); GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_multiply_matrix(matrix: *mut c_void, other: *mut c_void, order: i32) -> i32 {
    let Some(o) = get_matrix(other) else { return GP_INVALID_PARAMETER; };
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.matrices.get_mut(&(matrix as usize)) { Some(m) => { *m = m.apply_order(o, order); GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_matrix_elements(matrix: *mut c_void, m11: f32, m12: f32, m21: f32, m22: f32, dx: f32, dy: f32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.matrices.get_mut(&(matrix as usize)) { Some(m) => { *m = Matrix2D { m11, m12, m21, m22, dx, dy }; GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_get_matrix_elements(matrix: *mut c_void, out: *mut f32) -> i32 {
    if !is_valid_slice_ptr(out.cast_const(), 6) { return GP_INVALID_PARAMETER; }
    let Some(m) = get_matrix(matrix) else { return GP_INVALID_PARAMETER; };
    let vals = [m.m11, m.m12, m.m21, m.m22, m.dx, m.dy];
    for (i, &v) in vals.iter().enumerate() {
        ptr::write_unaligned(out.add(i), v);
    }
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_invert_matrix(matrix: *mut c_void) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.matrices.get_mut(&(matrix as usize)) {
        Some(m) => match m.invert() { Some(inv) => { *m = inv; GP_OK } None => GP_INVALID_PARAMETER },
        None => GP_INVALID_PARAMETER,
    }
});

// ============================================================================
// Brushes & Pens
// ============================================================================

gpv_abi_fn!(pub hle_gdip_create_solid_fill(color: u32, brush: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(brush) { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    reg.brushes.insert(id, BrushData::Solid { argb: color });
    *brush = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_set_solid_fill_color(brush: *mut c_void, color: u32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.brushes.get_mut(&(brush as usize)) { Some(BrushData::Solid { argb }) => { *argb = color; GP_OK } _ => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_get_solid_fill_color(brush: *mut c_void, color: *mut u32) -> i32 {
    if !is_valid_mut_ptr(color) { return GP_INVALID_PARAMETER; }
    match get_brush(brush) { Some(BrushData::Solid { argb }) => { ptr::write_unaligned(color, argb); GP_OK } _ => GP_INVALID_PARAMETER }
});

gpv_abi_fn!(pub hle_gdip_create_line_brush(p1: *const GpPointF, p2: *const GpPointF, c1: u32, c2: u32, wrap_mode: i32, brush: *mut *mut c_void) -> i32 {
    if !is_valid_ptr(p1) || !is_valid_ptr(p2) || !is_valid_mut_ptr(brush) { return GP_INVALID_PARAMETER; }
    let a = ptr::read_unaligned(p1);
    let b = ptr::read_unaligned(p2);
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    reg.brushes.insert(id, BrushData::LinearGradient { p1: (a.x, a.y), p2: (b.x, b.y), stops: vec![(0.0, c1), (1.0, c2)], wrap_mode });
    *brush = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_create_line_brush_i(p1: *const GpPointI, p2: *const GpPointI, c1: u32, c2: u32, wrap_mode: i32, brush: *mut *mut c_void) -> i32 {
    if !is_valid_ptr(p1) || !is_valid_ptr(p2) || !is_valid_mut_ptr(brush) { return GP_INVALID_PARAMETER; }
    let a = ptr::read_unaligned(p1);
    let b = ptr::read_unaligned(p2);
    let pf1 = GpPointF { x: a.x as f32, y: a.y as f32 };
    let pf2 = GpPointF { x: b.x as f32, y: b.y as f32 };
    hle_gdip_create_line_brush(&pf1, &pf2, c1, c2, wrap_mode, brush)
});
gpv_abi_fn!(pub hle_gdip_create_line_brush_from_rect(rect: *const GpRectF, c1: u32, c2: u32, mode: i32, wrap_mode: i32, brush: *mut *mut c_void) -> i32 {
    if !is_valid_ptr(rect) || !is_valid_mut_ptr(brush) { return GP_INVALID_PARAMETER; }
    let r = ptr::read_unaligned(rect);
    let (p1, p2) = match mode {
        1 => ((r.x, r.y), (r.x, r.y + r.height)),               // Vertical
        2 => ((r.x, r.y), (r.x + r.width, r.y + r.height)),     // ForwardDiagonal
        3 => ((r.x + r.width, r.y), (r.x, r.y + r.height)),     // BackwardDiagonal
        _ => ((r.x, r.y), (r.x + r.width, r.y)),                // Horizontal
    };
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    reg.brushes.insert(id, BrushData::LinearGradient { p1, p2, stops: vec![(0.0, c1), (1.0, c2)], wrap_mode });
    *brush = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_create_line_brush_from_rect_i(rect: *const GpRectI, c1: u32, c2: u32, mode: i32, wrap_mode: i32, brush: *mut *mut c_void) -> i32 {
    if !is_valid_ptr(rect) { return GP_INVALID_PARAMETER; }
    let r = ptr::read_unaligned(rect);
    let rf = GpRectF { x: r.x as f32, y: r.y as f32, width: r.width as f32, height: r.height as f32 };
    hle_gdip_create_line_brush_from_rect(&rf, c1, c2, mode, wrap_mode, brush)
});
gpv_abi_fn!(pub hle_gdip_create_line_brush_from_rect_with_angle(rect: *const GpRectF, c1: u32, c2: u32, angle: f32, _is_scalable: i32, wrap_mode: i32, brush: *mut *mut c_void) -> i32 {
    if !is_valid_ptr(rect) || !is_valid_mut_ptr(brush) { return GP_INVALID_PARAMETER; }
    let r = ptr::read_unaligned(rect);
    let cx = r.x + r.width * 0.5;
    let cy = r.y + r.height * 0.5;
    let (s, c) = angle.to_radians().sin_cos();
    let half = 0.5 * (r.width.abs() * c.abs() + r.height.abs() * s.abs());
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    reg.brushes.insert(id, BrushData::LinearGradient { p1: (cx - c * half, cy - s * half), p2: (cx + c * half, cy + s * half), stops: vec![(0.0, c1), (1.0, c2)], wrap_mode });
    *brush = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_set_line_preset_blend(brush: *mut c_void, colors: *const u32, positions: *const f32, count: i32) -> i32 {
    if count < 2 { return GP_INVALID_PARAMETER; }
    let n = (count as usize).min(64);
    if !is_valid_slice_ptr(colors, n) || !is_valid_slice_ptr(positions, n) { return GP_INVALID_PARAMETER; }
    let mut stops = Vec::with_capacity(n);
    for i in 0..n {
        stops.push((ptr::read_unaligned(positions.add(i)).clamp(0.0, 1.0), ptr::read_unaligned(colors.add(i))));
    }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.brushes.get_mut(&(brush as usize)) { Some(BrushData::LinearGradient { stops: dst, .. }) => { *dst = stops; GP_OK } _ => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_clone_brush(brush: *mut c_void, clone_brush: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(clone_brush) { return GP_INVALID_PARAMETER; }
    *clone_brush = ptr::null_mut();
    let Some(b) = get_brush(brush) else { return GP_INVALID_PARAMETER; };
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    reg.brushes.insert(id, b);
    *clone_brush = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_delete_brush(brush: *mut c_void) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.brushes.remove(&(brush as usize)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});

gpv_abi_fn!(pub hle_gdip_create_pen1(color: u32, width: f32, _unit: i32, pen: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(pen) || !width.is_finite() { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.pens.len() >= MAX_GDIPLUS_OBJECTS_PER_KIND { return GP_OUT_OF_MEMORY; }
    let id = reg.alloc_id();
    reg.pens.insert(id, PenData { brush: BrushData::Solid { argb: color }, width: width.clamp(0.0, MAX_GDIPLUS_PEN_WIDTH), dash_style: 0, start_cap: 0, end_cap: 0, line_join: 0 });
    *pen = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_create_pen2(brush: *mut c_void, width: f32, _unit: i32, pen: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(pen) || !width.is_finite() { return GP_INVALID_PARAMETER; }
    let Some(b) = get_brush(brush) else { return GP_INVALID_PARAMETER; };
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.pens.len() >= MAX_GDIPLUS_OBJECTS_PER_KIND { return GP_OUT_OF_MEMORY; }
    let id = reg.alloc_id();
    reg.pens.insert(id, PenData { brush: b, width: width.clamp(0.0, MAX_GDIPLUS_PEN_WIDTH), dash_style: 0, start_cap: 0, end_cap: 0, line_join: 0 });
    *pen = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_delete_pen(pen: *mut c_void) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.pens.remove(&(pen as usize)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_pen_width(pen: *mut c_void, width: f32) -> i32 {
    if !width.is_finite() { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.pens.get_mut(&(pen as usize)) { Some(p) => { p.width = width.clamp(0.0, MAX_GDIPLUS_PEN_WIDTH); GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_get_pen_width(pen: *mut c_void, width: *mut f32) -> i32 {
    if !is_valid_mut_ptr(width) { return GP_INVALID_PARAMETER; }
    match get_pen(pen) { Some(p) => { ptr::write_unaligned(width, p.width); GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_pen_color(pen: *mut c_void, color: u32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.pens.get_mut(&(pen as usize)) { Some(p) => { p.brush = BrushData::Solid { argb: color }; GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_pen_dash_style(pen: *mut c_void, style: i32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.pens.get_mut(&(pen as usize)) { Some(p) => { p.dash_style = style; GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_pen_start_cap(pen: *mut c_void, cap: i32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.pens.get_mut(&(pen as usize)) { Some(p) => { p.start_cap = cap; GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_pen_end_cap(pen: *mut c_void, cap: i32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.pens.get_mut(&(pen as usize)) { Some(p) => { p.end_cap = cap; GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_pen_line_join(pen: *mut c_void, join: i32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.pens.get_mut(&(pen as usize)) { Some(p) => { p.line_join = join; GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_pen_line_cap197819(pen: *mut c_void, start_cap: i32, end_cap: i32, _dash_cap: i32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.pens.get_mut(&(pen as usize)) { Some(p) => { p.start_cap = start_cap; p.end_cap = end_cap; GP_OK } None => GP_INVALID_PARAMETER }
});

// ============================================================================
// GraphicsPath
// ============================================================================

gpv_abi_fn!(pub hle_gdip_create_path(fill_mode: i32, path: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(path) { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    reg.paths.insert(id, PathData::new(fill_mode));
    *path = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_delete_path(path: *mut c_void) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.paths.remove(&(path as usize)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_reset_path(path: *mut c_void) -> i32 {
    if with_path_mut(path, |p| p.reset()).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_start_path_figure(path: *mut c_void) -> i32 {
    if with_path_mut(path, |p| p.start_figure()).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_close_path_figure(path: *mut c_void) -> i32 {
    if with_path_mut(path, |p| p.close_figure()).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_close_path_figures(path: *mut c_void) -> i32 {
    if with_path_mut(path, |p| p.close_all_figures()).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_path_fill_mode(path: *mut c_void, fill_mode: i32) -> i32 {
    if with_path_mut(path, |p| p.fill_mode = fill_mode).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_get_point_count(path: *mut c_void, count: *mut i32) -> i32 {
    if !is_valid_mut_ptr(count) { return GP_INVALID_PARAMETER; }
    match get_path(path) { Some(p) => { ptr::write_unaligned(count, p.point_count() as i32); GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_get_path_world_bounds(path: *mut c_void, bounds: *mut GpRectF, matrix: *mut c_void, _pen: *mut c_void) -> i32 {
    if !is_valid_mut_ptr(bounds) { return GP_INVALID_PARAMETER; }
    let Some(p) = get_path(path) else { return GP_INVALID_PARAMETER; };
    let eff = get_matrix(matrix).unwrap_or(Matrix2D::identity());
    let b = p.transformed(eff).bounds().unwrap_or(GpRectF { x: 0.0, y: 0.0, width: 0.0, height: 0.0 });
    ptr::write_unaligned(bounds, b);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_add_path_line(path: *mut c_void, x1: f32, y1: f32, x2: f32, y2: f32) -> i32 {
    if with_path_mut(path, |p| p.add_line(x1, y1, x2, y2)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_add_path_line_i(path: *mut c_void, x1: i32, y1: i32, x2: i32, y2: i32) -> i32 {
    hle_gdip_add_path_line(path, x1 as f32, y1 as f32, x2 as f32, y2 as f32)
});
gpv_abi_fn!(pub hle_gdip_add_path_line2(path: *mut c_void, pts: *const GpPointF, count: i32) -> i32 {
    if count < 2 { return GP_INVALID_PARAMETER; }
    let n = (count as usize).min(4096);
    if !is_valid_slice_ptr(pts, n) { return GP_INVALID_PARAMETER; }
    if with_path_mut(path, |p| { for i in 0..n { let pt = ptr::read_unaligned(pts.add(i)); p.append_point(pt.x, pt.y); } }).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_add_path_polygon(path: *mut c_void, pts: *const GpPointF, count: i32) -> i32 {
    if count < 3 { return GP_INVALID_PARAMETER; }
    let n = (count as usize).min(4096);
    if !is_valid_slice_ptr(pts, n) { return GP_INVALID_PARAMETER; }
    if with_path_mut(path, |p| { p.start_figure(); for i in 0..n { let pt = ptr::read_unaligned(pts.add(i)); p.append_point(pt.x, pt.y); } p.close_figure(); }).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_add_path_rectangle(path: *mut c_void, x: f32, y: f32, w: f32, h: f32) -> i32 {
    if with_path_mut(path, |p| p.add_rect(x, y, w, h)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_add_path_rectangle_i(path: *mut c_void, x: i32, y: i32, w: i32, h: i32) -> i32 {
    hle_gdip_add_path_rectangle(path, x as f32, y as f32, w as f32, h as f32)
});
gpv_abi_fn!(pub hle_gdip_add_path_ellipse(path: *mut c_void, x: f32, y: f32, w: f32, h: f32) -> i32 {
    if with_path_mut(path, |p| p.add_ellipse(x, y, w, h)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_add_path_ellipse_i(path: *mut c_void, x: i32, y: i32, w: i32, h: i32) -> i32 {
    hle_gdip_add_path_ellipse(path, x as f32, y as f32, w as f32, h as f32)
});
gpv_abi_fn!(pub hle_gdip_add_path_arc(path: *mut c_void, x: f32, y: f32, w: f32, h: f32, start_angle: f32, sweep_angle: f32) -> i32 {
    if with_path_mut(path, |p| p.add_arc_points(x, y, w, h, start_angle, sweep_angle)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_add_path_arc_i(path: *mut c_void, x: i32, y: i32, w: i32, h: i32, start_angle: f32, sweep_angle: f32) -> i32 {
    hle_gdip_add_path_arc(path, x as f32, y as f32, w as f32, h as f32, start_angle, sweep_angle)
});
gpv_abi_fn!(pub hle_gdip_add_path_pie(path: *mut c_void, x: f32, y: f32, w: f32, h: f32, start_angle: f32, sweep_angle: f32) -> i32 {
    if with_path_mut(path, |p| p.add_pie(x, y, w, h, start_angle, sweep_angle)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_add_path_bezier(path: *mut c_void, x1: f32, y1: f32, x2: f32, y2: f32, x3: f32, y3: f32, x4: f32, y4: f32) -> i32 {
    if with_path_mut(path, |p| p.add_cubic(x1, y1, x2, y2, x3, y3, x4, y4)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_add_path_beziers(path: *mut c_void, pts: *const GpPointF, count: i32) -> i32 {
    if count < 4 || (count - 1) % 3 != 0 || (count as usize) > MAX_GDIPLUS_PATH_POINTS || !is_valid_slice_ptr(pts, count as usize) { return GP_INVALID_PARAMETER; }
    let segs = ((count - 1) / 3) as usize;
    if with_path_mut(path, |p| {
        for s in 0..segs {
            let p0 = ptr::read_unaligned(pts.add(s * 3));
            let p1 = ptr::read_unaligned(pts.add(s * 3 + 1));
            let p2 = ptr::read_unaligned(pts.add(s * 3 + 2));
            let p3 = ptr::read_unaligned(pts.add(s * 3 + 3));
            p.add_cubic(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
        }
    }).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_transform_path(path: *mut c_void, matrix: *mut c_void) -> i32 {
    let Some(m) = get_matrix(matrix) else { return GP_INVALID_PARAMETER; };
    if with_path_mut(path, |p| { *p = p.transformed(m); }).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});

// ============================================================================
// Drawing & Filling primitives
// ============================================================================

gpv_abi_fn!(pub hle_gdip_draw_path(graphics: *mut c_void, pen: *mut c_void, path: *mut c_void) -> i32 {
    let (Some(g), Some(pe), Some(pa)) = (get_gfx(graphics), get_pen(pen), get_path(path)) else { return GP_INVALID_PARAMETER; };
    stroke_path_aa(&g, &pa, &pe);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_fill_path(graphics: *mut c_void, brush: *mut c_void, path: *mut c_void) -> i32 {
    let (Some(g), Some(b), Some(pa)) = (get_gfx(graphics), get_brush(brush), get_path(path)) else { return GP_INVALID_PARAMETER; };
    fill_path_aa(&g, &pa, &b);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_draw_line(graphics: *mut c_void, pen: *mut c_void, x1: f32, y1: f32, x2: f32, y2: f32) -> i32 {
    let (Some(g), Some(pe)) = (get_gfx(graphics), get_pen(pen)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(0);
    pa.add_line(x1, y1, x2, y2);
    stroke_path_aa(&g, &pa, &pe);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_draw_line_i(graphics: *mut c_void, pen: *mut c_void, x1: i32, y1: i32, x2: i32, y2: i32) -> i32 {
    hle_gdip_draw_line(graphics, pen, x1 as f32, y1 as f32, x2 as f32, y2 as f32)
});
gpv_abi_fn!(pub hle_gdip_draw_lines(graphics: *mut c_void, pen: *mut c_void, pts: *const GpPointF, count: i32) -> i32 {
    if !is_valid_ptr(pts) || count < 2 { return GP_INVALID_PARAMETER; }
    let (Some(g), Some(pe)) = (get_gfx(graphics), get_pen(pen)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(0);
    for i in 0..(count as usize).min(4096) { let pt = ptr::read_unaligned(pts.add(i)); pa.append_point(pt.x, pt.y); }
    stroke_path_aa(&g, &pa, &pe);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_draw_rectangle(graphics: *mut c_void, pen: *mut c_void, x: f32, y: f32, w: f32, h: f32) -> i32 {
    let (Some(g), Some(pe)) = (get_gfx(graphics), get_pen(pen)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(0);
    pa.add_rect(x, y, w, h);
    stroke_path_aa(&g, &pa, &pe);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_draw_rectangle_i(graphics: *mut c_void, pen: *mut c_void, x: i32, y: i32, w: i32, h: i32) -> i32 {
    hle_gdip_draw_rectangle(graphics, pen, x as f32, y as f32, w as f32, h as f32)
});
gpv_abi_fn!(pub hle_gdip_fill_rectangle(graphics: *mut c_void, brush: *mut c_void, x: f32, y: f32, w: f32, h: f32) -> i32 {
    let (Some(g), Some(b)) = (get_gfx(graphics), get_brush(brush)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(0);
    pa.add_rect(x, y, w, h);
    fill_path_aa(&g, &pa, &b);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_fill_rectangle_i(graphics: *mut c_void, brush: *mut c_void, x: i32, y: i32, w: i32, h: i32) -> i32 {
    hle_gdip_fill_rectangle(graphics, brush, x as f32, y as f32, w as f32, h as f32)
});
gpv_abi_fn!(pub hle_gdip_draw_ellipse(graphics: *mut c_void, pen: *mut c_void, x: f32, y: f32, w: f32, h: f32) -> i32 {
    let (Some(g), Some(pe)) = (get_gfx(graphics), get_pen(pen)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(0);
    pa.add_ellipse(x, y, w, h);
    stroke_path_aa(&g, &pa, &pe);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_draw_ellipse_i(graphics: *mut c_void, pen: *mut c_void, x: i32, y: i32, w: i32, h: i32) -> i32 {
    hle_gdip_draw_ellipse(graphics, pen, x as f32, y as f32, w as f32, h as f32)
});
gpv_abi_fn!(pub hle_gdip_fill_ellipse(graphics: *mut c_void, brush: *mut c_void, x: f32, y: f32, w: f32, h: f32) -> i32 {
    let (Some(g), Some(b)) = (get_gfx(graphics), get_brush(brush)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(0);
    pa.add_ellipse(x, y, w, h);
    fill_path_aa(&g, &pa, &b);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_fill_ellipse_i(graphics: *mut c_void, brush: *mut c_void, x: i32, y: i32, w: i32, h: i32) -> i32 {
    hle_gdip_fill_ellipse(graphics, brush, x as f32, y as f32, w as f32, h as f32)
});
gpv_abi_fn!(pub hle_gdip_draw_arc(graphics: *mut c_void, pen: *mut c_void, x: f32, y: f32, w: f32, h: f32, start_angle: f32, sweep_angle: f32) -> i32 {
    let (Some(g), Some(pe)) = (get_gfx(graphics), get_pen(pen)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(0);
    pa.add_arc_points(x, y, w, h, start_angle, sweep_angle);
    stroke_path_aa(&g, &pa, &pe);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_fill_pie(graphics: *mut c_void, brush: *mut c_void, x: f32, y: f32, w: f32, h: f32, start_angle: f32, sweep_angle: f32) -> i32 {
    let (Some(g), Some(b)) = (get_gfx(graphics), get_brush(brush)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(0);
    pa.add_pie(x, y, w, h, start_angle, sweep_angle);
    fill_path_aa(&g, &pa, &b);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_draw_pie(graphics: *mut c_void, pen: *mut c_void, x: f32, y: f32, w: f32, h: f32, start_angle: f32, sweep_angle: f32) -> i32 {
    let (Some(g), Some(pe)) = (get_gfx(graphics), get_pen(pen)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(0);
    pa.add_pie(x, y, w, h, start_angle, sweep_angle);
    stroke_path_aa(&g, &pa, &pe);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_draw_bezier(graphics: *mut c_void, pen: *mut c_void, x1: f32, y1: f32, x2: f32, y2: f32, x3: f32, y3: f32, x4: f32, y4: f32) -> i32 {
    let (Some(g), Some(pe)) = (get_gfx(graphics), get_pen(pen)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(0);
    pa.add_cubic(x1, y1, x2, y2, x3, y3, x4, y4);
    stroke_path_aa(&g, &pa, &pe);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_draw_polygon(graphics: *mut c_void, pen: *mut c_void, pts: *const GpPointF, count: i32) -> i32 {
    if !is_valid_ptr(pts) || count < 3 { return GP_INVALID_PARAMETER; }
    let (Some(g), Some(pe)) = (get_gfx(graphics), get_pen(pen)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(0);
    for i in 0..(count as usize).min(4096) { let pt = ptr::read_unaligned(pts.add(i)); pa.append_point(pt.x, pt.y); }
    pa.close_figure();
    stroke_path_aa(&g, &pa, &pe);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_fill_polygon(graphics: *mut c_void, brush: *mut c_void, pts: *const GpPointF, count: i32, fill_mode: i32) -> i32 {
    if !is_valid_ptr(pts) || count < 3 { return GP_INVALID_PARAMETER; }
    let (Some(g), Some(b)) = (get_gfx(graphics), get_brush(brush)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(fill_mode);
    for i in 0..(count as usize).min(4096) { let pt = ptr::read_unaligned(pts.add(i)); pa.append_point(pt.x, pt.y); }
    pa.close_figure();
    fill_path_aa(&g, &pa, &b);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_fill_polygon2(graphics: *mut c_void, brush: *mut c_void, pts: *const GpPointF, count: i32) -> i32 {
    hle_gdip_fill_polygon(graphics, brush, pts, count, 0)
});
gpv_abi_fn!(pub hle_gdip_draw_arc_i(graphics: *mut c_void, pen: *mut c_void, x: i32, y: i32, w: i32, h: i32, start_angle: f32, sweep_angle: f32) -> i32 {
    hle_gdip_draw_arc(graphics, pen, x as f32, y as f32, w as f32, h as f32, start_angle, sweep_angle)
});
gpv_abi_fn!(pub hle_gdip_fill_pie_i(graphics: *mut c_void, brush: *mut c_void, x: i32, y: i32, w: i32, h: i32, start_angle: f32, sweep_angle: f32) -> i32 {
    hle_gdip_fill_pie(graphics, brush, x as f32, y as f32, w as f32, h as f32, start_angle, sweep_angle)
});
gpv_abi_fn!(pub hle_gdip_draw_pie_i(graphics: *mut c_void, pen: *mut c_void, x: i32, y: i32, w: i32, h: i32, start_angle: f32, sweep_angle: f32) -> i32 {
    hle_gdip_draw_pie(graphics, pen, x as f32, y as f32, w as f32, h as f32, start_angle, sweep_angle)
});
gpv_abi_fn!(pub hle_gdip_draw_bezier_i(graphics: *mut c_void, pen: *mut c_void, x1: i32, y1: i32, x2: i32, y2: i32, x3: i32, y3: i32, x4: i32, y4: i32) -> i32 {
    hle_gdip_draw_bezier(graphics, pen, x1 as f32, y1 as f32, x2 as f32, y2 as f32, x3 as f32, y3 as f32, x4 as f32, y4 as f32)
});
gpv_abi_fn!(pub hle_gdip_draw_polygon_i(graphics: *mut c_void, pen: *mut c_void, pts: *const GpPointI, count: i32) -> i32 {
    if !is_valid_ptr(pts) || count < 3 { return GP_INVALID_PARAMETER; }
    let (Some(g), Some(pe)) = (get_gfx(graphics), get_pen(pen)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(0);
    for i in 0..(count as usize).min(4096) { let pt = ptr::read_unaligned(pts.add(i)); pa.append_point(pt.x as f32, pt.y as f32); }
    pa.close_figure();
    stroke_path_aa(&g, &pa, &pe);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_fill_polygon_i(graphics: *mut c_void, brush: *mut c_void, pts: *const GpPointI, count: i32, fill_mode: i32) -> i32 {
    if !is_valid_ptr(pts) || count < 3 { return GP_INVALID_PARAMETER; }
    let (Some(g), Some(b)) = (get_gfx(graphics), get_brush(brush)) else { return GP_INVALID_PARAMETER; };
    let mut pa = PathData::new(fill_mode);
    for i in 0..(count as usize).min(4096) { let pt = ptr::read_unaligned(pts.add(i)); pa.append_point(pt.x as f32, pt.y as f32); }
    pa.close_figure();
    fill_path_aa(&g, &pa, &b);
    GP_OK
});

// ============================================================================
// Fonts, StringFormat, DrawString, MeasureString
// ============================================================================

gpv_abi_fn!(pub hle_gdip_create_font_family_from_name(name: *const u16, _collection: *mut c_void, family: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(family) { return GP_INVALID_PARAMETER; }
    let s = read_utf16_str(name, -1);
    let kind = classify_family_name(&s);
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    reg.font_families.insert(id, FontFamilyData { _name: s, generic_kind: kind });
    *family = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_new_private_font_collection(collection: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(collection) { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    reg.font_collections.insert(id, PrivateFontCollectionData::default());
    *collection = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_delete_private_font_collection(collection: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(collection) { return GP_INVALID_PARAMETER; }
    let handle = *collection;
    *collection = ptr::null_mut();
    if handle.is_null() { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.font_collections.remove(&(handle as usize)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_private_add_font_file(collection: *mut c_void, filename: *const u16) -> i32 {
    if collection.is_null() || !is_valid_ptr(filename) { return GP_INVALID_PARAMETER; }
    let name = read_utf16_str(filename, -1);
    let kind = classify_family_name(&name);
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if !reg.font_collections.contains_key(&(collection as usize)) { return GP_INVALID_PARAMETER; }
    let fam_id = reg.alloc_id();
    reg.font_families.insert(fam_id, FontFamilyData { _name: name, generic_kind: kind });
    if let Some(col) = reg.font_collections.get_mut(&(collection as usize)) {
        col.family_ids.push(fam_id);
    }
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_private_add_memory_font(collection: *mut c_void, memory: *const c_void, length: i32) -> i32 {
    if collection.is_null() || !is_valid_ptr(memory) || length <= 0 { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if !reg.font_collections.contains_key(&(collection as usize)) { return GP_INVALID_PARAMETER; }
    let fam_id = reg.alloc_id();
    reg.font_families.insert(fam_id, FontFamilyData { _name: "PrivateMemoryFont".to_owned(), generic_kind: 0 });
    if let Some(col) = reg.font_collections.get_mut(&(collection as usize)) {
        col.family_ids.push(fam_id);
    }
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_get_font_collection_family_count(collection: *mut c_void, num_found: *mut i32) -> i32 {
    if collection.is_null() || !is_valid_mut_ptr(num_found) { return GP_INVALID_PARAMETER; }
    let reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(col) = reg.font_collections.get(&(collection as usize)) else { return GP_INVALID_PARAMETER; };
    *num_found = col.family_ids.len() as i32;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_get_font_collection_family_list(
    collection: *mut c_void,
    num_sought: i32,
    families: *mut *mut c_void,
    num_found: *mut i32,
) -> i32 {
    if collection.is_null() || !is_valid_mut_ptr(num_found) || (num_sought > 0 && !is_valid_mut_ptr(families)) {
        return GP_INVALID_PARAMETER;
    }
    let reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(col) = reg.font_collections.get(&(collection as usize)) else { return GP_INVALID_PARAMETER; };
    let count = if num_sought <= 0 { 0 } else { (num_sought as usize).min(col.family_ids.len()) };
    for (i, &fam_id) in col.family_ids.iter().enumerate().take(count) {
        ptr::write_unaligned(families.add(i), fam_id as *mut c_void);
    }
    *num_found = count as i32;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_get_font_size(font: *mut c_void, size: *mut f32) -> i32 {
    if !is_valid_mut_ptr(size) || font.is_null() { return GP_INVALID_PARAMETER; }
    let reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(fd) = reg.fonts.get(&(font as usize)) else { return GP_INVALID_PARAMETER; };
    *size = fd.em_size;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_get_generic_font_family_sans_serif(family: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(family) { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    reg.font_families.insert(id, FontFamilyData { _name: "Sans".to_owned(), generic_kind: 0 });
    *family = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_get_generic_font_family_serif(family: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(family) { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    reg.font_families.insert(id, FontFamilyData { _name: "Serif".to_owned(), generic_kind: 1 });
    *family = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_get_generic_font_family_monospace(family: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(family) { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    reg.font_families.insert(id, FontFamilyData { _name: "Mono".to_owned(), generic_kind: 2 });
    *family = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_delete_font_family(family: *mut c_void) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.font_families.remove(&(family as usize)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_create_font(family: *mut c_void, em_size: f32, style: i32, unit: i32, font: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(font) || !em_size.is_finite() { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.fonts.len() >= MAX_GDIPLUS_OBJECTS_PER_KIND { return GP_OUT_OF_MEMORY; }
    let fam = reg.font_families.get(&(family as usize)).cloned().unwrap_or(FontFamilyData { _name: "Sans".to_owned(), generic_kind: 0 });
    let id = reg.alloc_id();
    reg.fonts.insert(id, FontData { family: fam, em_size: em_size.clamp(1.0, MAX_GDIPLUS_FONT_EM_SIZE), style, unit });
    *font = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_delete_font(font: *mut c_void) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.fonts.remove(&(font as usize)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_create_string_format(flags: i32, _lang: u16, format: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(format) { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = reg.alloc_id();
    reg.string_formats.insert(id, StringFormatData { align: 0, line_align: 0, flags });
    *format = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_string_format_get_generic_typographic(format: *mut *mut c_void) -> i32 {
    if !is_valid_mut_ptr(format) { return GP_INVALID_PARAMETER; }
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let id = if let Some(existing) = reg.generic_typographic_format {
        existing
    } else {
        let new_id = reg.alloc_id();
        // StringFormatFlagsNoFitBlackBox | StringFormatFlagsLineLimit | StringFormatFlagsNoClip
        reg.string_formats.insert(new_id, StringFormatData { align: 0, line_align: 0, flags: 0x6004 });
        reg.generic_typographic_format = Some(new_id);
        new_id
    };
    *format = id as *mut c_void;
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_set_string_format_flags(format: *mut c_void, flags: i32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.string_formats.get_mut(&(format as usize)) { Some(f) => { f.flags = flags; GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_delete_string_format(format: *mut c_void) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if reg.string_formats.remove(&(format as usize)).is_some() { GP_OK } else { GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_string_format_align(format: *mut c_void, align: i32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.string_formats.get_mut(&(format as usize)) { Some(f) => { f.align = align; GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_set_string_format_line_align(format: *mut c_void, align: i32) -> i32 {
    let mut reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match reg.string_formats.get_mut(&(format as usize)) { Some(f) => { f.line_align = align; GP_OK } None => GP_INVALID_PARAMETER }
});
gpv_abi_fn!(pub hle_gdip_draw_string(
    graphics: *mut c_void,
    string: *const u16,
    length: i32,
    font: *mut c_void,
    layout_rect: *const GpRectF,
    string_format: *mut c_void,
    brush: *mut c_void,
) -> i32 {
    let Some(g) = get_gfx(graphics) else { return GP_INVALID_PARAMETER; };
    let Some(b) = get_brush(brush) else { return GP_INVALID_PARAMETER; };
    let (fd, sf) = {
        let reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let fd = reg.fonts.get(&(font as usize)).cloned().unwrap_or(FontData {
            family: FontFamilyData { _name: "Sans".to_owned(), generic_kind: 0 },
            em_size: 16.0,
            style: 0,
            unit: 2,
        });
        let sf = reg.string_formats.get(&(string_format as usize)).cloned().unwrap_or_default();
        (fd, sf)
    };
    let rect = if is_valid_ptr(layout_rect) {
        ptr::read_unaligned(layout_rect)
    } else {
        GpRectF { x: 0.0, y: 0.0, width: 0.0, height: 0.0 }
    };
    let text = read_utf16_str(string, length);
    draw_text_vector(&g, &text, &fd, rect, &sf, &b);
    let _ = (GP_GENERIC_ERROR, GP_OUT_OF_MEMORY, GP_OBJECT_BUSY);
    GP_OK
});
gpv_abi_fn!(pub hle_gdip_measure_string(
    graphics: *mut c_void,
    string: *const u16,
    length: i32,
    font: *mut c_void,
    layout_rect: *const GpRectF,
    _string_format: *mut c_void,
    bounding_box: *mut GpRectF,
    codepoints_fitted: *mut i32,
    lines_filled: *mut i32,
) -> i32 {
    if get_gfx(graphics).is_none() || !is_valid_mut_ptr(bounding_box) {
        return GP_INVALID_PARAMETER;
    }
    let fd = {
        let reg = registry().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        reg.fonts.get(&(font as usize)).cloned().unwrap_or(FontData {
            family: FontFamilyData { _name: "Sans".to_owned(), generic_kind: 0 },
            em_size: 16.0,
            style: 0,
            unit: 2,
        })
    };
    let rect = if is_valid_ptr(layout_rect) {
        ptr::read_unaligned(layout_rect)
    } else {
        GpRectF { x: 0.0, y: 0.0, width: 0.0, height: 0.0 }
    };
    let text = read_utf16_str(string, length);
    let (w, h, lines) = measure_text_vector(&text, &fd, rect);
    ptr::write_unaligned(bounding_box, GpRectF { x: rect.x, y: rect.y, width: w, height: h });
    if is_valid_mut_ptr(codepoints_fitted) {
        ptr::write_unaligned(codepoints_fitted, text.chars().count() as i32);
    }
    if is_valid_mut_ptr(lines_filled) {
        ptr::write_unaligned(lines_filled, lines as i32);
    }
    GP_OK
});

// ============================================================================
// Export tables
// ============================================================================

#[must_use]
pub fn classify_export(canonical_dll: &str, sym_name: &str) -> Option<ImportResolution> {
    if lookup_export(canonical_dll, sym_name).is_some() {
        Some(ImportResolution::HleImplemented)
    } else {
        None
    }
}

#[must_use]
pub fn lookup_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    if canonical != "gdiplus.dll" {
        return None;
    }
    let addr: usize = match sym_name {
        "GdipCreateFromHDC" => hle_gdip_create_from_hdc as *const () as usize,
        "GdipCreateFromHWND" => hle_gdip_create_from_hwnd as *const () as usize,
        "GdipCreateBitmapFromGraphics" => {
            hle_gdip_create_bitmap_from_graphics as *const () as usize
        }
        "GdipGetImageGraphicsContext" => hle_gdip_get_image_graphics_context as *const () as usize,
        "GdipGetImageWidth" => hle_gdip_get_image_width as *const () as usize,
        "GdipGetImageHeight" => hle_gdip_get_image_height as *const () as usize,
        "GdipDrawImageI" => hle_gdip_draw_image_i as *const () as usize,
        "GdipDrawImageRectI" => hle_gdip_draw_image_rect_i as *const () as usize,
        "GdipLoadImageFromFile" => hle_gdip_load_image_from_file as *const () as usize,
        "GdipLoadImageFromStream" => hle_gdip_load_image_from_stream as *const () as usize,
        "GdipDeleteGraphics" => hle_gdip_delete_graphics as *const () as usize,
        "GdipFlush" => hle_gdip_flush as *const () as usize,
        "GdipGraphicsClear" => hle_gdip_graphics_clear as *const () as usize,
        "GdipSetSmoothingMode" => hle_gdip_set_smoothing_mode as *const () as usize,
        "GdipGetSmoothingMode" => hle_gdip_get_smoothing_mode as *const () as usize,
        "GdipSetCompositingMode" => hle_gdip_set_compositing_mode as *const () as usize,
        "GdipGetCompositingMode" => hle_gdip_get_compositing_mode as *const () as usize,
        "GdipSetTextRenderingHint" => hle_gdip_set_text_rendering_hint as *const () as usize,
        "GdipGetTextRenderingHint" => hle_gdip_get_text_rendering_hint as *const () as usize,
        "GdipSetInterpolationMode" => hle_gdip_set_interpolation_mode as *const () as usize,
        "GdipSetPixelOffsetMode" => hle_gdip_set_pixel_offset_mode as *const () as usize,
        "GdipSaveGraphics" => hle_gdip_save_graphics as *const () as usize,
        "GdipRestoreGraphics" => hle_gdip_restore_graphics as *const () as usize,
        "GdipSetClipRect" => hle_gdip_set_clip_rect as *const () as usize,
        "GdipSetClipRectI" => hle_gdip_set_clip_rect_i as *const () as usize,
        "GdipResetClip" => hle_gdip_reset_clip as *const () as usize,
        "GdipResetWorldTransform" => hle_gdip_reset_world_transform as *const () as usize,
        "GdipTranslateWorldTransform" => hle_gdip_translate_world_transform as *const () as usize,
        "GdipRotateWorldTransform" => hle_gdip_rotate_world_transform as *const () as usize,
        "GdipScaleWorldTransform" => hle_gdip_scale_world_transform as *const () as usize,
        "GdipSetWorldTransform" => hle_gdip_set_world_transform as *const () as usize,
        "GdipGetWorldTransform" => hle_gdip_get_world_transform as *const () as usize,
        "GdipCreateMatrix" => hle_gdip_create_matrix as *const () as usize,
        "GdipCreateMatrix2" => hle_gdip_create_matrix2 as *const () as usize,
        "GdipDeleteMatrix" => hle_gdip_delete_matrix as *const () as usize,
        "GdipTranslateMatrix" => hle_gdip_translate_matrix as *const () as usize,
        "GdipRotateMatrix" => hle_gdip_rotate_matrix as *const () as usize,
        "GdipScaleMatrix" => hle_gdip_scale_matrix as *const () as usize,
        "GdipMultiplyMatrix" => hle_gdip_multiply_matrix as *const () as usize,
        "GdipSetMatrixElements" => hle_gdip_set_matrix_elements as *const () as usize,
        "GdipGetMatrixElements" => hle_gdip_get_matrix_elements as *const () as usize,
        "GdipInvertMatrix" => hle_gdip_invert_matrix as *const () as usize,
        "GdipCreateSolidFill" => hle_gdip_create_solid_fill as *const () as usize,
        "GdipSetSolidFillColor" => hle_gdip_set_solid_fill_color as *const () as usize,
        "GdipGetSolidFillColor" => hle_gdip_get_solid_fill_color as *const () as usize,
        "GdipCreateLineBrush" => hle_gdip_create_line_brush as *const () as usize,
        "GdipCreateLineBrushI" => hle_gdip_create_line_brush_i as *const () as usize,
        "GdipCreateLineBrushFromRect" => hle_gdip_create_line_brush_from_rect as *const () as usize,
        "GdipCreateLineBrushFromRectI" => {
            hle_gdip_create_line_brush_from_rect_i as *const () as usize
        }
        "GdipCreateLineBrushFromRectWithAngle" => {
            hle_gdip_create_line_brush_from_rect_with_angle as *const () as usize
        }
        "GdipSetLinePresetBlend" => hle_gdip_set_line_preset_blend as *const () as usize,
        "GdipCloneBrush" => hle_gdip_clone_brush as *const () as usize,
        "GdipDeleteBrush" => hle_gdip_delete_brush as *const () as usize,
        "GdipCreatePen1" => hle_gdip_create_pen1 as *const () as usize,
        "GdipCreatePen2" => hle_gdip_create_pen2 as *const () as usize,
        "GdipDeletePen" => hle_gdip_delete_pen as *const () as usize,
        "GdipSetPenWidth" => hle_gdip_set_pen_width as *const () as usize,
        "GdipGetPenWidth" => hle_gdip_get_pen_width as *const () as usize,
        "GdipSetPenColor" => hle_gdip_set_pen_color as *const () as usize,
        "GdipSetPenDashStyle" => hle_gdip_set_pen_dash_style as *const () as usize,
        "GdipSetPenStartCap" => hle_gdip_set_pen_start_cap as *const () as usize,
        "GdipSetPenEndCap" => hle_gdip_set_pen_end_cap as *const () as usize,
        "GdipSetPenLineJoin" => hle_gdip_set_pen_line_join as *const () as usize,
        "GdipSetPenLineCap197819" => hle_gdip_set_pen_line_cap197819 as *const () as usize,
        "GdipCreatePath" => hle_gdip_create_path as *const () as usize,
        "GdipDeletePath" => hle_gdip_delete_path as *const () as usize,
        "GdipResetPath" => hle_gdip_reset_path as *const () as usize,
        "GdipStartPathFigure" => hle_gdip_start_path_figure as *const () as usize,
        "GdipClosePathFigure" => hle_gdip_close_path_figure as *const () as usize,
        "GdipClosePathFigures" => hle_gdip_close_path_figures as *const () as usize,
        "GdipSetPathFillMode" => hle_gdip_set_path_fill_mode as *const () as usize,
        "GdipGetPointCount" => hle_gdip_get_point_count as *const () as usize,
        "GdipGetPathWorldBounds" => hle_gdip_get_path_world_bounds as *const () as usize,
        "GdipAddPathLine" => hle_gdip_add_path_line as *const () as usize,
        "GdipAddPathLineI" => hle_gdip_add_path_line_i as *const () as usize,
        "GdipAddPathLine2" => hle_gdip_add_path_line2 as *const () as usize,
        "GdipAddPathPolygon" => hle_gdip_add_path_polygon as *const () as usize,
        "GdipAddPathRectangle" => hle_gdip_add_path_rectangle as *const () as usize,
        "GdipAddPathRectangleI" => hle_gdip_add_path_rectangle_i as *const () as usize,
        "GdipAddPathEllipse" => hle_gdip_add_path_ellipse as *const () as usize,
        "GdipAddPathEllipseI" => hle_gdip_add_path_ellipse_i as *const () as usize,
        "GdipAddPathArc" => hle_gdip_add_path_arc as *const () as usize,
        "GdipAddPathArcI" => hle_gdip_add_path_arc_i as *const () as usize,
        "GdipAddPathPie" => hle_gdip_add_path_pie as *const () as usize,
        "GdipAddPathBezier" => hle_gdip_add_path_bezier as *const () as usize,
        "GdipAddPathBeziers" => hle_gdip_add_path_beziers as *const () as usize,
        "GdipTransformPath" => hle_gdip_transform_path as *const () as usize,
        "GdipDrawPath" => hle_gdip_draw_path as *const () as usize,
        "GdipFillPath" => hle_gdip_fill_path as *const () as usize,
        "GdipDrawLine" => hle_gdip_draw_line as *const () as usize,
        "GdipDrawLineI" => hle_gdip_draw_line_i as *const () as usize,
        "GdipDrawLines" => hle_gdip_draw_lines as *const () as usize,
        "GdipDrawRectangle" => hle_gdip_draw_rectangle as *const () as usize,
        "GdipDrawRectangleI" => hle_gdip_draw_rectangle_i as *const () as usize,
        "GdipFillRectangle" => hle_gdip_fill_rectangle as *const () as usize,
        "GdipFillRectangleI" => hle_gdip_fill_rectangle_i as *const () as usize,
        "GdipDrawEllipse" => hle_gdip_draw_ellipse as *const () as usize,
        "GdipDrawEllipseI" => hle_gdip_draw_ellipse_i as *const () as usize,
        "GdipFillEllipse" => hle_gdip_fill_ellipse as *const () as usize,
        "GdipFillEllipseI" => hle_gdip_fill_ellipse_i as *const () as usize,
        "GdipDrawArc" => hle_gdip_draw_arc as *const () as usize,
        "GdipDrawArcI" => hle_gdip_draw_arc_i as *const () as usize,
        "GdipDrawPie" => hle_gdip_draw_pie as *const () as usize,
        "GdipDrawPieI" => hle_gdip_draw_pie_i as *const () as usize,
        "GdipFillPie" => hle_gdip_fill_pie as *const () as usize,
        "GdipFillPieI" => hle_gdip_fill_pie_i as *const () as usize,
        "GdipDrawBezier" => hle_gdip_draw_bezier as *const () as usize,
        "GdipDrawBezierI" => hle_gdip_draw_bezier_i as *const () as usize,
        "GdipDrawPolygon" => hle_gdip_draw_polygon as *const () as usize,
        "GdipDrawPolygonI" => hle_gdip_draw_polygon_i as *const () as usize,
        "GdipFillPolygon" => hle_gdip_fill_polygon as *const () as usize,
        "GdipFillPolygonI" => hle_gdip_fill_polygon_i as *const () as usize,
        "GdipFillPolygon2" => hle_gdip_fill_polygon2 as *const () as usize,
        "GdipCreateFontFamilyFromName" => {
            hle_gdip_create_font_family_from_name as *const () as usize
        }
        "GdipNewPrivateFontCollection" => {
            hle_gdip_new_private_font_collection as *const () as usize
        }
        "GdipDeletePrivateFontCollection" => {
            hle_gdip_delete_private_font_collection as *const () as usize
        }
        "GdipPrivateAddFontFile" => hle_gdip_private_add_font_file as *const () as usize,
        "GdipPrivateAddMemoryFont" => hle_gdip_private_add_memory_font as *const () as usize,
        "GdipGetFontCollectionFamilyCount" => {
            hle_gdip_get_font_collection_family_count as *const () as usize
        }
        "GdipGetFontCollectionFamilyList" => {
            hle_gdip_get_font_collection_family_list as *const () as usize
        }
        "GdipGetFontSize" => hle_gdip_get_font_size as *const () as usize,
        "GdipGetGenericFontFamilySansSerif" => {
            hle_gdip_get_generic_font_family_sans_serif as *const () as usize
        }
        "GdipGetGenericFontFamilySerif" => {
            hle_gdip_get_generic_font_family_serif as *const () as usize
        }
        "GdipGetGenericFontFamilyMonospace" => {
            hle_gdip_get_generic_font_family_monospace as *const () as usize
        }
        "GdipDeleteFontFamily" => hle_gdip_delete_font_family as *const () as usize,
        "GdipCreateFont" => hle_gdip_create_font as *const () as usize,
        "GdipDeleteFont" => hle_gdip_delete_font as *const () as usize,
        "GdipCreateStringFormat" => hle_gdip_create_string_format as *const () as usize,
        "GdipStringFormatGetGenericTypographic" => {
            hle_gdip_string_format_get_generic_typographic as *const () as usize
        }
        "GdipSetStringFormatFlags" => hle_gdip_set_string_format_flags as *const () as usize,
        "GdipDeleteStringFormat" => hle_gdip_delete_string_format as *const () as usize,
        "GdipSetStringFormatAlign" => hle_gdip_set_string_format_align as *const () as usize,
        "GdipSetStringFormatLineAlign" => {
            hle_gdip_set_string_format_line_align as *const () as usize
        }
        "GdipDrawString" => hle_gdip_draw_string as *const () as usize,
        "GdipMeasureString" => hle_gdip_measure_string as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry479_gdiplus_vector_blend_gradient_bezier_and_text() {
        let hdc = 0x4790_1234usize;
        let store = GdiFramebufferStore::global();
        store.ensure_surface_size(hdc, 256, 160);

        unsafe {
            let mut gfx: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_gdip_create_from_hdc(hdc as *mut c_void, &mut gfx),
                GP_OK
            );
            assert_eq!(hle_gdip_set_smoothing_mode(gfx, 4), GP_OK);
            assert_eq!(hle_gdip_graphics_clear(gfx, 0xFFF4_F1EA), GP_OK);

            let r = GpRectF {
                x: 10.0,
                y: 10.0,
                width: 236.0,
                height: 140.0,
            };
            let mut grad: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_gdip_create_line_brush_from_rect(&r, 0xFF1E_3A8A, 0xFF14_B8A6, 0, 4, &mut grad),
                GP_OK
            );
            assert_eq!(
                hle_gdip_fill_rectangle(gfx, grad, 16.0, 16.0, 120.0, 60.0),
                GP_OK
            );

            let mut path: *mut c_void = ptr::null_mut();
            assert_eq!(hle_gdip_create_path(0, &mut path), GP_OK);
            assert_eq!(
                hle_gdip_add_path_bezier(path, 20.0, 120.0, 80.0, 40.0, 160.0, 150.0, 220.0, 80.0),
                GP_OK
            );
            let mut pen: *mut c_void = ptr::null_mut();
            assert_eq!(hle_gdip_create_pen1(0xD0E1_1D48, 5.0, 2, &mut pen), GP_OK);
            assert_eq!(hle_gdip_draw_path(gfx, pen, path), GP_OK);

            let mut fam: *mut c_void = ptr::null_mut();
            assert_eq!(hle_gdip_get_generic_font_family_sans_serif(&mut fam), GP_OK);
            let mut font: *mut c_void = ptr::null_mut();
            assert_eq!(hle_gdip_create_font(fam, 18.0, 1, 2, &mut font), GP_OK);
            let mut ink: *mut c_void = ptr::null_mut();
            assert_eq!(hle_gdip_create_solid_fill(0xFF11_1827, &mut ink), GP_OK);
            let label: Vec<u16> = "GDI+".encode_utf16().chain(Some(0)).collect();
            let tr = GpRectF {
                x: 148.0,
                y: 24.0,
                width: 96.0,
                height: 40.0,
            };
            assert_eq!(
                hle_gdip_draw_string(gfx, label.as_ptr(), -1, font, &tr, ptr::null_mut(), ink),
                GP_OK
            );

            assert_eq!(hle_gdip_delete_brush(ink), GP_OK);
            assert_eq!(hle_gdip_delete_font(font), GP_OK);
            assert_eq!(hle_gdip_delete_font_family(fam), GP_OK);
            assert_eq!(hle_gdip_delete_pen(pen), GP_OK);
            assert_eq!(hle_gdip_delete_path(path), GP_OK);
            assert_eq!(hle_gdip_delete_brush(grad), GP_OK);
            assert_eq!(hle_gdip_delete_graphics(gfx), GP_OK);
        }

        let (w, h, px) = store.snapshot(hdc).expect("surface snapshot");
        assert_eq!((w, h), (256, 160));
        let left_grad = px[40 * 256 + 24];
        let right_grad = px[40 * 256 + 128];
        assert_ne!(
            left_grad, right_grad,
            "linear gradient must vary horizontally"
        );
        let bg = px[2 * 256 + 2];
        assert_eq!(bg, 0x00F4_F1EA);
        let non_bg = px.iter().filter(|&&c| c != bg).count();
        assert!(non_bg > 5000, "expected drawn GDI+ pixels, got {non_bg}");
        store.clear_dc(hdc);
    }

    #[test]
    fn entry520_gdiplus_bitmap_graphics_roundtrip_and_int_primitives() {
        let store = GdiFramebufferStore::global();
        let hwnd = 0x5200_0042usize as *mut c_void;
        unsafe {
            let mut win_gfx: *mut c_void = ptr::null_mut();
            assert_eq!(hle_gdip_create_from_hwnd(hwnd, &mut win_gfx), GP_OK);
            let dst_hdc = get_gfx(win_gfx).expect("hwnd gfx").hdc;

            let mut bmp: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_gdip_create_bitmap_from_graphics(128, 96, win_gfx, &mut bmp),
                GP_OK
            );
            let (mut w, mut h) = (0u32, 0u32);
            assert_eq!(hle_gdip_get_image_width(bmp, &mut w), GP_OK);
            assert_eq!(hle_gdip_get_image_height(bmp, &mut h), GP_OK);
            assert_eq!((w, h), (128, 96));

            let mut mem_gfx: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_gdip_get_image_graphics_context(bmp, &mut mem_gfx),
                GP_OK
            );
            assert_eq!(hle_gdip_graphics_clear(mem_gfx, 0xFF20_242B), GP_OK);

            let mut brush: *mut c_void = ptr::null_mut();
            let mut pen: *mut c_void = ptr::null_mut();
            assert_eq!(hle_gdip_create_solid_fill(0xFF38_BDF8, &mut brush), GP_OK);
            assert_eq!(hle_gdip_create_pen1(0xFFF5_9E0B, 3.0, 2, &mut pen), GP_OK);

            let tri = [
                GpPointI { x: 12, y: 80 },
                GpPointI { x: 64, y: 12 },
                GpPointI { x: 112, y: 80 },
            ];
            assert_eq!(
                hle_gdip_fill_polygon_i(mem_gfx, brush, tri.as_ptr(), 3, 0),
                GP_OK
            );
            assert_eq!(
                hle_gdip_draw_polygon_i(mem_gfx, pen, tri.as_ptr(), 3),
                GP_OK
            );
            assert_eq!(
                hle_gdip_fill_pie_i(mem_gfx, brush, 10, 10, 40, 40, 0.0, 180.0),
                GP_OK
            );
            assert_eq!(
                hle_gdip_draw_pie_i(mem_gfx, pen, 10, 10, 40, 40, 0.0, 180.0),
                GP_OK
            );
            assert_eq!(
                hle_gdip_draw_arc_i(mem_gfx, pen, 70, 10, 40, 40, 0.0, 270.0),
                GP_OK
            );
            assert_eq!(
                hle_gdip_draw_bezier_i(mem_gfx, pen, 8, 88, 40, 20, 88, 20, 120, 88),
                GP_OK
            );
            assert_eq!(hle_gdip_draw_image_i(win_gfx, bmp, 0, 0), GP_OK);

            let (sw, sh, px) = store.snapshot(dst_hdc).expect("blitted hwnd surface");
            assert_eq!((sw, sh), (128, 96));
            let non_bg = px.iter().filter(|&&c| c != 0x0020_242B).count();
            assert!(
                non_bg > 500,
                "expected blitted integer primitives, got {non_bg}"
            );

            // Private font collection + font size + generic typographic string format
            let mut col: *mut c_void = ptr::null_mut();
            assert_eq!(hle_gdip_new_private_font_collection(&mut col), GP_OK);
            let dummy = [1u8, 2, 3, 4];
            assert_eq!(
                hle_gdip_private_add_memory_font(col, dummy.as_ptr().cast(), 4),
                GP_OK
            );
            let mut count = 0i32;
            assert_eq!(
                hle_gdip_get_font_collection_family_count(col, &mut count),
                GP_OK
            );
            assert_eq!(count, 1);
            let mut fam: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_gdip_get_font_collection_family_list(col, 1, &mut fam, &mut count),
                GP_OK
            );
            assert_eq!(count, 1);
            assert!(!fam.is_null());
            let mut font: *mut c_void = ptr::null_mut();
            assert_eq!(hle_gdip_create_font(fam, 14.5, 0, 2, &mut font), GP_OK);
            let mut fsz = 0.0f32;
            assert_eq!(hle_gdip_get_font_size(font, &mut fsz), GP_OK);
            assert!((fsz - 14.5).abs() < 0.001);
            let mut sf: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_gdip_string_format_get_generic_typographic(&mut sf),
                GP_OK
            );
            assert_eq!(hle_gdip_set_string_format_flags(sf, 0x1000), GP_OK);

            assert_eq!(hle_gdip_delete_font(font), GP_OK);
            assert_eq!(hle_gdip_delete_font_family(fam), GP_OK);
            assert_eq!(hle_gdip_delete_private_font_collection(&mut col), GP_OK);
            assert!(col.is_null());
            assert_eq!(hle_gdip_delete_pen(pen), GP_OK);
            assert_eq!(hle_gdip_delete_brush(brush), GP_OK);
            assert_eq!(hle_gdip_delete_graphics(mem_gfx), GP_OK);
            assert!(try_dispose_image(bmp));
            assert_eq!(hle_gdip_delete_graphics(win_gfx), GP_OK);
            store.clear_dc(dst_hdc);
        }
    }
}
