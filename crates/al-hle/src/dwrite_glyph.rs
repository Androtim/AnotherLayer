//! Built-from-scratch TrueType (`loca`/`glyf`) outline parser, fallback 5x7 ASCII
//! vector glyph generator, and 4x4 supersampled non-zero winding alpha rasterizer.
//!
//! Written strictly from public specifications (OpenType / TrueType `loca` and `glyf`
//! table specifications) using Rust `std` only.

/// Maximum contours accepted per glyph (anti-OOM cap).
pub const MAX_GLYPH_CONTOURS: usize = 256;
/// Maximum total points accepted per glyph (anti-OOM cap).
pub const MAX_GLYPH_POINTS: usize = 8192;
/// Maximum recursion depth for compound glyphs (prevents cyclic DoS).
pub const MAX_COMPOUND_DEPTH: usize = 8;
/// Maximum components allowed inside a single compound glyph.
pub const MAX_COMPOUND_COMPONENTS: usize = 64;
/// Maximum total compound glyph component expansions across a single glyph tree (prevents DAG bombs).
pub const MAX_COMPOUND_EXPANSIONS: usize = 256;
/// Maximum rasterized bitmap width or height in pixels (anti-OOM cap).
pub const MAX_GLYPH_BITMAP_DIM: usize = 256;
/// Maximum flattened edges accepted by the rasterizer (anti-OOM cap for external outlines).
pub const MAX_RASTER_EDGES: usize = 131_072;
/// Maximum quadratic Bezier subdivision depth (at most 64 segments per curve).
const MAX_FLATTEN_DEPTH: u8 = 6;
/// Quadratic Bezier flatness tolerance in pixels.
const FLATNESS_TOLERANCE_PX: f32 = 0.25;

// TrueType simple glyph point flags.
const FLAG_ON_CURVE: u8 = 0x01;
const FLAG_X_SHORT: u8 = 0x02;
const FLAG_Y_SHORT: u8 = 0x04;
const FLAG_REPEAT: u8 = 0x08;
const FLAG_X_SAME_OR_POS: u8 = 0x10;
const FLAG_Y_SAME_OR_POS: u8 = 0x20;

// TrueType compound glyph component flags.
const COMP_ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
const COMP_ARGS_ARE_XY_VALUES: u16 = 0x0002;
const COMP_WE_HAVE_A_SCALE: u16 = 0x0008;
const COMP_MORE_COMPONENTS: u16 = 0x0020;
const COMP_WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
const COMP_WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;

/// 2D floating-point coordinate used in glyph outlines.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GlyphPoint {
    pub x: f32,
    pub y: f32,
}

impl GlyphPoint {
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    fn midpoint(self, other: Self) -> Self {
        Self {
            x: (self.x + other.x) * 0.5,
            y: (self.y + other.y) * 0.5,
        }
    }
}

/// Segment inside a closed glyph contour.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GlyphSegment {
    LineTo(GlyphPoint),
    QuadTo { ctrl: GlyphPoint, end: GlyphPoint },
}

/// Closed vector contour in glyph coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct GlyphContour {
    pub start: GlyphPoint,
    pub segments: Vec<GlyphSegment>,
}

/// Complete vector outline for a single glyph.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GlyphOutline {
    pub contours: Vec<GlyphContour>,
}

impl GlyphOutline {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.contours.is_empty()
    }
}

/// 2D affine transform using DirectWrite / Direct2D row-vector convention:
/// `x' = m11 * x + m21 * y + dx`, `y' = m12 * x + m22 * y + dy`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlyphTransform {
    pub m11: f32,
    pub m12: f32,
    pub m21: f32,
    pub m22: f32,
    pub dx: f32,
    pub dy: f32,
}

impl Default for GlyphTransform {
    fn default() -> Self {
        Self::identity()
    }
}

impl GlyphTransform {
    #[inline]
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            m11: 1.0,
            m12: 0.0,
            m21: 0.0,
            m22: 1.0,
            dx: 0.0,
            dy: 0.0,
        }
    }

    #[inline]
    #[must_use]
    pub fn apply(self, p: GlyphPoint) -> GlyphPoint {
        GlyphPoint {
            x: self.m11 * p.x + self.m21 * p.y + self.dx,
            y: self.m12 * p.x + self.m22 * p.y + self.dy,
        }
    }

    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.m11.is_finite()
            && self.m12.is_finite()
            && self.m21.is_finite()
            && self.m22.is_finite()
            && self.dx.is_finite()
            && self.dy.is_finite()
    }
}

/// 8-bit grayscale alpha coverage bitmap for a rasterized glyph or glyph run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GlyphBitmap {
    pub width: u32,
    pub height: u32,
    /// Horizontal offset from the baseline origin to the left edge of `alpha`.
    pub offset_x: i32,
    /// Vertical offset from the baseline origin to the top edge of `alpha`.
    pub offset_y: i32,
    /// Row-major alpha coverage values (`0` = transparent, `255` = opaque).
    pub alpha: Vec<u8>,
}

impl GlyphBitmap {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0 || self.alpha.is_empty()
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn read_i8(&mut self) -> Option<i8> {
        self.read_u8().map(|b| b as i8)
    }

    fn read_u16(&mut self) -> Option<u16> {
        let s = self.data.get(self.pos..self.pos.checked_add(2)?)?;
        self.pos += 2;
        Some(u16::from_be_bytes([s[0], s[1]]))
    }

    fn read_i16(&mut self) -> Option<i16> {
        self.read_u16().map(|v| v as i16)
    }

    fn skip(&mut self, len: usize) -> Option<()> {
        let end = self.pos.checked_add(len)?;
        if end > self.data.len() {
            return None;
        }
        self.pos = end;
        Some(())
    }
}

/// Resolves the byte range `[start, end)` inside `glyf` for `glyph_id` from `loca`.
#[must_use]
pub fn parse_loca_range(
    loca: &[u8],
    index_to_loc_format: i16,
    num_glyphs: u16,
    glyph_id: u16,
) -> Option<(usize, usize)> {
    if glyph_id >= num_glyphs {
        return None;
    }
    let idx = usize::from(glyph_id);
    let (start, end) = match index_to_loc_format {
        0 => {
            let need = usize::from(num_glyphs).checked_add(1)?.checked_mul(2)?;
            if loca.len() < need {
                return None;
            }
            let o0 = idx.checked_mul(2)?;
            let o1 = o0.checked_add(2)?;
            let s = usize::from(u16::from_be_bytes([loca[o0], loca[o0 + 1]])) * 2;
            let e = usize::from(u16::from_be_bytes([loca[o1], loca[o1 + 1]])) * 2;
            (s, e)
        }
        1 => {
            let need = usize::from(num_glyphs).checked_add(1)?.checked_mul(4)?;
            if loca.len() < need {
                return None;
            }
            let o0 = idx.checked_mul(4)?;
            let o1 = o0.checked_add(4)?;
            let s =
                u32::from_be_bytes([loca[o0], loca[o0 + 1], loca[o0 + 2], loca[o0 + 3]]) as usize;
            let e =
                u32::from_be_bytes([loca[o1], loca[o1 + 1], loca[o1 + 2], loca[o1 + 3]]) as usize;
            (s, e)
        }
        _ => return None,
    };
    if start > end {
        return None;
    }
    Some((start, end))
}

struct ParseBudget {
    contours_used: usize,
    points_used: usize,
    components_visited: usize,
}

/// Parses a TrueType glyph outline from `loca` and `glyf` tables.
///
/// Returns `Some(GlyphOutline::default())` for valid empty glyphs (such as space).
/// Returns `None` on malformed, truncated, cyclic, or over-limit glyph data.
#[must_use]
pub fn parse_glyf_outline(
    glyf: &[u8],
    loca: &[u8],
    index_to_loc_format: i16,
    num_glyphs: u16,
    glyph_id: u16,
) -> Option<GlyphOutline> {
    let mut ancestors = Vec::with_capacity(MAX_COMPOUND_DEPTH);
    let mut budget = ParseBudget {
        contours_used: 0,
        points_used: 0,
        components_visited: 0,
    };
    let mut out = GlyphOutline::default();
    parse_glyf_recursive(
        glyf,
        loca,
        index_to_loc_format,
        num_glyphs,
        glyph_id,
        GlyphTransform::identity(),
        0,
        &mut ancestors,
        &mut budget,
        &mut out,
    )?;
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn parse_glyf_recursive(
    glyf: &[u8],
    loca: &[u8],
    index_to_loc_format: i16,
    num_glyphs: u16,
    glyph_id: u16,
    transform: GlyphTransform,
    depth: usize,
    ancestors: &mut Vec<u16>,
    budget: &mut ParseBudget,
    out: &mut GlyphOutline,
) -> Option<()> {
    if depth >= MAX_COMPOUND_DEPTH || ancestors.contains(&glyph_id) || !transform.is_finite() {
        return None;
    }
    budget.components_visited = budget.components_visited.checked_add(1)?;
    if budget.components_visited > MAX_COMPOUND_EXPANSIONS {
        return None;
    }
    let (start, end) = parse_loca_range(loca, index_to_loc_format, num_glyphs, glyph_id)?;
    if start == end {
        return Some(());
    }
    let slice = glyf.get(start..end)?;
    if slice.len() < 10 {
        return None;
    }
    let mut cur = Cursor::new(slice);
    let num_contours = cur.read_i16()?;
    // Skip xMin, yMin, xMax, yMax.
    cur.skip(8)?;

    if num_contours == 0 {
        return Some(());
    }

    if num_contours > 0 {
        let contour_count = usize::from(num_contours as u16);
        if contour_count > MAX_GLYPH_CONTOURS {
            return None;
        }
        budget.contours_used = budget.contours_used.checked_add(contour_count)?;
        if budget.contours_used > MAX_GLYPH_CONTOURS {
            return None;
        }
        parse_simple_glyph(&mut cur, contour_count, transform, budget, out)
    } else {
        ancestors.push(glyph_id);
        let res = parse_compound_glyph(
            &mut cur,
            glyf,
            loca,
            index_to_loc_format,
            num_glyphs,
            transform,
            depth,
            ancestors,
            budget,
            out,
        );
        ancestors.pop();
        res
    }
}

fn parse_simple_glyph(
    cur: &mut Cursor<'_>,
    contour_count: usize,
    transform: GlyphTransform,
    budget: &mut ParseBudget,
    out: &mut GlyphOutline,
) -> Option<()> {
    let mut end_pts = Vec::with_capacity(contour_count);
    let mut prev_end: Option<usize> = None;
    for _ in 0..contour_count {
        let ep = usize::from(cur.read_u16()?);
        if let Some(pe) = prev_end {
            if ep <= pe {
                return None;
            }
        }
        prev_end = Some(ep);
        end_pts.push(ep);
    }

    let num_points = end_pts.last().copied()?.checked_add(1)?;
    if num_points > MAX_GLYPH_POINTS {
        return None;
    }
    budget.points_used = budget.points_used.checked_add(num_points)?;
    if budget.points_used > MAX_GLYPH_POINTS {
        return None;
    }

    // Safely skip TrueType hinting instructions.
    let instr_len = usize::from(cur.read_u16()?);
    cur.skip(instr_len)?;

    // Decode repeat-compressed point flags.
    let mut flags = Vec::with_capacity(num_points);
    while flags.len() < num_points {
        let f = cur.read_u8()?;
        flags.push(f);
        if (f & FLAG_REPEAT) != 0 {
            let count = usize::from(cur.read_u8()?);
            if flags.len().checked_add(count)? > num_points {
                return None;
            }
            for _ in 0..count {
                flags.push(f);
            }
        }
    }

    // Decode delta-encoded X coordinates.
    let mut xs = Vec::with_capacity(num_points);
    let mut x_acc: i32 = 0;
    for &f in &flags {
        let dx: i32 = if (f & FLAG_X_SHORT) != 0 {
            let mag = i32::from(cur.read_u8()?);
            if (f & FLAG_X_SAME_OR_POS) != 0 {
                mag
            } else {
                -mag
            }
        } else if (f & FLAG_X_SAME_OR_POS) != 0 {
            0
        } else {
            i32::from(cur.read_i16()?)
        };
        x_acc = x_acc.saturating_add(dx);
        xs.push(x_acc as f32);
    }

    // Decode delta-encoded Y coordinates.
    let mut ys = Vec::with_capacity(num_points);
    let mut y_acc: i32 = 0;
    for &f in &flags {
        let dy: i32 = if (f & FLAG_Y_SHORT) != 0 {
            let mag = i32::from(cur.read_u8()?);
            if (f & FLAG_Y_SAME_OR_POS) != 0 {
                mag
            } else {
                -mag
            }
        } else if (f & FLAG_Y_SAME_OR_POS) != 0 {
            0
        } else {
            i32::from(cur.read_i16()?)
        };
        y_acc = y_acc.saturating_add(dy);
        ys.push(y_acc as f32);
    }

    // Convert each contour's raw points into closed LineTo/QuadTo segments,
    // inserting TrueType implicit on-curve midpoints between consecutive off-curve points.
    let mut c_start = 0usize;
    for c_end in end_pts {
        if c_end < c_start || c_end >= num_points {
            return None;
        }
        let len = c_end - c_start + 1;
        if len >= 2 {
            let mut pts = Vec::with_capacity(len);
            for i in c_start..=c_end {
                let tp = transform.apply(GlyphPoint::new(xs[i], ys[i]));
                if !tp.x.is_finite() || !tp.y.is_finite() {
                    return None;
                }
                pts.push((tp, (flags[i] & FLAG_ON_CURVE) != 0));
            }
            if let Some(contour) = build_closed_contour(&pts) {
                out.contours.push(contour);
            }
        }
        c_start = c_end + 1;
    }

    Some(())
}

fn build_closed_contour(pts: &[(GlyphPoint, bool)]) -> Option<GlyphContour> {
    let n = pts.len();
    if n < 2 {
        return None;
    }

    let (p0, on0) = pts[0];
    let (plast, on_last) = pts[n - 1];

    // Determine starting on-curve point and slice indices to process.
    let (start, iter_start, iter_end) = if on0 {
        (p0, 1usize, n)
    } else if on_last {
        (plast, 0usize, n - 1)
    } else {
        (plast.midpoint(p0), 0usize, n)
    };

    let mut segments = Vec::with_capacity(n);
    let mut pending_ctrl: Option<GlyphPoint> = None;

    for &(pt, on_curve) in &pts[iter_start..iter_end] {
        match (pending_ctrl, on_curve) {
            (None, true) => {
                segments.push(GlyphSegment::LineTo(pt));
            }
            (None, false) => {
                pending_ctrl = Some(pt);
            }
            (Some(ctrl), true) => {
                segments.push(GlyphSegment::QuadTo { ctrl, end: pt });
                pending_ctrl = None;
            }
            (Some(ctrl), false) => {
                let implied = ctrl.midpoint(pt);
                segments.push(GlyphSegment::QuadTo { ctrl, end: implied });
                pending_ctrl = Some(pt);
            }
        }
    }

    if let Some(ctrl) = pending_ctrl {
        segments.push(GlyphSegment::QuadTo { ctrl, end: start });
    } else {
        let last_end = segments.last().map(|s| match *s {
            GlyphSegment::LineTo(p) => p,
            GlyphSegment::QuadTo { end, .. } => end,
        })?;
        if (last_end.x - start.x).abs() > 1e-4 || (last_end.y - start.y).abs() > 1e-4 {
            segments.push(GlyphSegment::LineTo(start));
        }
    }

    Some(GlyphContour { start, segments })
}

#[allow(clippy::too_many_arguments)]
fn parse_compound_glyph(
    cur: &mut Cursor<'_>,
    glyf: &[u8],
    loca: &[u8],
    index_to_loc_format: i16,
    num_glyphs: u16,
    parent_transform: GlyphTransform,
    depth: usize,
    ancestors: &mut Vec<u16>,
    budget: &mut ParseBudget,
    out: &mut GlyphOutline,
) -> Option<()> {
    let mut count = 0usize;
    loop {
        count += 1;
        if count > MAX_COMPOUND_COMPONENTS {
            return None;
        }
        let flags = cur.read_u16()?;
        let child_gid = cur.read_u16()?;
        if child_gid >= num_glyphs {
            return None;
        }

        let (dx, dy) = if (flags & COMP_ARG_1_AND_2_ARE_WORDS) != 0 {
            if (flags & COMP_ARGS_ARE_XY_VALUES) != 0 {
                (f32::from(cur.read_i16()?), f32::from(cur.read_i16()?))
            } else {
                // Anchor point indices (skip safely).
                let _ = cur.read_u16()?;
                let _ = cur.read_u16()?;
                (0.0, 0.0)
            }
        } else if (flags & COMP_ARGS_ARE_XY_VALUES) != 0 {
            (f32::from(cur.read_i8()?), f32::from(cur.read_i8()?))
        } else {
            let _ = cur.read_u8()?;
            let _ = cur.read_u8()?;
            (0.0, 0.0)
        };

        let (m11, m12, m21, m22) = if (flags & COMP_WE_HAVE_A_SCALE) != 0 {
            let s = f2dot14(cur.read_i16()?);
            (s, 0.0, 0.0, s)
        } else if (flags & COMP_WE_HAVE_AN_X_AND_Y_SCALE) != 0 {
            let sx = f2dot14(cur.read_i16()?);
            let sy = f2dot14(cur.read_i16()?);
            (sx, 0.0, 0.0, sy)
        } else if (flags & COMP_WE_HAVE_A_TWO_BY_TWO) != 0 {
            let xscale = f2dot14(cur.read_i16()?);
            let scale01 = f2dot14(cur.read_i16()?);
            let scale10 = f2dot14(cur.read_i16()?);
            let yscale = f2dot14(cur.read_i16()?);
            (xscale, scale01, scale10, yscale)
        } else {
            (1.0, 0.0, 0.0, 1.0)
        };

        let comp = GlyphTransform {
            m11,
            m12,
            m21,
            m22,
            dx,
            dy,
        };
        // Compose: apply component transform first, then parent transform.
        let combined = compose_transforms(comp, parent_transform);
        if !combined.is_finite() {
            return None;
        }
        parse_glyf_recursive(
            glyf,
            loca,
            index_to_loc_format,
            num_glyphs,
            child_gid,
            combined,
            depth + 1,
            ancestors,
            budget,
            out,
        )?;

        if (flags & COMP_MORE_COMPONENTS) == 0 {
            break;
        }
    }
    Some(())
}

#[inline]
fn f2dot14(raw: i16) -> f32 {
    f32::from(raw) / 16384.0
}

#[inline]
fn compose_transforms(first: GlyphTransform, second: GlyphTransform) -> GlyphTransform {
    GlyphTransform {
        m11: first.m11 * second.m11 + first.m12 * second.m21,
        m12: first.m11 * second.m12 + first.m12 * second.m22,
        m21: first.m21 * second.m11 + first.m22 * second.m21,
        m22: first.m21 * second.m12 + first.m22 * second.m22,
        dx: first.dx * second.m11 + first.dy * second.m21 + second.dx,
        dy: first.dx * second.m12 + first.dy * second.m22 + second.dy,
    }
}

// ---- Quadratic Bezier Flattening & 4x4 Supersampled Non-Zero Winding Rasterizer ----

fn flatten_quad_bezier(
    p0: GlyphPoint,
    p1: GlyphPoint,
    p2: GlyphPoint,
    tolerance: f32,
    depth: u8,
    out: &mut Vec<GlyphPoint>,
) {
    if !p0.x.is_finite()
        || !p0.y.is_finite()
        || !p1.x.is_finite()
        || !p1.y.is_finite()
        || !p2.x.is_finite()
        || !p2.y.is_finite()
    {
        return;
    }
    let mid = p0.midpoint(p2);
    let dx = p1.x - mid.x;
    let dy = p1.y - mid.y;
    // Maximum deviation of a quadratic Bezier from its chord is 0.5 * |p1 - mid(p0, p2)|.
    let err = (dx * dx + dy * dy).sqrt() * 0.5;
    if depth >= MAX_FLATTEN_DEPTH || !err.is_finite() || err <= tolerance {
        out.push(p2);
        return;
    }
    let p01 = p0.midpoint(p1);
    let p12 = p1.midpoint(p2);
    let p012 = p01.midpoint(p12);
    if !p012.x.is_finite() || !p012.y.is_finite() {
        out.push(p2);
        return;
    }
    flatten_quad_bezier(p0, p01, p012, tolerance, depth + 1, out);
    flatten_quad_bezier(p012, p12, p2, tolerance, depth + 1, out);
}

fn flatten_contour(contour: &GlyphContour, transform: GlyphTransform) -> Vec<GlyphPoint> {
    let mut poly = Vec::with_capacity(contour.segments.len() + 1);
    let start = transform.apply(contour.start);
    poly.push(start);
    let mut cur = start;
    for seg in &contour.segments {
        match *seg {
            GlyphSegment::LineTo(p) => {
                let tp = transform.apply(p);
                poly.push(tp);
                cur = tp;
            }
            GlyphSegment::QuadTo { ctrl, end } => {
                let tc = transform.apply(ctrl);
                let te = transform.apply(end);
                flatten_quad_bezier(cur, tc, te, FLATNESS_TOLERANCE_PX, 0, &mut poly);
                cur = te;
            }
        }
    }
    poly
}

struct Edge {
    x0: f32,
    y0: f32,
    x1: f32,
    y_lo: f32,
    y_hi: f32,
    dir: i32,
    inv_dy: f32,
}

/// Rasterizes a single glyph outline with font Y-up flipped to screen Y-down.
#[cfg(test)]
#[must_use]
pub fn rasterize_outline(
    outline: &GlyphOutline,
    scale_x: f32,
    scale_y: f32,
    subpixel_dx: f32,
    subpixel_dy: f32,
) -> GlyphBitmap {
    let m = GlyphTransform {
        m11: scale_x,
        m12: 0.0,
        m21: 0.0,
        m22: -scale_y,
        dx: subpixel_dx,
        dy: subpixel_dy,
    };
    rasterize_outline_matrix(outline, m)
}

/// Rasterizes a single glyph outline already mapped through `transform` into screen pixel space
/// using 4x4 supersampled non-zero winding coverage.
#[must_use]
pub fn rasterize_outline_matrix(outline: &GlyphOutline, transform: GlyphTransform) -> GlyphBitmap {
    if outline.is_empty() || !transform.is_finite() || outline.contours.len() > MAX_GLYPH_CONTOURS {
        return GlyphBitmap::default();
    }

    let mut edges: Vec<Edge> = Vec::new();
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for contour in &outline.contours {
        if contour.segments.len() > MAX_GLYPH_POINTS {
            return GlyphBitmap::default();
        }
        let poly = flatten_contour(contour, transform);
        if poly.len() < 2 {
            continue;
        }
        if edges.len().saturating_add(poly.len()) > MAX_RASTER_EDGES {
            return GlyphBitmap::default();
        }
        for &p in &poly {
            if !p.x.is_finite() || !p.y.is_finite() {
                return GlyphBitmap::default();
            }
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        for w in poly.windows(2) {
            push_edge(&mut edges, w[0], w[1]);
        }
        // Close implicitly if last point differs from first.
        if let (Some(&first), Some(&last)) = (poly.first(), poly.last()) {
            push_edge(&mut edges, last, first);
        }
    }

    if edges.is_empty()
        || !min_x.is_finite()
        || !min_y.is_finite()
        || !max_x.is_finite()
        || !max_y.is_finite()
    {
        return GlyphBitmap::default();
    }

    let ix0 = min_x.floor() as i32;
    let iy0 = min_y.floor() as i32;
    let ix1 = max_x.ceil() as i32;
    let iy1 = max_y.ceil() as i32;

    if ix1 <= ix0 || iy1 <= iy0 {
        return GlyphBitmap::default();
    }

    let w = (i64::from(ix1) - i64::from(ix0)).min(MAX_GLYPH_BITMAP_DIM as i64) as usize;
    let h = (i64::from(iy1) - i64::from(iy0)).min(MAX_GLYPH_BITMAP_DIM as i64) as usize;
    if w == 0 || h == 0 {
        return GlyphBitmap::default();
    }

    let mut alpha = vec![0u8; w * h];
    let mut crossings: Vec<(f32, i32)> = Vec::with_capacity(edges.len());
    let mut row_cov = vec![0u8; w];
    let base_x = ix0 as f32;

    for py in 0..h {
        row_cov.fill(0);
        let y_base = (i64::from(iy0) + py as i64) as f32;

        for sr in 0..4u32 {
            let sy = y_base + (sr as f32 + 0.5) * 0.25;
            crossings.clear();
            for e in &edges {
                if sy >= e.y_lo && sy < e.y_hi {
                    let t = (sy - e.y0) * e.inv_dy;
                    let ix = e.x0 + (e.x1 - e.x0) * t;
                    if ix.is_finite() {
                        crossings.push((ix, e.dir));
                    }
                }
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut winding = 0i32;
            let mut span_start = 0.0f32;
            for &(cx, dir) in &crossings {
                let prev = winding;
                winding = winding.saturating_add(dir);
                if prev == 0 && winding != 0 {
                    span_start = cx;
                } else if prev != 0 && winding == 0 {
                    let span_end = cx;
                    if span_start.is_finite() && span_end.is_finite() && span_end > span_start {
                        // Map [span_start, span_end) to 4x sub-column sample indices.
                        let max_sc = (w * 4) as isize - 1;
                        let max_scf = max_sc as f32;
                        let lo = ((span_start - base_x) * 4.0 - 0.5)
                            .ceil()
                            .clamp(0.0, max_scf) as isize;
                        let hi = ((span_end - base_x) * 4.0 - 0.5)
                            .floor()
                            .clamp(0.0, max_scf) as isize;
                        for sc in lo..=hi {
                            let sx = base_x + (sc as f32 + 0.5) * 0.25;
                            if sx >= span_start && sx < span_end {
                                let px = (sc as usize) >> 2;
                                row_cov[px] = row_cov[px].saturating_add(1);
                            }
                        }
                    }
                }
            }
        }

        let dst = &mut alpha[py * w..(py + 1) * w];
        for (d, &c) in dst.iter_mut().zip(row_cov.iter()) {
            *d = ((u32::from(c) * 255 + 8) / 16).min(255) as u8;
        }
    }

    trim_empty_border(GlyphBitmap {
        width: w as u32,
        height: h as u32,
        offset_x: ix0,
        offset_y: iy0,
        alpha,
    })
}

fn push_edge(edges: &mut Vec<Edge>, a: GlyphPoint, b: GlyphPoint) {
    if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
        return;
    }
    let dy = b.y - a.y;
    if !dy.is_finite() || dy.abs() <= 1e-6 {
        return;
    }
    let inv_dy = 1.0 / dy;
    if !inv_dy.is_finite() {
        return;
    }
    let (y_lo, y_hi, dir) = if dy > 0.0 {
        (a.y, b.y, 1)
    } else {
        (b.y, a.y, -1)
    };
    edges.push(Edge {
        x0: a.x,
        y0: a.y,
        x1: b.x,
        y_lo,
        y_hi,
        dir,
        inv_dy,
    });
}

fn trim_empty_border(bmp: GlyphBitmap) -> GlyphBitmap {
    let w = bmp.width as usize;
    let h = bmp.height as usize;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;

    for y in 0..h {
        let row = &bmp.alpha[y * w..(y + 1) * w];
        for (x, &a) in row.iter().enumerate() {
            if a != 0 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }

    if min_x >= max_x || min_y >= max_y {
        return GlyphBitmap::default();
    }
    if min_x == 0 && min_y == 0 && max_x == w && max_y == h {
        return bmp;
    }

    let nw = max_x - min_x;
    let nh = max_y - min_y;
    let mut alpha = Vec::with_capacity(nw * nh);
    for y in min_y..max_y {
        alpha.extend_from_slice(&bmp.alpha[y * w + min_x..y * w + max_x]);
    }
    GlyphBitmap {
        width: nw as u32,
        height: nh as u32,
        offset_x: bmp.offset_x.saturating_add(min_x as i32),
        offset_y: bmp.offset_y.saturating_add(min_y as i32),
        alpha,
    }
}

/// Composites a sequence of rasterized glyph bitmaps into a single tight alpha bitmap
/// using max coverage where glyphs overlap.
#[must_use]
pub fn composite_glyph_bitmaps(items: &[GlyphBitmap]) -> GlyphBitmap {
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;

    for b in items {
        if b.is_empty() {
            continue;
        }
        let Some(needed) = (b.width as usize).checked_mul(b.height as usize) else {
            continue;
        };
        if b.alpha.len() < needed {
            continue;
        }
        min_x = min_x.min(b.offset_x);
        min_y = min_y.min(b.offset_y);
        let bw_i32 = i32::try_from(b.width).unwrap_or(i32::MAX);
        let bh_i32 = i32::try_from(b.height).unwrap_or(i32::MAX);
        max_x = max_x.max(b.offset_x.saturating_add(bw_i32));
        max_y = max_y.max(b.offset_y.saturating_add(bh_i32));
    }

    if min_x >= max_x || min_y >= max_y {
        return GlyphBitmap::default();
    }

    // Clamp total analysis texture dimensions to keep memory bounded.
    let w = (i64::from(max_x) - i64::from(min_x)).clamp(0, 4096) as usize;
    let h = (i64::from(max_y) - i64::from(min_y)).clamp(0, 2048) as usize;
    if w == 0 || h == 0 {
        return GlyphBitmap::default();
    }
    let mut alpha = vec![0u8; w * h];

    for b in items {
        if b.is_empty() {
            continue;
        }
        let bw = b.width as usize;
        let bh = b.height as usize;
        let Some(needed) = bw.checked_mul(bh) else {
            continue;
        };
        if b.alpha.len() < needed {
            continue;
        }
        for py in 0..bh {
            let dy = i64::from(b.offset_y) - i64::from(min_y) + py as i64;
            if dy < 0 || dy >= h as i64 {
                continue;
            }
            let dy = dy as usize;
            for px in 0..bw {
                let dx = i64::from(b.offset_x) - i64::from(min_x) + px as i64;
                if dx < 0 || dx >= w as i64 {
                    continue;
                }
                let src_a = b.alpha[py * bw + px];
                let slot = &mut alpha[dy * w + dx as usize];
                if src_a > *slot {
                    *slot = src_a;
                }
            }
        }
    }

    GlyphBitmap {
        width: w as u32,
        height: h as u32,
        offset_x: min_x,
        offset_y: min_y,
        alpha,
    }
}

// ---- Built-in 5x7 ASCII Vector Fallback Outlines ----

/// Returns a crisp vector glyph outline synthesized from a built-in 5x7 bitmap font
/// for printable ASCII (`0x20..=0x7E`), or a hollow `.notdef` box for other non-whitespace glyphs.
#[must_use]
pub fn fallback_glyph_outline(ch: char, units_per_em: u16) -> GlyphOutline {
    if ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' {
        return GlyphOutline::default();
    }
    let upm = f32::from(units_per_em.max(100));
    let Some(rows) = ascii_5x7(ch) else {
        // Hollow `.notdef` box using opposite winding for the inner cutout.
        let x0 = upm * 0.08;
        let x1 = upm * 0.52;
        let y0 = 0.0;
        let y1 = upm * 0.70;
        let t = upm * 0.07;
        return GlyphOutline {
            contours: vec![
                rect_contour_ccw(x0, y0, x1, y1),
                rect_contour_cw(x0 + t, y0 + t, x1 - t, y1 - t),
            ],
        };
    };

    let cell_w = upm * 0.095;
    let cell_h = upm * 0.10;
    let origin_x = upm * 0.06;
    let descender = matches!(ch, 'g' | 'j' | 'p' | 'q' | 'y');
    let base_y = if descender { -cell_h * 1.5 } else { 0.0 };

    let mut contours = Vec::new();
    for (r, &bits) in rows.iter().enumerate() {
        let y0 = base_y + (6 - r) as f32 * cell_h;
        let y1 = y0 + cell_h;
        let mut c = 0usize;
        while c < 5 {
            if (bits & (1 << (4 - c))) != 0 {
                let start_c = c;
                while c < 5 && (bits & (1 << (4 - c))) != 0 {
                    c += 1;
                }
                let x0 = origin_x + start_c as f32 * cell_w;
                let x1 = origin_x + c as f32 * cell_w;
                contours.push(rect_contour_ccw(x0, y0, x1, y1));
            } else {
                c += 1;
            }
        }
    }

    GlyphOutline { contours }
}

fn rect_contour_ccw(x0: f32, y0: f32, x1: f32, y1: f32) -> GlyphContour {
    let p0 = GlyphPoint::new(x0, y0);
    GlyphContour {
        start: p0,
        segments: vec![
            GlyphSegment::LineTo(GlyphPoint::new(x1, y0)),
            GlyphSegment::LineTo(GlyphPoint::new(x1, y1)),
            GlyphSegment::LineTo(GlyphPoint::new(x0, y1)),
            GlyphSegment::LineTo(p0),
        ],
    }
}

fn rect_contour_cw(x0: f32, y0: f32, x1: f32, y1: f32) -> GlyphContour {
    let p0 = GlyphPoint::new(x0, y0);
    GlyphContour {
        start: p0,
        segments: vec![
            GlyphSegment::LineTo(GlyphPoint::new(x0, y1)),
            GlyphSegment::LineTo(GlyphPoint::new(x1, y1)),
            GlyphSegment::LineTo(GlyphPoint::new(x1, y0)),
            GlyphSegment::LineTo(p0),
        ],
    }
}

/// 5x7 monochrome font bitmaps for printable ASCII `0x21..=0x7E` (bit 4 = leftmost pixel).
fn ascii_5x7(ch: char) -> Option<[u8; 7]> {
    let code = ch as u32;
    if !(0x21..=0x7E).contains(&code) {
        return None;
    }
    Some(ASCII_5X7[(code - 0x21) as usize])
}

const ASCII_5X7: [[u8; 7]; 94] = [
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04], // !
    [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00], // "
    [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A], // #
    [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04], // $
    [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13], // %
    [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D], // &
    [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00], // '
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02], // (
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08], // )
    [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00], // *
    [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00], // +
    [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08], // ,
    [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00], // -
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06], // .
    [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10], // /
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // 0
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // 1
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F], // 2
    [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E], // 3
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // 4
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // 5
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E], // 6
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // 7
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // 8
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // 9
    [0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00], // :
    [0x00, 0x06, 0x06, 0x00, 0x06, 0x04, 0x08], // ;
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02], // <
    [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00], // =
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08], // >
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04], // ?
    [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E], // @
    [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // A
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // B
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // C
    [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E], // D
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // E
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // F
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F], // G
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // H
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // I
    [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C], // J
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // K
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // L
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // M
    [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11], // N
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // O
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // P
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // Q
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // R
    [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E], // S
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // T
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // U
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // V
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11], // W
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // X
    [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04], // Y
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // Z
    [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E], // [
    [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01], // \
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E], // ]
    [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00], // ^
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F], // _
    [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00], // `
    [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F], // a
    [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E], // b
    [0x00, 0x00, 0x0E, 0x11, 0x10, 0x11, 0x0E], // c
    [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F], // d
    [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E], // e
    [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08], // f
    [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x0E], // g
    [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11], // h
    [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E], // i
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C], // j
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12], // k
    [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // l
    [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11], // m
    [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11], // n
    [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E], // o
    [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10], // p
    [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01], // q
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10], // r
    [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E], // s
    [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06], // t
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D], // u
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04], // v
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A], // w
    [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11], // x
    [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E], // y
    [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F], // z
    [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02], // {
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // |
    [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08], // }
    [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00], // ~
];
