//! Pure-`std` zero-crate software rasterizer for GDI32 bitmap text, Win32 3D edges,
//! frame controls, focus rects, and classic Win32 dialog/control surfaces.
//!
//! Renders into [`super::gdi_framebuffer::GdiFramebufferStore`] so pure-GDI32 native
//! Win32 applications (PuTTY, puttygen, pterm, SciTE) produce crisp, legible frames
//! on Linux Wayland (`wl_shm`) and PNG captures (`AL_GDI_CAPTURE_PATH`).

use super::gdi_framebuffer::GdiFramebufferStore;

// Standard Win32 COLORREF values (`0x00BB_GGRR`).
pub const CLR_WHITE: u32 = 0x00FF_FFFF;
pub const CLR_BLACK: u32 = 0x0000_0000;
pub const CLR_BTNFACE: u32 = 0x00F0_F0F0;
pub const CLR_BTNHIGHLIGHT: u32 = 0x00FF_FFFF;
pub const CLR_3DLIGHT: u32 = 0x00E3_E3E3;
pub const CLR_BTNSHADOW: u32 = 0x00A0_A0A0;
pub const CLR_3DDKSHADOW: u32 = 0x0069_6969;
pub const CLR_GRAYTEXT: u32 = 0x006D_6D6D;
pub const CLR_CAPTION_BG: u32 = 0x008A_5B2B; // Classic steel blue (#2B5B8A)
pub const CLR_CAPTION_TEXT: u32 = 0x00FF_FFFF;
pub const CLR_HIGHLIGHT: u32 = 0x00D4_7800; // Accent blue (#0078D4)
pub const CLR_HIGHLIGHT_TEXT: u32 = 0x00FF_FFFF;
pub const CLR_WINDOW: u32 = 0x00FF_FFFF;
pub const CLR_WINDOWTEXT: u32 = 0x001E_1E1E;
pub const CLR_TAB_INACTIVE: u32 = 0x00E5_E5E5;

// DrawEdge constants.
pub const BDR_RAISEDOUTER: u32 = 0x0001;
pub const BDR_SUNKENOUTER: u32 = 0x0002;
pub const BDR_RAISEDINNER: u32 = 0x0004;
pub const BDR_SUNKENINNER: u32 = 0x0008;
pub const BF_LEFT: u32 = 0x0001;
pub const BF_TOP: u32 = 0x0002;
pub const BF_RIGHT: u32 = 0x0004;
pub const BF_BOTTOM: u32 = 0x0008;
pub const BF_MIDDLE: u32 = 0x0800;
pub const BF_ADJUST: u32 = 0x2000;

// DrawFrameControl constants.
pub const DFC_CAPTION: u32 = 1;
pub const DFC_SCROLL: u32 = 3;
pub const DFC_BUTTON: u32 = 4;
pub const DFCS_CAPTIONCLOSE: u32 = 0x0000;
pub const DFCS_CAPTIONMIN: u32 = 0x0001;
pub const DFCS_CAPTIONMAX: u32 = 0x0002;
pub const DFCS_BUTTONCHECK: u32 = 0x0000;
pub const DFCS_BUTTONRADIO: u32 = 0x0004;
pub const DFCS_BUTTONPUSH: u32 = 0x0010;
pub const DFCS_CHECKED: u32 = 0x0400;
pub const DFCS_PUSHED: u32 = 0x0200;
pub const DFCS_INACTIVE: u32 = 0x0100;
pub const DFCS_SCROLLUP: u32 = 0x0000;
pub const DFCS_SCROLLDOWN: u32 = 0x0001;
pub const DFCS_SCROLLLEFT: u32 = 0x0002;
pub const DFCS_SCROLLRIGHT: u32 = 0x0003;
pub const DFCS_SCROLLCOMBOBOX: u32 = 0x0005;

// DrawText constants.
pub const DT_LEFT: u32 = 0x0000_0000;
pub const DT_CENTER: u32 = 0x0000_0001;
pub const DT_RIGHT: u32 = 0x0000_0002;
pub const DT_VCENTER: u32 = 0x0000_0004;
pub const DT_BOTTOM: u32 = 0x0000_0008;
pub const DT_SINGLELINE: u32 = 0x0000_0020;
pub const DT_CALCRECT: u32 = 0x0000_0400;
pub const DT_NOPREFIX: u32 = 0x0000_0800;

/// Bitmap cell width in pixels (5x9 glyph inside a 6x12 cell at scale 1).
pub const FONT_CELL_W: i32 = 6;
/// Bitmap cell height in pixels (includes true 2px descenders and underline row).
pub const FONT_CELL_H: i32 = 12;
/// Height of a classic Win32 menu bar strip in pixels.
pub const MENU_BAR_HEIGHT: i32 = 20;

/// Returns a 9-row, 5-bit-wide baseline-aligned glyph bitmap (MSB = leftmost pixel,
/// bits `4..=0`). Shared baseline is row `6`, cap height is rows `0..=6`, x-height is
/// rows `2..=6`, and true descenders (`g`, `j`, `p`, `q`, `y`, `,`, `;`) occupy rows
/// `7..=8`.
#[must_use]
pub const fn glyph_5x9(ch: char) -> [u8; 9] {
    match ch {
        'g' => [0x00, 0x00, 0x0F, 0x11, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0D, 0x13, 0x11, 0x11, 0x0F, 0x01, 0x01],
        'y' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04, 0x08, 0x10],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08, 0x00],
        ';' => [0x00, 0x00, 0x04, 0x00, 0x00, 0x04, 0x04, 0x08, 0x00],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F, 0x00, 0x00],
        'c' => [0x00, 0x00, 0x0E, 0x11, 0x10, 0x11, 0x0E, 0x00, 0x00],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E, 0x00, 0x00],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x15, 0x00, 0x00],
        'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11, 0x00, 0x00],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E, 0x00, 0x00],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10, 0x00, 0x00],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E, 0x00, 0x00],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D, 0x00, 0x00],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04, 0x00, 0x00],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A, 0x00, 0x00],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x00, 0x00],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F, 0x00, 0x00],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E, 0x00, 0x00],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F, 0x00, 0x00],
        'h' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11, 0x00, 0x00],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E, 0x00, 0x00],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12, 0x00, 0x00],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E, 0x00, 0x00],
        'f' => [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08, 0x00, 0x00],
        't' => [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x02, 0x00],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x02, 0x04, 0x08, 0x00],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E, 0x00],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E, 0x00],
        '{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x04, 0x02, 0x00],
        '}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x04, 0x08, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F, 0x00],
        _ => {
            let g = glyph_5x7(ch);
            [g[0], g[1], g[2], g[3], g[4], g[5], g[6], 0x00, 0x00]
        }
    }
}

/// Returns a 7-row, 5-bit-wide glyph bitmap (MSB = leftmost pixel, bits `4..=0`).
/// Covers printable ASCII `0x20..=0x7E`.
#[must_use]
pub const fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '"' => [0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '&' => [0x08, 0x14, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '\'' => [0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '*' => [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x04, 0x00, 0x00, 0x00, 0x04, 0x00],
        ';' => [0x00, 0x04, 0x00, 0x00, 0x04, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '?' => [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        '\\' => [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '`' => [0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x11, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x15],
        'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        '{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        '~' => [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
        _ => [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
    }
}

/// Strips Win32 `&` mnemonic prefix markers (turning `&&` into `&`) unless `noprefix` is set.
#[must_use]
pub fn strip_mnemonic_prefix(text: &str, noprefix: bool) -> (String, Option<usize>) {
    if noprefix {
        return (text.to_owned(), None);
    }
    let mut out = String::with_capacity(text.len());
    let mut underline_idx = None;
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c == '&' {
            if let Some(next) = chars.next() {
                if next == '&' {
                    out.push('&');
                } else if next.is_whitespace() {
                    out.push('&');
                    out.push(next);
                } else {
                    if underline_idx.is_none() {
                        underline_idx = Some(out.chars().count());
                    }
                    out.push(next);
                }
            } else {
                out.push('&');
            }
        } else {
            out.push(c);
        }
    }
    (out, underline_idx)
}

/// Draws a 1px horizontal line `[x0..x1, y]` in `colorref`.
pub fn draw_hline(
    store: &GdiFramebufferStore,
    hdc: usize,
    x0: i32,
    x1: i32,
    y: i32,
    colorref: u32,
) {
    let Some(y1) = y.checked_add(1) else {
        return;
    };
    let (start, end) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
    store.fill_rect(hdc, start, y, end, y1, colorref);
}

/// Draws a 1px vertical line `[x, y0..y1]` in `colorref`.
pub fn draw_vline(
    store: &GdiFramebufferStore,
    hdc: usize,
    x: i32,
    y0: i32,
    y1: i32,
    colorref: u32,
) {
    let Some(x1) = x.checked_add(1) else {
        return;
    };
    let (start, end) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
    store.fill_rect(hdc, x, start, x1, end, colorref);
}

/// Draws a 1px rectangular outline.
pub fn draw_rect_outline(
    store: &GdiFramebufferStore,
    hdc: usize,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    colorref: u32,
) {
    if right <= left || bottom <= top {
        return;
    }
    store.fill_rect(hdc, left, top, right, top.saturating_add(1), colorref);
    store.fill_rect(hdc, left, bottom.saturating_sub(1), right, bottom, colorref);
    store.fill_rect(hdc, left, top, left.saturating_add(1), bottom, colorref);
    store.fill_rect(hdc, right.saturating_sub(1), top, right, bottom, colorref);
}

/// Bresenham integer line rasterizer.
pub fn draw_line(
    store: &GdiFramebufferStore,
    hdc: usize,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    colorref: u32,
) {
    let mut cx = i64::from(x0);
    let mut cy = i64::from(y0);
    let tx = i64::from(x1);
    let ty = i64::from(y1);
    let dx = (tx - cx).abs();
    let sx = if cx < tx { 1i64 } else { -1i64 };
    let dy = -(ty - cy).abs();
    let sy = if cy < ty { 1i64 } else { -1i64 };
    let mut err = dx + dy;
    let mut steps = 0usize;
    let max_steps = 8192usize;
    loop {
        if let (Ok(px), Ok(py)) = (i32::try_from(cx), i32::try_from(cy)) {
            store.set_pixel_colorref(hdc, px, py, colorref);
        }
        if (cx == tx && cy == ty) || steps >= max_steps {
            break;
        }
        let e2 = err.saturating_mul(2);
        if e2 >= dy {
            err = err.saturating_add(dy);
            cx = cx.saturating_add(sx);
        }
        if e2 <= dx {
            err = err.saturating_add(dx);
            cy = cy.saturating_add(sy);
        }
        steps += 1;
    }
}

/// Draws a dotted focus rectangle inside `[left..right, top..bottom)`.
pub fn draw_focus_rect(
    store: &GdiFramebufferStore,
    hdc: usize,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
) {
    if right <= left || bottom <= top {
        return;
    }
    const MAX_RASTER_DIM: i32 = 4096;
    let x_start = left.max(0);
    let x_end = right.min(MAX_RASTER_DIM);
    let y_start = top.max(0);
    let y_end = bottom.min(MAX_RASTER_DIM);
    let bottom_m1 = bottom.saturating_sub(1);
    let right_m1 = right.saturating_sub(1);
    let mut x = x_start;
    while x < x_end {
        if ((i64::from(x) - i64::from(left)) & 1) == 0 {
            store.set_pixel_colorref(hdc, x, top, CLR_3DDKSHADOW);
            store.set_pixel_colorref(hdc, x, bottom_m1, CLR_3DDKSHADOW);
        }
        x += 1;
    }
    let mut y = y_start;
    while y < y_end {
        if ((i64::from(y) - i64::from(top)) & 1) == 0 {
            store.set_pixel_colorref(hdc, left, y, CLR_3DDKSHADOW);
            store.set_pixel_colorref(hdc, right_m1, y, CLR_3DDKSHADOW);
        }
        y += 1;
    }
}

/// Draws a Win32 `DrawEdge` 3D border onto `hdc`.
#[allow(clippy::too_many_arguments)]
pub fn draw_edge(
    store: &GdiFramebufferStore,
    hdc: usize,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    edge: u32,
    flags: u32,
) {
    let width = i64::from(right) - i64::from(left);
    let height = i64::from(bottom) - i64::from(top);
    if width < 2 || height < 2 {
        return;
    }
    if (flags & BF_MIDDLE) != 0 {
        store.fill_rect(hdc, left, top, right, bottom, CLR_BTNFACE);
    }
    let (outer_tl, outer_br) = if (edge & BDR_RAISEDOUTER) != 0 {
        (CLR_BTNHIGHLIGHT, CLR_3DDKSHADOW)
    } else if (edge & BDR_SUNKENOUTER) != 0 {
        (CLR_BTNSHADOW, CLR_BTNHIGHLIGHT)
    } else {
        (CLR_BTNFACE, CLR_BTNFACE)
    };
    let (inner_tl, inner_br) = if (edge & BDR_RAISEDINNER) != 0 {
        (CLR_3DLIGHT, CLR_BTNSHADOW)
    } else if (edge & BDR_SUNKENINNER) != 0 {
        (CLR_3DDKSHADOW, CLR_3DLIGHT)
    } else {
        (CLR_BTNFACE, CLR_BTNFACE)
    };

    let draw_outer = (edge & (BDR_RAISEDOUTER | BDR_SUNKENOUTER)) != 0;
    let draw_inner = (edge & (BDR_RAISEDINNER | BDR_SUNKENINNER)) != 0;

    if draw_outer {
        if (flags & BF_TOP) != 0 {
            draw_hline(store, hdc, left, right, top, outer_tl);
        }
        if (flags & BF_LEFT) != 0 {
            draw_vline(store, hdc, left, top, bottom, outer_tl);
        }
        if (flags & BF_BOTTOM) != 0 {
            draw_hline(store, hdc, left, right, bottom - 1, outer_br);
        }
        if (flags & BF_RIGHT) != 0 {
            draw_vline(store, hdc, right - 1, top, bottom, outer_br);
        }
    }
    if draw_inner && width >= 4 && height >= 4 {
        let il = left.saturating_add(i32::from(draw_outer));
        let it = top.saturating_add(i32::from(draw_outer));
        let ir = right.saturating_sub(i32::from(draw_outer));
        let ib = bottom.saturating_sub(i32::from(draw_outer));
        if (flags & BF_TOP) != 0 {
            draw_hline(store, hdc, il, ir, it, inner_tl);
        }
        if (flags & BF_LEFT) != 0 {
            draw_vline(store, hdc, il, it, ib, inner_tl);
        }
        if (flags & BF_BOTTOM) != 0 {
            draw_hline(store, hdc, il, ir, ib.saturating_sub(1), inner_br);
        }
        if (flags & BF_RIGHT) != 0 {
            draw_vline(store, hdc, ir.saturating_sub(1), it, ib, inner_br);
        }
    }
}

/// Draws a Win32 `DrawFrameControl` glyph/button into `[left..right, top..bottom)`.
#[allow(clippy::too_many_arguments)]
pub fn draw_frame_control(
    store: &GdiFramebufferStore,
    hdc: usize,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    u_type: u32,
    u_state: u32,
) {
    if right <= left || bottom <= top {
        return;
    }
    let pushed = (u_state & DFCS_PUSHED) != 0;
    let checked = (u_state & DFCS_CHECKED) != 0;
    let inactive = (u_state & DFCS_INACTIVE) != 0;
    let fg = if inactive { CLR_GRAYTEXT } else { CLR_BLACK };
    let base_state = u_state & 0x00FF;
    let width = i64::from(right) - i64::from(left);
    let height = i64::from(bottom) - i64::from(top);
    let cx = (i64::from(left) + width / 2) as i32;
    let cy = (i64::from(top) + height / 2) as i32;

    match u_type {
        DFC_BUTTON => match base_state {
            DFCS_BUTTONCHECK => {
                store.fill_rect(hdc, left, top, right, bottom, CLR_WINDOW);
                draw_edge(
                    store,
                    hdc,
                    left,
                    top,
                    right,
                    bottom,
                    BDR_SUNKENOUTER | BDR_SUNKENINNER,
                    BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
                );
                if checked {
                    // Draw a crisp checkmark.
                    draw_line(store, hdc, cx - 3, cy, cx - 1, cy + 2, fg);
                    draw_line(store, hdc, cx - 3, cy + 1, cx - 1, cy + 3, fg);
                    draw_line(store, hdc, cx - 1, cy + 2, cx + 3, cy - 2, fg);
                    draw_line(store, hdc, cx - 1, cy + 3, cx + 3, cy - 1, fg);
                }
            }
            DFCS_BUTTONRADIO => {
                let d = width.min(height).min(i64::from(i32::MAX)) as i32;
                let r = (d / 2).clamp(4, 6);
                let r_outer_min = (r - 1) * (r - 1) + (r / 2);
                let r_outer_max = r * r + r;
                let dot_r2 = if r >= 6 { 5 } else { 4 };
                for py in (cy - r)..=(cy + r) {
                    for px in (cx - r)..=(cx + r) {
                        let dx = px - cx;
                        let dy = py - cy;
                        let d2 = dx * dx + dy * dy;
                        if d2 <= r_outer_min {
                            let col = if checked && d2 <= dot_r2 {
                                fg
                            } else {
                                CLR_WINDOW
                            };
                            store.set_pixel_colorref(hdc, px, py, col);
                        } else if d2 <= r_outer_max {
                            let col = if dx + dy <= 0 {
                                CLR_BTNSHADOW
                            } else {
                                CLR_BTNHIGHLIGHT
                            };
                            store.set_pixel_colorref(hdc, px, py, col);
                        }
                    }
                }
                // Crisp inner top-left dark bevel ring for classic Win32 radio feel.
                for py in (cy - r + 1)..=(cy + r - 1) {
                    for px in (cx - r + 1)..=(cx + r - 1) {
                        let dx = px - cx;
                        let dy = py - cy;
                        let d2 = dx * dx + dy * dy;
                        if d2 > (r - 2) * (r - 2) + (r / 2) && d2 <= r_outer_min && dx + dy < 0 {
                            store.set_pixel_colorref(hdc, px, py, CLR_3DDKSHADOW);
                        }
                    }
                }
            }
            _ => {
                // Push button.
                store.fill_rect(hdc, left, top, right, bottom, CLR_BTNFACE);
                let edge = if pushed {
                    BDR_SUNKENOUTER | BDR_SUNKENINNER
                } else {
                    BDR_RAISEDOUTER | BDR_RAISEDINNER
                };
                draw_edge(
                    store,
                    hdc,
                    left,
                    top,
                    right,
                    bottom,
                    edge,
                    BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
                );
            }
        },
        DFC_SCROLL => {
            store.fill_rect(hdc, left, top, right, bottom, CLR_BTNFACE);
            draw_edge(
                store,
                hdc,
                left,
                top,
                right,
                bottom,
                if pushed {
                    BDR_SUNKENOUTER
                } else {
                    BDR_RAISEDOUTER | BDR_RAISEDINNER
                },
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
            match base_state {
                DFCS_SCROLLUP => {
                    for i in 0..4 {
                        draw_hline(store, hdc, cx - i, cx + i + 1, cy - 2 + i, fg);
                    }
                }
                DFCS_SCROLLDOWN | DFCS_SCROLLCOMBOBOX => {
                    for i in 0..4 {
                        draw_hline(store, hdc, cx - i, cx + i + 1, cy + 2 - i, fg);
                    }
                }
                DFCS_SCROLLLEFT => {
                    for i in 0..4 {
                        draw_vline(store, hdc, cx - 2 + i, cy - i, cy + i + 1, fg);
                    }
                }
                DFCS_SCROLLRIGHT => {
                    for i in 0..4 {
                        draw_vline(store, hdc, cx + 2 - i, cy - i, cy + i + 1, fg);
                    }
                }
                _ => {}
            }
        }
        DFC_CAPTION => {
            store.fill_rect(hdc, left, top, right, bottom, CLR_BTNFACE);
            draw_edge(
                store,
                hdc,
                left,
                top,
                right,
                bottom,
                if pushed {
                    BDR_SUNKENOUTER
                } else {
                    BDR_RAISEDOUTER | BDR_RAISEDINNER
                },
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
            match base_state {
                DFCS_CAPTIONCLOSE => {
                    draw_line(store, hdc, cx - 3, cy - 3, cx + 3, cy + 3, fg);
                    draw_line(store, hdc, cx - 2, cy - 3, cx + 3, cy + 2, fg);
                    draw_line(store, hdc, cx + 3, cy - 3, cx - 3, cy + 3, fg);
                    draw_line(store, hdc, cx + 2, cy - 3, cx - 3, cy + 2, fg);
                }
                DFCS_CAPTIONMIN => {
                    draw_hline(store, hdc, cx - 3, cx + 4, cy + 2, fg);
                    draw_hline(store, hdc, cx - 3, cx + 4, cy + 3, fg);
                }
                DFCS_CAPTIONMAX => {
                    draw_rect_outline(store, hdc, cx - 3, cy - 3, cx + 4, cy + 4, fg);
                    draw_hline(store, hdc, cx - 3, cx + 4, cy - 2, fg);
                }
                _ => {}
            }
        }
        _ => {
            store.fill_rect(hdc, left, top, right, bottom, CLR_BTNFACE);
            draw_edge(
                store,
                hdc,
                left,
                top,
                right,
                bottom,
                BDR_RAISEDOUTER | BDR_RAISEDINNER,
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
        }
    }
}

/// Renders a single line of bitmap text at `(x, y)` with optional clip rectangle.
#[allow(clippy::too_many_arguments)]
pub fn draw_text_at(
    store: &GdiFramebufferStore,
    hdc: usize,
    x: i32,
    y: i32,
    text: &str,
    fg_colorref: u32,
    bg_colorref: u32,
    opaque: bool,
    underline_idx: Option<usize>,
    clip: Option<[i32; 4]>,
) {
    let mut pen_x = x;
    let clip_ok = |px: i32, py: i32| -> bool {
        if let Some([cl, ct, cr, cb]) = clip {
            px >= cl && px < cr && py >= ct && py < cb
        } else {
            true
        }
    };

    for (idx, ch) in text.chars().enumerate() {
        if ch == '\n' || ch == '\r' {
            continue;
        }
        let glyph = glyph_5x9(ch);
        if opaque {
            let bx0 = clip.map_or(pen_x, |c| pen_x.max(c[0]));
            let by0 = clip.map_or(y, |c| y.max(c[1]));
            let bx1 = clip.map_or(pen_x.saturating_add(FONT_CELL_W), |c| {
                pen_x.saturating_add(FONT_CELL_W).min(c[2])
            });
            let by1 = clip.map_or(y.saturating_add(FONT_CELL_H), |c| {
                y.saturating_add(FONT_CELL_H).min(c[3])
            });
            store.fill_rect(hdc, bx0, by0, bx1, by1, bg_colorref);
        }
        for (row, &bits) in glyph.iter().enumerate() {
            let py = y.saturating_add(1 + row as i32);
            for col in 0..5i32 {
                if ((bits >> (4 - col)) & 1) != 0 {
                    let px = pen_x.saturating_add(col);
                    if clip_ok(px, py) {
                        store.set_pixel_colorref(hdc, px, py, fg_colorref);
                    }
                }
            }
        }
        if underline_idx == Some(idx) {
            // Draw underline neatly below the shared baseline, skipping descender pixels.
            let has_descender = (glyph[7] | glyph[8]) != 0;
            let uy = y.saturating_add(if has_descender { 10 } else { 9 });
            for col in 0..5i32 {
                let px = pen_x.saturating_add(col);
                if clip_ok(px, uy) {
                    store.set_pixel_colorref(hdc, px, uy, fg_colorref);
                }
            }
        }
        pen_x = pen_x.saturating_add(FONT_CELL_W);
    }
}

/// Renders text inside `[left..right, top..bottom)` obeying `DT_CENTER`, `DT_RIGHT`,
/// `DT_VCENTER`, `DT_SINGLELINE`, and `DT_NOPREFIX`. Returns rendered height in pixels.
#[allow(clippy::too_many_arguments)]
pub fn draw_text_in_rect(
    store: &GdiFramebufferStore,
    hdc: usize,
    text: &str,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    format: u32,
    fg_colorref: u32,
    bg_colorref: u32,
    opaque: bool,
) -> i32 {
    let noprefix = (format & DT_NOPREFIX) != 0;
    let lines: Vec<&str> = if (format & DT_SINGLELINE) != 0 {
        vec![text]
    } else {
        text.split('\n').map(|s| s.trim_end_matches('\r')).collect()
    };
    let total_h = (lines.len().min(i32::MAX as usize) as i32).saturating_mul(FONT_CELL_H);
    let rect_h = (i64::from(bottom) - i64::from(top)).max(0);
    let rect_w = (i64::from(right) - i64::from(left)).max(0);

    let mut cur_y = if (format & DT_VCENTER) != 0 && rect_h > i64::from(total_h) {
        (i64::from(top) + (rect_h - i64::from(total_h)) / 2) as i32
    } else if (format & DT_BOTTOM) != 0 && rect_h > i64::from(total_h) {
        (i64::from(bottom) - i64::from(total_h)) as i32
    } else {
        top
    };

    let clip = if right > left && bottom > top {
        Some([left, top, right, bottom])
    } else {
        None
    };

    for line in &lines {
        let (clean, ul) = strip_mnemonic_prefix(line, noprefix);
        let line_w = (clean.chars().count().min(i32::MAX as usize) as i64) * i64::from(FONT_CELL_W);
        let cur_x = if (format & DT_CENTER) != 0 && rect_w > line_w {
            (i64::from(left) + (rect_w - line_w) / 2) as i32
        } else if (format & DT_RIGHT) != 0 && rect_w > line_w {
            (i64::from(right) - line_w) as i32
        } else {
            left
        };
        draw_text_at(
            store,
            hdc,
            cur_x,
            cur_y,
            &clean,
            fg_colorref,
            bg_colorref,
            opaque,
            ul,
            clip,
        );
        cur_y = cur_y.saturating_add(FONT_CELL_H);
    }

    total_h
}

/// Logical control classification used when painting decoded `RT_DIALOG` surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DialogControlKind {
    PushButton,
    DefPushButton,
    CheckBox,
    RadioButton,
    GroupBox,
    Edit,
    Static,
    StaticEtched,
    StaticSunken,
    ListBox,
    ComboBox,
    ScrollBar,
    TabControl,
    TreeView,
    ListView,
    ProgressBar,
    TrackBar,
    UpDown,
    Toolbar,
    StatusBar,
    Editor,
    Other,
}

impl DialogControlKind {
    /// Classifies a Win32 control class name + window style bits into a visual kind.
    #[must_use]
    pub fn classify(class_name: &str, style: u32) -> Self {
        let lower = class_name.to_ascii_lowercase();
        if lower == "button" {
            let bs_type = style & 0x0F;
            match bs_type {
                0x01 => Self::DefPushButton,                 // BS_DEFPUSHBUTTON
                0x02 | 0x03 | 0x05 | 0x06 => Self::CheckBox, // BS_CHECKBOX / AUTOCHECKBOX / 3STATE
                0x04 | 0x09 => Self::RadioButton,            // BS_RADIOBUTTON / AUTORADIOBUTTON
                0x07 => Self::GroupBox,                      // BS_GROUPBOX
                _ => Self::PushButton,
            }
        } else if lower == "edit" {
            Self::Edit
        } else if lower == "static" {
            let ss_type = style & 0x1F;
            if ss_type == 0x10 || ss_type == 0x11 || ss_type == 0x12 {
                Self::StaticEtched
            } else if (style & 0x0000_1000) != 0 {
                Self::StaticSunken
            } else {
                Self::Static
            }
        } else if lower == "listbox" {
            Self::ListBox
        } else if lower == "combobox" || lower.contains("sysdatetimepick") {
            Self::ComboBox
        } else if lower == "scrollbar" {
            Self::ScrollBar
        } else if lower.contains("systabcontrol") || lower.contains("tabctrl") {
            Self::TabControl
        } else if lower.contains("systreeview") {
            Self::TreeView
        } else if lower.contains("syslistview") {
            Self::ListView
        } else if lower.contains("progress") {
            Self::ProgressBar
        } else if lower.contains("trackbar") {
            Self::TrackBar
        } else if lower.contains("updown") {
            Self::UpDown
        } else if lower.contains("toolbarwindow") || lower.contains("rebarwindow") {
            Self::Toolbar
        } else if lower.contains("statusbar") {
            Self::StatusBar
        } else if lower.contains("scintilla") || lower.contains("richedit") {
            Self::Editor
        } else {
            Self::Other
        }
    }
}

/// Snapshot of a single child control inside a dialog for GDI32 software rendering.
#[derive(Debug, Clone)]
pub struct DialogPaintControl {
    pub id: u32,
    pub kind: DialogControlKind,
    pub text: String,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub checked: bool,
    pub visible: bool,
    pub enabled: bool,
    pub multiline: bool,
}

/// Height in pixels of the rendered Win32 dialog caption bar.
pub const DIALOG_CAPTION_HEIGHT: i32 = 24;
/// Border padding around the dialog client area.
pub const DIALOG_FRAME_BORDER: i32 = 3;

/// Renders a classic top-level Win32 application window (outer raised 3D frame,
/// steel-blue title bar with min/max/close buttons, optional decoded `RT_MENU` menu
/// bar strip, `#F0F0F0` client background, and visible child controls) into `hdc`.
#[allow(clippy::too_many_arguments)]
pub fn render_win32_toplevel_surface(
    store: &GdiFramebufferStore,
    hdc: usize,
    title: &str,
    menu_items: &[String],
    client_w: u32,
    client_h: u32,
    controls: &[DialogPaintControl],
) {
    render_win32_toplevel_surface_with_bg(
        store, hdc, title, menu_items, client_w, client_h, controls, None,
    );
}

/// Renders a classic top-level Win32 application window, optionally blitting the
/// guest window procedure's own painted client pixels beneath child controls.
#[allow(clippy::too_many_arguments)]
pub fn render_win32_toplevel_surface_with_bg(
    store: &GdiFramebufferStore,
    hdc: usize,
    title: &str,
    menu_items: &[String],
    client_w: u32,
    client_h: u32,
    controls: &[DialogPaintControl],
    guest_bg: Option<(u32, u32, &[u32])>,
) {
    let cw = client_w.clamp(240, 2048) as i32;
    let ch = client_h.clamp(160, 2048) as i32;
    let menu_h = if menu_items.is_empty() {
        0
    } else {
        MENU_BAR_HEIGHT
    };
    let total_w = cw + DIALOG_FRAME_BORDER * 2;
    let total_h = ch + DIALOG_CAPTION_HEIGHT + menu_h + DIALOG_FRAME_BORDER * 2;

    store.fill_rect(hdc, 0, 0, total_w, total_h, CLR_BTNFACE);
    draw_edge(
        store,
        hdc,
        0,
        0,
        total_w,
        total_h,
        BDR_RAISEDOUTER | BDR_RAISEDINNER,
        BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
    );

    let cap_x = DIALOG_FRAME_BORDER;
    let cap_y = DIALOG_FRAME_BORDER;
    store.fill_rect(
        hdc,
        cap_x,
        cap_y,
        cap_x + cw,
        cap_y + DIALOG_CAPTION_HEIGHT,
        CLR_CAPTION_BG,
    );
    draw_text_in_rect(
        store,
        hdc,
        title,
        cap_x + 8,
        cap_y,
        (cap_x + cw - 72).max(cap_x + 12),
        cap_y + DIALOG_CAPTION_HEIGHT,
        DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
        CLR_CAPTION_TEXT,
        CLR_CAPTION_BG,
        false,
    );
    let btn_sz = 18;
    let btn_y = cap_y + (DIALOG_CAPTION_HEIGHT - btn_sz) / 2;
    draw_frame_control(
        store,
        hdc,
        cap_x + cw - btn_sz - 3,
        btn_y,
        cap_x + cw - 3,
        btn_y + btn_sz,
        DFC_CAPTION,
        DFCS_CAPTIONCLOSE,
    );
    draw_frame_control(
        store,
        hdc,
        cap_x + cw - btn_sz * 2 - 5,
        btn_y,
        cap_x + cw - btn_sz - 5,
        btn_y + btn_sz,
        DFC_CAPTION,
        DFCS_CAPTIONMAX,
    );
    draw_frame_control(
        store,
        hdc,
        cap_x + cw - btn_sz * 3 - 7,
        btn_y,
        cap_x + cw - btn_sz * 2 - 7,
        btn_y + btn_sz,
        DFC_CAPTION,
        DFCS_CAPTIONMIN,
    );

    if menu_h > 0 {
        let my = cap_y + DIALOG_CAPTION_HEIGHT;
        store.fill_rect(hdc, cap_x, my, cap_x + cw, my + menu_h, CLR_BTNFACE);
        draw_hline(
            store,
            hdc,
            cap_x,
            cap_x + cw,
            my + menu_h - 1,
            CLR_BTNSHADOW,
        );
        let mut mx = cap_x + 6;
        for item in menu_items {
            let (clean, _) = strip_mnemonic_prefix(item, false);
            let iw = (clean.chars().count() as i32 * FONT_CELL_W) + 12;
            if mx + iw > cap_x + cw - 2 {
                break;
            }
            draw_text_in_rect(
                store,
                hdc,
                item,
                mx + 6,
                my,
                mx + iw - 6,
                my + menu_h - 1,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE,
                CLR_WINDOWTEXT,
                CLR_BTNFACE,
                false,
            );
            mx += iw;
        }
    }

    let ox = DIALOG_FRAME_BORDER;
    let oy = DIALOG_FRAME_BORDER + DIALOG_CAPTION_HEIGHT + menu_h;
    if let Some((bg_w, bg_h, bg_px)) = guest_bg {
        store.blit_xrgb_clipped_to_hdc(hdc, ox, oy, bg_w, bg_h, cw as u32, ch as u32, bg_px);
    }
    // Compute any top/bottom chrome strip extents so overlapping Editor panes inset
    // cleanly instead of having line 1 covered by a TabControl/Toolbar/StatusBar.
    let mut top_inset = 0i32;
    let mut bottom_inset = 0i32;
    for ctrl in controls {
        if !ctrl.visible || ctrl.w <= 2 || ctrl.h <= 2 {
            continue;
        }
        let cx0 = ctrl.x.max(0);
        let cy0 = ctrl.y.max(0);
        let cx1 = ctrl.x.saturating_add(ctrl.w).min(cw);
        let cy1 = ctrl.y.saturating_add(ctrl.h).min(ch);
        if cx1 <= cx0 || cy1 <= cy0 {
            continue;
        }
        if matches!(
            ctrl.kind,
            DialogControlKind::Toolbar | DialogControlKind::TabControl
        ) && cy0 <= 4
            && cy1 <= 48
        {
            top_inset = top_inset.max(cy1);
        } else if ctrl.kind == DialogControlKind::StatusBar && cy1 >= ch - 4 && cy0 >= ch - 48 {
            bottom_inset = bottom_inset.max(ch - cy0);
        }
    }
    let clip_ctrl = |ctrl: &DialogPaintControl, min_y: i32, max_y: i32| {
        if !ctrl.visible || ctrl.w <= 2 || ctrl.h <= 2 {
            return None;
        }
        let x0 = ctrl.x.max(0);
        let y0 = ctrl.y.max(min_y);
        let x1 = ctrl.x.saturating_add(ctrl.w).min(cw);
        let y1 = ctrl.y.saturating_add(ctrl.h).min(max_y);
        if x1 - x0 <= 2 || y1 - y0 <= 2 {
            return None;
        }
        let mut c = ctrl.clone();
        c.x = x0;
        c.y = y0;
        c.w = x1 - x0;
        c.h = y1 - y0;
        Some(c)
    };
    // Paint non-chrome controls in Win32 bottom-to-top sibling Z-order (later-created
    // siblings sit behind earlier-created ones, so Scintilla stays above sibling panes),
    // with Editor panes inset away from top/bottom chrome strips. Paint chrome last.
    let editor_max_y = (ch - bottom_inset).max(top_inset);
    let is_bg_container = |ctrl: &DialogPaintControl| {
        ctrl.kind == DialogControlKind::GroupBox
            || (ctrl.kind == DialogControlKind::TabControl && ctrl.h > 48)
    };
    let is_chrome = |ctrl: &DialogPaintControl| {
        matches!(
            ctrl.kind,
            DialogControlKind::Toolbar | DialogControlKind::StatusBar
        ) || (ctrl.kind == DialogControlKind::TabControl && ctrl.h <= 48)
    };
    for ctrl in controls {
        if is_bg_container(ctrl) {
            if let Some(clipped) = clip_ctrl(ctrl, 0, ch) {
                paint_single_control(store, hdc, ox, oy, &clipped);
            }
        }
    }
    for ctrl in controls.iter().rev() {
        if !is_bg_container(ctrl) && !is_chrome(ctrl) {
            let (min_y, max_y) = if ctrl.kind == DialogControlKind::Editor {
                (top_inset, editor_max_y)
            } else {
                (0, ch)
            };
            if let Some(clipped) = clip_ctrl(ctrl, min_y, max_y) {
                paint_single_control(store, hdc, ox, oy, &clipped);
            }
        }
    }
    for ctrl in controls {
        if is_chrome(ctrl) {
            if let Some(clipped) = clip_ctrl(ctrl, 0, ch) {
                paint_single_control(store, hdc, ox, oy, &clipped);
            }
        }
    }
}

/// Renders a complete classic Win32 dialog window (outer raised frame, blue title
/// bar with caption text and min/max/close glyphs, `#F0F0F0` dialog face, and every
/// visible child control) into `hdc` inside [`GdiFramebufferStore`].
pub fn render_win32_dialog_surface(
    store: &GdiFramebufferStore,
    hdc: usize,
    title: &str,
    client_w: u32,
    client_h: u32,
    controls: &[DialogPaintControl],
) {
    let mut max_right = client_w.clamp(120, 2048) as i32;
    let mut max_bottom = client_h.clamp(60, 2048) as i32;
    for c in controls {
        if c.visible {
            let cw_i = c.w.max(4);
            let ch_i = c.h.max(4);
            max_right = max_right.max(c.x.saturating_add(cw_i).saturating_add(12));
            max_bottom = max_bottom.max(c.y.saturating_add(ch_i).saturating_add(12));
        }
    }
    let cw = max_right.clamp(120, 2048);
    let ch = max_bottom.clamp(60, 2048);
    let total_w = cw + DIALOG_FRAME_BORDER * 2;
    let total_h = ch + DIALOG_CAPTION_HEIGHT + DIALOG_FRAME_BORDER * 2;

    // 1. Dialog background & outer 3D frame.
    store.fill_rect(hdc, 0, 0, total_w, total_h, CLR_BTNFACE);
    draw_edge(
        store,
        hdc,
        0,
        0,
        total_w,
        total_h,
        BDR_RAISEDOUTER | BDR_RAISEDINNER,
        BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
    );

    // 2. Classic Win32 title bar.
    let cap_x = DIALOG_FRAME_BORDER;
    let cap_y = DIALOG_FRAME_BORDER;
    store.fill_rect(
        hdc,
        cap_x,
        cap_y,
        cap_x + cw,
        cap_y + DIALOG_CAPTION_HEIGHT,
        CLR_CAPTION_BG,
    );
    draw_text_in_rect(
        store,
        hdc,
        title,
        cap_x + 8,
        cap_y,
        (cap_x + cw - 52).max(cap_x + 12),
        cap_y + DIALOG_CAPTION_HEIGHT,
        DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
        CLR_CAPTION_TEXT,
        CLR_CAPTION_BG,
        false,
    );
    // Close & minimize caption buttons.
    let btn_sz = 18;
    let btn_y = cap_y + (DIALOG_CAPTION_HEIGHT - btn_sz) / 2;
    draw_frame_control(
        store,
        hdc,
        cap_x + cw - btn_sz - 3,
        btn_y,
        cap_x + cw - 3,
        btn_y + btn_sz,
        DFC_CAPTION,
        DFCS_CAPTIONCLOSE,
    );
    draw_frame_control(
        store,
        hdc,
        cap_x + cw - btn_sz * 2 - 5,
        btn_y,
        cap_x + cw - btn_sz - 5,
        btn_y + btn_sz,
        DFC_CAPTION,
        DFCS_CAPTIONMIN,
    );

    let ox = DIALOG_FRAME_BORDER;
    let oy = DIALOG_FRAME_BORDER + DIALOG_CAPTION_HEIGHT;

    // First pass: paint group boxes so controls inside them sit cleanly on top.
    for ctrl in controls {
        if !ctrl.visible || ctrl.kind != DialogControlKind::GroupBox {
            continue;
        }
        paint_single_control(store, hdc, ox, oy, ctrl);
    }
    // Second pass: paint all remaining controls.
    for ctrl in controls {
        if !ctrl.visible || ctrl.kind == DialogControlKind::GroupBox {
            continue;
        }
        paint_single_control(store, hdc, ox, oy, ctrl);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_control_text(
    store: &GdiFramebufferStore,
    hdc: usize,
    text: &str,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    format: u32,
    bg_colorref: u32,
    enabled: bool,
) {
    if enabled {
        draw_text_in_rect(
            store,
            hdc,
            text,
            left,
            top,
            right,
            bottom,
            format,
            CLR_WINDOWTEXT,
            bg_colorref,
            false,
        );
    } else {
        draw_text_in_rect(
            store,
            hdc,
            text,
            left + 1,
            top + 1,
            right + 1,
            bottom + 1,
            format,
            CLR_BTNHIGHLIGHT,
            bg_colorref,
            false,
        );
        draw_text_in_rect(
            store,
            hdc,
            text,
            left,
            top,
            right,
            bottom,
            format,
            CLR_GRAYTEXT,
            bg_colorref,
            false,
        );
    }
}

fn paint_single_control(
    store: &GdiFramebufferStore,
    hdc: usize,
    ox: i32,
    oy: i32,
    ctrl: &DialogPaintControl,
) {
    let x0 = ox + ctrl.x;
    let y0 = oy + ctrl.y;
    let w = ctrl.w.max(4);
    let h = ctrl.h.max(4);
    let x1 = x0 + w;
    let y1 = y0 + h;

    match ctrl.kind {
        DialogControlKind::GroupBox => {
            let top_line = y0 + 5;
            draw_edge(
                store,
                hdc,
                x0,
                top_line,
                x1,
                y1,
                BDR_SUNKENOUTER | BDR_RAISEDINNER,
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
            if !ctrl.text.is_empty() {
                let (clean, _) = strip_mnemonic_prefix(&ctrl.text, false);
                let label_w = (clean.chars().count() as i32 * FONT_CELL_W + 6).min(w - 12);
                if label_w > 4 {
                    store.fill_rect(hdc, x0 + 8, y0 - 1, x0 + 8 + label_w, y0 + 13, CLR_BTNFACE);
                    draw_control_text(
                        store,
                        hdc,
                        &ctrl.text,
                        x0 + 11,
                        y0 - 1,
                        x0 + 8 + label_w,
                        y0 + 12,
                        DT_LEFT | DT_VCENTER | DT_SINGLELINE,
                        CLR_BTNFACE,
                        ctrl.enabled,
                    );
                }
            }
        }
        DialogControlKind::PushButton | DialogControlKind::DefPushButton => {
            if ctrl.kind == DialogControlKind::DefPushButton {
                draw_rect_outline(store, hdc, x0, y0, x1, y1, CLR_BLACK);
                draw_frame_control(
                    store,
                    hdc,
                    x0 + 1,
                    y0 + 1,
                    x1 - 1,
                    y1 - 1,
                    DFC_BUTTON,
                    DFCS_BUTTONPUSH | if ctrl.enabled { 0 } else { DFCS_INACTIVE },
                );
            } else {
                draw_frame_control(
                    store,
                    hdc,
                    x0,
                    y0,
                    x1,
                    y1,
                    DFC_BUTTON,
                    DFCS_BUTTONPUSH | if ctrl.enabled { 0 } else { DFCS_INACTIVE },
                );
            }
            if !ctrl.text.is_empty() {
                draw_control_text(
                    store,
                    hdc,
                    &ctrl.text,
                    x0 + 3,
                    y0 + 2,
                    x1 - 3,
                    y1 - 2,
                    DT_CENTER | DT_VCENTER | DT_SINGLELINE,
                    CLR_BTNFACE,
                    ctrl.enabled,
                );
            }
        }
        DialogControlKind::CheckBox => {
            let box_sz = 13.min(h);
            let by = y0 + (h - box_sz) / 2;
            draw_frame_control(
                store,
                hdc,
                x0,
                by,
                x0 + box_sz,
                by + box_sz,
                DFC_BUTTON,
                DFCS_BUTTONCHECK
                    | if ctrl.checked { DFCS_CHECKED } else { 0 }
                    | if ctrl.enabled { 0 } else { DFCS_INACTIVE },
            );
            if !ctrl.text.is_empty() {
                draw_control_text(
                    store,
                    hdc,
                    &ctrl.text,
                    x0 + box_sz + 5,
                    y0,
                    x1,
                    y1,
                    DT_LEFT | DT_VCENTER | DT_SINGLELINE,
                    CLR_BTNFACE,
                    ctrl.enabled,
                );
            }
        }
        DialogControlKind::RadioButton => {
            let box_sz = 13.min(h);
            let by = y0 + (h - box_sz) / 2;
            draw_frame_control(
                store,
                hdc,
                x0,
                by,
                x0 + box_sz,
                by + box_sz,
                DFC_BUTTON,
                DFCS_BUTTONRADIO
                    | if ctrl.checked { DFCS_CHECKED } else { 0 }
                    | if ctrl.enabled { 0 } else { DFCS_INACTIVE },
            );
            if !ctrl.text.is_empty() {
                draw_control_text(
                    store,
                    hdc,
                    &ctrl.text,
                    x0 + box_sz + 5,
                    y0,
                    x1,
                    y1,
                    DT_LEFT | DT_VCENTER | DT_SINGLELINE,
                    CLR_BTNFACE,
                    ctrl.enabled,
                );
            }
        }
        DialogControlKind::Edit => {
            let bg = if ctrl.enabled {
                CLR_WINDOW
            } else {
                CLR_BTNFACE
            };
            store.fill_rect(hdc, x0, y0, x1, y1, bg);
            draw_edge(
                store,
                hdc,
                x0,
                y0,
                x1,
                y1,
                BDR_SUNKENOUTER | BDR_SUNKENINNER,
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
            if !ctrl.text.is_empty() {
                let flags = if ctrl.multiline || ctrl.text.contains('\n') {
                    DT_LEFT | DT_NOPREFIX
                } else {
                    DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX
                };
                draw_text_in_rect(
                    store,
                    hdc,
                    &ctrl.text,
                    x0 + 4,
                    y0 + 3,
                    x1 - 4,
                    y1 - 3,
                    flags,
                    if ctrl.enabled {
                        CLR_WINDOWTEXT
                    } else {
                        CLR_GRAYTEXT
                    },
                    bg,
                    false,
                );
            }
        }
        DialogControlKind::ComboBox => {
            let box_h = h.min(22);
            let drop_w = 17.min(w / 2);
            let bg = if ctrl.enabled {
                CLR_WINDOW
            } else {
                CLR_BTNFACE
            };
            store.fill_rect(hdc, x0, y0, x1, y0 + box_h, bg);
            draw_edge(
                store,
                hdc,
                x0,
                y0,
                x1,
                y0 + box_h,
                BDR_SUNKENOUTER | BDR_SUNKENINNER,
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
            draw_frame_control(
                store,
                hdc,
                x1 - drop_w - 2,
                y0 + 2,
                x1 - 2,
                y0 + box_h - 2,
                DFC_SCROLL,
                DFCS_SCROLLCOMBOBOX | if ctrl.enabled { 0 } else { DFCS_INACTIVE },
            );
            if !ctrl.text.is_empty() {
                draw_control_text(
                    store,
                    hdc,
                    &ctrl.text,
                    x0 + 4,
                    y0 + 2,
                    x1 - drop_w - 4,
                    y0 + box_h - 2,
                    DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                    bg,
                    ctrl.enabled,
                );
            }
        }
        DialogControlKind::TreeView => {
            store.fill_rect(hdc, x0, y0, x1, y1, CLR_WINDOW);
            draw_edge(
                store,
                hdc,
                x0,
                y0,
                x1,
                y1,
                BDR_SUNKENOUTER | BDR_SUNKENINNER,
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
            if !ctrl.text.is_empty() {
                let mut row_y = y0 + 4;
                for (idx, line) in ctrl.text.split('\n').enumerate() {
                    if row_y + FONT_CELL_H + 2 > y1 {
                        break;
                    }
                    let (fg, bg) = if idx == 0 {
                        store.fill_rect(
                            hdc,
                            x0 + 2,
                            row_y,
                            x1 - 2,
                            row_y + FONT_CELL_H + 2,
                            CLR_HIGHLIGHT,
                        );
                        (CLR_HIGHLIGHT_TEXT, CLR_HIGHLIGHT)
                    } else {
                        (CLR_WINDOWTEXT, CLR_WINDOW)
                    };
                    draw_text_in_rect(
                        store,
                        hdc,
                        line,
                        x0 + 6,
                        row_y + 1,
                        x1 - 4,
                        row_y + FONT_CELL_H + 1,
                        DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                        fg,
                        bg,
                        false,
                    );
                    row_y += FONT_CELL_H + 4;
                }
            }
        }
        DialogControlKind::ProgressBar => {
            // Optional encoded state: "\x1dpos\x1fmin\x1fmax\x1fbar_rgb\x1fbk_rgb\x1fstate"
            let (pos, min_v, max_v, bar_color, bk_color, pbst_state) =
                if let Some(enc) = ctrl.text.strip_prefix('\x1d') {
                    let mut it = enc.split('\x1f');
                    let pos = it.next().and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
                    let min_v = it.next().and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
                    let max_v = it.next().and_then(|s| s.parse::<i32>().ok()).unwrap_or(100);
                    let bar_c = it
                        .next()
                        .and_then(|s| s.parse::<u32>().ok())
                        .unwrap_or(0xFF00_0000);
                    let bk_c = it
                        .next()
                        .and_then(|s| s.parse::<u32>().ok())
                        .unwrap_or(0xFF00_0000);
                    let st = it.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(1);
                    (pos, min_v, max_v, bar_c, bk_c, st)
                } else {
                    (0, 0, 100, 0xFF00_0000, 0xFF00_0000, 1)
                };
            let bg = if bk_color == 0xFF00_0000 {
                CLR_3DLIGHT
            } else {
                bk_color & 0x00FF_FFFF
            };
            let fg = if bar_color != 0xFF00_0000 {
                bar_color & 0x00FF_FFFF
            } else {
                match pbst_state {
                    2 => 0x001C_2BC4, // PBST_ERROR: crisp red (#C42B1C)
                    3 => 0x002B_82D9, // PBST_PAUSED: warm amber (#D9822B)
                    _ => CLR_HIGHLIGHT,
                }
            };
            store.fill_rect(hdc, x0, y0, x1, y1, bg);
            draw_edge(
                store,
                hdc,
                x0,
                y0,
                x1,
                y1,
                BDR_SUNKENOUTER,
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
            let span = (i64::from(max_v) - i64::from(min_v)).max(1);
            let clamped = i64::from(pos).clamp(i64::from(min_v), i64::from(max_v));
            let inner_w = (x1 - x0 - 4).max(0);
            let fill_w = ((clamped - i64::from(min_v)) * i64::from(inner_w) / span) as i32;
            if fill_w > 0 && y1 - y0 > 4 {
                let fx0 = x0 + 2;
                let fy0 = y0 + 2;
                let fx1 = fx0 + fill_w;
                let fy1 = y1 - 2;
                store.fill_rect(hdc, fx0, fy0, fx1, fy1, fg);
                // Subtle top sheen highlight line for crisp visual depth.
                let sheen = {
                    let r = ((fg & 0xFF) + (255 - (fg & 0xFF)) / 3).min(255);
                    let g = (((fg >> 8) & 0xFF) + (255 - ((fg >> 8) & 0xFF)) / 3).min(255);
                    let b = (((fg >> 16) & 0xFF) + (255 - ((fg >> 16) & 0xFF)) / 3).min(255);
                    r | (g << 8) | (b << 16)
                };
                draw_hline(store, hdc, fx0, fx1, fy0, sheen);
                if fy1 - fy0 >= 6 {
                    draw_hline(store, hdc, fx0, fx1, fy0 + 1, sheen);
                }
            }
        }
        DialogControlKind::TrackBar => {
            // Optional encoded state: "\x1dpos\x1fmin\x1fmax\x1ftic_freq\x1fsel_start\x1fsel_end\x1fhas_sel\x1fvert"
            let (pos, min_v, max_v, tic_freq, sel_start, sel_end, has_sel, is_vert) =
                if let Some(enc) = ctrl.text.strip_prefix('\x1d') {
                    let mut it = enc.split('\x1f');
                    let pos = it.next().and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
                    let min_v = it.next().and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
                    let max_v = it.next().and_then(|s| s.parse::<i32>().ok()).unwrap_or(100);
                    let tic = it.next().and_then(|s| s.parse::<i32>().ok()).unwrap_or(1);
                    let ss = it.next().and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
                    let se = it.next().and_then(|s| s.parse::<i32>().ok()).unwrap_or(0);
                    let hs = it.next().is_some_and(|s| s == "1");
                    let iv = it.next().is_some_and(|s| s == "1");
                    (pos, min_v, max_v, tic.max(1), ss, se, hs, iv)
                } else {
                    (0, 0, 100, 10, 0, 0, false, h > w * 2)
                };
            store.fill_rect(hdc, x0, y0, x1, y1, CLR_BTNFACE);
            let span = (i64::from(max_v) - i64::from(min_v)).max(1);
            let clamped = i64::from(pos).clamp(i64::from(min_v), i64::from(max_v));
            if !is_vert {
                let pad = 9.min(w / 4);
                let track_x0 = x0 + pad;
                let track_x1 = (x1 - pad).max(track_x0 + 2);
                let track_span = (track_x1 - track_x0).max(1);
                let cy = y0 + (h / 2) - 2;
                let gy0 = (cy - 2).max(y0 + 2);
                let gy1 = (cy + 2).min(y1 - 2);
                store.fill_rect(hdc, track_x0, gy0, track_x1, gy1, CLR_3DLIGHT);
                draw_edge(
                    store,
                    hdc,
                    track_x0,
                    gy0,
                    track_x1,
                    gy1,
                    BDR_SUNKENOUTER | BDR_SUNKENINNER,
                    BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
                );
                let thumb_cx = track_x0
                    + (((clamped - i64::from(min_v)) * i64::from(track_span)) / span) as i32;
                if has_sel && sel_end > sel_start {
                    let sx0 = track_x0
                        + (((i64::from(sel_start).clamp(i64::from(min_v), i64::from(max_v))
                            - i64::from(min_v))
                            * i64::from(track_span))
                            / span) as i32;
                    let sx1 = track_x0
                        + (((i64::from(sel_end).clamp(i64::from(min_v), i64::from(max_v))
                            - i64::from(min_v))
                            * i64::from(track_span))
                            / span) as i32;
                    if sx1 > sx0 {
                        store.fill_rect(hdc, sx0, gy0 + 1, sx1, gy1 - 1, CLR_HIGHLIGHT);
                    }
                } else if thumb_cx > track_x0 + 1 {
                    store.fill_rect(hdc, track_x0 + 1, gy0 + 1, thumb_cx, gy1 - 1, CLR_HIGHLIGHT);
                }
                // Tick marks below the track groove.
                let tick_y0 = (gy1 + 4).min(y1 - 1);
                let tick_y1 = (tick_y0 + 4).min(y1 - 1);
                if tick_y1 > tick_y0 {
                    let raw_steps = (span / i64::from(tic_freq)).max(1);
                    let max_ticks = (track_span / 6).max(2) as i64;
                    let step_mul = ((raw_steps + max_ticks - 1) / max_ticks).max(1);
                    let eff_step = i64::from(tic_freq) * step_mul;
                    let mut v = i64::from(min_v);
                    while v <= i64::from(max_v) {
                        let tx = track_x0
                            + (((v - i64::from(min_v)) * i64::from(track_span)) / span) as i32;
                        draw_vline(store, hdc, tx, tick_y0, tick_y1, CLR_3DDKSHADOW);
                        v += eff_step;
                    }
                }
                // Classic raised 3D slider thumb knob.
                let tw = 11;
                let th = (h - 6).clamp(14, 20);
                let tx0 = (thumb_cx - tw / 2).clamp(x0 + 1, (x1 - tw - 1).max(x0 + 1));
                let ty0 = (cy - th / 2).clamp(y0 + 1, (y1 - th - 1).max(y0 + 1));
                let tx1 = tx0 + tw;
                let ty1 = ty0 + th;
                store.fill_rect(hdc, tx0, ty0, tx1, ty1, CLR_BTNFACE);
                draw_edge(
                    store,
                    hdc,
                    tx0,
                    ty0,
                    tx1,
                    ty1,
                    BDR_RAISEDOUTER | BDR_RAISEDINNER,
                    BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
                );
                draw_vline(store, hdc, tx0 + tw / 2, ty0 + 4, ty1 - 4, CLR_BTNSHADOW);
            } else {
                let pad = 9.min(h / 4);
                let track_y0 = y0 + pad;
                let track_y1 = (y1 - pad).max(track_y0 + 2);
                let track_span = (track_y1 - track_y0).max(1);
                let cx = x0 + (w / 2);
                let gx0 = (cx - 2).max(x0 + 2);
                let gx1 = (cx + 2).min(x1 - 2);
                store.fill_rect(hdc, gx0, track_y0, gx1, track_y1, CLR_3DLIGHT);
                draw_edge(
                    store,
                    hdc,
                    gx0,
                    track_y0,
                    gx1,
                    track_y1,
                    BDR_SUNKENOUTER | BDR_SUNKENINNER,
                    BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
                );
                let thumb_cy = track_y0
                    + (((clamped - i64::from(min_v)) * i64::from(track_span)) / span) as i32;
                let tw = (w - 6).clamp(14, 20);
                let th = 11;
                let tx0 = (cx - tw / 2).clamp(x0 + 1, (x1 - tw - 1).max(x0 + 1));
                let ty0 = (thumb_cy - th / 2).clamp(y0 + 1, (y1 - th - 1).max(y0 + 1));
                store.fill_rect(hdc, tx0, ty0, tx0 + tw, ty0 + th, CLR_BTNFACE);
                draw_edge(
                    store,
                    hdc,
                    tx0,
                    ty0,
                    tx0 + tw,
                    ty0 + th,
                    BDR_RAISEDOUTER | BDR_RAISEDINNER,
                    BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
                );
                draw_hline(
                    store,
                    hdc,
                    tx0 + 4,
                    tx0 + tw - 4,
                    ty0 + th / 2,
                    CLR_BTNSHADOW,
                );
            }
        }
        DialogControlKind::UpDown => {
            if w > h + h / 2 {
                let mid = x0 + w / 2;
                draw_frame_control(store, hdc, x0, y0, mid, y1, DFC_SCROLL, DFCS_SCROLLLEFT);
                draw_frame_control(store, hdc, mid, y0, x1, y1, DFC_SCROLL, DFCS_SCROLLRIGHT);
            } else {
                let mid = y0 + h / 2;
                draw_frame_control(store, hdc, x0, y0, x1, mid, DFC_SCROLL, DFCS_SCROLLUP);
                draw_frame_control(store, hdc, x0, mid, x1, y1, DFC_SCROLL, DFCS_SCROLLDOWN);
            }
        }
        DialogControlKind::Toolbar => {
            store.fill_rect(hdc, x0, y0, x1, y1, CLR_BTNFACE);
            draw_hline(store, hdc, x0, x1, y0, CLR_BTNHIGHLIGHT);
            draw_hline(store, hdc, x0, x1, y1 - 1, CLR_BTNSHADOW);
            let mut bx = x0 + 6;
            if h < 18 {
                return;
            }
            let btn_sz = (h - 6).clamp(14, 22);
            let by = y0 + (h - btn_sz) / 2;
            let mut idx = 0;
            while bx + btn_sz + 4 < x1 && idx < 16 {
                draw_edge(
                    store,
                    hdc,
                    bx,
                    by,
                    bx + btn_sz,
                    by + btn_sz,
                    BDR_RAISEDINNER,
                    BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
                );
                // Simple crisp geometric icon placeholder inside each toolbar slot.
                let icx = bx + btn_sz / 2;
                let icy = by + btn_sz / 2;
                match idx % 4 {
                    0 => {
                        store.fill_rect(hdc, icx - 4, icy - 5, icx + 4, icy + 5, CLR_WINDOW);
                        draw_rect_outline(
                            store,
                            hdc,
                            icx - 4,
                            icy - 5,
                            icx + 4,
                            icy + 5,
                            CLR_3DDKSHADOW,
                        );
                    }
                    1 => {
                        store.fill_rect(hdc, icx - 5, icy - 3, icx + 5, icy + 4, 0x004A_B8E8);
                        draw_rect_outline(
                            store,
                            hdc,
                            icx - 5,
                            icy - 3,
                            icx + 5,
                            icy + 4,
                            CLR_3DDKSHADOW,
                        );
                    }
                    2 => {
                        store.fill_rect(hdc, icx - 4, icy - 4, icx + 4, icy + 4, 0x00C8_7830);
                        store.fill_rect(hdc, icx - 2, icy - 4, icx + 2, icy - 1, CLR_WINDOW);
                    }
                    _ => {
                        draw_hline(store, hdc, icx - 4, icx + 4, icy - 2, CLR_3DDKSHADOW);
                        draw_hline(store, hdc, icx - 4, icx + 4, icy, CLR_3DDKSHADOW);
                        draw_hline(store, hdc, icx - 4, icx + 2, icy + 2, CLR_3DDKSHADOW);
                    }
                }
                bx += btn_sz + 4;
                if idx == 2 || idx == 5 || idx == 8 {
                    draw_vline(store, hdc, bx + 1, by + 2, by + btn_sz - 2, CLR_BTNSHADOW);
                    draw_vline(
                        store,
                        hdc,
                        bx + 2,
                        by + 2,
                        by + btn_sz - 2,
                        CLR_BTNHIGHLIGHT,
                    );
                    bx += 7;
                }
                idx += 1;
            }
        }
        DialogControlKind::StatusBar => {
            store.fill_rect(hdc, x0, y0, x1, y1, CLR_BTNFACE);
            draw_hline(store, hdc, x0, x1, y0, CLR_BTNSHADOW);
            if ctrl.text.contains('\x1f') {
                let parts: Vec<&str> = ctrl.text.split('\x1f').collect();
                let count = parts.len().max(1);
                let total_w = (x1 - x0 - 4).max(1);
                let mut cur_x = x0 + 2;
                for (i, part_raw) in parts.iter().enumerate() {
                    let (req_right, label) = if let Some((w_str, lbl)) = part_raw.split_once('=') {
                        (w_str.parse::<i32>().ok(), lbl)
                    } else {
                        (None, *part_raw)
                    };
                    let lo = (cur_x + 24).min(x1 - 2);
                    let hi = x1 - 2;
                    let seg_right = if i + 1 == count {
                        hi
                    } else if let Some(rr) = req_right {
                        if rr > 0 {
                            (x0 + rr).clamp(lo, hi)
                        } else {
                            hi
                        }
                    } else {
                        (x0 + 2 + total_w * ((i + 1) as i32) / (count as i32)).clamp(lo, hi)
                    };
                    if seg_right > cur_x + 6 {
                        draw_edge(
                            store,
                            hdc,
                            cur_x,
                            y0 + 2,
                            seg_right,
                            y1 - 2,
                            BDR_SUNKENOUTER,
                            BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
                        );
                        draw_text_in_rect(
                            store,
                            hdc,
                            label.trim_start(),
                            cur_x + 5,
                            y0 + 2,
                            seg_right - 4,
                            y1 - 2,
                            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                            CLR_WINDOWTEXT,
                            CLR_BTNFACE,
                            false,
                        );
                    }
                    cur_x = seg_right + 3;
                    if cur_x >= x1 - 4 {
                        break;
                    }
                }
            } else {
                let main_right = (x1 - 160).max(x0 + 80).min(x1 - 2);
                draw_edge(
                    store,
                    hdc,
                    x0 + 2,
                    y0 + 2,
                    main_right,
                    y1 - 2,
                    BDR_SUNKENOUTER,
                    BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
                );
                let label = if ctrl.text.is_empty() {
                    "Ready"
                } else {
                    ctrl.text.as_str()
                };
                draw_text_in_rect(
                    store,
                    hdc,
                    label,
                    x0 + 6,
                    y0 + 2,
                    main_right - 4,
                    y1 - 2,
                    DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                    CLR_WINDOWTEXT,
                    CLR_BTNFACE,
                    false,
                );
                if main_right + 6 < x1 - 2 {
                    draw_edge(
                        store,
                        hdc,
                        main_right + 4,
                        y0 + 2,
                        x1 - 2,
                        y1 - 2,
                        BDR_SUNKENOUTER,
                        BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
                    );
                }
            }
        }
        DialogControlKind::Editor => {
            store.fill_rect(hdc, x0, y0, x1, y1, CLR_WINDOW);
            draw_edge(
                store,
                hdc,
                x0,
                y0,
                x1,
                y1,
                BDR_SUNKENOUTER | BDR_SUNKENINNER,
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
            let gutter_w = 34.min((w / 5).max(16));
            store.fill_rect(hdc, x0 + 2, y0 + 2, x0 + gutter_w, y1 - 2, 0x00F4_F4F4);
            draw_vline(store, hdc, x0 + gutter_w, y0 + 2, y1 - 2, CLR_3DLIGHT);
            let line_step = FONT_CELL_H + 2;
            let max_rows = ((y1 - y0 - 8) / line_step).clamp(1, 200) as usize;
            let has_doc = !ctrl.text.is_empty() && ctrl.text != "Source" && ctrl.text != "Run";
            let lines: Vec<&str> = if has_doc {
                ctrl.text.lines().take(max_rows).collect()
            } else {
                Vec::new()
            };
            let gutter_rows = if lines.is_empty() { 1 } else { lines.len() };
            for r in 0..gutter_rows {
                let ry = y0 + 5 + r as i32 * line_step;
                let num = (r + 1).to_string();
                draw_text_in_rect(
                    store,
                    hdc,
                    &num,
                    x0 + 4,
                    ry,
                    x0 + gutter_w - 4,
                    ry + FONT_CELL_H,
                    DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                    CLR_GRAYTEXT,
                    0x00F4_F4F4,
                    false,
                );
            }
            // Active line highlight & crisp insertion caret in line 1.
            if y1 - y0 > FONT_CELL_H + 10 {
                store.fill_rect(
                    hdc,
                    x0 + gutter_w + 1,
                    y0 + 4,
                    x1 - 2,
                    y0 + 4 + line_step,
                    0x00FF_F8F0,
                );
                if lines.is_empty() {
                    draw_vline(
                        store,
                        hdc,
                        x0 + gutter_w + 6,
                        y0 + 5,
                        y0 + 5 + FONT_CELL_H,
                        CLR_BLACK,
                    );
                }
            }
            for (r, line) in lines.iter().enumerate() {
                let ry = y0 + 5 + r as i32 * line_step;
                let bg = if r == 0 { 0x00FF_F8F0 } else { CLR_WINDOW };
                let clean = line.strip_suffix('\r').unwrap_or(line);
                draw_text_in_rect(
                    store,
                    hdc,
                    clean,
                    x0 + gutter_w + 8,
                    ry,
                    x1 - 4,
                    ry + FONT_CELL_H,
                    DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                    CLR_WINDOWTEXT,
                    bg,
                    false,
                );
            }
        }
        DialogControlKind::ListBox | DialogControlKind::ListView => {
            store.fill_rect(hdc, x0, y0, x1, y1, CLR_WINDOW);
            draw_edge(
                store,
                hdc,
                x0,
                y0,
                x1,
                y1,
                BDR_SUNKENOUTER | BDR_SUNKENINNER,
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
            if ctrl.kind == DialogControlKind::ListView && ctrl.text.contains('\x1e') {
                // Report-mode encoding: header line (`cx=title\x1f...`), then `\x1e` rows (`cell\x1f...`).
                let mut sections = ctrl.text.split('\x1e');
                let hdr_line = sections.next().unwrap_or("");
                let mut col_xs: Vec<(i32, i32, &str)> = Vec::new();
                let mut cx_cur = x0 + 2;
                let max_x = x1 - 2;
                if !hdr_line.is_empty() {
                    let hdr_h = 22;
                    let hy1 = (y0 + 2 + hdr_h).min(y1 - 2);
                    store.fill_rect(hdc, x0 + 2, y0 + 2, max_x, hy1, CLR_BTNFACE);
                    draw_hline(store, hdc, x0 + 2, max_x, hy1 - 1, CLR_BTNSHADOW);
                    for col_spec in hdr_line.split('\x1f') {
                        if cx_cur >= max_x - 4 {
                            break;
                        }
                        let (cw_opt, label) = if let Some((ws, lbl)) = col_spec.split_once('=') {
                            (ws.parse::<i32>().ok(), lbl)
                        } else {
                            (None, col_spec)
                        };
                        let col_w = cw_opt.unwrap_or(100).max(28);
                        let cx_next = (cx_cur + col_w).min(max_x);
                        draw_text_in_rect(
                            store,
                            hdc,
                            label,
                            cx_cur + 5,
                            y0 + 2,
                            cx_next - 3,
                            hy1 - 1,
                            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                            CLR_WINDOWTEXT,
                            CLR_BTNFACE,
                            false,
                        );
                        draw_vline(store, hdc, cx_next - 1, y0 + 3, hy1 - 1, CLR_BTNSHADOW);
                        col_xs.push((cx_cur, cx_next, label));
                        cx_cur = cx_next;
                    }
                    let mut row_y = hy1;
                    let row_h = FONT_CELL_H + 8;
                    let alt_bg = 0x00F9_F5F2; // subtle light slate stripe (#F2F5F9 in COLORREF BGR)
                    let grid_clr = 0x00EC_E6DF; // soft gridline (#DFE6EC in COLORREF BGR)
                    for (r_idx, row_line) in sections.enumerate() {
                        if row_y + row_h > y1 - 2 {
                            break;
                        }
                        let row_bg = if r_idx % 2 == 1 { alt_bg } else { CLR_WINDOW };
                        store.fill_rect(hdc, x0 + 2, row_y, max_x, row_y + row_h, row_bg);
                        for (c_idx, cell) in row_line.split('\x1f').enumerate() {
                            if let Some(&(cl, cr, _)) = col_xs.get(c_idx) {
                                draw_text_in_rect(
                                    store,
                                    hdc,
                                    cell,
                                    cl + 5,
                                    row_y + 1,
                                    cr - 4,
                                    row_y + row_h - 1,
                                    DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                                    CLR_WINDOWTEXT,
                                    row_bg,
                                    false,
                                );
                                draw_vline(store, hdc, cr - 1, row_y, row_y + row_h, grid_clr);
                            }
                        }
                        draw_hline(store, hdc, x0 + 2, max_x, row_y + row_h - 1, grid_clr);
                        row_y += row_h;
                    }
                }
            } else if !ctrl.text.is_empty() {
                draw_text_in_rect(
                    store,
                    hdc,
                    &ctrl.text,
                    x0 + 4,
                    y0 + 4,
                    x1 - 4,
                    y1 - 4,
                    DT_LEFT | DT_NOPREFIX,
                    CLR_WINDOWTEXT,
                    CLR_WINDOW,
                    false,
                );
            }
        }
        DialogControlKind::TabControl => {
            store.fill_rect(hdc, x0, y0 + 22, x1, y1, CLR_BTNFACE);
            draw_edge(
                store,
                hdc,
                x0,
                y0 + 22,
                x1,
                y1,
                BDR_RAISEDOUTER | BDR_RAISEDINNER,
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
            if ctrl.text.contains('\x1f') {
                let mut parts = ctrl.text.split('\x1f');
                let cur_sel = parts
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0);
                let labels: Vec<&str> = parts.collect();
                let mut tx = x0 + 2;
                for (idx, label) in labels.iter().enumerate() {
                    if tx >= x1 - 4 {
                        break;
                    }
                    let tw = ((label.len() as i32) * 7 + 18).max(48).min(x1 - tx);
                    let active = idx == cur_sel;
                    let (ty0, bg) = if active {
                        (y0, CLR_WINDOW)
                    } else {
                        (y0 + 2, CLR_TAB_INACTIVE)
                    };
                    store.fill_rect(hdc, tx, ty0, tx + tw, y0 + 23, bg);
                    draw_edge(
                        store,
                        hdc,
                        tx,
                        ty0,
                        tx + tw,
                        y0 + 23,
                        BDR_RAISEDOUTER | BDR_RAISEDINNER,
                        BF_LEFT | BF_TOP | BF_RIGHT,
                    );
                    if !label.is_empty() {
                        draw_text_in_rect(
                            store,
                            hdc,
                            label,
                            tx + 4,
                            ty0 + 2,
                            tx + tw - 4,
                            y0 + 22,
                            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
                            CLR_WINDOWTEXT,
                            bg,
                            false,
                        );
                    }
                    tx += tw + 2;
                }
            } else {
                let tab_w = 80.min(w);
                store.fill_rect(hdc, x0, y0, x0 + tab_w, y0 + 23, CLR_WINDOW);
                draw_edge(
                    store,
                    hdc,
                    x0,
                    y0,
                    x0 + tab_w,
                    y0 + 23,
                    BDR_RAISEDOUTER | BDR_RAISEDINNER,
                    BF_LEFT | BF_TOP | BF_RIGHT,
                );
                if !ctrl.text.is_empty() {
                    draw_text_in_rect(
                        store,
                        hdc,
                        &ctrl.text,
                        x0 + 4,
                        y0 + 2,
                        x0 + tab_w - 4,
                        y0 + 22,
                        DT_CENTER | DT_VCENTER | DT_SINGLELINE,
                        CLR_WINDOWTEXT,
                        CLR_WINDOW,
                        false,
                    );
                }
                if x0 + tab_w + 4 < x1 {
                    store.fill_rect(
                        hdc,
                        x0 + tab_w + 2,
                        y0 + 2,
                        (x0 + tab_w + 70).min(x1),
                        y0 + 22,
                        CLR_TAB_INACTIVE,
                    );
                }
            }
        }
        DialogControlKind::ScrollBar => {
            store.fill_rect(hdc, x0, y0, x1, y1, CLR_3DLIGHT);
            if h >= w {
                let sz = w.min(18);
                draw_frame_control(store, hdc, x0, y0, x1, y0 + sz, DFC_SCROLL, DFCS_SCROLLUP);
                draw_frame_control(store, hdc, x0, y1 - sz, x1, y1, DFC_SCROLL, DFCS_SCROLLDOWN);
            } else {
                let sz = h.min(18);
                draw_frame_control(store, hdc, x0, y0, x0 + sz, y1, DFC_SCROLL, DFCS_SCROLLLEFT);
                draw_frame_control(
                    store,
                    hdc,
                    x1 - sz,
                    y0,
                    x1,
                    y1,
                    DFC_SCROLL,
                    DFCS_SCROLLRIGHT,
                );
            }
        }
        DialogControlKind::StaticEtched => {
            draw_edge(
                store,
                hdc,
                x0,
                y0,
                x1,
                y1,
                BDR_SUNKENOUTER | BDR_RAISEDINNER,
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
        }
        DialogControlKind::StaticSunken => {
            draw_edge(
                store,
                hdc,
                x0,
                y0,
                x1,
                y1,
                BDR_SUNKENOUTER,
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
            if !ctrl.text.is_empty() {
                draw_control_text(
                    store,
                    hdc,
                    &ctrl.text,
                    x0 + 3,
                    y0 + 1,
                    x1 - 3,
                    y1 - 1,
                    DT_LEFT | DT_VCENTER,
                    CLR_BTNFACE,
                    ctrl.enabled,
                );
            }
        }
        DialogControlKind::Static => {
            if !ctrl.text.is_empty() {
                draw_control_text(
                    store,
                    hdc,
                    &ctrl.text,
                    x0,
                    y0,
                    x1,
                    y1,
                    DT_LEFT,
                    CLR_BTNFACE,
                    ctrl.enabled,
                );
            }
        }
        DialogControlKind::Other => {
            draw_edge(
                store,
                hdc,
                x0,
                y0,
                x1,
                y1,
                BDR_SUNKENOUTER,
                BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
            );
            if !ctrl.text.is_empty() {
                draw_text_in_rect(
                    store,
                    hdc,
                    &ctrl.text,
                    x0 + 3,
                    y0 + 2,
                    x1 - 3,
                    y1 - 2,
                    DT_LEFT | DT_VCENTER | DT_SINGLELINE,
                    CLR_WINDOWTEXT,
                    CLR_BTNFACE,
                    false,
                );
            }
        }
    }
}

#[inline]
fn point_in_clip(x: i32, y: i32, clip: Option<[i32; 4]>) -> bool {
    match clip {
        Some([cl, ct, cr, cb]) => x >= cl && x < cr && y >= ct && y < cb,
        None => true,
    }
}

/// Writes a single pixel if inside `clip` (`[left, top, right, bottom)`).
#[inline]
pub fn set_pixel_clipped(
    store: &GdiFramebufferStore,
    hdc: usize,
    x: i32,
    y: i32,
    colorref: u32,
    clip: Option<[i32; 4]>,
) {
    if point_in_clip(x, y, clip) {
        store.set_pixel_colorref(hdc, x, y, colorref);
    }
}

/// Fills `[left..right, top..bottom)` intersected with `clip`.
#[allow(clippy::too_many_arguments)]
pub fn fill_rect_clipped(
    store: &GdiFramebufferStore,
    hdc: usize,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    colorref: u32,
    clip: Option<[i32; 4]>,
) {
    let (l, t, r, b) = match clip {
        Some([cl, ct, cr, cb]) => (left.max(cl), top.max(ct), right.min(cr), bottom.min(cb)),
        None => (left, top, right, bottom),
    };
    if r > l && b > t {
        store.fill_rect(hdc, l, t, r, b, colorref);
    }
}

/// Intersects two optional clip rectangles.
#[must_use]
pub fn intersect_clip_rects(a: Option<[i32; 4]>, b: Option<[i32; 4]>) -> Option<[i32; 4]> {
    match (a, b) {
        (Some(x), Some(y)) => Some([
            x[0].max(y[0]),
            x[1].max(y[1]),
            x[2].min(y[2]),
            x[3].min(y[3]),
        ]),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

/// Bresenham line rasterizer honoring pen thickness and optional clip rectangle.
#[allow(clippy::too_many_arguments)]
pub fn draw_line_thick(
    store: &GdiFramebufferStore,
    hdc: usize,
    mut x0: i32,
    mut y0: i32,
    x1: i32,
    y1: i32,
    colorref: u32,
    thickness: i32,
    clip: Option<[i32; 4]>,
) {
    let w = thickness.clamp(1, 32);
    let r_neg = (w - 1) / 2;
    let r_pos = w / 2;
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut steps = 0usize;
    let max_steps = 8192usize;
    loop {
        if w == 1 {
            set_pixel_clipped(store, hdc, x0, y0, colorref, clip);
        } else {
            fill_rect_clipped(
                store,
                hdc,
                x0 - r_neg,
                y0 - r_neg,
                x0 + r_pos + 1,
                y0 + r_pos + 1,
                colorref,
                clip,
            );
        }
        if (x0 == x1 && y0 == y1) || steps >= max_steps {
            break;
        }
        let e2 = err * 2;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
        steps += 1;
    }
}

/// Draws a rectangular outline honoring pen thickness and optional clip rectangle.
#[allow(clippy::too_many_arguments)]
pub fn draw_rect_with_brush_pen(
    store: &GdiFramebufferStore,
    hdc: usize,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    brush_color: Option<u32>,
    pen: Option<(u32, i32)>,
    clip: Option<[i32; 4]>,
) {
    if right <= left || bottom <= top {
        return;
    }
    if let Some(bg) = brush_color {
        fill_rect_clipped(store, hdc, left, top, right, bottom, bg, clip);
    }
    if let Some((fg, width)) = pen {
        let w = width.clamp(1, 32);
        let x1 = right - 1;
        let y1 = bottom - 1;
        draw_line_thick(store, hdc, left, top, x1, top, fg, w, clip);
        draw_line_thick(store, hdc, left, y1, x1, y1, fg, w, clip);
        draw_line_thick(store, hdc, left, top, left, y1, fg, w, clip);
        draw_line_thick(store, hdc, x1, top, x1, y1, fg, w, clip);
    }
}

/// Draws a rounded rectangle (fill + stroke) honoring brush, pen, and clip rect.
#[allow(clippy::too_many_arguments)]
pub fn draw_round_rect(
    store: &GdiFramebufferStore,
    hdc: usize,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    ellipse_w: i32,
    ellipse_h: i32,
    brush_color: Option<u32>,
    pen: Option<(u32, i32)>,
    clip: Option<[i32; 4]>,
) {
    if right <= left || bottom <= top {
        return;
    }
    let rect_w = right - left;
    let rect_h = bottom - top;
    let rx = (ellipse_w.max(0) / 2).min(rect_w / 2);
    let ry = (ellipse_h.max(0) / 2).min(rect_h / 2);
    if rx <= 0 || ry <= 0 {
        draw_rect_with_brush_pen(store, hdc, left, top, right, bottom, brush_color, pen, clip);
        return;
    }
    let inside_round = |px: i32, py: i32, inset: i32| -> bool {
        let il = left + inset;
        let it = top + inset;
        let ir = right - 1 - inset;
        let ib = bottom - 1 - inset;
        if px < il || px > ir || py < it || py > ib {
            return false;
        }
        let crx = (rx - inset).max(0) as f32;
        let cry = (ry - inset).max(0) as f32;
        if crx <= 0.5 || cry <= 0.5 {
            return true;
        }
        let dx = if (px as f32) < il as f32 + crx {
            (il as f32 + crx) - px as f32
        } else if (px as f32) > ir as f32 - crx {
            px as f32 - (ir as f32 - crx)
        } else {
            0.0
        };
        let dy = if (py as f32) < it as f32 + cry {
            (it as f32 + cry) - py as f32
        } else if (py as f32) > ib as f32 - cry {
            py as f32 - (ib as f32 - cry)
        } else {
            0.0
        };
        (dx * dx) / (crx * crx) + (dy * dy) / (cry * cry) <= 1.0
    };
    let y0 = clip.map_or(top, |c| top.max(c[1]));
    let y1 = clip.map_or(bottom, |c| bottom.min(c[3]));
    let x0 = clip.map_or(left, |c| left.max(c[0]));
    let x1 = clip.map_or(right, |c| right.min(c[2]));
    let pen_w = pen.map_or(0, |(_, w)| w.clamp(1, 32));
    for py in y0..y1 {
        for px in x0..x1 {
            if !inside_round(px, py, 0) {
                continue;
            }
            let is_border = pen.is_some() && !inside_round(px, py, pen_w);
            if is_border {
                if let Some((fg, _)) = pen {
                    store.set_pixel_colorref(hdc, px, py, fg);
                }
            } else if let Some(bg) = brush_color {
                store.set_pixel_colorref(hdc, px, py, bg);
            }
        }
    }
}

/// Draws a filled and/or stroked ellipse inside `[left..right, top..bottom)`.
#[allow(clippy::too_many_arguments)]
pub fn draw_ellipse(
    store: &GdiFramebufferStore,
    hdc: usize,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    brush_color: Option<u32>,
    pen: Option<(u32, i32)>,
    clip: Option<[i32; 4]>,
) {
    if right <= left || bottom <= top {
        return;
    }
    let rx = (right - left) as f32 * 0.5;
    let ry = (bottom - top) as f32 * 0.5;
    let cx = left as f32 + rx - 0.5;
    let cy = top as f32 + ry - 0.5;
    if rx < 0.5 || ry < 0.5 {
        return;
    }
    let pen_w = pen.map_or(0.0, |(_, w)| w.clamp(1, 32) as f32);
    let irx = (rx - pen_w).max(0.0);
    let iry = (ry - pen_w).max(0.0);
    let y0 = clip.map_or(top, |c| top.max(c[1]));
    let y1 = clip.map_or(bottom, |c| bottom.min(c[3]));
    let x0 = clip.map_or(left, |c| left.max(c[0]));
    let x1 = clip.map_or(right, |c| right.min(c[2]));
    for py in y0..y1 {
        let dy = py as f32 - cy;
        for px in x0..x1 {
            let dx = px as f32 - cx;
            let outer = (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry);
            if outer > 1.0 {
                continue;
            }
            let inner = if pen.is_some() && irx > 0.25 && iry > 0.25 {
                (dx * dx) / (irx * irx) + (dy * dy) / (iry * iry)
            } else if pen.is_some() {
                2.0
            } else {
                0.0
            };
            if pen.is_some() && inner > 1.0 {
                if let Some((fg, _)) = pen {
                    store.set_pixel_colorref(hdc, px, py, fg);
                }
            } else if let Some(bg) = brush_color {
                store.set_pixel_colorref(hdc, px, py, bg);
            }
        }
    }
}

/// Draws a polyline (connected line segments) with pen thickness and clip rectangle.
pub fn draw_polyline(
    store: &GdiFramebufferStore,
    hdc: usize,
    pts: &[(i32, i32)],
    pen: (u32, i32),
    clip: Option<[i32; 4]>,
) {
    if pts.len() < 2 {
        return;
    }
    let (fg, w) = pen;
    for pair in pts.windows(2) {
        draw_line_thick(
            store, hdc, pair[0].0, pair[0].1, pair[1].0, pair[1].1, fg, w, clip,
        );
    }
}

/// Draws a filled (even-odd scanline) and/or stroked polygon.
pub fn draw_polygon(
    store: &GdiFramebufferStore,
    hdc: usize,
    pts: &[(i32, i32)],
    brush_color: Option<u32>,
    pen: Option<(u32, i32)>,
    clip: Option<[i32; 4]>,
) {
    if pts.len() < 2 {
        return;
    }
    if let Some(bg) = brush_color {
        if pts.len() >= 3 {
            let mut min_y = i32::MAX;
            let mut max_y = i32::MIN;
            for &(_, y) in pts {
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
            if let Some([_, ct, _, cb]) = clip {
                min_y = min_y.max(ct);
                max_y = max_y.min(cb - 1);
            }
            let mut nodes = Vec::with_capacity(pts.len());
            let n = pts.len();
            for y in min_y..=max_y {
                nodes.clear();
                let yf = y as f32 + 0.5;
                let mut j = n - 1;
                for i in 0..n {
                    let (xi, yi) = (pts[i].0 as f32, pts[i].1 as f32);
                    let (xj, yj) = (pts[j].0 as f32, pts[j].1 as f32);
                    if (yi < yf && yj >= yf) || (yj < yf && yi >= yf) {
                        let x_int = xi + (yf - yi) / (yj - yi) * (xj - xi);
                        nodes.push(x_int);
                    }
                    j = i;
                }
                nodes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let mut idx = 0;
                while idx + 1 < nodes.len() {
                    let sx0 = nodes[idx].floor() as i32;
                    let sx1 = nodes[idx + 1].ceil() as i32 + 1;
                    fill_rect_clipped(store, hdc, sx0, y, sx1, y + 1, bg, clip);
                    idx += 2;
                }
            }
        }
    }
    if let Some((fg, w)) = pen {
        for i in 0..pts.len() {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            draw_line_thick(store, hdc, a.0, a.1, b.0, b.1, fg, w, clip);
        }
    }
}

/// Draws a filled and/or stroked elliptical pie wedge (`SetArcDirection` CCW/CW aware).
#[allow(clippy::too_many_arguments)]
pub fn draw_pie(
    store: &GdiFramebufferStore,
    hdc: usize,
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
    xr1: i32,
    yr1: i32,
    xr2: i32,
    yr2: i32,
    brush_color: Option<u32>,
    pen: Option<(u32, i32)>,
    clip: Option<[i32; 4]>,
) {
    if right <= left || bottom <= top {
        return;
    }
    let rx = (right - left) as f32 * 0.5;
    let ry = (bottom - top) as f32 * 0.5;
    let cx = left as f32 + rx;
    let cy = top as f32 + ry;
    if rx < 0.5 || ry < 0.5 {
        return;
    }
    let tau = std::f32::consts::TAU;
    let norm_ang = |a: f32| -> f32 {
        let mut r = a % tau;
        if r < 0.0 {
            r += tau;
        }
        r
    };
    let a1 = norm_ang((yr1 as f32 - cy).atan2(xr1 as f32 - cx));
    let a2 = norm_ang((yr2 as f32 - cy).atan2(xr2 as f32 - cx));
    let span = norm_ang(a1 - a2);
    let in_sector = |ang: f32| -> bool {
        if span <= 0.001 {
            true
        } else {
            norm_ang(a1 - ang) <= span
        }
    };
    let pen_w = pen.map_or(0.0, |(_, w)| w.clamp(1, 32) as f32);
    let irx = (rx - pen_w).max(0.0);
    let iry = (ry - pen_w).max(0.0);
    let y0 = clip.map_or(top, |c| top.max(c[1]));
    let y1 = clip.map_or(bottom, |c| bottom.min(c[3]));
    let x0 = clip.map_or(left, |c| left.max(c[0]));
    let x1 = clip.map_or(right, |c| right.min(c[2]));
    for py in y0..y1 {
        let dy = py as f32 + 0.5 - cy;
        for px in x0..x1 {
            let dx = px as f32 + 0.5 - cx;
            let outer = (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry);
            if outer > 1.0 {
                continue;
            }
            let ang = norm_ang(dy.atan2(dx));
            if !in_sector(ang) {
                continue;
            }
            let inner = if pen.is_some() && irx > 0.25 && iry > 0.25 {
                (dx * dx) / (irx * irx) + (dy * dy) / (iry * iry)
            } else if pen.is_some() {
                2.0
            } else {
                0.0
            };
            if pen.is_some() && inner > 1.0 {
                if let Some((fg, _)) = pen {
                    store.set_pixel_colorref(hdc, px, py, fg);
                }
            } else if let Some(bg) = brush_color {
                store.set_pixel_colorref(hdc, px, py, bg);
            }
        }
    }
    if let (Some((fg, w)), Some(_)) = (pen, brush_color) {
        let p1x = (cx + rx * a1.cos()).round() as i32;
        let p1y = (cy + ry * a1.sin()).round() as i32;
        let p2x = (cx + rx * a2.cos()).round() as i32;
        let p2y = (cy + ry * a2.sin()).round() as i32;
        draw_line_thick(store, hdc, cx as i32, cy as i32, p1x, p1y, fg, w, clip);
        draw_line_thick(store, hdc, cx as i32, cy as i32, p2x, p2y, fg, w, clip);
    }
}

/// Flattens and strokes one or more cubic Bezier segments (`cpt = 1 + 3*n`).
pub fn draw_poly_bezier(
    store: &GdiFramebufferStore,
    hdc: usize,
    pts: &[(i32, i32)],
    pen: (u32, i32),
    clip: Option<[i32; 4]>,
) {
    if pts.len() < 4 || (pts.len() - 1) % 3 != 0 {
        return;
    }
    let (fg, w) = pen;
    let steps = 16usize;
    let mut i = 0;
    while i + 3 < pts.len() {
        let (x0, y0) = (pts[i].0 as f32, pts[i].1 as f32);
        let (x1, y1) = (pts[i + 1].0 as f32, pts[i + 1].1 as f32);
        let (x2, y2) = (pts[i + 2].0 as f32, pts[i + 2].1 as f32);
        let (x3, y3) = (pts[i + 3].0 as f32, pts[i + 3].1 as f32);
        let mut prev_x = pts[i].0;
        let mut prev_y = pts[i].1;
        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let u = 1.0 - t;
            let b0 = u * u * u;
            let b1 = 3.0 * u * u * t;
            let b2 = 3.0 * u * t * t;
            let b3 = t * t * t;
            let nx = (b0 * x0 + b1 * x1 + b2 * x2 + b3 * x3).round() as i32;
            let ny = (b0 * y0 + b1 * y1 + b2 * y2 + b3 * y3).round() as i32;
            draw_line_thick(store, hdc, prev_x, prev_y, nx, ny, fg, w, clip);
            prev_x = nx;
            prev_y = ny;
        }
        i += 3;
    }
}

/// Vertex color entry matching Win32 `TRIVERTEX` (8-bit channels).
#[derive(Debug, Clone, Copy)]
pub struct GradientVertex {
    pub x: i32,
    pub y: i32,
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

/// Fills a Gouraud-shaded gradient triangle honoring optional clip rectangle.
pub fn fill_gradient_triangle(
    store: &GdiFramebufferStore,
    hdc: usize,
    v0: GradientVertex,
    v1: GradientVertex,
    v2: GradientVertex,
    clip: Option<[i32; 4]>,
) {
    let min_x = v0.x.min(v1.x).min(v2.x);
    let max_x = v0.x.max(v1.x).max(v2.x);
    let min_y = v0.y.min(v1.y).min(v2.y);
    let max_y = v0.y.max(v1.y).max(v2.y);
    let (x0, y0, x1, y1) = match clip {
        Some([cl, ct, cr, cb]) => (
            min_x.max(cl),
            min_y.max(ct),
            max_x.min(cr - 1),
            max_y.min(cb - 1),
        ),
        None => (min_x, min_y, max_x, max_y),
    };
    let denom = ((v1.y - v2.y) * (v0.x - v2.x) + (v2.x - v1.x) * (v0.y - v2.y)) as f32;
    if denom.abs() < 1e-5 {
        return;
    }
    let inv = 1.0 / denom;
    for py in y0..=y1 {
        for px in x0..=x1 {
            let w0 = ((v1.y - v2.y) * (px - v2.x) + (v2.x - v1.x) * (py - v2.y)) as f32 * inv;
            let w1 = ((v2.y - v0.y) * (px - v2.x) + (v0.x - v2.x) * (py - v2.y)) as f32 * inv;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -0.001 && w1 >= -0.001 && w2 >= -0.001 {
                let r = (w0 * v0.r as f32 + w1 * v1.r as f32 + w2 * v2.r as f32).clamp(0.0, 255.0)
                    as u32;
                let g = (w0 * v0.g as f32 + w1 * v1.g as f32 + w2 * v2.g as f32).clamp(0.0, 255.0)
                    as u32;
                let b = (w0 * v0.b as f32 + w1 * v1.b as f32 + w2 * v2.b as f32).clamp(0.0, 255.0)
                    as u32;
                let colorref = r | (g << 8) | (b << 16);
                store.set_pixel_colorref(hdc, px, py, colorref);
            }
        }
    }
}

/// Fills an axis-aligned linear gradient rectangle (`horizontal` = `GRADIENT_FILL_RECT_H`).
pub fn fill_gradient_rect(
    store: &GdiFramebufferStore,
    hdc: usize,
    v0: GradientVertex,
    v1: GradientVertex,
    horizontal: bool,
    clip: Option<[i32; 4]>,
) {
    let left = v0.x.min(v1.x);
    let right = v0.x.max(v1.x);
    let top = v0.y.min(v1.y);
    let bottom = v0.y.max(v1.y);
    let (x0, y0, x1, y1) = match clip {
        Some([cl, ct, cr, cb]) => (left.max(cl), top.max(ct), right.min(cr), bottom.min(cb)),
        None => (left, top, right, bottom),
    };
    let span = if horizontal {
        (right - left).max(1) as f32
    } else {
        (bottom - top).max(1) as f32
    };
    for py in y0..y1 {
        let ty = if horizontal {
            0.0
        } else {
            (py - top) as f32 / span
        };
        for px in x0..x1 {
            let t = if horizontal {
                (px - left) as f32 / span
            } else {
                ty
            };
            let r = (v0.r as f32 + (v1.r as f32 - v0.r as f32) * t).clamp(0.0, 255.0) as u32;
            let g = (v0.g as f32 + (v1.g as f32 - v0.g as f32) * t).clamp(0.0, 255.0) as u32;
            let b = (v0.b as f32 + (v1.b as f32 - v0.b as f32) * t).clamp(0.0, 255.0) as u32;
            store.set_pixel_colorref(hdc, px, py, r | (g << 8) | (b << 16));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::gdi_framebuffer::encode_png_rgb_from_xrgb;

    #[test]
    fn strip_mnemonic_tracks_underline_and_escapes_double_amp() {
        let (clean, idx) = strip_mnemonic_prefix("&Open && Save", false);
        assert_eq!(clean, "Open & Save");
        assert_eq!(idx, Some(0));
        let (raw, raw_idx) = strip_mnemonic_prefix("&Open", true);
        assert_eq!(raw, "&Open");
        assert_eq!(raw_idx, None);
    }

    #[test]
    fn render_dialog_auto_sizes_and_respects_visibility() {
        let store = GdiFramebufferStore::global();
        let hdc = 0x7777_0378usize;
        store.clear_dc(hdc);
        let controls = vec![
            DialogPaintControl {
                id: 1,
                kind: DialogControlKind::DefPushButton,
                text: "&OK".to_owned(),
                x: 20,
                y: 220, // Extends past declared client_h=120 to verify auto-grow
                w: 80,
                h: 26,
                checked: false,
                visible: true,
                enabled: true,
                multiline: false,
            },
            DialogPaintControl {
                id: 2,
                kind: DialogControlKind::Edit,
                text: "Hidden control".to_owned(),
                x: 20,
                y: 600,
                w: 80,
                h: 24,
                checked: false,
                visible: false,
                enabled: true,
                multiline: false,
            },
            DialogPaintControl {
                id: 3,
                kind: DialogControlKind::TreeView,
                text: "Session\nLogging\nTerminal".to_owned(),
                x: 10,
                y: 10,
                w: 140,
                h: 120,
                checked: false,
                visible: true,
                enabled: true,
                multiline: false,
            },
        ];
        render_win32_dialog_surface(store, hdc, "Test Dialog", 240, 120, &controls);
        let (w, h, px) = store.snapshot(hdc).expect("dialog surface exists");
        assert_eq!(w, 240 + DIALOG_FRAME_BORDER as u32 * 2);
        // Should expand to fit OK button (220 + 26 + 12 = 258 client height), NOT hidden control at y=600.
        assert_eq!(
            h,
            258 + DIALOG_CAPTION_HEIGHT as u32 + DIALOG_FRAME_BORDER as u32 * 2
        );
        let png = encode_png_rgb_from_xrgb(w, h, &px);
        assert!(png.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));
        store.clear_dc(hdc);
    }

    #[test]
    fn draw_primitives_produce_non_uniform_pixels() {
        let store = GdiFramebufferStore::global();
        let hdc = 0x7777_0379usize;
        store.clear_dc(hdc);
        store.fill_rect(hdc, 0, 0, 120, 60, CLR_BTNFACE);
        draw_edge(
            store,
            hdc,
            4,
            4,
            116,
            56,
            BDR_RAISEDOUTER | BDR_RAISEDINNER,
            BF_LEFT | BF_TOP | BF_RIGHT | BF_BOTTOM,
        );
        draw_frame_control(
            store,
            hdc,
            10,
            12,
            24,
            26,
            DFC_BUTTON,
            DFCS_BUTTONCHECK | DFCS_CHECKED,
        );
        draw_text_in_rect(
            store,
            hdc,
            "PuTTY OK",
            30,
            12,
            110,
            28,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
            CLR_WINDOWTEXT,
            CLR_BTNFACE,
            false,
        );
        let (_, _, px) = store.snapshot(hdc).expect("surface exists");
        let first = px[0];
        assert!(px.iter().any(|&p| p != first));
        store.clear_dc(hdc);
    }

    #[test]
    fn toplevel_z_order_keeps_editor_above_later_sibling_and_draws_multiline_text() {
        let store = GdiFramebufferStore::global();
        let hdc = 0x7777_0413usize;
        store.clear_dc(hdc);
        // Earlier sibling (index 0) sits above later sibling (index 1) in Win32 Z-order.
        let controls = [
            DialogPaintControl {
                id: 100,
                kind: DialogControlKind::Editor,
                text: "First line\nSecond line".to_string(),
                x: 0,
                y: 0,
                w: 320,
                h: 200,
                checked: false,
                visible: true,
                enabled: true,
                multiline: true,
            },
            DialogPaintControl {
                id: 101,
                kind: DialogControlKind::ListView,
                text: String::new(),
                x: 0,
                y: 0,
                w: 320,
                h: 200,
                checked: false,
                visible: true,
                enabled: true,
                multiline: false,
            },
        ];
        render_win32_toplevel_surface(store, hdc, "Editor Test", &[], 320, 200, &controls);
        let (w, h, px) = store.snapshot(hdc).expect("toplevel surface exists");
        assert!(w >= 320 && h >= 200);
        let client_y0 = (DIALOG_FRAME_BORDER + DIALOG_CAPTION_HEIGHT) as usize;
        let client_x0 = DIALOG_FRAME_BORDER as usize;
        // Count dark text pixels inside the editor area (line 1 & line 2).
        let mut dark_px = 0usize;
        for y in (client_y0 + 4)..(client_y0 + 60) {
            for x in (client_x0 + 38)..(client_x0 + 220) {
                let p = px[y * w as usize + x];
                if (p & 0x00FF_FFFF) == CLR_WINDOWTEXT {
                    dark_px += 1;
                }
            }
        }
        assert!(
            dark_px > 20,
            "expected editor text pixels above overlapping sibling, got {dark_px}"
        );
        store.clear_dc(hdc);
    }

    #[test]
    fn gdi_primitives_and_dc_state_roundtrip_render_clipped_pixels() {
        let store = GdiFramebufferStore::global();
        let mem_dc = 0x7777_0416usize;
        let win_dc = 0x7777_0417usize;
        store.clear_dc(mem_dc);
        store.clear_dc(win_dc);

        // Save/restore DC clip and brush/pen colors.
        crate::win64_os_ext::godot_batch4::set_dc_clip_rect(mem_dc, None);
        crate::win64_os_ext::godot_batch4::set_dc_brush_color(mem_dc, 0x0010_80E0);
        crate::win64_os_ext::godot_batch4::set_dc_pen_color(mem_dc, 0x00FF_FFFF);
        let depth = crate::win64_os_ext::godot_batch4::save_dc_state(mem_dc);
        assert!(depth >= 1);
        crate::win64_os_ext::godot_batch4::intersect_dc_clip_rect(mem_dc, 0, 0, 64, 64);
        assert_eq!(
            crate::win64_os_ext::godot_batch4::lookup_dc_clip_rect(mem_dc),
            Some([0, 0, 64, 64])
        );
        assert!(crate::win64_os_ext::godot_batch4::restore_dc_state(
            mem_dc, depth
        ));
        assert_eq!(
            crate::win64_os_ext::godot_batch4::lookup_dc_clip_rect(mem_dc),
            None
        );

        let clip = Some([4, 4, 120, 120]);
        draw_round_rect(
            store,
            mem_dc,
            10,
            10,
            70,
            50,
            12,
            12,
            Some(0x0020_8040),
            Some((0x00FF_FFFF, 2)),
            clip,
        );
        draw_ellipse(
            store,
            mem_dc,
            40,
            40,
            90,
            90,
            Some(0x00E0_6020),
            Some((0x00FF_FFFF, 1)),
            clip,
        );
        draw_polygon(
            store,
            mem_dc,
            &[(15, 70), (50, 70), (32, 105)],
            Some(0x0030_50D0),
            Some((0x00FF_FFFF, 1)),
            clip,
        );
        draw_poly_bezier(
            store,
            mem_dc,
            &[(10, 110), (40, 80), (80, 120), (110, 95)],
            (0x0000_FF00, 2),
            clip,
        );
        fill_gradient_rect(
            store,
            mem_dc,
            GradientVertex {
                x: 80,
                y: 10,
                r: 255,
                g: 0,
                b: 0,
            },
            GradientVertex {
                x: 118,
                y: 36,
                r: 0,
                g: 0,
                b: 255,
            },
            true,
            clip,
        );
        assert!(store.blit_hdc_to_hdc(win_dc, 0, 0, 128, 128, mem_dc, 0, 0));
        let (_, _, px) = store.snapshot(win_dc).expect("window surface exists");
        assert!(
            px.iter().any(|&p| (p & 0x00FF_FFFF) != 0),
            "expected non-zero blitted pixels"
        );
        // Clip excluded (0, 0).
        assert_eq!(px[0] & 0x00FF_FFFF, 0);
        store.clear_dc(mem_dc);
        store.clear_dc(win_dc);
    }

    #[test]
    fn datetime_picker_and_multi_tab_strip_render() {
        assert_eq!(
            DialogControlKind::classify("SysDateTimePick32", 0),
            DialogControlKind::ComboBox
        );
        let store = GdiFramebufferStore::global();
        let hdc = 0x77_0091_usize;
        store.clear_dc(hdc);
        let controls = [DialogPaintControl {
            id: 1,
            kind: DialogControlKind::TabControl,
            text: "0\x1fBasic Controls\x1fNumbers and Lists\x1fData Choosers".to_owned(),
            x: 8,
            y: 8,
            w: 380,
            h: 160,
            checked: false,
            visible: true,
            enabled: true,
            multiline: false,
        }];
        render_win32_toplevel_surface(store, hdc, "Tabs", &[], 400, 200, &controls);
        let (w, h, px) = store.snapshot(hdc).expect("tab surface");
        assert!(w >= 400 && h >= 200);
        assert!(px.iter().any(|&p| (p & 0x00FF_FFFF) == 0x00FFFFFF));
        store.clear_dc(hdc);
    }

    #[test]
    fn listview_report_and_multipart_statusbar_render() {
        let store = GdiFramebufferStore::global();
        let hdc = 0x77_0092_usize;
        store.clear_dc(hdc);
        let controls = [
            DialogPaintControl {
                id: 1,
                kind: DialogControlKind::ListView,
                text: "120=Name\x1f80=Lang\x1eSQLite\x1fC\x1eRaylib\x1fC".to_owned(),
                x: 8,
                y: 8,
                w: 300,
                h: 120,
                checked: false,
                visible: true,
                enabled: true,
                multiline: false,
            },
            DialogPaintControl {
                id: 2,
                kind: DialogControlKind::StatusBar,
                text: "120=Part A\x1f240=Part B\x1f390=Part C\x1f-1=Tail".to_owned(),
                x: 0,
                y: 160,
                w: 400,
                h: 22,
                checked: false,
                visible: true,
                enabled: true,
                multiline: false,
            },
        ];
        render_win32_toplevel_surface(store, hdc, "DB", &[], 400, 182, &controls);
        let (w, h, px) = store.snapshot(hdc).expect("listview surface");
        assert!(w >= 400 && h >= 182);
        // Header/row region contains both white window pixels and dark text pixels.
        assert!(px.iter().any(|&p| (p & 0x00FF_FFFF) == 0x00FFFFFF));
        assert!(px.iter().any(|&p| (p & 0x00FF_FFFF) == 0x0000_0000));
        store.clear_dc(hdc);
    }

    #[test]
    fn strip_mnemonic_preserves_ampersand_before_space_and_end() {
        assert_eq!(
            strip_mnemonic_prefix("Volume & Dynamics", false),
            ("Volume & Dynamics".to_owned(), None)
        );
        assert_eq!(
            strip_mnemonic_prefix("Save &", false),
            ("Save &".to_owned(), None)
        );
        assert_eq!(
            strip_mnemonic_prefix("&File", false),
            ("File".to_owned(), Some(0))
        );
        assert_eq!(
            strip_mnemonic_prefix("A&&B", false),
            ("A&B".to_owned(), None)
        );
    }

    #[test]
    fn trackbar_progressbar_and_updown_render() {
        assert_eq!(
            DialogControlKind::classify("msctls_trackbar32", 0),
            DialogControlKind::TrackBar
        );
        assert_eq!(
            DialogControlKind::classify("msctls_updown32", 0),
            DialogControlKind::UpDown
        );
        let store = GdiFramebufferStore::global();
        let hdc = 0x77_0093_usize;
        store.clear_dc(hdc);
        let controls = [
            DialogPaintControl {
                id: 1,
                kind: DialogControlKind::TrackBar,
                text: "\x1d50\x1f0\x1f100\x1f10\x1f20\x1f80\x1f1\x1f0".to_owned(),
                x: 10,
                y: 10,
                w: 220,
                h: 34,
                checked: false,
                visible: true,
                enabled: true,
                multiline: false,
            },
            DialogPaintControl {
                id: 2,
                kind: DialogControlKind::ProgressBar,
                text: "\x1d75\x1f0\x1f100\x1f4278190080\x1f4278190080\x1f1".to_owned(),
                x: 10,
                y: 52,
                w: 220,
                h: 20,
                checked: false,
                visible: true,
                enabled: true,
                multiline: false,
            },
            DialogPaintControl {
                id: 3,
                kind: DialogControlKind::ProgressBar,
                text: "\x1d60\x1f0\x1f100\x1f4278190080\x1f4278190080\x1f3".to_owned(),
                x: 10,
                y: 80,
                w: 220,
                h: 20,
                checked: false,
                visible: true,
                enabled: true,
                multiline: false,
            },
            DialogPaintControl {
                id: 4,
                kind: DialogControlKind::ProgressBar,
                text: "\x1d90\x1f0\x1f100\x1f4278190080\x1f4278190080\x1f2".to_owned(),
                x: 10,
                y: 108,
                w: 220,
                h: 20,
                checked: false,
                visible: true,
                enabled: true,
                multiline: false,
            },
            DialogPaintControl {
                id: 5,
                kind: DialogControlKind::UpDown,
                text: String::new(),
                x: 240,
                y: 10,
                w: 18,
                h: 24,
                checked: false,
                visible: true,
                enabled: true,
                multiline: false,
            },
        ];
        render_win32_toplevel_surface(store, hdc, "Rich", &[], 280, 150, &controls);
        let (_w, _h, px) = store.snapshot(hdc).expect("rich surface");
        // Verify Normal (blue #0078D4), Paused (amber #D9822B), and Error (red #C42B1C) bars painted.
        // Note: GdiFramebufferStore stores pixels as BGRA/XRGB (`0x00RR_GGBB`).
        assert!(px.iter().any(|&p| (p & 0x00FF_FFFF) == 0x0000_78D4));
        assert!(px.iter().any(|&p| (p & 0x00FF_FFFF) == 0x00D9_822B));
        assert!(px.iter().any(|&p| (p & 0x00FF_FFFF) == 0x00C4_2B1C));
        store.clear_dc(hdc);
    }

    #[test]
    fn entry510_disabled_dialog_controls_render_grayed() {
        let store = GdiFramebufferStore::global();
        let hdc_en = 0x77_0094_usize;
        let hdc_dis = 0x77_0095_usize;
        store.clear_dc(hdc_en);
        store.clear_dc(hdc_dis);
        let mk = |enabled: bool| {
            [
                DialogPaintControl {
                    id: 1,
                    kind: DialogControlKind::PushButton,
                    text: "Save key".to_owned(),
                    x: 10,
                    y: 10,
                    w: 110,
                    h: 26,
                    checked: false,
                    visible: true,
                    enabled,
                    multiline: false,
                },
                DialogPaintControl {
                    id: 2,
                    kind: DialogControlKind::ComboBox,
                    text: "Telnet".to_owned(),
                    x: 10,
                    y: 44,
                    w: 110,
                    h: 22,
                    checked: false,
                    visible: true,
                    enabled,
                    multiline: false,
                },
            ]
        };
        render_win32_dialog_surface(store, hdc_en, "En", 140, 80, &mk(true));
        render_win32_dialog_surface(store, hdc_dis, "Dis", 140, 80, &mk(false));
        let (_, _, px_en) = store.snapshot(hdc_en).expect("enabled dialog");
        let (_, _, px_dis) = store.snapshot(hdc_dis).expect("disabled dialog");
        assert_ne!(px_en, px_dis);
        // Disabled combo box should use CLR_BTNFACE (0xF0F0F0) and CLR_GRAYTEXT (0x6D6D6D).
        assert!(px_dis.iter().any(|&p| (p & 0x00FF_FFFF) == 0x006D_6D6D));
        assert!(px_en.iter().any(|&p| (p & 0x00FF_FFFF) == 0x001E_1E1E));
        store.clear_dc(hdc_en);
        store.clear_dc(hdc_dis);
    }

    #[test]
    fn toplevel_menu_bar_renders_labels_and_skips_when_empty() {
        let _global_lock = crate::win64_os_ext::lock_global_os_ext_for_test();
        let store = GdiFramebufferStore::global();
        let hdc_with = 0x5620_2001usize;
        let hdc_without = 0x5620_2002usize;
        let os = crate::win64_os_ext::default_os_ext();
        let h_menu = os.godot_user32_final_a_m.create_popup_menu();
        assert!(!h_menu.is_null());
        for label in ["&File", "&View", "&Help"] {
            let mut wide: Vec<u16> = label.encode_utf16().chain(std::iter::once(0)).collect();
            let info = crate::win64_os_ext::godot_user32_final_a_m::MenuItemInfoW {
                f_mask: crate::win64_os_ext::godot_user32_final_a_m::MIIM_FTYPE
                    | crate::win64_os_ext::godot_user32_final_a_m::MIIM_STRING,
                f_type: crate::win64_os_ext::godot_user32_final_a_m::MFT_STRING,
                dw_type_data: wide.as_mut_ptr(),
                ..Default::default()
            };
            let ok = unsafe {
                os.godot_user32_final_a_m
                    .insert_menu_item_w(h_menu, u32::MAX, 1, &info)
            };
            assert_eq!(ok, 1);
        }
        let items = os.godot_user32_final_a_m.menu_item_texts(h_menu as usize);
        assert_eq!(items, vec!["&File", "&View", "&Help"]);

        render_win32_toplevel_surface_with_bg(
            store,
            hdc_with,
            "Menu Test",
            &items,
            260,
            160,
            &[],
            None,
        );
        render_win32_toplevel_surface_with_bg(
            store,
            hdc_without,
            "No Menu",
            &[],
            260,
            160,
            &[],
            None,
        );
        let (w_with, h_with, px_with) = store.snapshot(hdc_with).expect("with menu");
        let (w_no, h_no, _px_no) = store.snapshot(hdc_without).expect("without menu");
        assert_eq!(w_with, w_no);
        assert_eq!(h_with, h_no + MENU_BAR_HEIGHT as u32);

        let menu_y0 = (DIALOG_FRAME_BORDER + DIALOG_CAPTION_HEIGHT) as usize;
        let menu_y1 = menu_y0 + (MENU_BAR_HEIGHT - 1) as usize;
        let bg_rgb =
            crate::win64_os_ext::gdi_framebuffer::colorref_to_xrgb(CLR_BTNFACE) & 0x00FF_FFFF;
        let mut non_bg_in_strip = 0usize;
        for y in menu_y0..menu_y1 {
            for x in
                (DIALOG_FRAME_BORDER as usize)..(w_with as usize - DIALOG_FRAME_BORDER as usize)
            {
                if (px_with[y * w_with as usize + x] & 0x00FF_FFFF) != bg_rgb {
                    non_bg_in_strip += 1;
                }
            }
        }
        assert!(
            non_bg_in_strip > 40,
            "expected menu bar glyph pixels, got {non_bg_in_strip}"
        );
        store.clear_dc(hdc_with);
        store.clear_dc(hdc_without);
    }
}
