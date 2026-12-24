//! Pure-Rust WebP decoder (`VP8L` lossless RFC 9649, `VP8 ` lossy RFC 6386,
//! and `ALPH` alpha plane) for WIC (`windowscodecs.dll`).
//!
//! Zero external crates: uses Rust `std` plus shared helpers from `wic_com`.
//!
//! Written strictly from the public WebP Container Specification, RFC 9649
//! (WebP Lossless Bitstream Specification), and RFC 6386 (VP8 Data Format and
//! Decoding Guide).
//!
//! Supports:
//! - Simple `VP8L` lossless WebP files.
//! - Simple `VP8 ` lossy keyframe WebP files (RFC 6386 via `wic_webp_vp8`).
//! - Extended `VP8X` containers (with `ALPH` alpha channel, safely skipping
//!   `ICCP`, `EXIF`, and `XMP ` metadata chunks).
//! - Animated `ANIM` + `ANMF` multi-frame lossless and lossy WebP files
//!   (including per-frame `ALPH`, compositing frame rectangles honoring
//!   `frame_x * 2`, `frame_y * 2`, alpha blending vs. overwrite, and
//!   dispose-to-background flags, capped at 64 frames).
//! - Full RFC 9649 `VP8L` bitstream:
//!   - Predictor transform (all 14 modes `0..=13`)
//!   - Cross-color transform (`green_to_red`, `green_to_blue`, `red_to_blue`)
//!   - Subtract-green transform
//!   - Color-indexing (palette) transform with delta decoding and 1/2/4/8 bpp packing
//!   - Color cache (`color_cache_bits` 1..=11)
//!   - Canonical prefix (Huffman) trees (simple 1/2-symbol and normal with RLE 16/17/18)
//!   - Meta-prefix (entropy image) multi-group coding
//!   - Spatially coded LZ77 back-references with RFC 9649 2D distance map
//! - `ALPH` chunk decompression (raw method 0 and VP8L-compressed method 1)
//!   and inverse filtering (none, horizontal, vertical, gradient).

#[path = "wic_webp_vp8.rs"]
mod wic_webp_vp8;

use crate::d3d12_com::E_OUTOFMEMORY;
use crate::wic_com::{
    validate_image_dims, DecodedImage, WicPixelFormat, GUID_CONTAINER_FORMAT_WEBP,
    WIC_MAX_DECODED_BYTES, WIC_MAX_INPUT_BYTES, WINCODEC_ERR_BADHEADER, WINCODEC_ERR_BADIMAGE,
};

/// Maximum number of frames accepted from an animated WebP stream.
pub const WEBP_MAX_FRAMES: usize = 64;
/// Maximum number of RIFF chunks or ANMF sub-chunks processed per WebP stream.
const MAX_WEBP_CHUNKS: usize = 1024;

const VP8L_SIGNATURE: u8 = 0x2F;
const MAX_HUFFMAN_BITS: usize = 15;
const PRIMARY_BITS: usize = 8;
const PRIMARY_SIZE: usize = 1 << PRIMARY_BITS;
const PRIMARY_MASK: u32 = (PRIMARY_SIZE - 1) as u32;
const NUM_LITERAL_CODES: usize = 256;
const NUM_LENGTH_CODES: usize = 24;
const NUM_DISTANCE_CODES: usize = 40;
const NUM_CODE_LENGTH_CODES: usize = 19;
const MAX_TRANSFORM_COUNT: usize = 4;
const MAX_HUFFMAN_GROUPS: usize = 4_096;
const COLOR_CACHE_HASH_MUL: u32 = 0x1E35_A7BD;

const CODE_LENGTH_CODE_ORDER: [usize; NUM_CODE_LENGTH_CODES] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];

/// RFC 9649 Table 1: 120-entry 2D `(xi, yi)` distance map for LZ77 spatial copies.
const DISTANCE_MAP: [(i8, i8); 120] = [
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (0, 2),
    (2, 0),
    (1, 2),
    (-1, 2),
    (2, 1),
    (-2, 1),
    (2, 2),
    (-2, 2),
    (0, 3),
    (3, 0),
    (1, 3),
    (-1, 3),
    (3, 1),
    (-3, 1),
    (2, 3),
    (-2, 3),
    (3, 2),
    (-3, 2),
    (0, 4),
    (4, 0),
    (1, 4),
    (-1, 4),
    (4, 1),
    (-4, 1),
    (3, 3),
    (-3, 3),
    (2, 4),
    (-2, 4),
    (4, 2),
    (-4, 2),
    (0, 5),
    (3, 4),
    (-3, 4),
    (4, 3),
    (-4, 3),
    (5, 0),
    (1, 5),
    (-1, 5),
    (5, 1),
    (-5, 1),
    (2, 5),
    (-2, 5),
    (5, 2),
    (-5, 2),
    (4, 4),
    (-4, 4),
    (3, 5),
    (-3, 5),
    (5, 3),
    (-5, 3),
    (0, 6),
    (6, 0),
    (1, 6),
    (-1, 6),
    (6, 1),
    (-6, 1),
    (2, 6),
    (-2, 6),
    (6, 2),
    (-6, 2),
    (4, 5),
    (-4, 5),
    (5, 4),
    (-5, 4),
    (3, 6),
    (-3, 6),
    (6, 3),
    (-6, 3),
    (0, 7),
    (7, 0),
    (1, 7),
    (-1, 7),
    (5, 5),
    (-5, 5),
    (7, 1),
    (-7, 1),
    (4, 6),
    (-4, 6),
    (6, 4),
    (-6, 4),
    (2, 7),
    (-2, 7),
    (7, 2),
    (-7, 2),
    (3, 7),
    (-3, 7),
    (7, 3),
    (-7, 3),
    (5, 6),
    (-5, 6),
    (6, 5),
    (-6, 5),
    (8, 0),
    (4, 7),
    (-4, 7),
    (7, 4),
    (-7, 4),
    (8, 1),
    (8, 2),
    (6, 6),
    (-6, 6),
    (8, 3),
    (5, 7),
    (-5, 7),
    (7, 5),
    (-7, 5),
    (8, 4),
    (6, 7),
    (-6, 7),
    (7, 6),
    (-7, 6),
    (8, 5),
    (7, 7),
    (-7, 7),
    (8, 6),
    (8, 7),
];

/// Fast signature probe for WebP (`RIFF....WEBP`) streams.
#[must_use]
pub(crate) fn is_webp(data: &[u8]) -> bool {
    data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WEBP"
}

#[inline]
fn read_le_u24(data: &[u8], off: usize) -> Result<u32, i32> {
    let end = off.checked_add(3).ok_or(WINCODEC_ERR_BADHEADER)?;
    let b = data.get(off..end).ok_or(WINCODEC_ERR_BADHEADER)?;
    Ok(u32::from(b[0]) | (u32::from(b[1]) << 8) | (u32::from(b[2]) << 16))
}

#[inline]
fn read_le_u32(data: &[u8], off: usize) -> Result<u32, i32> {
    let end = off.checked_add(4).ok_or(WINCODEC_ERR_BADHEADER)?;
    let b = data.get(off..end).ok_or(WINCODEC_ERR_BADHEADER)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn div_round_up(val: usize, shift: u32) -> usize {
    if shift >= usize::BITS {
        return usize::from(val > 0);
    }
    let step = 1usize << shift;
    val.saturating_add(step - 1) >> shift
}

#[inline]
fn pixel_count_checked(width: usize, height: usize) -> Result<usize, i32> {
    let count = width.checked_mul(height).ok_or(E_OUTOFMEMORY)?;
    let bytes = count.checked_mul(4).ok_or(E_OUTOFMEMORY)?;
    if bytes > WIC_MAX_DECODED_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    Ok(count)
}

// ---- LSB-first Bit Reader ----

struct Vp8lBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bits: u64,
    bit_count: u32,
}

impl<'a> Vp8lBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bits: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn remaining_bits(&self) -> usize {
        self.data
            .len()
            .saturating_sub(self.pos)
            .saturating_mul(8)
            .saturating_add(self.bit_count as usize)
    }

    #[inline]
    fn fill(&mut self) {
        while self.bit_count <= 56 && self.pos < self.data.len() {
            self.bits |= u64::from(self.data[self.pos]) << self.bit_count;
            self.pos += 1;
            self.bit_count += 8;
        }
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32, i32> {
        self.read_bits(1)
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, i32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        if self.bit_count < n {
            self.fill();
            if self.bit_count < n {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
        }
        let mask = if n == 32 { u64::MAX } else { (1u64 << n) - 1 };
        let val = (self.bits & mask) as u32;
        self.bits >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    #[inline]
    fn peek_bits_zero_padded(&mut self) -> u32 {
        self.fill();
        (self.bits & 0xFFFF_FFFF) as u32
    }

    #[inline]
    fn consume(&mut self, n: u32) -> Result<(), i32> {
        if n > 32 {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        if n > self.bit_count {
            self.fill();
            if n > self.bit_count {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
        }
        self.bits >>= n;
        self.bit_count -= n;
        Ok(())
    }
}

// ---- Two-Level Canonical Prefix (Huffman) Code ----

#[derive(Clone, Copy)]
struct HuffEntry {
    /// Code bit length (`0` means invalid/unassigned entry).
    bits: u8,
    /// When `bits <= PRIMARY_BITS`, holds decoded symbol.
    /// When `bits > PRIMARY_BITS` in the primary table, holds secondary table offset.
    val: u16,
    /// In primary table, nonzero value equals secondary table index bit-width (`max_len - PRIMARY_BITS`).
    sub_bits: u8,
}

impl HuffEntry {
    const EMPTY: Self = Self {
        bits: 0,
        val: 0,
        sub_bits: 0,
    };
}

struct HuffmanTree {
    /// If `Some(sym)`, the tree has a single symbol and consumes 0 bits.
    single_symbol: Option<u32>,
    primary: [HuffEntry; PRIMARY_SIZE],
    secondary: Vec<HuffEntry>,
}

impl HuffmanTree {
    fn from_single(symbol: u32) -> Self {
        Self {
            single_symbol: Some(symbol),
            primary: [HuffEntry::EMPTY; PRIMARY_SIZE],
            secondary: Vec::new(),
        }
    }

    fn from_two_symbols(sym0: u32, sym1: u32) -> Result<Self, i32> {
        let s0 = u16::try_from(sym0).map_err(|_| WINCODEC_ERR_BADIMAGE)?;
        let s1 = u16::try_from(sym1).map_err(|_| WINCODEC_ERR_BADIMAGE)?;
        let mut primary = [HuffEntry::EMPTY; PRIMARY_SIZE];
        for (i, slot) in primary.iter_mut().enumerate() {
            let sym = if (i & 1) == 0 { s0 } else { s1 };
            *slot = HuffEntry {
                bits: 1,
                val: sym,
                sub_bits: 0,
            };
        }
        Ok(Self {
            single_symbol: None,
            primary,
            secondary: Vec::new(),
        })
    }

    fn from_code_lengths(code_lengths: &[u8]) -> Result<Self, i32> {
        let mut counts = [0u32; MAX_HUFFMAN_BITS + 1];
        let mut max_len = 0usize;
        let mut num_nonzero = 0usize;
        let mut last_nonzero = 0usize;

        for (sym, &len) in code_lengths.iter().enumerate() {
            let l = usize::from(len);
            if l > MAX_HUFFMAN_BITS {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            if l > 0 {
                counts[l] += 1;
                if l > max_len {
                    max_len = l;
                }
                num_nonzero += 1;
                last_nonzero = sym;
            }
        }

        if num_nonzero == 0 {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        if num_nonzero == 1 {
            return Ok(Self::from_single(last_nonzero as u32));
        }

        // Check Kraft inequality (overflow = invalid, incomplete = invalid per RFC 9649).
        let mut left = 1i64;
        for &c in &counts[1..=max_len] {
            left <<= 1;
            left -= i64::from(c);
            if left < 0 {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
        }
        if left != 0 {
            return Err(WINCODEC_ERR_BADIMAGE);
        }

        // Compute starting canonical code (MSB-first) per bit length.
        let mut next_code = [0u32; MAX_HUFFMAN_BITS + 1];
        let mut code = 0u32;
        for bits in 1..=MAX_HUFFMAN_BITS {
            code = (code + counts[bits - 1]) << 1;
            next_code[bits] = code;
        }

        let mut primary = [HuffEntry::EMPTY; PRIMARY_SIZE];
        let mut secondary: Vec<HuffEntry> = Vec::new();

        // First pass: determine max bit length needed per 8-bit primary prefix.
        let mut sub_max_len = [0u8; PRIMARY_SIZE];
        let mut assigned_codes: Vec<(u32, u8, u16)> = Vec::with_capacity(num_nonzero);
        for (sym, &len) in code_lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let l = usize::from(len);
            let msb_code = next_code[l];
            next_code[l] += 1;
            let lsb_code = reverse_bits(msb_code, l as u32);
            let sym_u16 = u16::try_from(sym).map_err(|_| WINCODEC_ERR_BADIMAGE)?;
            assigned_codes.push((lsb_code, len, sym_u16));
            if l > PRIMARY_BITS {
                let prefix = (lsb_code & PRIMARY_MASK) as usize;
                if len > sub_max_len[prefix] {
                    sub_max_len[prefix] = len;
                }
            }
        }

        // Allocate secondary sub-tables.
        let mut sub_offsets = [0usize; PRIMARY_SIZE];
        for prefix in 0..PRIMARY_SIZE {
            let max_l = usize::from(sub_max_len[prefix]);
            if max_l > PRIMARY_BITS {
                let sbits = max_l - PRIMARY_BITS;
                let offset = secondary.len();
                let size = 1usize << sbits;
                if offset + size > u16::MAX as usize {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                sub_offsets[prefix] = offset;
                secondary.resize(offset + size, HuffEntry::EMPTY);
                primary[prefix] = HuffEntry {
                    bits: max_l as u8,
                    val: offset as u16,
                    sub_bits: sbits as u8,
                };
            }
        }

        // Populate primary and secondary entries.
        for (lsb_code, len, sym) in assigned_codes {
            let l = usize::from(len);
            if l <= PRIMARY_BITS {
                let step = 1usize << l;
                let mut idx = lsb_code as usize;
                while idx < PRIMARY_SIZE {
                    primary[idx] = HuffEntry {
                        bits: len,
                        val: sym,
                        sub_bits: 0,
                    };
                    idx += step;
                }
            } else {
                let prefix = (lsb_code & PRIMARY_MASK) as usize;
                let entry = primary[prefix];
                let sbits = usize::from(entry.sub_bits);
                let sub_size = 1usize << sbits;
                let base = sub_offsets[prefix];
                let low = (lsb_code >> PRIMARY_BITS) as usize;
                let step = 1usize << (l - PRIMARY_BITS);
                let mut idx = low;
                while idx < sub_size {
                    secondary[base + idx] = HuffEntry {
                        bits: (l - PRIMARY_BITS) as u8,
                        val: sym,
                        sub_bits: 0,
                    };
                    idx += step;
                }
            }
        }

        Ok(Self {
            single_symbol: None,
            primary,
            secondary,
        })
    }

    #[inline]
    fn read_symbol(&self, br: &mut Vp8lBitReader<'_>) -> Result<u32, i32> {
        if let Some(sym) = self.single_symbol {
            return Ok(sym);
        }
        let peek = br.peek_bits_zero_padded();
        let entry = self.primary[(peek & PRIMARY_MASK) as usize];
        if entry.bits == 0 {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        if entry.sub_bits == 0 {
            br.consume(u32::from(entry.bits))?;
            Ok(u32::from(entry.val))
        } else {
            br.consume(PRIMARY_BITS as u32)?;
            let sub_mask = (1u32 << entry.sub_bits) - 1;
            let sub_peek = br.peek_bits_zero_padded();
            let sub_idx = usize::from(entry.val) + ((sub_peek & sub_mask) as usize);
            let sub_entry = *self.secondary.get(sub_idx).ok_or(WINCODEC_ERR_BADIMAGE)?;
            if sub_entry.bits == 0 {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            br.consume(u32::from(sub_entry.bits))?;
            Ok(u32::from(sub_entry.val))
        }
    }
}

#[inline]
fn reverse_bits(code: u32, len: u32) -> u32 {
    if len == 0 || len > 32 {
        return 0;
    }
    code.reverse_bits() >> (32 - len)
}

fn read_prefix_code(br: &mut Vp8lBitReader<'_>, alphabet_size: usize) -> Result<HuffmanTree, i32> {
    let simple_code = br.read_bit()? == 1;
    if simple_code {
        let num_symbols = br.read_bits(1)? + 1;
        let is_first_8bits = br.read_bit()? == 1;
        let first_bits = if is_first_8bits { 8 } else { 1 };
        let sym0 = br.read_bits(first_bits)?;
        if (sym0 as usize) >= alphabet_size {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        if num_symbols == 1 {
            Ok(HuffmanTree::from_single(sym0))
        } else {
            let sym1 = br.read_bits(8)?;
            if (sym1 as usize) >= alphabet_size {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            HuffmanTree::from_two_symbols(sym0, sym1)
        }
    } else {
        let num_code_lengths = br.read_bits(4)? as usize + 4;
        let mut cl_code_lengths = [0u8; NUM_CODE_LENGTH_CODES];
        for i in 0..num_code_lengths {
            cl_code_lengths[CODE_LENGTH_CODE_ORDER[i]] = br.read_bits(3)? as u8;
        }
        let cl_tree = HuffmanTree::from_code_lengths(&cl_code_lengths)?;

        let use_max_symbol = br.read_bit()? == 1;
        let mut max_symbol = if use_max_symbol {
            let length_nbits = 2 + 2 * br.read_bits(3)?;
            let val = 2usize + br.read_bits(length_nbits)? as usize;
            if val > alphabet_size {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            val
        } else {
            alphabet_size
        };

        let mut code_lengths = vec![0u8; alphabet_size];
        let mut prev_code_len = 8u8;
        let mut symbol = 0usize;
        while symbol < alphabet_size {
            if max_symbol == 0 {
                break;
            }
            max_symbol -= 1;
            let code_len = cl_tree.read_symbol(br)?;
            match code_len {
                0..=15 => {
                    code_lengths[symbol] = code_len as u8;
                    symbol += 1;
                    if code_len != 0 {
                        prev_code_len = code_len as u8;
                    }
                }
                16 => {
                    let repeat = br.read_bits(2)? as usize + 3;
                    if symbol + repeat > alphabet_size {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                    code_lengths[symbol..symbol + repeat].fill(prev_code_len);
                    symbol += repeat;
                }
                17 => {
                    let repeat = br.read_bits(3)? as usize + 3;
                    if symbol + repeat > alphabet_size {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                    symbol += repeat;
                }
                18 => {
                    let repeat = br.read_bits(7)? as usize + 11;
                    if symbol + repeat > alphabet_size {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                    symbol += repeat;
                }
                _ => return Err(WINCODEC_ERR_BADIMAGE),
            }
        }
        HuffmanTree::from_code_lengths(&code_lengths)
    }
}

struct HtreeGroup {
    green: HuffmanTree,
    red: HuffmanTree,
    blue: HuffmanTree,
    alpha: HuffmanTree,
    distance: HuffmanTree,
}

impl HtreeGroup {
    fn read(br: &mut Vp8lBitReader<'_>, color_cache_size: usize) -> Result<Self, i32> {
        let green_size = NUM_LITERAL_CODES + NUM_LENGTH_CODES + color_cache_size;
        let green = read_prefix_code(br, green_size)?;
        let red = read_prefix_code(br, NUM_LITERAL_CODES)?;
        let blue = read_prefix_code(br, NUM_LITERAL_CODES)?;
        let alpha = read_prefix_code(br, NUM_LITERAL_CODES)?;
        let distance = read_prefix_code(br, NUM_DISTANCE_CODES)?;
        Ok(Self {
            green,
            red,
            blue,
            alpha,
            distance,
        })
    }
}

// ---- Color Cache ----

struct ColorCache {
    bits: u32,
    colors: Vec<u32>,
}

impl ColorCache {
    fn new(bits: u32) -> Self {
        Self {
            bits,
            colors: vec![0u32; 1usize << bits],
        }
    }

    #[inline]
    fn insert(&mut self, argb: u32) {
        let idx = (COLOR_CACHE_HASH_MUL.wrapping_mul(argb) >> (32 - self.bits)) as usize;
        self.colors[idx] = argb;
    }

    #[inline]
    fn lookup(&self, idx: usize) -> Result<u32, i32> {
        self.colors.get(idx).copied().ok_or(WINCODEC_ERR_BADIMAGE)
    }
}

// ---- LZ77 Helpers ----

#[inline]
fn prefix_decode(code: u32, br: &mut Vp8lBitReader<'_>) -> Result<u32, i32> {
    if code >= 40 {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    if code < 4 {
        return Ok(code + 1);
    }
    let extra_bits = (code - 2) >> 1;
    let offset = (2 + (code & 1)) << extra_bits;
    Ok(offset + br.read_bits(extra_bits)? + 1)
}

#[inline]
fn plane_code_to_distance(xsize: usize, plane_code: u32) -> usize {
    if plane_code > 120 {
        return (plane_code - 120) as usize;
    }
    if plane_code == 0 {
        return 1;
    }
    let (xi, yi) = DISTANCE_MAP[(plane_code - 1) as usize];
    let dist = i64::from(xi) + i64::from(yi) * (xsize as i64);
    if dist < 1 {
        1
    } else {
        dist as usize
    }
}

// ---- Pixel & Transform Helpers ----

#[inline]
fn add_pixels_mod256(a: u32, b: u32) -> u32 {
    let aa = ((a >> 24) & 0xFF).wrapping_add((b >> 24) & 0xFF) & 0xFF;
    let rr = ((a >> 16) & 0xFF).wrapping_add((b >> 16) & 0xFF) & 0xFF;
    let gg = ((a >> 8) & 0xFF).wrapping_add((b >> 8) & 0xFF) & 0xFF;
    let bb = (a & 0xFF).wrapping_add(b & 0xFF) & 0xFF;
    (aa << 24) | (rr << 16) | (gg << 8) | bb
}

#[inline]
fn average2(a: u32, b: u32) -> u32 {
    let aa = (((a >> 24) & 0xFF) + ((b >> 24) & 0xFF)) >> 1;
    let rr = (((a >> 16) & 0xFF) + ((b >> 16) & 0xFF)) >> 1;
    let gg = (((a >> 8) & 0xFF) + ((b >> 8) & 0xFF)) >> 1;
    let bb = ((a & 0xFF) + (b & 0xFF)) >> 1;
    (aa << 24) | (rr << 16) | (gg << 8) | bb
}

#[inline]
fn clamp_i32_u8(v: i32) -> u32 {
    v.clamp(0, 255) as u32
}

#[inline]
fn clamp_add_subtract_full(a: u32, b: u32, c: u32) -> u32 {
    let mut out = 0u32;
    for shift in [0u32, 8, 16, 24] {
        let av = ((a >> shift) & 0xFF) as i32;
        let bv = ((b >> shift) & 0xFF) as i32;
        let cv = ((c >> shift) & 0xFF) as i32;
        out |= clamp_i32_u8(av + bv - cv) << shift;
    }
    out
}

#[inline]
fn clamp_add_subtract_half(a: u32, b: u32) -> u32 {
    let mut out = 0u32;
    for shift in [0u32, 8, 16, 24] {
        let av = ((a >> shift) & 0xFF) as i32;
        let bv = ((b >> shift) & 0xFF) as i32;
        out |= clamp_i32_u8(av + (av - bv) / 2) << shift;
    }
    out
}

#[inline]
fn select_predictor(left: u32, top: u32, top_left: u32) -> u32 {
    let mut pa = 0i32;
    let mut pb = 0i32;
    for shift in [0u32, 8, 16, 24] {
        let l = ((left >> shift) & 0xFF) as i32;
        let t = ((top >> shift) & 0xFF) as i32;
        let tl = ((top_left >> shift) & 0xFF) as i32;
        pa += (t - tl).abs();
        pb += (l - tl).abs();
    }
    // Per RFC 9649 §4.2.1 Mode 11 (Select): strict `<` so ties pick `top`.
    if pa < pb {
        left
    } else {
        top
    }
}

#[inline]
fn color_transform_delta(t: u8, c: u8) -> u8 {
    ((i32::from(t as i8) * i32::from(c as i8)) >> 5) as u8
}

enum Vp8lTransform {
    Predictor {
        bits: u32,
        tx_width: usize,
        data: Vec<u32>,
    },
    CrossColor {
        bits: u32,
        tx_width: usize,
        data: Vec<u32>,
    },
    SubtractGreen,
    ColorIndexing {
        orig_width: usize,
        width_bits: u32,
        palette: Vec<u32>,
    },
}

fn apply_predictor_inverse(
    pixels: &mut [u32],
    width: usize,
    height: usize,
    bits: u32,
    tx_width: usize,
    tx_data: &[u32],
) -> Result<(), i32> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    let expected_px = width.checked_mul(height).ok_or(WINCODEC_ERR_BADIMAGE)?;
    let tx_height = div_round_up(height, bits);
    let expected_tx = tx_height
        .checked_mul(tx_width)
        .ok_or(WINCODEC_ERR_BADIMAGE)?;
    if pixels.len() < expected_px || tx_data.len() < expected_tx {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    // Top-left pixel uses opaque black predictor.
    pixels[0] = add_pixels_mod256(pixels[0], 0xFF00_0000);
    // First row uses Left predictor.
    for x in 1..width {
        pixels[x] = add_pixels_mod256(pixels[x], pixels[x - 1]);
    }
    for y in 1..height {
        let row_off = y * width;
        // First pixel of each row uses Top predictor.
        pixels[row_off] = add_pixels_mod256(pixels[row_off], pixels[row_off - width]);
        let ty = y >> bits;
        for x in 1..width {
            let mode = ((tx_data[ty * tx_width + (x >> bits)] >> 8) & 0xFF) as u8;
            let idx = row_off + x;
            let left = pixels[idx - 1];
            let top = pixels[idx - width];
            let top_left = pixels[idx - width - 1];
            // Per RFC 9649 §4.2.1, TR for x == width - 1 wraps to pixel (0, y) = pixels[row_off].
            let top_right = if x + 1 < width {
                pixels[idx - width + 1]
            } else {
                pixels[row_off]
            };
            let pred = match mode {
                0 => 0xFF00_0000,
                1 => left,
                2 => top,
                3 => top_right,
                4 => top_left,
                5 => average2(average2(left, top_right), top),
                6 => average2(left, top_left),
                7 => average2(left, top),
                8 => average2(top_left, top),
                9 => average2(top, top_right),
                10 => average2(average2(left, top_left), average2(top, top_right)),
                11 => select_predictor(left, top, top_left),
                12 => clamp_add_subtract_full(left, top, top_left),
                13 => clamp_add_subtract_half(average2(left, top), top_left),
                _ => return Err(WINCODEC_ERR_BADIMAGE),
            };
            pixels[idx] = add_pixels_mod256(pixels[idx], pred);
        }
    }
    Ok(())
}

fn apply_color_inverse(
    pixels: &mut [u32],
    width: usize,
    height: usize,
    bits: u32,
    tx_width: usize,
    tx_data: &[u32],
) -> Result<(), i32> {
    let expected_px = width.checked_mul(height).ok_or(WINCODEC_ERR_BADIMAGE)?;
    let tx_height = div_round_up(height, bits);
    let expected_tx = tx_height
        .checked_mul(tx_width)
        .ok_or(WINCODEC_ERR_BADIMAGE)?;
    if pixels.len() < expected_px || tx_data.len() < expected_tx {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    for y in 0..height {
        let row_off = y * width;
        let ty = y >> bits;
        for x in 0..width {
            let cte = tx_data[ty * tx_width + (x >> bits)];
            let green_to_red = (cte & 0xFF) as u8;
            let green_to_blue = ((cte >> 8) & 0xFF) as u8;
            let red_to_blue = ((cte >> 16) & 0xFF) as u8;
            let argb = pixels[row_off + x];
            let a = argb & 0xFF00_0000;
            let r = ((argb >> 16) & 0xFF) as u8;
            let g = ((argb >> 8) & 0xFF) as u8;
            let b = (argb & 0xFF) as u8;
            let new_r = r.wrapping_add(color_transform_delta(green_to_red, g));
            let new_b = b
                .wrapping_add(color_transform_delta(green_to_blue, g))
                .wrapping_add(color_transform_delta(red_to_blue, new_r));
            pixels[row_off + x] =
                a | (u32::from(new_r) << 16) | (u32::from(g) << 8) | u32::from(new_b);
        }
    }
    Ok(())
}

fn apply_subtract_green_inverse(pixels: &mut [u32]) {
    for argb in pixels.iter_mut() {
        let a = *argb & 0xFF00_0000;
        let g = ((*argb >> 8) & 0xFF) as u8;
        let r = (((*argb >> 16) & 0xFF) as u8).wrapping_add(g);
        let b = ((*argb & 0xFF) as u8).wrapping_add(g);
        *argb = a | (u32::from(r) << 16) | (u32::from(g) << 8) | u32::from(b);
    }
}

fn apply_color_indexing_inverse(
    packed: &[u32],
    packed_width: usize,
    orig_width: usize,
    height: usize,
    width_bits: u32,
    palette: &[u32],
) -> Result<Vec<u32>, i32> {
    if width_bits > 3 {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let expected_packed = packed_width
        .checked_mul(height)
        .ok_or(WINCODEC_ERR_BADIMAGE)?;
    if packed.len() < expected_packed || div_round_up(orig_width, width_bits) > packed_width {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let total = pixel_count_checked(orig_width, height)?;
    let mut out = vec![0u32; total];
    let bits_per_pixel = 8u32 >> width_bits;
    let index_mask = (1u32 << bits_per_pixel) - 1;
    let pixels_per_word_mask = (1usize << width_bits) - 1;

    for y in 0..height {
        let src_row = &packed[y * packed_width..(y + 1) * packed_width];
        let dst_row = &mut out[y * orig_width..(y + 1) * orig_width];
        if width_bits == 0 {
            for x in 0..orig_width {
                let idx = ((src_row[x] >> 8) & 0xFF) as usize;
                dst_row[x] = palette.get(idx).copied().unwrap_or(0);
            }
        } else {
            for x in 0..orig_width {
                let word = src_row[x >> width_bits];
                let green = (word >> 8) & 0xFF;
                let shift = ((x & pixels_per_word_mask) as u32) * bits_per_pixel;
                let idx = ((green >> shift) & index_mask) as usize;
                dst_row[x] = palette.get(idx).copied().unwrap_or(0);
            }
        }
    }
    Ok(out)
}

// ---- Recursive VP8L Image Decoder ----

fn decode_vp8l_image_data(
    br: &mut Vp8lBitReader<'_>,
    width: usize,
    height: usize,
    is_level0: bool,
) -> Result<Vec<u32>, i32> {
    if width == 0 || height == 0 {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let total_pixels = pixel_count_checked(width, height)?;

    // Optional color cache.
    let mut color_cache = if br.read_bit()? == 1 {
        let cache_bits = br.read_bits(4)?;
        if !(1..=11).contains(&cache_bits) {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        Some(ColorCache::new(cache_bits))
    } else {
        None
    };
    let color_cache_size = color_cache.as_ref().map_or(0, |c| c.colors.len());

    // Optional meta-prefix (entropy) image when at level 0.
    let mut huffman_bits = 0u32;
    let mut h_width = 0usize;
    let mut huffman_image: Option<Vec<u16>> = None;
    let num_htree_groups = if is_level0 && br.read_bit()? == 1 {
        let hbits = br.read_bits(3)? + 2;
        let hw = div_round_up(width, hbits);
        let hh = div_round_up(height, hbits);
        let raw_himg = decode_vp8l_image_data(br, hw, hh, false)?;
        let mut max_group = 0usize;
        let mut groups_map = Vec::with_capacity(raw_himg.len());
        for px in raw_himg {
            let gid = ((px >> 8) & 0xFFFF) as usize;
            if gid > max_group {
                max_group = gid;
            }
            groups_map.push(gid as u16);
        }
        let count = max_group + 1;
        if count > MAX_HUFFMAN_GROUPS {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        huffman_bits = hbits;
        h_width = hw;
        huffman_image = Some(groups_map);
        count
    } else {
        1
    };

    if br.remaining_bits() < num_htree_groups.saturating_mul(20) {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let mut groups = Vec::with_capacity(num_htree_groups.min(64));
    for _ in 0..num_htree_groups {
        groups.push(HtreeGroup::read(br, color_cache_size)?);
    }

    let mut pixels = vec![0u32; total_pixels];
    let mut pos = 0usize;
    let mut last_x = 0usize;
    let mut last_y = 0usize;
    let h_mask = if huffman_image.is_some() {
        (1usize << huffman_bits) - 1
    } else {
        0
    };
    let mut active_group_idx = if let Some(ref himg) = huffman_image {
        usize::from(*himg.first().ok_or(WINCODEC_ERR_BADIMAGE)?)
    } else {
        0
    };

    while pos < total_pixels {
        if let Some(ref himg) = huffman_image {
            if (last_x & h_mask) == 0 {
                let h_idx = (last_y >> huffman_bits)
                    .saturating_mul(h_width)
                    .saturating_add(last_x >> huffman_bits);
                active_group_idx = usize::from(*himg.get(h_idx).ok_or(WINCODEC_ERR_BADIMAGE)?);
            }
        }
        let group = groups.get(active_group_idx).ok_or(WINCODEC_ERR_BADIMAGE)?;
        let code = group.green.read_symbol(br)?;

        if code < NUM_LITERAL_CODES as u32 {
            let g = code;
            let r = group.red.read_symbol(br)?;
            let b = group.blue.read_symbol(br)?;
            let a = group.alpha.read_symbol(br)?;
            let argb = (a << 24) | (r << 16) | (g << 8) | b;
            pixels[pos] = argb;
            if let Some(ref mut cache) = color_cache {
                cache.insert(argb);
            }
            pos += 1;
            last_x += 1;
            if last_x == width {
                last_x = 0;
                last_y += 1;
            }
        } else if code < (NUM_LITERAL_CODES + NUM_LENGTH_CODES) as u32 {
            let len_code = code - NUM_LITERAL_CODES as u32;
            let length = prefix_decode(len_code, br)? as usize;
            let dist_sym = group.distance.read_symbol(br)?;
            let plane_code = prefix_decode(dist_sym, br)?;
            let dist = plane_code_to_distance(width, plane_code);
            if dist == 0 || dist > pos || pos.checked_add(length).map_or(true, |e| e > total_pixels)
            {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            for _ in 0..length {
                let argb = pixels[pos - dist];
                pixels[pos] = argb;
                if let Some(ref mut cache) = color_cache {
                    cache.insert(argb);
                }
                pos += 1;
            }
            last_x = pos % width;
            last_y = pos / width;
            if let Some(ref himg) = huffman_image {
                if pos < total_pixels {
                    let h_idx = (last_y >> huffman_bits)
                        .saturating_mul(h_width)
                        .saturating_add(last_x >> huffman_bits);
                    active_group_idx = usize::from(*himg.get(h_idx).ok_or(WINCODEC_ERR_BADIMAGE)?);
                }
            }
        } else {
            let cache_idx = (code - (NUM_LITERAL_CODES + NUM_LENGTH_CODES) as u32) as usize;
            let argb = match color_cache {
                Some(ref cache) => cache.lookup(cache_idx)?,
                None => return Err(WINCODEC_ERR_BADIMAGE),
            };
            pixels[pos] = argb;
            pos += 1;
            last_x += 1;
            if last_x == width {
                last_x = 0;
                last_y += 1;
            }
        }
    }

    Ok(pixels)
}

/// Decodes a VP8L image body (starting right after the 5-byte header) into ARGB `u32` pixels.
fn decode_vp8l_body(br: &mut Vp8lBitReader<'_>, width: u32, height: u32) -> Result<Vec<u32>, i32> {
    let _out_bytes = validate_image_dims(width, height, 4)?;

    let mut cur_width = width as usize;
    let h = height as usize;
    let mut transforms: Vec<Vp8lTransform> = Vec::with_capacity(MAX_TRANSFORM_COUNT);
    let mut seen_mask = 0u8;

    while br.read_bit()? == 1 {
        if transforms.len() >= MAX_TRANSFORM_COUNT {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let kind = br.read_bits(2)?;
        let bit = 1u8 << kind;
        if (seen_mask & bit) != 0 {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        seen_mask |= bit;

        match kind {
            0 => {
                let bits = br.read_bits(3)? + 2;
                let tx_width = div_round_up(cur_width, bits);
                let tx_height = div_round_up(h, bits);
                let data = decode_vp8l_image_data(br, tx_width, tx_height, false)?;
                transforms.push(Vp8lTransform::Predictor {
                    bits,
                    tx_width,
                    data,
                });
            }
            1 => {
                let bits = br.read_bits(3)? + 2;
                let tx_width = div_round_up(cur_width, bits);
                let tx_height = div_round_up(h, bits);
                let data = decode_vp8l_image_data(br, tx_width, tx_height, false)?;
                transforms.push(Vp8lTransform::CrossColor {
                    bits,
                    tx_width,
                    data,
                });
            }
            2 => {
                transforms.push(Vp8lTransform::SubtractGreen);
            }
            3 => {
                let color_table_size = br.read_bits(8)? as usize + 1;
                let mut palette = decode_vp8l_image_data(br, color_table_size, 1, false)?;
                for i in 1..palette.len() {
                    palette[i] = add_pixels_mod256(palette[i], palette[i - 1]);
                }
                let width_bits = if color_table_size <= 2 {
                    3
                } else if color_table_size <= 4 {
                    2
                } else if color_table_size <= 16 {
                    1
                } else {
                    0
                };
                let orig_width = cur_width;
                cur_width = div_round_up(cur_width, width_bits);
                transforms.push(Vp8lTransform::ColorIndexing {
                    orig_width,
                    width_bits,
                    palette,
                });
            }
            _ => return Err(WINCODEC_ERR_BADIMAGE),
        }
    }

    let mut pixels = decode_vp8l_image_data(br, cur_width, h, true)?;

    // Apply transforms in reverse order.
    for transform in transforms.into_iter().rev() {
        match transform {
            Vp8lTransform::Predictor {
                bits,
                tx_width,
                data,
            } => {
                apply_predictor_inverse(&mut pixels, cur_width, h, bits, tx_width, &data)?;
            }
            Vp8lTransform::CrossColor {
                bits,
                tx_width,
                data,
            } => {
                apply_color_inverse(&mut pixels, cur_width, h, bits, tx_width, &data)?;
            }
            Vp8lTransform::SubtractGreen => {
                apply_subtract_green_inverse(&mut pixels);
            }
            Vp8lTransform::ColorIndexing {
                orig_width,
                width_bits,
                palette,
            } => {
                pixels = apply_color_indexing_inverse(
                    &pixels, cur_width, orig_width, h, width_bits, &palette,
                )?;
                cur_width = orig_width;
            }
        }
    }

    if cur_width != width as usize || pixels.len() != (width as usize) * h {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    Ok(pixels)
}

/// Decodes a raw `VP8L` chunk payload into `(width, height, bgra_pixels)`.
fn decode_vp8l_chunk(payload: &[u8]) -> Result<(u32, u32, Vec<u8>), i32> {
    if payload.len() < 5 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let mut br = Vp8lBitReader::new(payload);
    let sig = br.read_bits(8)? as u8;
    if sig != VP8L_SIGNATURE {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let width = br.read_bits(14)? + 1;
    let height = br.read_bits(14)? + 1;
    let _alpha_is_used = br.read_bit()?;
    let version = br.read_bits(3)?;
    if version != 0 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let out_bytes = validate_image_dims(width, height, 4)?;
    let pixels = decode_vp8l_body(&mut br, width, height)?;

    // Convert ARGB u32 pixels to tightly packed WIC BGRA32 bytes.
    let mut bgra = Vec::with_capacity(out_bytes);
    for argb in pixels {
        let b = (argb & 0xFF) as u8;
        let g = ((argb >> 8) & 0xFF) as u8;
        let r = ((argb >> 16) & 0xFF) as u8;
        let a = ((argb >> 24) & 0xFF) as u8;
        bgra.push(b);
        bgra.push(g);
        bgra.push(r);
        bgra.push(a);
    }

    Ok((width, height, bgra))
}

// ---- ALPH Chunk Decoder (WebP Container Specification) ----

fn unfilter_alpha(alpha: &mut [u8], width: usize, height: usize, filter: u8) -> Result<(), i32> {
    let expected = width.checked_mul(height).ok_or(WINCODEC_ERR_BADIMAGE)?;
    if alpha.len() < expected {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    match filter {
        0 => Ok(()),
        1 => {
            // Horizontal filter: left neighbor, or top neighbor at column 0.
            for y in 0..height {
                let row = y * width;
                for x in 0..width {
                    if x == 0 && y == 0 {
                        continue;
                    }
                    let pred = if x == 0 {
                        alpha[row - width]
                    } else {
                        alpha[row + x - 1]
                    };
                    alpha[row + x] = alpha[row + x].wrapping_add(pred);
                }
            }
            Ok(())
        }
        2 => {
            // Vertical filter: top neighbor, or left neighbor at row 0.
            for y in 0..height {
                let row = y * width;
                for x in 0..width {
                    if x == 0 && y == 0 {
                        continue;
                    }
                    let pred = if y == 0 {
                        alpha[row + x - 1]
                    } else {
                        alpha[row - width + x]
                    };
                    alpha[row + x] = alpha[row + x].wrapping_add(pred);
                }
            }
            Ok(())
        }
        3 => {
            // Gradient filter: clamp(left + top - top_left, 0, 255).
            for y in 0..height {
                let row = y * width;
                for x in 0..width {
                    if x == 0 && y == 0 {
                        continue;
                    }
                    let pred = if y == 0 {
                        alpha[row + x - 1]
                    } else if x == 0 {
                        alpha[row - width]
                    } else {
                        let l = i32::from(alpha[row + x - 1]);
                        let t = i32::from(alpha[row - width + x]);
                        let tl = i32::from(alpha[row - width + x - 1]);
                        (l + t - tl).clamp(0, 255) as u8
                    };
                    alpha[row + x] = alpha[row + x].wrapping_add(pred);
                }
            }
            Ok(())
        }
        _ => Err(WINCODEC_ERR_BADHEADER),
    }
}

fn decode_alph_chunk(payload: &[u8], width: u32, height: u32) -> Result<Vec<u8>, i32> {
    if payload.is_empty() {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let header = payload[0];
    let compression = header & 0x03;
    let filter = (header >> 2) & 0x03;
    let _preprocessing = (header >> 4) & 0x03;
    let data = &payload[1..];
    let count = pixel_count_checked(width as usize, height as usize)?;

    let mut alpha = match compression {
        0 => {
            if data.len() < count {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            data[..count].to_vec()
        }
        1 => {
            // Per WebP Container Spec (RFC 9649 Section 2.7.2), VP8L-compressed ALPH
            // omits the 5-byte VP8L header (implicit frame dimensions) and stores alpha
            // values in the green channel.
            let mut br = Vp8lBitReader::new(data);
            let pixels = decode_vp8l_body(&mut br, width, height)?;
            let mut plane = Vec::with_capacity(count);
            for argb in pixels {
                plane.push(((argb >> 8) & 0xFF) as u8);
            }
            plane
        }
        _ => return Err(WINCODEC_ERR_BADHEADER),
    };

    unfilter_alpha(&mut alpha, width as usize, height as usize, filter)?;
    Ok(alpha)
}

fn apply_alpha_to_bgra(bgra: &mut [u8], alpha: &[u8]) {
    for (px, &a) in bgra.chunks_exact_mut(4).zip(alpha.iter()) {
        px[3] = a;
    }
}

// ---- Animation Compositing Helpers ----

#[inline]
fn blend_bgra_over(dst: [u8; 4], src: [u8; 4]) -> [u8; 4] {
    let sa = u32::from(src[3]);
    if sa == 255 {
        return src;
    }
    if sa == 0 {
        return dst;
    }
    let da = u32::from(dst[3]);
    let da_eff = da * (255 - sa);
    let out_a_255 = sa * 255 + da_eff;
    let out_a = ((out_a_255 + 127) / 255).min(255) as u8;
    if out_a == 0 {
        return [0, 0, 0, 0];
    }
    let ch = |sc: u8, dc: u8| -> u8 {
        let num = u32::from(sc) * sa * 255 + u32::from(dc) * da_eff;
        ((num + out_a_255 / 2) / out_a_255).min(255) as u8
    };
    [
        ch(src[0], dst[0]),
        ch(src[1], dst[1]),
        ch(src[2], dst[2]),
        out_a,
    ]
}

fn fill_rect_bgra(
    canvas: &mut [u8],
    canvas_w: usize,
    rx: usize,
    ry: usize,
    rw: usize,
    rh: usize,
    color: [u8; 4],
) {
    if rw == 0 || rh == 0 || canvas_w == 0 {
        return;
    }
    let Some(x_end) = rx.checked_add(rw) else {
        return;
    };
    let Some(y_end) = ry.checked_add(rh) else {
        return;
    };
    if x_end > canvas_w {
        return;
    }
    for y in ry..y_end {
        let Some(start) = y
            .checked_mul(canvas_w)
            .and_then(|r| r.checked_add(rx))
            .and_then(|p| p.checked_mul(4))
        else {
            return;
        };
        let Some(end) = start.checked_add(rw.saturating_mul(4)) else {
            return;
        };
        let Some(row) = canvas.get_mut(start..end) else {
            return;
        };
        for px in row.chunks_exact_mut(4) {
            px.copy_from_slice(&color);
        }
    }
}

fn composite_anmf_frame(canvas: &mut [u8], canvas_w: usize, frame: &AnmfFrame) {
    if frame.width == 0 || frame.height == 0 || canvas_w == 0 {
        return;
    }
    let Some(row_bytes) = frame.width.checked_mul(4) else {
        return;
    };
    for y in 0..frame.height {
        let Some(src_start) = y.checked_mul(row_bytes) else {
            return;
        };
        let Some(src_end) = src_start.checked_add(row_bytes) else {
            return;
        };
        let Some(src_row) = frame.bgra.get(src_start..src_end) else {
            return;
        };
        let Some(dst_off) = frame
            .y
            .checked_add(y)
            .and_then(|dy| dy.checked_mul(canvas_w))
            .and_then(|r| r.checked_add(frame.x))
            .and_then(|p| p.checked_mul(4))
        else {
            return;
        };
        let Some(dst_end) = dst_off.checked_add(row_bytes) else {
            return;
        };
        let Some(dst_row) = canvas.get_mut(dst_off..dst_end) else {
            return;
        };
        if !frame.blend_alpha {
            dst_row.copy_from_slice(src_row);
        } else {
            for (d, s) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
                let out = blend_bgra_over([d[0], d[1], d[2], d[3]], [s[0], s[1], s[2], s[3]]);
                d.copy_from_slice(&out);
            }
        }
    }
}

// ---- RIFF / WEBP Container Parser ----

fn decode_anmf_payload(payload: &[u8], canvas_w: u32, canvas_h: u32) -> Result<AnmfFrame, i32> {
    if payload.len() < 16 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let frame_x = read_le_u24(payload, 0)?
        .checked_mul(2)
        .ok_or(WINCODEC_ERR_BADIMAGE)?;
    let frame_y = read_le_u24(payload, 3)?
        .checked_mul(2)
        .ok_or(WINCODEC_ERR_BADIMAGE)?;
    let frame_w = read_le_u24(payload, 6)?
        .checked_add(1)
        .ok_or(WINCODEC_ERR_BADIMAGE)?;
    let frame_h = read_le_u24(payload, 9)?
        .checked_add(1)
        .ok_or(WINCODEC_ERR_BADIMAGE)?;
    let _duration_ms = read_le_u24(payload, 12)?;
    let flags = payload[15];
    let no_blend = (flags & 0x02) != 0;
    let dispose_bg = (flags & 0x01) != 0;

    if frame_x.checked_add(frame_w).map_or(true, |e| e > canvas_w)
        || frame_y.checked_add(frame_h).map_or(true, |e| e > canvas_h)
    {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let _ = validate_image_dims(frame_w, frame_h, 4)?;

    let mut pos = 16usize;
    let mut sub_chunks = 0usize;
    let mut decoded_frame: Option<Vec<u8>> = None;
    let mut pending_alpha: Option<&[u8]> = None;
    while pos < payload.len() {
        sub_chunks += 1;
        if sub_chunks > MAX_WEBP_CHUNKS {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let data_start = pos.checked_add(8).ok_or(WINCODEC_ERR_BADHEADER)?;
        if data_start > payload.len() {
            return Err(WINCODEC_ERR_BADHEADER);
        }
        let fourcc = &payload[pos..pos + 4];
        let chunk_size = read_le_u32(payload, pos + 4)? as usize;
        let data_end = data_start
            .checked_add(chunk_size)
            .ok_or(WINCODEC_ERR_BADIMAGE)?;
        if data_end > payload.len() {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let chunk_data = &payload[data_start..data_end];
        let pad = chunk_size & 1;
        pos = data_end.saturating_add(pad).min(payload.len());

        match fourcc {
            b"ALPH" => {
                pending_alpha = Some(chunk_data);
            }
            b"VP8 " => {
                if decoded_frame.is_some() {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                let (fw, fh, mut bgra) = wic_webp_vp8::decode_vp8_chunk(chunk_data)?;
                if fw != frame_w || fh != frame_h {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                if let Some(alph_data) = pending_alpha.take() {
                    let alpha = decode_alph_chunk(alph_data, fw, fh)?;
                    apply_alpha_to_bgra(&mut bgra, &alpha);
                }
                decoded_frame = Some(bgra);
            }
            b"VP8L" => {
                if decoded_frame.is_some() {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                let (fw, fh, bgra) = decode_vp8l_chunk(chunk_data)?;
                if fw != frame_w || fh != frame_h {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                decoded_frame = Some(bgra);
            }
            _ => {}
        }
    }

    let bgra = decoded_frame.ok_or(WINCODEC_ERR_BADIMAGE)?;
    Ok(AnmfFrame {
        x: frame_x as usize,
        y: frame_y as usize,
        width: frame_w as usize,
        height: frame_h as usize,
        bgra,
        blend_alpha: !no_blend,
        dispose_bg,
    })
}

struct AnmfFrame {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    bgra: Vec<u8>,
    blend_alpha: bool,
    dispose_bg: bool,
}

fn make_decoded_image(width: u32, height: u32, pixels: Vec<u8>) -> DecodedImage {
    DecodedImage {
        width,
        height,
        format: WicPixelFormat::Bgra32,
        container: GUID_CONTAINER_FORMAT_WEBP,
        pixels,
    }
}

/// Decodes a WebP (`VP8 `, `VP8L`, `VP8X` + `ALPH`, or `ANIM`/`ANMF`) byte stream
/// into one or more `Bgra32` [`DecodedImage`] frames.
pub fn decode_webp(data: &[u8]) -> Result<Vec<DecodedImage>, i32> {
    if data.len() > WIC_MAX_INPUT_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    if !is_webp(data) {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let riff_size = read_le_u32(data, 4)? as usize;
    if riff_size < 4 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let riff_end = 8usize
        .checked_add(riff_size)
        .ok_or(WINCODEC_ERR_BADHEADER)?;
    if riff_end > data.len() {
        return Err(WINCODEC_ERR_BADIMAGE);
    }

    let mut pos = 12usize;
    let mut top_chunks = 0usize;
    let mut vp8x_canvas: Option<(u32, u32, u8)> = None;
    let mut anim_bg_bgra: Option<[u8; 4]> = None;
    let mut canvas: Option<Vec<u8>> = None;
    let mut total_decoded_bytes = 0usize;
    let mut frames: Vec<DecodedImage> = Vec::new();
    let mut saw_anmf = false;
    let mut pending_alpha: Option<&[u8]> = None;

    while pos < riff_end {
        top_chunks += 1;
        if top_chunks > MAX_WEBP_CHUNKS {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let data_start = pos.checked_add(8).ok_or(WINCODEC_ERR_BADHEADER)?;
        if data_start > riff_end {
            return Err(WINCODEC_ERR_BADHEADER);
        }
        let fourcc = &data[pos..pos + 4];
        let chunk_size = read_le_u32(data, pos + 4)? as usize;
        let data_end = data_start
            .checked_add(chunk_size)
            .ok_or(WINCODEC_ERR_BADIMAGE)?;
        if data_end > riff_end {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let chunk_data = &data[data_start..data_end];
        let pad = chunk_size & 1;
        pos = data_end.saturating_add(pad);
        if pos > riff_end && pad == 1 && data_end == riff_end {
            pos = riff_end;
        } else if pos > riff_end {
            return Err(WINCODEC_ERR_BADIMAGE);
        }

        match fourcc {
            b"VP8X" => {
                if vp8x_canvas.is_some() || chunk_data.len() < 10 {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                let flags = chunk_data[0];
                let cw = read_le_u24(chunk_data, 4)?
                    .checked_add(1)
                    .ok_or(WINCODEC_ERR_BADIMAGE)?;
                let ch = read_le_u24(chunk_data, 7)?
                    .checked_add(1)
                    .ok_or(WINCODEC_ERR_BADIMAGE)?;
                let _ = validate_image_dims(cw, ch, 4)?;
                vp8x_canvas = Some((cw, ch, flags));
            }
            b"ANIM" => {
                if chunk_data.len() < 6 {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                // WebP Container Spec stores background color directly in BGRA byte order.
                anim_bg_bgra = Some([chunk_data[0], chunk_data[1], chunk_data[2], chunk_data[3]]);
            }
            b"ANMF" => {
                let (cw, ch, flags) = vp8x_canvas.ok_or(WINCODEC_ERR_BADHEADER)?;
                if (flags & 0x02) == 0 {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                if frames.len() >= WEBP_MAX_FRAMES {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                saw_anmf = true;
                let frame = decode_anmf_payload(chunk_data, cw, ch)?;
                let canvas_bytes = validate_image_dims(cw, ch, 4)?;
                let extra_canvas = if canvas.is_none() { canvas_bytes } else { 0 };
                let projected = total_decoded_bytes
                    .checked_add(canvas_bytes)
                    .and_then(|v| v.checked_add(extra_canvas))
                    .ok_or(E_OUTOFMEMORY)?;
                if projected > WIC_MAX_DECODED_BYTES {
                    return Err(E_OUTOFMEMORY);
                }
                total_decoded_bytes = total_decoded_bytes
                    .checked_add(canvas_bytes)
                    .ok_or(E_OUTOFMEMORY)?;
                let bg = anim_bg_bgra.unwrap_or([0, 0, 0, 0]);
                let buf = canvas.get_or_insert_with(|| {
                    let mut c = vec![0u8; canvas_bytes];
                    fill_rect_bgra(&mut c, cw as usize, 0, 0, cw as usize, ch as usize, bg);
                    c
                });
                composite_anmf_frame(buf, cw as usize, &frame);
                frames.push(make_decoded_image(cw, ch, buf.clone()));
                if frame.dispose_bg {
                    fill_rect_bgra(
                        buf,
                        cw as usize,
                        frame.x,
                        frame.y,
                        frame.width,
                        frame.height,
                        bg,
                    );
                }
            }
            b"ALPH" => {
                pending_alpha = Some(chunk_data);
            }
            b"VP8 " => {
                if saw_anmf {
                    continue;
                }
                let (w, h, mut bgra) = wic_webp_vp8::decode_vp8_chunk(chunk_data)?;
                if let Some((cw, ch, _)) = vp8x_canvas {
                    if w != cw || h != ch {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                }
                if let Some(alph_data) = pending_alpha.take() {
                    let alpha = decode_alph_chunk(alph_data, w, h)?;
                    apply_alpha_to_bgra(&mut bgra, &alpha);
                }
                frames.push(make_decoded_image(w, h, bgra));
                break;
            }
            b"VP8L" => {
                if saw_anmf {
                    continue;
                }
                let (w, h, bgra) = decode_vp8l_chunk(chunk_data)?;
                if let Some((cw, ch, _)) = vp8x_canvas {
                    if w != cw || h != ch {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                }
                frames.push(make_decoded_image(w, h, bgra));
                break;
            }
            // Safely skip ICCP, EXIF, XMP , ALPH (for non-VP8), and unknown metadata chunks.
            _ => {}
        }
    }

    if frames.is_empty() {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::d3d12_com::S_OK;
    use crate::wic_com::{
        decode_image_frames, try_co_create_wic_factory, CLSID_WIC_IMAGING_FACTORY,
        CLSID_WIC_WEBP_DECODER, GUID_CONTAINER_FORMAT_WEBP, IID_IWIC_BITMAP_DECODER,
        IID_IWIC_IMAGING_FACTORY, WINCODEC_ERR_BADHEADER, WINCODEC_ERR_UNSUPPORTEDOPERATION,
    };
    use crate::win64_os_ext::{default_os_ext, lock_global_os_ext_for_test};
    use std::ffi::c_void;
    use std::ptr;

    fn wrap_riff_webp(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(b"WEBP");
        for (fourcc, payload) in chunks {
            body.extend_from_slice(*fourcc);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if (payload.len() & 1) == 1 {
                body.push(0);
            }
        }
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn make_vp8x(w: u32, h: u32, flags: u8) -> [u8; 10] {
        let mut b = [0u8; 10];
        b[0] = flags;
        let wm1 = w - 1;
        let hm1 = h - 1;
        b[4] = (wm1 & 0xFF) as u8;
        b[5] = ((wm1 >> 8) & 0xFF) as u8;
        b[6] = ((wm1 >> 16) & 0xFF) as u8;
        b[7] = (hm1 & 0xFF) as u8;
        b[8] = ((hm1 >> 8) & 0xFF) as u8;
        b[9] = ((hm1 >> 16) & 0xFF) as u8;
        b
    }

    fn make_anmf(
        rect: [u32; 4],
        duration_ms: u32,
        no_blend: bool,
        dispose_bg: bool,
        vp8l: &[u8],
    ) -> Vec<u8> {
        let [x, y, w, h] = rect;
        let mut out = Vec::new();
        let x2 = x / 2;
        let y2 = y / 2;
        let wm1 = w - 1;
        let hm1 = h - 1;
        out.extend_from_slice(&x2.to_le_bytes()[..3]);
        out.extend_from_slice(&y2.to_le_bytes()[..3]);
        out.extend_from_slice(&wm1.to_le_bytes()[..3]);
        out.extend_from_slice(&hm1.to_le_bytes()[..3]);
        out.extend_from_slice(&duration_ms.to_le_bytes()[..3]);
        let mut flags = 0u8;
        if no_blend {
            flags |= 0x02;
        }
        if dispose_bg {
            flags |= 0x01;
        }
        out.push(flags);
        out.extend_from_slice(b"VP8L");
        out.extend_from_slice(&(vp8l.len() as u32).to_le_bytes());
        out.extend_from_slice(vp8l);
        if (vp8l.len() & 1) == 1 {
            out.push(0);
        }
        out
    }

    struct BitWriter {
        bits: u64,
        count: u32,
        out: Vec<u8>,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bits: 0,
                count: 0,
                out: Vec::new(),
            }
        }
        fn write_bits(&mut self, val: u32, n: u32) {
            self.bits |= u64::from(val) << self.count;
            self.count += n;
            while self.count >= 8 {
                self.out.push((self.bits & 0xFF) as u8);
                self.bits >>= 8;
                self.count -= 8;
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.count > 0 {
                self.out.push((self.bits & 0xFF) as u8);
            }
            self.out
        }
    }

    /// Encodes a solid-color ARGB image as a minimal valid VP8L payload using
    /// single-symbol simple Huffman trees (no transforms, no color cache).
    fn encode_solid_vp8l(w: u32, h: u32, a: u8, r: u8, g: u8, b: u8) -> Vec<u8> {
        let mut bw = BitWriter::new();
        bw.write_bits(u32::from(VP8L_SIGNATURE), 8);
        bw.write_bits(w - 1, 14);
        bw.write_bits(h - 1, 14);
        bw.write_bits(u32::from(a != 255), 1); // alpha_is_used
        bw.write_bits(0, 3); // version
        bw.write_bits(0, 1); // no transforms
        bw.write_bits(0, 1); // no color cache
        bw.write_bits(0, 1); // no meta prefix
        for ch in [g, r, b, a] {
            bw.write_bits(1, 1); // simple code
            bw.write_bits(0, 1); // 1 symbol
            bw.write_bits(1, 1); // 8-bit first symbol
            bw.write_bits(u32::from(ch), 8);
        }
        // Distance tree (single symbol 0)
        bw.write_bits(1, 1);
        bw.write_bits(0, 1);
        bw.write_bits(0, 1);
        bw.write_bits(0, 1);
        bw.finish()
    }

    #[test]
    fn vp8l_solid_and_vp8x_metadata_skip() {
        let vp8l = encode_solid_vp8l(4, 3, 200, 10, 120, 240);
        let simple = wrap_riff_webp(&[(b"VP8L", &vp8l)]);
        let frames = decode_webp(&simple).expect("decode simple VP8L");
        assert_eq!(frames.len(), 1);
        let img = &frames[0];
        assert_eq!(img.width, 4);
        assert_eq!(img.height, 3);
        assert_eq!(img.format, WicPixelFormat::Bgra32);
        assert_eq!(img.container, GUID_CONTAINER_FORMAT_WEBP);
        for px in img.pixels.chunks_exact(4) {
            assert_eq!(px, &[240, 120, 10, 200]);
        }

        // VP8X wrapping ICCP, EXIF, XMP , and VP8L.
        let vp8x = make_vp8x(4, 3, 0x20 | 0x10 | 0x08 | 0x04);
        let ext = wrap_riff_webp(&[
            (b"VP8X", &vp8x),
            (b"ICCP", b"fake-icc-odd!"),
            (b"EXIF", b"fake-exif"),
            (b"XMP ", b"<x/>"),
            (b"VP8L", &vp8l),
        ]);
        let (cont, ext_frames) = decode_image_frames(&ext).expect("decode VP8X");
        assert_eq!(cont, GUID_CONTAINER_FORMAT_WEBP);
        assert_eq!(ext_frames, frames);
    }

    #[test]
    fn vp8l_color_indexing_and_subtract_green() {
        // 2-color palette (red, semi-transparent blue) packed at 1 bpp for 4x1 image.
        let mut bw = BitWriter::new();
        bw.write_bits(u32::from(VP8L_SIGNATURE), 8);
        bw.write_bits(3, 14); // width = 4
        bw.write_bits(0, 14); // height = 1
        bw.write_bits(1, 1); // alpha used
        bw.write_bits(0, 3); // version
                             // Transform 1: color indexing (2 colors)
        bw.write_bits(1, 1);
        bw.write_bits(3, 2); // COLOR_INDEXING_TRANSFORM
        bw.write_bits(1, 8); // color_table_size - 1 = 1 -> 2 colors
                             // Palette sub-image (2x1): no cache, simple 2-symbol green/red/blue/alpha.
                             // Color 0: ARGB(255, 255, 0, 0)
                             // Color 1 delta: want ARGB(128, 0, 0, 255) -> delta mod 256 = (129, 1, 0, 255)
        bw.write_bits(0, 1); // no color cache
                             // green: 0, 0 (1 symbol)
        bw.write_bits(1, 1);
        bw.write_bits(0, 1);
        bw.write_bits(0, 1);
        bw.write_bits(0, 1);
        // red: 255, 1 (2 symbols)
        bw.write_bits(1, 1);
        bw.write_bits(1, 1);
        bw.write_bits(1, 1);
        bw.write_bits(255, 8);
        bw.write_bits(1, 8);
        // blue: 0, 255 (2 symbols)
        bw.write_bits(1, 1);
        bw.write_bits(1, 1);
        bw.write_bits(0, 1);
        bw.write_bits(0, 1);
        bw.write_bits(255, 8);
        // alpha: 255, 129 (2 symbols)
        bw.write_bits(1, 1);
        bw.write_bits(1, 1);
        bw.write_bits(1, 1);
        bw.write_bits(255, 8);
        bw.write_bits(129, 8);
        // dist: single symbol 0
        bw.write_bits(1, 1);
        bw.write_bits(0, 1);
        bw.write_bits(0, 1);
        bw.write_bits(0, 1);
        // Palette pixels: [sym0, sym1]
        bw.write_bits(0, 1); // red=255
        bw.write_bits(0, 1); // blue=0
        bw.write_bits(0, 1); // alpha=255
        bw.write_bits(1, 1); // red=1
        bw.write_bits(1, 1); // blue=255
        bw.write_bits(1, 1); // alpha=129
                             // Transform 2: subtract green
        bw.write_bits(1, 1);
        bw.write_bits(2, 2);
        // End transforms
        bw.write_bits(0, 1);
        // Main packed image is 1x1 (4 pixels packed in 1 green byte = 0b0000_1010 -> [0, 1, 0, 1])
        bw.write_bits(0, 1); // no color cache
        bw.write_bits(0, 1); // no meta prefix
        for ch in [0b0000_1010u8, 0, 0, 0] {
            bw.write_bits(1, 1);
            bw.write_bits(0, 1);
            bw.write_bits(1, 1);
            bw.write_bits(u32::from(ch), 8);
        }
        bw.write_bits(1, 1);
        bw.write_bits(0, 1);
        bw.write_bits(0, 1);
        bw.write_bits(0, 1);

        let webp = wrap_riff_webp(&[(b"VP8L", &bw.finish())]);
        let frames = decode_webp(&webp).expect("decode indexed VP8L");
        assert_eq!(frames.len(), 1);
        let img = &frames[0];
        assert_eq!(img.width, 4);
        assert_eq!(img.height, 1);
        // BGRA order: [0,0,255,255], [255,0,0,128], [0,0,255,255], [255,0,0,128]
        assert_eq!(
            img.pixels,
            vec![0, 0, 255, 255, 255, 0, 0, 128, 0, 0, 255, 255, 255, 0, 0, 128]
        );
    }

    #[test]
    fn anim_anmf_multiframe_blend_and_dispose() {
        let vp8x = make_vp8x(4, 4, 0x02 | 0x10);
        // Background color in BGRA: opaque black [0, 0, 0, 255].
        let anim = [0u8, 0, 0, 255, 0, 0];
        let f0_vp8l = encode_solid_vp8l(2, 2, 255, 200, 0, 0);
        let f0 = make_anmf([0, 0, 2, 2], 100, true, true, &f0_vp8l);
        // Frame 1 blends semi-transparent blue over (0,0) which was disposed to black.
        let f1_vp8l = encode_solid_vp8l(2, 2, 128, 0, 0, 254);
        let f1 = make_anmf([0, 0, 2, 2], 100, false, false, &f1_vp8l);
        // Frame 2 overwrites (2,2).
        let f2_vp8l = encode_solid_vp8l(2, 2, 255, 0, 200, 0);
        let f2 = make_anmf([2, 2, 2, 2], 100, true, false, &f2_vp8l);

        let webp = wrap_riff_webp(&[
            (b"VP8X", &vp8x),
            (b"ANIM", &anim),
            (b"ANMF", &f0),
            (b"ANMF", &f1),
            (b"ANMF", &f2),
        ]);
        let frames = decode_webp(&webp).expect("decode animated WebP");
        assert_eq!(frames.len(), 3);
        // Frame 0: (0,0) is opaque red [0, 0, 200, 255].
        assert_eq!(&frames[0].pixels[0..4], &[0, 0, 200, 255]);
        // Frame 1: (0,0) was disposed to black, blended with alpha=128 blue -> approx [128, 0, 0, 255].
        let px1 = &frames[1].pixels[0..4];
        assert_eq!(px1[1], 0);
        assert_eq!(px1[2], 0);
        assert_eq!(px1[3], 255);
        assert!((127..=129).contains(&px1[0]), "got blue={}", px1[0]);
        // Frame 2: (2,2) is opaque green [0, 200, 0, 255], (0,0) retained from frame 1.
        let p22 = (2 * 4 + 2) * 4;
        assert_eq!(&frames[2].pixels[p22..p22 + 4], &[0, 200, 0, 255]);
        assert_eq!(&frames[2].pixels[0..4], px1);
    }

    #[test]
    fn lossy_vp8_returns_unsupported_and_malformed_inputs_do_not_panic() {
        let trunc_lossy =
            wrap_riff_webp(&[(b"VP8 ", &[0x30, 0x01, 0x00, 0x9D, 0x01, 0x2A, 1, 0, 1, 0])]);
        assert!(decode_webp(&trunc_lossy).is_err());

        // Inter-frame VP8 tag (frame_type = 1) is not valid in WebP.
        let inter_lossy =
            wrap_riff_webp(&[(b"VP8 ", &[0x31, 0x01, 0x00, 0x9D, 0x01, 0x2A, 1, 0, 1, 0])]);
        assert_eq!(
            decode_webp(&inter_lossy),
            Err(WINCODEC_ERR_UNSUPPORTEDOPERATION)
        );

        assert_eq!(decode_webp(b""), Err(WINCODEC_ERR_BADHEADER));
        assert_eq!(
            decode_webp(b"RIFF\x04\x00\x00\x00PNG "),
            Err(WINCODEC_ERR_BADHEADER)
        );

        // Truncated VP8L inside valid RIFF.
        let trunc = wrap_riff_webp(&[(b"VP8L", &[0x2F, 0x00, 0x00])]);
        assert!(decode_webp(&trunc).is_err());

        // Wrong version number (version = 1).
        let mut bad_ver = encode_solid_vp8l(1, 1, 255, 0, 0, 0);
        bad_ver[4] |= 0x20;
        assert_eq!(
            decode_webp(&wrap_riff_webp(&[(b"VP8L", &bad_ver)])),
            Err(WINCODEC_ERR_BADHEADER)
        );

        // Bomb: 16384x16384 exceeds WIC_MAX_DECODED_BYTES (64 MiB).
        let mut bomb_bw = BitWriter::new();
        bomb_bw.write_bits(u32::from(VP8L_SIGNATURE), 8);
        bomb_bw.write_bits(16383, 14);
        bomb_bw.write_bits(16383, 14);
        bomb_bw.write_bits(0, 1);
        bomb_bw.write_bits(0, 3);
        let bomb = wrap_riff_webp(&[(b"VP8L", &bomb_bw.finish())]);
        assert_eq!(decode_webp(&bomb), Err(E_OUTOFMEMORY));

        // 65 ANMF frames exceeds WEBP_MAX_FRAMES (64).
        let vp8x = make_vp8x(2, 2, 0x02);
        let f_vp8l = encode_solid_vp8l(2, 2, 255, 1, 2, 3);
        let f = make_anmf([0, 0, 2, 2], 10, true, false, &f_vp8l);
        let mut chunks: Vec<(&[u8; 4], &[u8])> = vec![(b"VP8X", &vp8x), (b"ANIM", &[0; 6])];
        for _ in 0..=WEBP_MAX_FRAMES {
            chunks.push((b"ANMF", &f));
        }
        assert!(decode_webp(&wrap_riff_webp(&chunks)).is_err());
    }

    #[test]
    fn wic_com_webp_decoder_roundtrip() {
        let _global_lock = lock_global_os_ext_for_test();
        let vp8l = encode_solid_vp8l(2, 2, 255, 11, 22, 33);
        let webp = wrap_riff_webp(&[(b"VP8L", &vp8l)]);

        // Minimal read-only IStream implementation for testing.
        #[repr(C)]
        struct MemStream {
            vtbl: *const usize,
            refs: u32,
            data: Vec<u8>,
            pos: usize,
        }
        unsafe extern "win64" fn stm_qi(
            _this: *mut MemStream,
            _riid: *const crate::d3d12_com::Guid,
            ppv: *mut *mut c_void,
        ) -> i32 {
            unsafe { *ppv = ptr::null_mut() };
            crate::d3d12_com::E_NOINTERFACE
        }
        unsafe extern "win64" fn stm_addref(this: *mut MemStream) -> u32 {
            unsafe {
                (*this).refs += 1;
                (*this).refs
            }
        }
        unsafe extern "win64" fn stm_release(this: *mut MemStream) -> u32 {
            unsafe {
                (*this).refs -= 1;
                let r = (*this).refs;
                if r == 0 {
                    drop(Box::from_raw(this));
                }
                r
            }
        }
        unsafe extern "win64" fn stm_read(
            this: *mut MemStream,
            pv: *mut c_void,
            cb: u32,
            pcb_read: *mut u32,
        ) -> i32 {
            unsafe {
                let s = &mut *this;
                let rem = s.data.len().saturating_sub(s.pos);
                let n = rem.min(cb as usize);
                if n > 0 {
                    ptr::copy_nonoverlapping(s.data.as_ptr().add(s.pos), pv.cast::<u8>(), n);
                    s.pos += n;
                }
                if !pcb_read.is_null() {
                    *pcb_read = n as u32;
                }
                S_OK
            }
        }
        unsafe extern "win64" fn stm_write(
            _this: *mut MemStream,
            _pv: *const c_void,
            _cb: u32,
            _pcb: *mut u32,
        ) -> i32 {
            crate::d3d12_com::E_NOTIMPL
        }
        unsafe extern "win64" fn stm_seek(
            this: *mut MemStream,
            dlib_move: i64,
            dw_origin: u32,
            plib_new_pos: *mut u64,
        ) -> i32 {
            unsafe {
                let s = &mut *this;
                let base = match dw_origin {
                    0 => 0i64,
                    1 => s.pos as i64,
                    2 => s.data.len() as i64,
                    _ => return crate::d3d12_com::E_INVALIDARG,
                };
                let next = base.saturating_add(dlib_move).max(0) as usize;
                s.pos = next.min(s.data.len());
                if !plib_new_pos.is_null() {
                    *plib_new_pos = s.pos as u64;
                }
                S_OK
            }
        }
        let vtbl = Box::leak(Box::new([
            stm_qi as *const () as usize,
            stm_addref as *const () as usize,
            stm_release as *const () as usize,
            stm_read as *const () as usize,
            stm_write as *const () as usize,
            stm_seek as *const () as usize,
        ]));
        let make_stream = |bytes: &[u8]| -> *mut c_void {
            Box::into_raw(Box::new(MemStream {
                vtbl: vtbl.as_ptr(),
                refs: 1,
                data: bytes.to_vec(),
                pos: 0,
            }))
            .cast()
        };
        unsafe fn vslot<T: Copy>(obj: *mut c_void, idx: usize) -> T {
            let vtbl = unsafe { *(obj as *const *const usize) };
            let ptr = unsafe { *vtbl.add(idx) };
            unsafe { std::mem::transmute_copy(&ptr) }
        }

        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
        type FnDecFromStream = unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const crate::d3d12_com::Guid,
            u32,
            *mut *mut c_void,
        ) -> i32;
        type FnGetCont = unsafe extern "win64" fn(*mut c_void, *mut crate::d3d12_com::Guid) -> i32;
        type FnGetFrame = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type FnGetSize = unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32;
        type FnCopyPixels = unsafe extern "win64" fn(
            *mut c_void,
            *const crate::wic_com::WicRect,
            u32,
            u32,
            *mut u8,
        ) -> i32;
        type FnDecInit = unsafe extern "win64" fn(*mut c_void, *mut c_void, u32) -> i32;

        unsafe {
            let mut factory: *mut c_void = ptr::null_mut();
            assert_eq!(
                try_co_create_wic_factory(
                    &CLSID_WIC_IMAGING_FACTORY,
                    ptr::null_mut(),
                    &IID_IWIC_IMAGING_FACTORY,
                    &mut factory,
                ),
                Some(S_OK)
            );
            let rel: FnRelease = vslot(factory, 2);
            let dec_from_stm: FnDecFromStream = vslot(factory, 4);

            let stm = make_stream(&webp);
            let mut dec: *mut c_void = ptr::null_mut();
            assert_eq!(dec_from_stm(factory, stm, ptr::null(), 0, &mut dec), S_OK);
            let rel_stm: FnRelease = vslot(stm, 2);
            assert_eq!(rel_stm(stm), 0);

            let get_cont: FnGetCont = vslot(dec, 5);
            let mut cont = crate::d3d12_com::Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(get_cont(dec, &mut cont), S_OK);
            assert_eq!(cont, GUID_CONTAINER_FORMAT_WEBP);

            let get_frame: FnGetFrame = vslot(dec, 13);
            let mut frame: *mut c_void = ptr::null_mut();
            assert_eq!(get_frame(dec, 0, &mut frame), S_OK);
            let get_size: FnGetSize = vslot(frame, 3);
            let mut w = 0u32;
            let mut h = 0u32;
            assert_eq!(get_size(frame, &mut w, &mut h), S_OK);
            assert_eq!((w, h), (2, 2));

            let copy_px: FnCopyPixels = vslot(frame, 7);
            let mut buf = [0u8; 16];
            assert_eq!(copy_px(frame, ptr::null(), 8, 16, buf.as_mut_ptr()), S_OK);
            assert_eq!(&buf[0..4], &[33, 22, 11, 255]);
            assert_eq!(rel(frame), 0);
            assert_eq!(rel(dec), 0);

            // CoCreateInstance via CLSID_WIC_WEBP_DECODER.
            let mut clsid_dec: *mut c_void = ptr::null_mut();
            assert_eq!(
                try_co_create_wic_factory(
                    &CLSID_WIC_WEBP_DECODER,
                    ptr::null_mut(),
                    &IID_IWIC_BITMAP_DECODER,
                    &mut clsid_dec,
                ),
                Some(S_OK)
            );
            let dec_init: FnDecInit = vslot(clsid_dec, 4);
            let stm2 = make_stream(&webp);
            assert_eq!(dec_init(clsid_dec, stm2, 0), S_OK);
            assert_eq!(rel_stm(stm2), 0);
            assert_eq!(rel(clsid_dec), 0);

            assert_eq!(rel(factory), 0);
        }
        assert_eq!(default_os_ext().wic.active_object_count(), 0);
    }

    #[test]
    fn embedded_real_vp8_lossy_and_alph_wic_roundtrip() {
        const EMBED_LOSSY_32X24_WEBP: &[u8] = &[
            0x52, 0x49, 0x46, 0x46, 0x0E, 0x01, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x20, 0x02, 0x01, 0x00, 0x00, 0xF0, 0x08, 0x00, 0x9D, 0x01, 0x2A, 0x20, 0x00,
            0x18, 0x00, 0x3E, 0x91, 0x3A, 0x9A, 0x48, 0xA5, 0xA3, 0x22, 0xA1, 0x30, 0x18, 0x08,
            0x00, 0xB0, 0x12, 0x09, 0x6C, 0x00, 0x9D, 0x32, 0x84, 0x74, 0x5F, 0x8A, 0x7E, 0x40,
            0x72, 0x87, 0x38, 0x6B, 0x3B, 0xFC, 0x99, 0xFE, 0x01, 0xDA, 0x03, 0xCB, 0xB3, 0x39,
            0x57, 0xFA, 0x06, 0xF2, 0xAF, 0xB0, 0x07, 0xA0, 0x07, 0xEA, 0x07, 0x5A, 0x78, 0x4A,
            0x3D, 0x57, 0x65, 0x7B, 0xBA, 0x0D, 0xF8, 0x4F, 0x32, 0x63, 0x63, 0x0A, 0xDB, 0xF1,
            0x12, 0x40, 0x00, 0xFE, 0xF9, 0x74, 0xF1, 0xEB, 0xFF, 0x8F, 0x66, 0x8F, 0x1F, 0xFB,
            0x71, 0xE8, 0xA1, 0xFC, 0xCA, 0xB6, 0x1C, 0x97, 0x96, 0xD4, 0x4D, 0xF1, 0x36, 0x6D,
            0x9A, 0xAF, 0xDD, 0xB9, 0xF2, 0xD7, 0x34, 0x2B, 0x0B, 0x4A, 0xFE, 0xF0, 0xE4, 0xC1,
            0x30, 0x1F, 0x38, 0x9C, 0xBF, 0xA6, 0x67, 0x39, 0xC3, 0xC5, 0xF0, 0xC7, 0x6A, 0xF3,
            0xDA, 0x9E, 0x9C, 0x14, 0xEB, 0x03, 0xF8, 0x10, 0x21, 0x69, 0x67, 0x70, 0xDA, 0xF3,
            0x66, 0x3C, 0x1D, 0x4F, 0x76, 0x72, 0x51, 0x0E, 0x1A, 0x57, 0x7B, 0xFF, 0x76, 0x72,
            0x51, 0x0E, 0x8F, 0xFB, 0xEF, 0x7A, 0x06, 0x0B, 0x51, 0x44, 0xFF, 0xFF, 0x62, 0x1E,
            0x5F, 0xFD, 0xDB, 0x5F, 0xA0, 0xF6, 0xF4, 0xF5, 0x81, 0x14, 0xF8, 0x27, 0xB1, 0xF0,
            0x5F, 0x2F, 0x07, 0x55, 0x5D, 0x39, 0x15, 0xA1, 0xB7, 0x5A, 0x81, 0x00, 0x48, 0x07,
            0x45, 0xDA, 0xBB, 0x32, 0x8E, 0x46, 0x7B, 0x0B, 0xD1, 0xCF, 0xF9, 0x2F, 0x1C, 0x32,
            0x4D, 0x3C, 0xFE, 0xFF, 0x81, 0xA5, 0xF4, 0xB8, 0xF0, 0x10, 0xEE, 0xAF, 0x6F, 0xBC,
            0x76, 0xD4, 0xFF, 0x80, 0x36, 0xD3, 0x76, 0x76, 0xC2, 0x8B, 0xAF, 0x3E, 0xCD, 0xF3,
            0xFD, 0x0A, 0xDC, 0xD7, 0xBF, 0xF9, 0xF5, 0x29, 0x3C, 0xC0, 0x00, 0x00,
        ];
        const EMBED_ALPH_LOSSY_32X24_WEBP: &[u8] = &[
            0x52, 0x49, 0x46, 0x46, 0xBC, 0x01, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x58, 0x0A, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x17,
            0x00, 0x00, 0x41, 0x4C, 0x50, 0x48, 0x85, 0x00, 0x00, 0x00, 0x05, 0x47, 0x40, 0x20,
            0x08, 0xC1, 0x07, 0xFF, 0xA7, 0xEA, 0x46, 0x44, 0x44, 0x7A, 0x58, 0xE1, 0xB8, 0x91,
            0x24, 0x45, 0xAA, 0x3D, 0xF0, 0x83, 0xFF, 0xFC, 0x67, 0x07, 0xA0, 0x7A, 0xC7, 0x01,
            0x58, 0xFF, 0x4D, 0x38, 0xD5, 0xD4, 0xB8, 0x10, 0xD1, 0x7F, 0x85, 0x6D, 0xDB, 0x36,
            0x76, 0x3A, 0xF9, 0xC9, 0x1A, 0xBD, 0xA6, 0x58, 0x76, 0xC3, 0x58, 0xD8, 0x4C, 0x64,
            0x30, 0xE6, 0x36, 0x99, 0x99, 0x8C, 0x59, 0x93, 0x91, 0xC1, 0x2C, 0x7B, 0xF3, 0xCD,
            0x60, 0x28, 0xBD, 0x25, 0x99, 0x34, 0x97, 0xEB, 0x3F, 0xA2, 0x86, 0xF6, 0x49, 0xC4,
            0x51, 0x52, 0x31, 0x34, 0xB5, 0xDA, 0xD0, 0x64, 0x54, 0x61, 0x54, 0x35, 0x97, 0x64,
            0x54, 0x29, 0x19, 0x51, 0x48, 0x1D, 0x09, 0x02, 0x9F, 0x0E, 0x00, 0xC0, 0xD7, 0x02,
            0xA4, 0x3F, 0x73, 0x41, 0x53, 0x05, 0x17, 0xAC, 0x14, 0xE0, 0x7A, 0xC8, 0xCC, 0x84,
            0xEF, 0x2D, 0x13, 0x00, 0x56, 0x50, 0x38, 0x20, 0x10, 0x01, 0x00, 0x00, 0xF0, 0x08,
            0x00, 0x9D, 0x01, 0x2A, 0x20, 0x00, 0x18, 0x00, 0x3E, 0x91, 0x3A, 0x99, 0x49, 0x25,
            0xA3, 0x22, 0x21, 0x30, 0x18, 0x08, 0x00, 0xB0, 0x12, 0x09, 0x6C, 0x00, 0x9D, 0x32,
            0x84, 0x70, 0x37, 0x92, 0xFE, 0x40, 0x72, 0x86, 0xBD, 0xDE, 0xEE, 0xFF, 0x26, 0x7F,
            0x80, 0x76, 0x80, 0xF2, 0xEC, 0xCE, 0x55, 0xFE, 0x81, 0xBC, 0xAB, 0xD6, 0x01, 0xFA,
            0x81, 0xD6, 0x7A, 0x13, 0x27, 0x23, 0x42, 0x17, 0xF8, 0x98, 0xE4, 0xE6, 0x60, 0x2B,
            0x4F, 0x3A, 0x66, 0x36, 0x95, 0x34, 0x44, 0x90, 0x00, 0xFE, 0xF7, 0xF0, 0x75, 0x23,
            0xDF, 0xFD, 0x6E, 0xD1, 0xA3, 0x78, 0xE5, 0xAB, 0x30, 0xB2, 0x99, 0x7F, 0xC4, 0x05,
            0x6B, 0x83, 0x97, 0xB0, 0xA8, 0x83, 0x66, 0x9D, 0xE8, 0x4C, 0xE8, 0xA3, 0x59, 0xFE,
            0x1C, 0x68, 0x71, 0xA5, 0x35, 0xED, 0x71, 0xD6, 0x54, 0xFF, 0x67, 0xC8, 0x56, 0xE8,
            0x89, 0xE1, 0x0A, 0xFF, 0xDE, 0x54, 0x11, 0xD4, 0x05, 0xA8, 0x6B, 0x5E, 0x5C, 0x8C,
            0x1C, 0x95, 0xC0, 0x76, 0x50, 0x10, 0xB4, 0x9B, 0x63, 0x81, 0x17, 0xFD, 0x2E, 0x0A,
            0x07, 0x47, 0x64, 0x76, 0x2C, 0x9C, 0x80, 0x17, 0x23, 0xE3, 0xEC, 0x74, 0x84, 0x60,
            0xFE, 0xE8, 0xBD, 0x95, 0x8F, 0x3F, 0xEE, 0x75, 0x78, 0x78, 0x94, 0x84, 0xCF, 0x7F,
            0xFD, 0x88, 0x79, 0x7F, 0xF7, 0x6D, 0x7E, 0x83, 0xDB, 0xD3, 0xD6, 0x04, 0x46, 0x21,
            0x3D, 0x8F, 0xF3, 0x75, 0xD3, 0xBA, 0x01, 0xC8, 0xB9, 0x01, 0xB5, 0xDC, 0xB3, 0x2F,
            0x97, 0x34, 0x15, 0x99, 0x62, 0x7B, 0x32, 0x8E, 0x41, 0xBA, 0xEC, 0xDB, 0x9B, 0x7D,
            0x71, 0x54, 0x2F, 0xF7, 0x47, 0xC7, 0x5F, 0xC8, 0xB8, 0x7A, 0xC7, 0xFF, 0x8E, 0x37,
            0xF2, 0xE0, 0x6D, 0xB7, 0x98, 0x50, 0x35, 0x35, 0x25, 0x76, 0xBA, 0x11, 0x9B, 0xD5,
            0x19, 0xE2, 0x33, 0xE5, 0x99, 0xED, 0x31, 0x04, 0x7B, 0xFF, 0x9F, 0x7C, 0x79, 0x69,
            0x28, 0x00, 0x00, 0x00,
        ];

        // 1. Simple lossy VP8 keyframe (32x24 SMPTE bars).
        let (cont, frames) = decode_image_frames(EMBED_LOSSY_32X24_WEBP).expect("decode lossy VP8");
        assert_eq!(cont, GUID_CONTAINER_FORMAT_WEBP);
        assert_eq!(frames.len(), 1);
        let img = &frames[0];
        assert_eq!((img.width, img.height), (32, 24));
        assert_eq!(img.format, WicPixelFormat::Bgra32);
        let bar_samples: &[(usize, [u8; 4])] = &[
            (2, [194, 189, 193, 255]),
            (7, [191, 192, 5, 255]),
            (11, [154, 200, 57, 255]),
            (16, [3, 190, 186, 255]),
            (20, [1, 191, 2, 255]),
            (25, [189, 2, 190, 255]),
            (29, [157, 16, 209, 255]),
        ];
        for &(x, exp_rgba) in bar_samples {
            let off = (4 * 32 + x) * 4;
            let got = &img.pixels[off..off + 4];
            assert!(got[2].abs_diff(exp_rgba[0]) <= 1);
            assert!(got[1].abs_diff(exp_rgba[1]) <= 1);
            assert!(got[0].abs_diff(exp_rgba[2]) <= 1);
            assert_eq!(got[3], exp_rgba[3]);
        }

        // Verify WIC pixel format conversions from decoded lossy VP8 image.
        let rgba = img.convert(WicPixelFormat::Rgba32).expect("to Rgba32");
        let rgb24 = img.convert(WicPixelFormat::Rgb24).expect("to Rgb24");
        let bgr24 = img.convert(WicPixelFormat::Bgr24).expect("to Bgr24");
        let off4 = (4 * 32 + 2) * 4;
        let off3 = (4 * 32 + 2) * 3;
        assert_eq!(
            &rgba.pixels[off4..off4 + 3],
            &[img.pixels[off4 + 2], img.pixels[off4 + 1], img.pixels[off4]]
        );
        assert_eq!(rgba.pixels[off4 + 3], 255);
        assert_eq!(&rgb24.pixels[off3..off3 + 3], &rgba.pixels[off4..off4 + 3]);
        assert_eq!(&bgr24.pixels[off3..off3 + 3], &img.pixels[off4..off4 + 3]);

        // 2. VP8X + ALPH (VP8L-compressed, horizontal filter) + lossy VP8 (32x24).
        let (cont_a, frames_a) =
            decode_image_frames(EMBED_ALPH_LOSSY_32X24_WEBP).expect("decode VP8X+ALPH+VP8");
        assert_eq!(cont_a, GUID_CONTAINER_FORMAT_WEBP);
        assert_eq!(frames_a.len(), 1);
        let imga = &frames_a[0];
        assert_eq!((imga.width, imga.height), (32, 24));
        let alpha_row0: &[u8] = &[1, 0, 0, 0, 0, 0, 0, 0];
        let alpha_row12: &[u8] = &[192, 187, 183, 179, 175, 170, 166, 162];
        let alpha_row23_end: &[u8] = &[255, 255, 255, 252, 248, 243, 239, 235];
        for (x, &ea) in alpha_row0.iter().enumerate() {
            assert_eq!(imga.pixels[x * 4 + 3], ea);
        }
        for (x, &ea) in alpha_row12.iter().enumerate() {
            assert_eq!(imga.pixels[(12 * 32 + x) * 4 + 3], ea);
        }
        for (i, &ea) in alpha_row23_end.iter().enumerate() {
            assert_eq!(imga.pixels[(23 * 32 + 24 + i) * 4 + 3], ea);
        }

        // 3. Raw uncompressed ALPH (method 0) across all 4 filter modes (0..=3).
        let vp8_payload = &EMBED_LOSSY_32X24_WEBP[20..20 + 258];
        let mut raw_alpha = vec![0u8; 32 * 24];
        for y in 0..24usize {
            for x in 0..32usize {
                raw_alpha[y * 32 + x] = ((x * 7 + y * 9) & 0xFF) as u8;
            }
        }
        for filter in 0u8..=3 {
            let mut alph_chunk = Vec::with_capacity(1 + raw_alpha.len());
            alph_chunk.push(filter << 2);
            for y in 0..24usize {
                for x in 0..32usize {
                    let cur = raw_alpha[y * 32 + x];
                    let pred = match filter {
                        0 => 0,
                        1 => {
                            if x == 0 && y == 0 {
                                0
                            } else if x == 0 {
                                raw_alpha[(y - 1) * 32]
                            } else {
                                raw_alpha[y * 32 + x - 1]
                            }
                        }
                        2 => {
                            if x == 0 && y == 0 {
                                0
                            } else if y == 0 {
                                raw_alpha[x - 1]
                            } else {
                                raw_alpha[(y - 1) * 32 + x]
                            }
                        }
                        _ => {
                            if x == 0 && y == 0 {
                                0
                            } else if y == 0 {
                                raw_alpha[x - 1]
                            } else if x == 0 {
                                raw_alpha[(y - 1) * 32]
                            } else {
                                let l = i32::from(raw_alpha[y * 32 + x - 1]);
                                let t = i32::from(raw_alpha[(y - 1) * 32 + x]);
                                let tl = i32::from(raw_alpha[(y - 1) * 32 + x - 1]);
                                (l + t - tl).clamp(0, 255) as u8
                            }
                        }
                    };
                    alph_chunk.push(cur.wrapping_sub(pred));
                }
            }
            let vp8x = make_vp8x(32, 24, 0x10);
            let test_webp = wrap_riff_webp(&[
                (b"VP8X", &vp8x),
                (b"ALPH", &alph_chunk),
                (b"VP8 ", vp8_payload),
            ]);
            let decoded = decode_webp(&test_webp).expect("decode uncompressed ALPH");
            for (i, &ea) in raw_alpha.iter().enumerate() {
                assert_eq!(decoded[0].pixels[i * 4 + 3], ea, "filter {filter} px {i}");
            }
        }

        // 4. Animated ANIM/ANMF wrapping lossy VP8 and ALPH+VP8 frames.
        let alph_payload = &EMBED_ALPH_LOSSY_32X24_WEBP[38..38 + 133];
        let vp8a_payload = &EMBED_ALPH_LOSSY_32X24_WEBP[180..180 + 272];
        let make_lossy_anmf = |alph: Option<&[u8]>, vp8: &[u8], no_blend: bool| -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&0u32.to_le_bytes()[..3]);
            out.extend_from_slice(&0u32.to_le_bytes()[..3]);
            out.extend_from_slice(&31u32.to_le_bytes()[..3]);
            out.extend_from_slice(&23u32.to_le_bytes()[..3]);
            out.extend_from_slice(&100u32.to_le_bytes()[..3]);
            out.push(if no_blend { 0x02 } else { 0x00 });
            if let Some(a) = alph {
                out.extend_from_slice(b"ALPH");
                out.extend_from_slice(&(a.len() as u32).to_le_bytes());
                out.extend_from_slice(a);
                if (a.len() & 1) == 1 {
                    out.push(0);
                }
            }
            out.extend_from_slice(b"VP8 ");
            out.extend_from_slice(&(vp8.len() as u32).to_le_bytes());
            out.extend_from_slice(vp8);
            if (vp8.len() & 1) == 1 {
                out.push(0);
            }
            out
        };
        let anim_webp = wrap_riff_webp(&[
            (b"VP8X", &make_vp8x(32, 24, 0x12)),
            (b"ANIM", &[0, 0, 0, 255, 0, 0]),
            (b"ANMF", &make_lossy_anmf(None, vp8_payload, true)),
            (
                b"ANMF",
                &make_lossy_anmf(Some(alph_payload), vp8a_payload, true),
            ),
        ]);
        let anim_frames = decode_webp(&anim_webp).expect("decode animated lossy WebP");
        assert_eq!(anim_frames.len(), 2);
        assert_eq!(anim_frames[0].pixels, img.pixels);
        assert_eq!(anim_frames[1].pixels, imga.pixels);

        // 5. End-to-end IWICImagingFactory decoding of lossy VP8 and VP8X+ALPH+VP8.
        let _global_lock = lock_global_os_ext_for_test();
        #[repr(C)]
        struct MemStream {
            vtbl: *const usize,
            refs: u32,
            data: Vec<u8>,
            pos: usize,
        }
        unsafe extern "win64" fn stm_qi(
            _this: *mut MemStream,
            _riid: *const crate::d3d12_com::Guid,
            ppv: *mut *mut c_void,
        ) -> i32 {
            unsafe { *ppv = ptr::null_mut() };
            crate::d3d12_com::E_NOINTERFACE
        }
        unsafe extern "win64" fn stm_addref(this: *mut MemStream) -> u32 {
            unsafe {
                (*this).refs += 1;
                (*this).refs
            }
        }
        unsafe extern "win64" fn stm_release(this: *mut MemStream) -> u32 {
            unsafe {
                (*this).refs -= 1;
                let r = (*this).refs;
                if r == 0 {
                    drop(Box::from_raw(this));
                }
                r
            }
        }
        unsafe extern "win64" fn stm_read(
            this: *mut MemStream,
            pv: *mut c_void,
            cb: u32,
            pcb_read: *mut u32,
        ) -> i32 {
            unsafe {
                let s = &mut *this;
                let rem = s.data.len().saturating_sub(s.pos);
                let n = rem.min(cb as usize);
                if n > 0 {
                    ptr::copy_nonoverlapping(s.data.as_ptr().add(s.pos), pv.cast::<u8>(), n);
                    s.pos += n;
                }
                if !pcb_read.is_null() {
                    *pcb_read = n as u32;
                }
                S_OK
            }
        }
        unsafe extern "win64" fn stm_write(
            _this: *mut MemStream,
            _pv: *const c_void,
            _cb: u32,
            _pcb: *mut u32,
        ) -> i32 {
            crate::d3d12_com::E_NOTIMPL
        }
        unsafe extern "win64" fn stm_seek(
            this: *mut MemStream,
            dlib_move: i64,
            dw_origin: u32,
            plib_new_pos: *mut u64,
        ) -> i32 {
            unsafe {
                let s = &mut *this;
                let base = match dw_origin {
                    0 => 0i64,
                    1 => s.pos as i64,
                    2 => s.data.len() as i64,
                    _ => return crate::d3d12_com::E_INVALIDARG,
                };
                let next = base.saturating_add(dlib_move).max(0) as usize;
                s.pos = next.min(s.data.len());
                if !plib_new_pos.is_null() {
                    *plib_new_pos = s.pos as u64;
                }
                S_OK
            }
        }
        let vtbl = Box::leak(Box::new([
            stm_qi as *const () as usize,
            stm_addref as *const () as usize,
            stm_release as *const () as usize,
            stm_read as *const () as usize,
            stm_write as *const () as usize,
            stm_seek as *const () as usize,
        ]));
        unsafe fn vslot<T: Copy>(obj: *mut c_void, idx: usize) -> T {
            let vtbl = unsafe { *(obj as *const *const usize) };
            let ptr = unsafe { *vtbl.add(idx) };
            unsafe { std::mem::transmute_copy(&ptr) }
        }
        type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
        type FnDecFromStream = unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const crate::d3d12_com::Guid,
            u32,
            *mut *mut c_void,
        ) -> i32;
        type FnGetFrame = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        type FnGetSize = unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32;
        type FnCopyPixels = unsafe extern "win64" fn(
            *mut c_void,
            *const crate::wic_com::WicRect,
            u32,
            u32,
            *mut u8,
        ) -> i32;

        unsafe {
            let mut factory: *mut c_void = ptr::null_mut();
            assert_eq!(
                try_co_create_wic_factory(
                    &CLSID_WIC_IMAGING_FACTORY,
                    ptr::null_mut(),
                    &IID_IWIC_IMAGING_FACTORY,
                    &mut factory,
                ),
                Some(S_OK)
            );
            let rel: FnRelease = vslot(factory, 2);
            let dec_from_stm: FnDecFromStream = vslot(factory, 4);

            for (bytes, expected) in [
                (EMBED_LOSSY_32X24_WEBP, &img.pixels),
                (EMBED_ALPH_LOSSY_32X24_WEBP, &imga.pixels),
            ] {
                let stm: *mut c_void = Box::into_raw(Box::new(MemStream {
                    vtbl: vtbl.as_ptr(),
                    refs: 1,
                    data: bytes.to_vec(),
                    pos: 0,
                }))
                .cast();
                let mut dec: *mut c_void = ptr::null_mut();
                assert_eq!(dec_from_stm(factory, stm, ptr::null(), 0, &mut dec), S_OK);
                let rel_stm: FnRelease = vslot(stm, 2);
                assert_eq!(rel_stm(stm), 0);
                let get_frame: FnGetFrame = vslot(dec, 13);
                let mut frame: *mut c_void = ptr::null_mut();
                assert_eq!(get_frame(dec, 0, &mut frame), S_OK);
                let get_size: FnGetSize = vslot(frame, 3);
                let (mut w, mut h) = (0u32, 0u32);
                assert_eq!(get_size(frame, &mut w, &mut h), S_OK);
                assert_eq!((w, h), (32, 24));
                let copy_px: FnCopyPixels = vslot(frame, 7);
                let mut buf = vec![0u8; 32 * 24 * 4];
                assert_eq!(
                    copy_px(
                        frame,
                        ptr::null(),
                        32 * 4,
                        buf.len() as u32,
                        buf.as_mut_ptr()
                    ),
                    S_OK
                );
                assert_eq!(&buf, expected);
                assert_eq!(rel(frame), 0);
                assert_eq!(rel(dec), 0);
            }
            assert_eq!(rel(factory), 0);
        }
        assert_eq!(default_os_ext().wic.active_object_count(), 0);
    }

    #[test]
    fn select_predictor_tie_picks_top() {
        // Exact tie encountered in real high-entropy noise image: |T - TL| == |L - TL| == 355.
        let left = (209u32 << 24) | (235 << 16) | (214 << 8) | 167;
        let top = (88u32 << 24) | (81 << 16) | (141 << 8) | 243;
        let top_left = (194u32 << 24) | (111 << 16) | (83 << 8) | 82;
        assert_eq!(select_predictor(left, top, top_left), top);
    }

    #[test]
    fn embedded_real_vp8l_bit_exact() {
        // Real libwebp lossless test streams generated externally at test time and checked
        // bit-exact (0 differing bytes across B, G, R, A) against their exact formulas.
        const GRAD_64X48_WEBP: &[u8] = &[
            0x52, 0x49, 0x46, 0x46, 0x48, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x4C, 0x3B, 0x00, 0x00, 0x00, 0x2F, 0x3F, 0xC0, 0x0B, 0x00, 0xB9, 0x8C, 0xE8,
            0x7F, 0x0C, 0x80, 0x84, 0xF0, 0x7F, 0xBC, 0x3C, 0xE0, 0xD1, 0xFF, 0x94, 0x3D, 0xD4,
            0xB6, 0x6D, 0xC3, 0xC8, 0x4E, 0xF2, 0xFF, 0xE1, 0x6D, 0x0C, 0x14, 0xA4, 0x6D, 0xC0,
            0xA2, 0x9D, 0x28, 0x68, 0xDB, 0x86, 0xC5, 0x7D, 0x5B, 0x62, 0x02, 0x88, 0x00, 0x00,
            0x68, 0xEB, 0x0A, 0xF7, 0x43, 0xBB, 0xFF, 0xAF, 0x00, 0x00,
        ];
        const PAL4_31X19_WEBP: &[u8] = &[
            0x52, 0x49, 0x46, 0x46, 0x4E, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x4C, 0x42, 0x00, 0x00, 0x00, 0x2F, 0x1E, 0x80, 0x04, 0x10, 0x1F, 0x20, 0x20,
            0x21, 0xF2, 0xC6, 0x6C, 0x4F, 0xDD, 0x10, 0x08, 0x10, 0x76, 0x5C, 0x3B, 0x25, 0x10,
            0x48, 0x72, 0xDA, 0x9F, 0x6D, 0x81, 0x40, 0x92, 0xBF, 0xCF, 0x7C, 0xC7, 0x98, 0xD1,
            0x55, 0x41, 0x4D, 0x23, 0x29, 0x50, 0x79, 0x2E, 0x78, 0x5C, 0x20, 0x0D, 0x07, 0xE8,
            0xC4, 0xCB, 0x52, 0xD2, 0x47, 0xF4, 0x7F, 0x11, 0x96, 0xB2, 0xA9, 0xEC, 0x18, 0xD2,
            0xDB, 0x36,
        ];
        const SMALL_ALPHA_WEBP: &[u8] = &[
            0x52, 0x49, 0x46, 0x46, 0x90, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x4C, 0x83, 0x00, 0x00, 0x00, 0x2F, 0x10, 0x00, 0x03, 0x10, 0x67, 0x20, 0x10,
            0x48, 0xC2, 0x19, 0x7B, 0x6C, 0x82, 0x6C, 0x9B, 0x9A, 0xCC, 0x1F, 0xEB, 0x24, 0x27,
            0xCC, 0x36, 0xEA, 0x7B, 0x30, 0xE7, 0xCF, 0x71, 0x44, 0x04, 0x92, 0x36, 0x36, 0x1F,
            0x4F, 0xFE, 0xE8, 0x1D, 0x13, 0x88, 0x33, 0xB0, 0x81, 0x04, 0xC6, 0x20, 0x30, 0x0A,
            0x00, 0x18, 0x92, 0xE3, 0xB9, 0xF7, 0x95, 0x60, 0x36, 0x01, 0x59, 0x66, 0x1A, 0xE8,
            0xA0, 0x01, 0x15, 0x68, 0x20, 0xC2, 0x1E, 0x0D, 0x88, 0x35, 0x3A, 0x44, 0xF4, 0xBF,
            0x07, 0xC1, 0xC7, 0x50, 0x52, 0x7E, 0xC6, 0x18, 0x7C, 0xCC, 0x25, 0xD5, 0xD1, 0xC7,
            0xE0, 0x53, 0x7E, 0xDA, 0xC0, 0xA9, 0x3F, 0xE7, 0x69, 0x1D, 0xF5, 0x6F, 0x03, 0x39,
            0xA4, 0xDB, 0x1A, 0xD0, 0x48, 0x0E, 0x0D, 0x58, 0xA3, 0x1D, 0xD2, 0x65, 0x0D, 0x58,
            0x45, 0x0E, 0x25, 0x70, 0x2E, 0xD1, 0x21, 0x57, 0xCE, 0x25, 0x38, 0x00,
        ];
        const ANIM_PARTIAL_WEBP: &[u8] = &[
            0x52, 0x49, 0x46, 0x46, 0xD0, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50,
            0x38, 0x58, 0x0A, 0x00, 0x00, 0x00, 0x12, 0x00, 0x00, 0x00, 0x27, 0x00, 0x00, 0x1D,
            0x00, 0x00, 0x41, 0x4E, 0x49, 0x4D, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x41, 0x4E, 0x4D, 0x46, 0x2A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x27, 0x00, 0x00, 0x1D, 0x00, 0x00, 0x64, 0x00, 0x00, 0x02, 0x56, 0x50,
            0x38, 0x4C, 0x11, 0x00, 0x00, 0x00, 0x2F, 0x27, 0x40, 0x07, 0x00, 0x07, 0x50, 0x94,
            0x52, 0x94, 0xA7, 0xFF, 0x81, 0x88, 0xE8, 0x7F, 0x00, 0x00, 0x41, 0x4E, 0x4D, 0x46,
            0x2A, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x03, 0x00, 0x00, 0x13, 0x00, 0x00, 0x0D,
            0x00, 0x00, 0x64, 0x00, 0x00, 0x00, 0x56, 0x50, 0x38, 0x4C, 0x11, 0x00, 0x00, 0x00,
            0x2F, 0x13, 0x40, 0x03, 0x00, 0x07, 0x50, 0xA8, 0xFE, 0x17, 0xA5, 0xFF, 0x81, 0x88,
            0xE8, 0x7F, 0x00, 0x00, 0x41, 0x4E, 0x4D, 0x46, 0x40, 0x00, 0x00, 0x00, 0x04, 0x00,
            0x00, 0x03, 0x00, 0x00, 0x19, 0x00, 0x00, 0x13, 0x00, 0x00, 0x64, 0x00, 0x00, 0x02,
            0x56, 0x50, 0x38, 0x4C, 0x27, 0x00, 0x00, 0x00, 0x2F, 0x19, 0xC0, 0x04, 0x10, 0x0F,
            0x70, 0x26, 0xEE, 0xA3, 0xB0, 0x1F, 0x8F, 0xF8, 0x4B, 0xB4, 0x91, 0x06, 0x45, 0x6D,
            0xDB, 0x40, 0x91, 0x06, 0x6C, 0xFC, 0x51, 0xE5, 0xB7, 0x93, 0x40, 0x44, 0xFF, 0x43,
            0x8D, 0x3A, 0x81, 0x57, 0x00, 0x00,
        ];

        // 1. grad_64x48 (predictor transform, odd VP8L chunk size).
        let grad = decode_webp(GRAD_64X48_WEBP).expect("decode grad_64x48");
        assert_eq!(grad.len(), 1);
        assert_eq!((grad[0].width, grad[0].height), (64, 48));
        for y in 0..48usize {
            for x in 0..64usize {
                let i = (y * 64 + x) * 4;
                let r = (x * 4) as u8;
                let g = (y * 5) as u8;
                let b = (x * 3 + y * 7) as u8;
                assert_eq!(&grad[0].pixels[i..i + 4], &[b, g, r, 255]);
            }
        }

        // 2. pal4_31x19 (color-indexing 2 bpp packing + alpha).
        let pal4 = decode_webp(PAL4_31X19_WEBP).expect("decode pal4_31x19");
        assert_eq!(pal4.len(), 1);
        assert_eq!((pal4[0].width, pal4[0].height), (31, 19));
        for y in 0..19usize {
            for x in 0..31usize {
                let i = (y * 31 + x) * 4;
                let exp = match (x + y) % 4 {
                    0 => [0, 0, 255, 255],
                    1 => [0, 255, 0, 255],
                    2 => [255, 40, 40, 255],
                    _ => [50, 200, 200, 180],
                };
                assert_eq!(&pal4[0].pixels[i..i + 4], &exp);
            }
        }

        // 3. small_alpha (17x13 color-indexing + alpha, odd VP8L chunk size).
        let small = decode_webp(SMALL_ALPHA_WEBP).expect("decode small_alpha");
        assert_eq!(small.len(), 1);
        assert_eq!((small[0].width, small[0].height), (17, 13));
        for y in 0..13usize {
            for x in 0..17usize {
                let i = (y * 17 + x) * 4;
                let r = if x < 8 { 255 } else { 30 };
                let g = if y < 6 { 200 } else { 40 };
                let b = if x + y < 15 { 220 } else { 10 };
                let a = if (x + y) % 3 == 0 { 128 } else { 255 };
                assert_eq!(&small[0].pixels[i..i + 4], &[b, g, r, a]);
            }
        }

        // 4. anim_partial (40x30 x 3 frames, VP8X + ANIM + ANMF partial rects).
        let anim = decode_webp(ANIM_PARTIAL_WEBP).expect("decode anim_partial");
        assert_eq!(anim.len(), 3);
        let bg = [60u8, 40, 20, 255];
        for px in anim[0].pixels.chunks_exact(4) {
            assert_eq!(px, &bg);
        }
        for y in 0..30usize {
            for x in 0..40usize {
                let i = (y * 40 + x) * 4;
                let exp1 = if (8..28).contains(&x) && (6..20).contains(&y) {
                    [40, 80, 255, 255]
                } else {
                    bg
                };
                assert_eq!(&anim[1].pixels[i..i + 4], &exp1);
                let exp2 = if (14..34).contains(&x) && (10..26).contains(&y) {
                    [120, 220, 40, 180]
                } else {
                    bg
                };
                assert_eq!(&anim[2].pixels[i..i + 4], &exp2);
            }
        }
    }
}
