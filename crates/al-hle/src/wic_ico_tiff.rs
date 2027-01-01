//! Pure-Rust ICO/CUR and baseline TIFF decoders for WIC (`windowscodecs.dll`).
//!
//! Zero external crates: uses Rust `std` plus shared helpers from `wic_com`.
//!
//! Supports:
//! - Multi-frame ICO (type 1) and CUR (type 2) containers with strict bounds,
//!   overlap rejection, max 64 frames, and max 1024 px dimensions.
//!   - PNG-compressed Vista+ entries (delegates to `wic_com::decode_png`).
//!   - BMP/DIB entries (1/4/8-bit paletted, 24-bit BGR, 32-bit BGRA) with
//!     bottom-up flip and 1-bit AND mask transparency.
//! - Little-endian (`II`) and big-endian (`MM`) TIFF with multi-page IFD chains,
//!   cycle detection, and max 64 pages.
//!   - Compression: uncompressed (1), LZW (5, MSB-first early-change-by-1),
//!     Deflate/ZIP (8 and 32946, reusing `wic_com::inflate_zlib_bounded`),
//!     and PackBits RLE (32773).
//!   - Predictor 2 (horizontal differencing) for 8-bit and 16-bit samples.
//!   - Photometric interpretations: WhiteIsZero (0), BlackIsZero (1), RGB (2),
//!     and Palette/ColorMap (3), with optional ExtraSamples alpha.
//!   - Strip and tiled layouts, chunky (1) and planar (2) configurations,
//!     1/4/8/16 bits per sample, and `XResolution`/`YResolution`/`ResolutionUnit` DPI.

use crate::d3d12_com::E_OUTOFMEMORY;
use crate::wic_com::{
    decode_png, inflate_zlib_bounded, validate_image_dims, DecodedImage, WicPixelFormat,
    GUID_CONTAINER_FORMAT_ICO, GUID_CONTAINER_FORMAT_TIFF, WIC_MAX_DECODED_BYTES,
    WIC_MAX_IMAGE_DIM, WINCODEC_ERR_BADHEADER, WINCODEC_ERR_BADIMAGE,
    WINCODEC_ERR_UNSUPPORTEDOPERATION, WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT,
};
use std::collections::BTreeSet;

/// Maximum number of frames accepted from a single ICO/CUR stream.
pub const ICO_MAX_FRAMES: usize = 64;
/// Maximum width or height (in pixels) accepted for any ICO/CUR entry.
pub const ICO_MAX_DIM: u32 = 1024;
/// Maximum number of pages accepted from a single TIFF IFD chain.
pub const TIFF_MAX_PAGES: usize = 64;
/// Maximum number of directory entries accepted per TIFF IFD.
const TIFF_MAX_IFD_ENTRIES: usize = 4096;
/// Maximum number of integer values read for any single TIFF array tag.
const TIFF_MAX_TAG_VALUES: usize = 65_536;

const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// Fast signature probe for ICO/CUR streams (`ICONDIR` + first entry bounds).
#[must_use]
pub(crate) fn is_ico_or_cur(data: &[u8]) -> bool {
    if data.len() < 22 || data[0] != 0 || data[1] != 0 {
        return false;
    }
    let kind = u16::from_le_bytes([data[2], data[3]]);
    let count = usize::from(u16::from_le_bytes([data[4], data[5]]));
    if !matches!(kind, 1 | 2) || count == 0 || count > ICO_MAX_FRAMES {
        return false;
    }
    let Some(dir_end) = 6usize.checked_add(count * 16) else {
        return false;
    };
    if data.len() < dir_end {
        return false;
    }
    let size = u32::from_le_bytes([data[14], data[15], data[16], data[17]]) as usize;
    let offset = u32::from_le_bytes([data[18], data[19], data[20], data[21]]) as usize;
    size >= 8 && offset >= dir_end && offset.checked_add(size).is_some_and(|e| e <= data.len())
}

/// Fast signature probe for little-endian (`II`) and big-endian (`MM`) TIFF streams.
#[must_use]
pub(crate) fn is_tiff(data: &[u8]) -> bool {
    data.starts_with(b"II\x2a\x00") || data.starts_with(b"MM\x00\x2a")
}

// ---- ICO / CUR Multi-Frame Decoder ----

#[derive(Clone, Copy)]
struct IcoEntry {
    offset: usize,
    size: usize,
}

fn read_le_u16(data: &[u8], off: usize) -> Result<u16, i32> {
    let end = off.checked_add(2).ok_or(WINCODEC_ERR_BADHEADER)?;
    let b = data.get(off..end).ok_or(WINCODEC_ERR_BADHEADER)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_le_u32(data: &[u8], off: usize) -> Result<u32, i32> {
    let end = off.checked_add(4).ok_or(WINCODEC_ERR_BADHEADER)?;
    let b = data.get(off..end).ok_or(WINCODEC_ERR_BADHEADER)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_le_i32(data: &[u8], off: usize) -> Result<i32, i32> {
    let end = off.checked_add(4).ok_or(WINCODEC_ERR_BADHEADER)?;
    let b = data.get(off..end).ok_or(WINCODEC_ERR_BADHEADER)?;
    Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn decode_ico_dib(entry: &[u8]) -> Result<DecodedImage, i32> {
    if entry.len() < 40 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let bi_size = read_le_u32(entry, 0)? as usize;
    if bi_size < 40 || bi_size > entry.len() {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let raw_w = read_le_i32(entry, 4)?;
    let raw_h = read_le_i32(entry, 8)?;
    let planes = read_le_u16(entry, 12)?;
    let bit_count = read_le_u16(entry, 14)?;
    let compression = read_le_u32(entry, 16)?;
    let clr_used = read_le_u32(entry, 32)?;

    if raw_w <= 0 || raw_h <= 0 || raw_h % 2 != 0 || planes != 1 || compression != 0 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let width = raw_w as u32;
    let height = (raw_h / 2) as u32;
    if width == 0 || height == 0 || width > ICO_MAX_DIM || height > ICO_MAX_DIM {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    if !matches!(bit_count, 1 | 4 | 8 | 24 | 32) {
        return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
    }

    let out_len = validate_image_dims(width, height, 4)?;
    let w = width as usize;
    let h = height as usize;
    let bpp = usize::from(bit_count);

    let (pal_count, palette_off) = if bpp <= 8 {
        let max_colors = 1usize << bpp;
        let used = if clr_used == 0 {
            max_colors
        } else {
            let u = clr_used as usize;
            if u > max_colors {
                return Err(WINCODEC_ERR_BADHEADER);
            }
            u
        };
        (used, bi_size)
    } else {
        (0usize, bi_size)
    };

    let pal_bytes = pal_count.checked_mul(4).ok_or(WINCODEC_ERR_BADIMAGE)?;
    let xor_off = palette_off
        .checked_add(pal_bytes)
        .ok_or(WINCODEC_ERR_BADIMAGE)?;
    if xor_off > entry.len() {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let palette = &entry[palette_off..xor_off];

    let xor_row_bits = w.checked_mul(bpp).ok_or(E_OUTOFMEMORY)?;
    let xor_stride = xor_row_bits
        .checked_add(31)
        .ok_or(E_OUTOFMEMORY)?
        .div_euclid(32)
        .checked_mul(4)
        .ok_or(E_OUTOFMEMORY)?;
    let xor_bytes = xor_stride.checked_mul(h).ok_or(E_OUTOFMEMORY)?;
    let and_off = xor_off
        .checked_add(xor_bytes)
        .ok_or(WINCODEC_ERR_BADIMAGE)?;
    if and_off > entry.len() {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let xor_data = &entry[xor_off..and_off];

    let and_stride = w
        .checked_add(31)
        .ok_or(E_OUTOFMEMORY)?
        .div_euclid(32)
        .checked_mul(4)
        .ok_or(E_OUTOFMEMORY)?;
    let and_bytes = and_stride.checked_mul(h).ok_or(E_OUTOFMEMORY)?;
    let and_data = if let Some(and_end) = and_off.checked_add(and_bytes) {
        if and_end <= entry.len() {
            Some(&entry[and_off..and_end])
        } else {
            None
        }
    } else {
        None
    };

    if bpp <= 24 && and_data.is_none() {
        return Err(WINCODEC_ERR_BADIMAGE);
    }

    let mut pixels = vec![0u8; out_len];
    let mut any_nonzero_alpha = false;

    for y in 0..h {
        let src_y = h - 1 - y;
        let xor_row = &xor_data[src_y * xor_stride..(src_y + 1) * xor_stride];
        let dst_row = &mut pixels[y * w * 4..(y + 1) * w * 4];
        let and_row = and_data.map(|a| &a[src_y * and_stride..(src_y + 1) * and_stride]);

        for x in 0..w {
            let (b, g, r, mut a) = match bit_count {
                1 => {
                    let idx = usize::from((xor_row[x >> 3] >> (7 - (x & 7))) & 1);
                    if idx >= pal_count {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                    let po = idx * 4;
                    (palette[po], palette[po + 1], palette[po + 2], 255u8)
                }
                4 => {
                    let byte = xor_row[x >> 1];
                    let idx = usize::from(if (x & 1) == 0 { byte >> 4 } else { byte & 0x0F });
                    if idx >= pal_count {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                    let po = idx * 4;
                    (palette[po], palette[po + 1], palette[po + 2], 255u8)
                }
                8 => {
                    let idx = usize::from(xor_row[x]);
                    if idx >= pal_count {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                    let po = idx * 4;
                    (palette[po], palette[po + 1], palette[po + 2], 255u8)
                }
                24 => {
                    let so = x * 3;
                    (xor_row[so], xor_row[so + 1], xor_row[so + 2], 255u8)
                }
                32 => {
                    let so = x * 4;
                    let alpha = xor_row[so + 3];
                    if alpha != 0 {
                        any_nonzero_alpha = true;
                    }
                    (xor_row[so], xor_row[so + 1], xor_row[so + 2], alpha)
                }
                _ => return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT),
            };

            if bit_count <= 24 {
                if let Some(mask) = and_row {
                    let transparent = ((mask[x >> 3] >> (7 - (x & 7))) & 1) != 0;
                    a = if transparent { 0 } else { 255 };
                }
            }

            let d = x * 4;
            dst_row[d] = b;
            dst_row[d + 1] = g;
            dst_row[d + 2] = r;
            dst_row[d + 3] = a;
        }
    }

    // For 32-bit DIB entries where every XOR alpha byte is 0, apply the 1-bit AND mask.
    if bit_count == 32 && !any_nonzero_alpha {
        if let Some(mask_all) = and_data {
            for y in 0..h {
                let src_y = h - 1 - y;
                let and_row = &mask_all[src_y * and_stride..(src_y + 1) * and_stride];
                let dst_row = &mut pixels[y * w * 4..(y + 1) * w * 4];
                for x in 0..w {
                    let transparent = ((and_row[x >> 3] >> (7 - (x & 7))) & 1) != 0;
                    dst_row[x * 4 + 3] = if transparent { 0 } else { 255 };
                }
            }
        }
    }

    Ok(DecodedImage {
        width,
        height,
        format: WicPixelFormat::Bgra32,
        container: GUID_CONTAINER_FORMAT_ICO,
        pixels,
    })
}

/// Decodes all entries of an ICO (type 1) or CUR (type 2) container into `32bppBGRA` frames.
pub fn decode_ico(data: &[u8]) -> Result<Vec<DecodedImage>, i32> {
    if data.len() > crate::wic_com::WIC_MAX_INPUT_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    if data.len() < 6 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let reserved = read_le_u16(data, 0)?;
    let image_type = read_le_u16(data, 2)?;
    let count = usize::from(read_le_u16(data, 4)?);

    if reserved != 0 || !matches!(image_type, 1 | 2) || count == 0 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    if count > ICO_MAX_FRAMES {
        return Err(E_OUTOFMEMORY);
    }
    let dir_end = 6usize
        .checked_add(count.checked_mul(16).ok_or(WINCODEC_ERR_BADHEADER)?)
        .ok_or(WINCODEC_ERR_BADHEADER)?;
    if dir_end > data.len() {
        return Err(WINCODEC_ERR_BADHEADER);
    }

    let mut entries = Vec::with_capacity(count);
    let mut ranges = Vec::with_capacity(count);

    for i in 0..count {
        let base = 6 + i * 16;
        let dir_w = if data[base] == 0 {
            256u32
        } else {
            u32::from(data[base])
        };
        let dir_h = if data[base + 1] == 0 {
            256u32
        } else {
            u32::from(data[base + 1])
        };
        if dir_w > ICO_MAX_DIM || dir_h > ICO_MAX_DIM {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let image_size = read_le_u32(data, base + 8)? as usize;
        let image_offset = read_le_u32(data, base + 12)? as usize;
        if image_size == 0 || image_offset < dir_end {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let end = image_offset
            .checked_add(image_size)
            .ok_or(WINCODEC_ERR_BADIMAGE)?;
        if end > data.len() {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        entries.push(IcoEntry {
            offset: image_offset,
            size: image_size,
        });
        ranges.push((image_offset, end));
    }

    // Reject overlapping entry payloads.
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
    }

    let mut frames = Vec::with_capacity(count);
    let mut cumulative_bytes = 0usize;

    for e in entries {
        let slice = &data[e.offset..e.offset + e.size];
        let mut frame = if slice.starts_with(PNG_SIG) {
            let png = decode_png(slice)?;
            if png.width == 0
                || png.height == 0
                || png.width > ICO_MAX_DIM
                || png.height > ICO_MAX_DIM
            {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            let mut bgra = png.convert(WicPixelFormat::Bgra32)?;
            bgra.container = GUID_CONTAINER_FORMAT_ICO;
            bgra
        } else {
            decode_ico_dib(slice)?
        };
        frame.container = GUID_CONTAINER_FORMAT_ICO;
        cumulative_bytes = cumulative_bytes
            .checked_add(frame.pixels.len())
            .ok_or(E_OUTOFMEMORY)?;
        if cumulative_bytes > WIC_MAX_DECODED_BYTES {
            return Err(E_OUTOFMEMORY);
        }
        frames.push(frame);
    }

    Ok(frames)
}

// ---- Baseline TIFF Decoder ----

struct TiffReader<'a> {
    data: &'a [u8],
    le: bool,
}

impl<'a> TiffReader<'a> {
    fn read_u16(&self, off: usize) -> Result<u16, i32> {
        let end = off.checked_add(2).ok_or(WINCODEC_ERR_BADHEADER)?;
        let b = self.data.get(off..end).ok_or(WINCODEC_ERR_BADHEADER)?;
        Ok(if self.le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    }

    fn read_u32(&self, off: usize) -> Result<u32, i32> {
        let end = off.checked_add(4).ok_or(WINCODEC_ERR_BADHEADER)?;
        let b = self.data.get(off..end).ok_or(WINCODEC_ERR_BADHEADER)?;
        Ok(if self.le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    }

    fn read_entry_ints(&self, entry: &IfdEntry, max_count: usize) -> Result<Vec<u64>, i32> {
        let elem_size = match entry.field_type {
            1 | 2 | 6 | 7 => 1usize,
            3 | 8 => 2usize,
            4 | 9 => 4usize,
            _ => return Err(WINCODEC_ERR_BADHEADER),
        };
        let count = entry.count as usize;
        if count > max_count {
            return Err(E_OUTOFMEMORY);
        }
        let total = count.checked_mul(elem_size).ok_or(WINCODEC_ERR_BADHEADER)?;
        let raw_bytes: &[u8] = if total <= 4 {
            &entry.raw_val[..total]
        } else {
            let off = self.u32_from_inline(&entry.raw_val) as usize;
            let end = off.checked_add(total).ok_or(WINCODEC_ERR_BADHEADER)?;
            self.data.get(off..end).ok_or(WINCODEC_ERR_BADHEADER)?
        };
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let s = i * elem_size;
            let v = match elem_size {
                1 => u64::from(raw_bytes[s]),
                2 => u64::from(if self.le {
                    u16::from_le_bytes([raw_bytes[s], raw_bytes[s + 1]])
                } else {
                    u16::from_be_bytes([raw_bytes[s], raw_bytes[s + 1]])
                }),
                4 => u64::from(if self.le {
                    u32::from_le_bytes([
                        raw_bytes[s],
                        raw_bytes[s + 1],
                        raw_bytes[s + 2],
                        raw_bytes[s + 3],
                    ])
                } else {
                    u32::from_be_bytes([
                        raw_bytes[s],
                        raw_bytes[s + 1],
                        raw_bytes[s + 2],
                        raw_bytes[s + 3],
                    ])
                }),
                _ => return Err(WINCODEC_ERR_BADHEADER),
            };
            out.push(v);
        }
        Ok(out)
    }

    fn read_entry_rational(&self, entry: &IfdEntry) -> Result<Option<f64>, i32> {
        if entry.count == 0 {
            return Ok(None);
        }
        match entry.field_type {
            5 => {
                let off = self.u32_from_inline(&entry.raw_val) as usize;
                let end = off.checked_add(8).ok_or(WINCODEC_ERR_BADHEADER)?;
                if end > self.data.len() {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                let num = self.read_u32(off)?;
                let den = self.read_u32(off + 4)?;
                if den == 0 {
                    Ok(None)
                } else {
                    Ok(Some(f64::from(num) / f64::from(den)))
                }
            }
            3 | 4 => {
                let vals = self.read_entry_ints(entry, 16)?;
                Ok(vals.first().map(|&v| v as f64))
            }
            _ => Ok(None),
        }
    }

    fn u32_from_inline(&self, b: &[u8; 4]) -> u32 {
        if self.le {
            u32::from_le_bytes(*b)
        } else {
            u32::from_be_bytes(*b)
        }
    }
}

struct IfdEntry {
    field_type: u16,
    count: u32,
    raw_val: [u8; 4],
}

#[derive(Default)]
struct TiffTags {
    width: Option<u32>,
    height: Option<u32>,
    bits_per_sample: Vec<u16>,
    compression: u16,
    photometric: Option<u16>,
    strip_offsets: Vec<usize>,
    strip_byte_counts: Option<Vec<usize>>,
    samples_per_pixel: u16,
    rows_per_strip: Option<u32>,
    x_resolution: Option<f64>,
    y_resolution: Option<f64>,
    planar_config: u16,
    resolution_unit: u16,
    predictor: u16,
    color_map: Option<Vec<u16>>,
    tile_width: Option<u32>,
    tile_length: Option<u32>,
    tile_offsets: Option<Vec<usize>>,
    tile_byte_counts: Option<Vec<usize>>,
    extra_samples: Vec<u16>,
}

fn parse_ifd(reader: &TiffReader<'_>, ifd_off: usize) -> Result<(TiffTags, usize), i32> {
    if ifd_off < 8
        || ifd_off
            .checked_add(2)
            .map_or(true, |e| e > reader.data.len())
    {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let count = usize::from(reader.read_u16(ifd_off)?);
    if count > TIFF_MAX_IFD_ENTRIES {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let entries_start = ifd_off + 2;
    let entries_bytes = count.checked_mul(12).ok_or(WINCODEC_ERR_BADHEADER)?;
    let next_ifd_pos = entries_start
        .checked_add(entries_bytes)
        .ok_or(WINCODEC_ERR_BADHEADER)?;
    if next_ifd_pos
        .checked_add(4)
        .map_or(true, |e| e > reader.data.len())
    {
        return Err(WINCODEC_ERR_BADHEADER);
    }

    let mut tags = TiffTags {
        compression: 1,
        samples_per_pixel: 1,
        planar_config: 1,
        resolution_unit: 2,
        predictor: 1,
        ..Default::default()
    };
    const TIFF_MAX_IFD_CUMULATIVE_VALUES: usize = 262_144;
    let mut seen_tags = std::collections::BTreeSet::new();
    let mut cumulative_values = 0usize;

    for i in 0..count {
        let base = entries_start + i * 12;
        let tag = reader.read_u16(base)?;
        if !seen_tags.insert(tag) {
            return Err(WINCODEC_ERR_BADHEADER);
        }
        let field_type = reader.read_u16(base + 2)?;
        let val_count = reader.read_u32(base + 4)?;
        let mut raw_val = [0u8; 4];
        raw_val.copy_from_slice(&reader.data[base + 8..base + 12]);
        let entry = IfdEntry {
            field_type,
            count: val_count,
            raw_val,
        };

        let to_u32_first = |r: &TiffReader<'_>, e: &IfdEntry| -> Result<u32, i32> {
            let vals = r.read_entry_ints(e, 16)?;
            let first = vals.first().copied().ok_or(WINCODEC_ERR_BADHEADER)?;
            u32::try_from(first).map_err(|_| WINCODEC_ERR_BADHEADER)
        };
        let to_u16_first = |r: &TiffReader<'_>, e: &IfdEntry| -> Result<u16, i32> {
            let v = to_u32_first(r, e)?;
            u16::try_from(v).map_err(|_| WINCODEC_ERR_BADHEADER)
        };
        let mut to_usize_vec = |r: &TiffReader<'_>, e: &IfdEntry| -> Result<Vec<usize>, i32> {
            let elem_count = usize::try_from(e.count).map_err(|_| WINCODEC_ERR_BADHEADER)?;
            cumulative_values = cumulative_values
                .checked_add(elem_count)
                .ok_or(WINCODEC_ERR_BADHEADER)?;
            if cumulative_values > TIFF_MAX_IFD_CUMULATIVE_VALUES {
                return Err(WINCODEC_ERR_BADHEADER);
            }
            let vals = r.read_entry_ints(e, TIFF_MAX_TAG_VALUES)?;
            vals.into_iter()
                .map(|v| usize::try_from(v).map_err(|_| WINCODEC_ERR_BADHEADER))
                .collect()
        };

        match tag {
            256 => tags.width = Some(to_u32_first(reader, &entry)?),
            257 => tags.height = Some(to_u32_first(reader, &entry)?),
            258 => {
                let vals = reader.read_entry_ints(&entry, 16)?;
                tags.bits_per_sample = vals
                    .into_iter()
                    .map(|v| u16::try_from(v).map_err(|_| WINCODEC_ERR_BADHEADER))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            259 => tags.compression = to_u16_first(reader, &entry)?,
            262 => tags.photometric = Some(to_u16_first(reader, &entry)?),
            273 => tags.strip_offsets = to_usize_vec(reader, &entry)?,
            277 => tags.samples_per_pixel = to_u16_first(reader, &entry)?,
            278 => tags.rows_per_strip = Some(to_u32_first(reader, &entry)?),
            279 => tags.strip_byte_counts = Some(to_usize_vec(reader, &entry)?),
            282 => tags.x_resolution = reader.read_entry_rational(&entry)?,
            283 => tags.y_resolution = reader.read_entry_rational(&entry)?,
            284 => tags.planar_config = to_u16_first(reader, &entry)?,
            296 => tags.resolution_unit = to_u16_first(reader, &entry)?,
            317 => tags.predictor = to_u16_first(reader, &entry)?,
            320 => {
                let vals = reader.read_entry_ints(&entry, 768)?;
                tags.color_map = Some(
                    vals.into_iter()
                        .map(|v| u16::try_from(v).map_err(|_| WINCODEC_ERR_BADHEADER))
                        .collect::<Result<Vec<_>, _>>()?,
                );
            }
            322 => tags.tile_width = Some(to_u32_first(reader, &entry)?),
            323 => tags.tile_length = Some(to_u32_first(reader, &entry)?),
            324 => tags.tile_offsets = Some(to_usize_vec(reader, &entry)?),
            325 => tags.tile_byte_counts = Some(to_usize_vec(reader, &entry)?),
            338 => {
                let vals = reader.read_entry_ints(&entry, 16)?;
                tags.extra_samples = vals
                    .into_iter()
                    .map(|v| u16::try_from(v).map_err(|_| WINCODEC_ERR_BADHEADER))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            _ => {}
        }
    }

    let next_ifd = reader.read_u32(next_ifd_pos)? as usize;
    if next_ifd != 0 && (next_ifd < 8 || next_ifd >= reader.data.len()) {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    Ok((tags, next_ifd))
}

fn decompress_packbits(src: &[u8], expected_len: usize) -> Result<Vec<u8>, i32> {
    let initial_cap = expected_len
        .min(src.len().saturating_mul(8).max(4096))
        .min(1024 * 1024);
    let mut out = Vec::with_capacity(initial_cap);
    let mut pos = 0usize;
    while out.len() < expected_len {
        if pos >= src.len() {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let header = src[pos] as i8;
        pos += 1;
        if header >= 0 {
            let count = usize::from(header as u8) + 1;
            let end = pos.checked_add(count).ok_or(WINCODEC_ERR_BADIMAGE)?;
            if end > src.len() || out.len().saturating_add(count) > expected_len {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            out.extend_from_slice(&src[pos..end]);
            pos = end;
        } else if header != -128 {
            let count = usize::from((-header) as u8) + 1;
            if pos >= src.len() || out.len().saturating_add(count) > expected_len {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            let val = src[pos];
            pos += 1;
            out.resize(out.len() + count, val);
        }
    }
    Ok(out)
}

struct MsbBitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> MsbBitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bits(&mut self, width: u8) -> Result<u16, i32> {
        let total_bits = self.data.len().saturating_mul(8);
        let need = usize::from(width);
        if self.bit_pos.saturating_add(need) > total_bits {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let mut val = 0u32;
        for _ in 0..need {
            let byte = self.data[self.bit_pos >> 3];
            let bit = u32::from((byte >> (7 - (self.bit_pos & 7))) & 1);
            val = (val << 1) | bit;
            self.bit_pos += 1;
        }
        Ok(val as u16)
    }
}

/// TIFF 6.0 MSB-first variable-width LZW (clear=256, EOI=257, 9..=12 bits, early-change-by-1).
fn decompress_tiff_lzw(src: &[u8], expected_len: usize) -> Result<Vec<u8>, i32> {
    const CLEAR: u16 = 256;
    const EOI: u16 = 257;
    const NO_PREFIX: u16 = u16::MAX;

    let mut reader = MsbBitReader::new(src);
    let mut code_width = 9u8;
    let mut next_code = 258u16;
    let mut prev_code: Option<u16> = None;

    let mut prefix = [NO_PREFIX; 4096];
    let mut suffix = [0u8; 4096];
    let mut first_char = [0u8; 4096];
    for i in 0..256usize {
        suffix[i] = i as u8;
        first_char[i] = i as u8;
    }

    let initial_cap = expected_len
        .min(src.len().saturating_mul(8).max(4096))
        .min(1024 * 1024);
    let mut out = Vec::with_capacity(initial_cap);
    let mut stack = [0u8; 4096];

    while out.len() < expected_len {
        let code = reader.read_bits(code_width)?;
        if code == CLEAR {
            code_width = 9;
            next_code = 258;
            prev_code = None;
            continue;
        }
        if code == EOI {
            break;
        }

        if let Some(prev) = prev_code {
            let mut stack_len = 0usize;
            let k: u8;
            if code < next_code {
                let mut cur = code;
                while cur != NO_PREFIX {
                    if stack_len >= stack.len() {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                    stack[stack_len] = suffix[usize::from(cur)];
                    stack_len += 1;
                    cur = prefix[usize::from(cur)];
                }
                k = first_char[usize::from(code)];
            } else if code == next_code && next_code < 4095 {
                k = first_char[usize::from(prev)];
                stack[0] = k;
                stack_len = 1;
                let mut cur = prev;
                while cur != NO_PREFIX {
                    if stack_len >= stack.len() {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                    stack[stack_len] = suffix[usize::from(cur)];
                    stack_len += 1;
                    cur = prefix[usize::from(cur)];
                }
            } else {
                return Err(WINCODEC_ERR_BADIMAGE);
            }

            let remaining = expected_len - out.len();
            let take = stack_len.min(remaining);
            for i in 0..take {
                out.push(stack[stack_len - 1 - i]);
            }

            if next_code < 4095 {
                let idx = usize::from(next_code);
                prefix[idx] = prev;
                suffix[idx] = k;
                first_char[idx] = first_char[usize::from(prev)];
                next_code += 1;
                // TIFF 6.0 early-change-by-1 width transitions.
                if matches!(next_code, 511 | 1023 | 2047) {
                    code_width += 1;
                }
            }
            prev_code = Some(code);
        } else {
            if code >= CLEAR {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            out.push(code as u8);
            prev_code = Some(code);
        }
    }

    if out.len() < expected_len {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    Ok(out)
}

fn decompress_tiff_chunk(
    compression: u16,
    src: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, i32> {
    match compression {
        1 => {
            if src.len() < expected_len {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            Ok(src[..expected_len].to_vec())
        }
        5 => decompress_tiff_lzw(src, expected_len),
        8 | 32946 => inflate_zlib_bounded(src, expected_len),
        32773 => decompress_packbits(src, expected_len),
        _ => Err(WINCODEC_ERR_UNSUPPORTEDOPERATION),
    }
}

fn undo_horizontal_predictor(
    buf: &mut [u8],
    rows: usize,
    row_width_px: usize,
    row_bytes: usize,
    samples: usize,
    bps: u16,
    le: bool,
) -> Result<(), i32> {
    let needed = rows.checked_mul(row_bytes).ok_or(WINCODEC_ERR_BADIMAGE)?;
    if buf.len() < needed {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    match bps {
        8 => {
            for r in 0..rows {
                let row = &mut buf[r * row_bytes..(r + 1) * row_bytes];
                for c in samples..row_bytes {
                    row[c] = row[c].wrapping_add(row[c - samples]);
                }
            }
            Ok(())
        }
        16 => {
            let total_samples = row_width_px
                .checked_mul(samples)
                .ok_or(WINCODEC_ERR_BADIMAGE)?;
            if total_samples.checked_mul(2).map_or(true, |b| b > row_bytes) {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            for r in 0..rows {
                let row = &mut buf[r * row_bytes..(r + 1) * row_bytes];
                for s in samples..total_samples {
                    let cur_off = s * 2;
                    let prev_off = (s - samples) * 2;
                    let prev = if le {
                        u16::from_le_bytes([row[prev_off], row[prev_off + 1]])
                    } else {
                        u16::from_be_bytes([row[prev_off], row[prev_off + 1]])
                    };
                    let cur = if le {
                        u16::from_le_bytes([row[cur_off], row[cur_off + 1]])
                    } else {
                        u16::from_be_bytes([row[cur_off], row[cur_off + 1]])
                    };
                    let sum = prev.wrapping_add(cur);
                    let bytes = if le {
                        sum.to_le_bytes()
                    } else {
                        sum.to_be_bytes()
                    };
                    row[cur_off] = bytes[0];
                    row[cur_off + 1] = bytes[1];
                }
            }
            Ok(())
        }
        _ => Err(WINCODEC_ERR_UNSUPPORTEDOPERATION),
    }
}

#[inline]
fn read_sample(row: &[u8], sample_idx: usize, bps: u16, le: bool) -> u16 {
    match bps {
        1 => u16::from((row[sample_idx >> 3] >> (7 - (sample_idx & 7))) & 1),
        4 => {
            let byte = row[sample_idx >> 1];
            u16::from(if (sample_idx & 1) == 0 {
                byte >> 4
            } else {
                byte & 0x0F
            })
        }
        8 => u16::from(row[sample_idx]),
        16 => {
            let off = sample_idx * 2;
            if le {
                u16::from_le_bytes([row[off], row[off + 1]])
            } else {
                u16::from_be_bytes([row[off], row[off + 1]])
            }
        }
        _ => 0,
    }
}

#[inline]
fn sample_to_u8(val: u16, bps: u16) -> u8 {
    match bps {
        1 => {
            if val == 0 {
                0
            } else {
                255
            }
        }
        4 => (val as u8).saturating_mul(17),
        8 => val as u8,
        16 => (val >> 8) as u8,
        _ => val as u8,
    }
}

fn compute_dpi(tags: &TiffTags) -> (f64, f64) {
    let scale = match tags.resolution_unit {
        2 => 1.0,
        3 => 2.54,
        _ => return (96.0, 96.0),
    };
    let sanitize = |v: Option<f64>| -> f64 {
        match v {
            Some(x) if x.is_finite() && x > 0.0 && (x * scale).is_finite() => x * scale,
            _ => 96.0,
        }
    };
    (sanitize(tags.x_resolution), sanitize(tags.y_resolution))
}

fn decode_tiff_page(
    data: &[u8],
    le: bool,
    tags: &TiffTags,
    decompressed_budget: &mut usize,
) -> Result<(DecodedImage, f64, f64), i32> {
    let width = tags.width.ok_or(WINCODEC_ERR_BADHEADER)?;
    let height = tags.height.ok_or(WINCODEC_ERR_BADHEADER)?;
    let _ = validate_image_dims(width, height, 4)?;

    let spp = usize::from(tags.samples_per_pixel);
    if !(1..=4).contains(&spp) {
        return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
    }
    let bps = if tags.bits_per_sample.is_empty() {
        1u16
    } else if tags.bits_per_sample.len() == 1 {
        tags.bits_per_sample[0]
    } else if tags.bits_per_sample.len() == spp {
        let first = tags.bits_per_sample[0];
        if tags.bits_per_sample.iter().any(|&b| b != first) {
            return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
        }
        first
    } else {
        return Err(WINCODEC_ERR_BADHEADER);
    };
    if !matches!(bps, 1 | 4 | 8 | 16) {
        return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
    }

    if !matches!(tags.compression, 1 | 5 | 8 | 32773 | 32946) {
        return Err(WINCODEC_ERR_UNSUPPORTEDOPERATION);
    }
    if !matches!(tags.predictor, 1 | 2) {
        return Err(WINCODEC_ERR_UNSUPPORTEDOPERATION);
    }
    if tags.predictor == 2 && !matches!(bps, 8 | 16) {
        return Err(WINCODEC_ERR_UNSUPPORTEDOPERATION);
    }
    if !matches!(tags.planar_config, 1 | 2) {
        return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
    }

    let photometric = tags.photometric.ok_or(WINCODEC_ERR_BADHEADER)?;
    match (photometric, spp) {
        (0 | 1, 1 | 2) | (2, 3 | 4) | (3, 1 | 2) => {}
        _ => return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT),
    }
    let _ = &tags.extra_samples;

    let palette = if photometric == 3 {
        if !matches!(bps, 1 | 4 | 8) {
            return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
        }
        let n = 1usize << bps;
        let cmap = tags.color_map.as_ref().ok_or(WINCODEC_ERR_BADHEADER)?;
        if cmap.len() != n * 3 {
            return Err(WINCODEC_ERR_BADHEADER);
        }
        let mut pal = Vec::with_capacity(n);
        for i in 0..n {
            pal.push([
                (cmap[i] >> 8) as u8,
                (cmap[n + i] >> 8) as u8,
                (cmap[2 * n + i] >> 8) as u8,
            ]);
        }
        Some(pal)
    } else {
        None
    };

    let w = width as usize;
    let h = height as usize;
    let is_tiled =
        tags.tile_width.is_some() || tags.tile_length.is_some() || tags.tile_offsets.is_some();

    let (chunk_w, chunk_h, chunks_across, chunks_down, offsets, byte_counts) = if is_tiled {
        let tw = tags.tile_width.ok_or(WINCODEC_ERR_BADHEADER)?;
        let th = tags.tile_length.ok_or(WINCODEC_ERR_BADHEADER)?;
        if tw == 0 || th == 0 || tw > WIC_MAX_IMAGE_DIM || th > WIC_MAX_IMAGE_DIM {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let offs = tags.tile_offsets.as_deref().ok_or(WINCODEC_ERR_BADHEADER)?;
        let tw_u = tw as usize;
        let th_u = th as usize;
        let across = w.div_ceil(tw_u);
        let down = h.div_ceil(th_u);
        (
            tw_u,
            th_u,
            across,
            down,
            offs,
            tags.tile_byte_counts.as_deref(),
        )
    } else {
        if tags.strip_offsets.is_empty() {
            return Err(WINCODEC_ERR_BADHEADER);
        }
        let rps = tags.rows_per_strip.unwrap_or(height);
        if rps == 0 {
            return Err(WINCODEC_ERR_BADHEADER);
        }
        let rps_u = (rps as usize).min(h);
        let down = h.div_ceil(rps_u);
        (
            w,
            rps_u,
            1usize,
            down,
            tags.strip_offsets.as_slice(),
            tags.strip_byte_counts.as_deref(),
        )
    };

    let chunks_per_plane = chunks_across
        .checked_mul(chunks_down)
        .ok_or(E_OUTOFMEMORY)?;
    let expected_chunks = if tags.planar_config == 1 {
        chunks_per_plane
    } else {
        chunks_per_plane.checked_mul(spp).ok_or(E_OUTOFMEMORY)?
    };
    if offsets.len() != expected_chunks {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    if let Some(bc) = byte_counts {
        if bc.len() != expected_chunks {
            return Err(WINCODEC_ERR_BADHEADER);
        }
    }

    let samples_per_chunk = if tags.planar_config == 1 { spp } else { 1 };
    let chunk_row_bytes = chunk_w
        .checked_mul(samples_per_chunk)
        .and_then(|s| s.checked_mul(usize::from(bps)))
        .and_then(|b| b.checked_add(7))
        .map(|b| b / 8)
        .ok_or(E_OUTOFMEMORY)?;

    let total_samples_bytes = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(spp))
        .ok_or(E_OUTOFMEMORY)?;
    if total_samples_bytes > WIC_MAX_DECODED_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    if is_tiled {
        let total_tile_bytes = chunk_row_bytes
            .checked_mul(chunk_h)
            .and_then(|tile_bytes| tile_bytes.checked_mul(expected_chunks))
            .ok_or(E_OUTOFMEMORY)?;
        if decompressed_budget
            .checked_add(total_tile_bytes)
            .map_or(true, |b| b > WIC_MAX_DECODED_BYTES.saturating_mul(2))
        {
            return Err(E_OUTOFMEMORY);
        }
    }
    let mut assembled = vec![0u8; total_samples_bytes];

    let planes = if tags.planar_config == 1 { 1 } else { spp };
    for plane in 0..planes {
        for cidx in 0..chunks_per_plane {
            let global_idx = plane * chunks_per_plane + cidx;
            let cx = cidx % chunks_across;
            let cy = cidx / chunks_across;
            let x0 = cx * chunk_w;
            let y0 = cy * chunk_h;
            let copy_w = chunk_w.min(w - x0);
            let copy_h = chunk_h.min(h - y0);
            let actual_chunk_h = if is_tiled { chunk_h } else { copy_h };

            let expected_len = chunk_row_bytes
                .checked_mul(actual_chunk_h)
                .ok_or(E_OUTOFMEMORY)?;
            if expected_len > WIC_MAX_DECODED_BYTES {
                return Err(E_OUTOFMEMORY);
            }
            *decompressed_budget = decompressed_budget
                .checked_add(expected_len)
                .ok_or(E_OUTOFMEMORY)?;
            if *decompressed_budget > WIC_MAX_DECODED_BYTES.saturating_mul(2) {
                return Err(E_OUTOFMEMORY);
            }

            let off = offsets[global_idx];
            let src_slice = if let Some(bc) = byte_counts {
                let len = bc[global_idx];
                let end = off.checked_add(len).ok_or(WINCODEC_ERR_BADIMAGE)?;
                data.get(off..end).ok_or(WINCODEC_ERR_BADIMAGE)?
            } else if tags.compression == 1 {
                let end = off.checked_add(expected_len).ok_or(WINCODEC_ERR_BADIMAGE)?;
                data.get(off..end).ok_or(WINCODEC_ERR_BADIMAGE)?
            } else {
                return Err(WINCODEC_ERR_BADHEADER);
            };

            let mut decoded = decompress_tiff_chunk(tags.compression, src_slice, expected_len)?;
            if tags.predictor == 2 {
                undo_horizontal_predictor(
                    &mut decoded,
                    actual_chunk_h,
                    chunk_w,
                    chunk_row_bytes,
                    samples_per_chunk,
                    bps,
                    le,
                )?;
            }

            for ry in 0..copy_h {
                let src_row = &decoded[ry * chunk_row_bytes..(ry + 1) * chunk_row_bytes];
                let dy = y0 + ry;
                if tags.planar_config == 1 {
                    for rx in 0..copy_w {
                        let base_dst = (dy * w + x0 + rx) * spp;
                        let base_src = rx * spp;
                        for s in 0..spp {
                            let raw_s = read_sample(src_row, base_src + s, bps, le);
                            assembled[base_dst + s] = sample_to_u8(raw_s, bps);
                        }
                    }
                } else {
                    for rx in 0..copy_w {
                        let raw_s = read_sample(src_row, rx, bps, le);
                        assembled[(dy * w + x0 + rx) * spp + plane] = sample_to_u8(raw_s, bps);
                    }
                }
            }
        }
    }

    let (format, pixels) = match (photometric, spp) {
        (0, 1) => {
            for v in &mut assembled {
                *v = 255 - *v;
            }
            (WicPixelFormat::Gray8, assembled)
        }
        (0, 2) => {
            let mut rgba = Vec::with_capacity(w * h * 4);
            for ga in assembled.chunks_exact(2) {
                let g = 255 - ga[0];
                rgba.extend_from_slice(&[g, g, g, ga[1]]);
            }
            (WicPixelFormat::Rgba32, rgba)
        }
        (1, 1) => (WicPixelFormat::Gray8, assembled),
        (1, 2) => {
            let mut rgba = Vec::with_capacity(w * h * 4);
            for ga in assembled.chunks_exact(2) {
                rgba.extend_from_slice(&[ga[0], ga[0], ga[0], ga[1]]);
            }
            (WicPixelFormat::Rgba32, rgba)
        }
        (2, 3) => (WicPixelFormat::Rgb24, assembled),
        (2, 4) => (WicPixelFormat::Rgba32, assembled),
        (3, 1) => {
            let pal = palette.as_deref().ok_or(WINCODEC_ERR_BADHEADER)?;
            let mut rgb = Vec::with_capacity(w * h * 3);
            for &idx in &assembled {
                // For 1-bit and 4-bit palette indices, `sample_to_u8` scaled them; reconstruct raw index.
                let pal_idx = match bps {
                    1 => usize::from(idx != 0),
                    4 => usize::from(idx / 17),
                    _ => usize::from(idx),
                };
                let c = pal.get(pal_idx).ok_or(WINCODEC_ERR_BADIMAGE)?;
                rgb.extend_from_slice(c);
            }
            (WicPixelFormat::Rgb24, rgb)
        }
        (3, 2) => {
            let pal = palette.as_deref().ok_or(WINCODEC_ERR_BADHEADER)?;
            let mut rgba = Vec::with_capacity(w * h * 4);
            for ia in assembled.chunks_exact(2) {
                let pal_idx = match bps {
                    1 => usize::from(ia[0] != 0),
                    4 => usize::from(ia[0] / 17),
                    _ => usize::from(ia[0]),
                };
                let c = pal.get(pal_idx).ok_or(WINCODEC_ERR_BADIMAGE)?;
                rgba.extend_from_slice(&[c[0], c[1], c[2], ia[1]]);
            }
            (WicPixelFormat::Rgba32, rgba)
        }
        _ => return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT),
    };

    let (dpi_x, dpi_y) = compute_dpi(tags);
    Ok((
        DecodedImage {
            width,
            height,
            format,
            container: GUID_CONTAINER_FORMAT_TIFF,
            pixels,
        },
        dpi_x,
        dpi_y,
    ))
}

/// Decodes all pages of a TIFF container along with per-page `(dpi_x, dpi_y)`.
pub fn decode_tiff_with_dpi(data: &[u8]) -> Result<Vec<(DecodedImage, f64, f64)>, i32> {
    if data.len() > crate::wic_com::WIC_MAX_INPUT_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    if data.len() < 8 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let le = if data.starts_with(b"II\x2a\x00") {
        true
    } else if data.starts_with(b"MM\x00\x2a") {
        false
    } else {
        return Err(WINCODEC_ERR_BADHEADER);
    };
    let reader = TiffReader { data, le };
    let mut ifd_off = reader.read_u32(4)? as usize;
    if ifd_off == 0 || ifd_off < 8 || ifd_off >= data.len() {
        return Err(WINCODEC_ERR_BADHEADER);
    }

    let mut visited = BTreeSet::new();
    let mut pages = Vec::new();
    let mut cumulative_bytes = 0usize;
    let mut decompressed_budget = 0usize;

    while ifd_off != 0 {
        if pages.len() >= TIFF_MAX_PAGES {
            return Err(E_OUTOFMEMORY);
        }
        if !visited.insert(ifd_off) {
            return Err(WINCODEC_ERR_BADHEADER);
        }
        let (tags, next_ifd) = parse_ifd(&reader, ifd_off)?;
        let (img, dpi_x, dpi_y) = decode_tiff_page(data, le, &tags, &mut decompressed_budget)?;
        cumulative_bytes = cumulative_bytes
            .checked_add(img.pixels.len())
            .ok_or(E_OUTOFMEMORY)?;
        if cumulative_bytes > WIC_MAX_DECODED_BYTES {
            return Err(E_OUTOFMEMORY);
        }
        pages.push((img, dpi_x, dpi_y));
        ifd_off = next_ifd;
    }

    if pages.is_empty() {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    Ok(pages)
}

/// Decodes all pages of a TIFF container into [`DecodedImage`] frames.
#[cfg(test)]
pub(crate) fn decode_tiff(data: &[u8]) -> Result<Vec<DecodedImage>, i32> {
    Ok(decode_tiff_with_dpi(data)?
        .into_iter()
        .map(|(img, _, _)| img)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wic_com::adler32;
    use al_shader::crc32_ieee;

    // ---- Test Builders ----

    fn build_png_rgba(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
        let chunk = |ctype: &[u8; 4], payload: &[u8]| -> Vec<u8> {
            let mut out = Vec::with_capacity(12 + payload.len());
            out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            out.extend_from_slice(ctype);
            out.extend_from_slice(payload);
            let mut crc_in = Vec::with_capacity(4 + payload.len());
            crc_in.extend_from_slice(ctype);
            crc_in.extend_from_slice(payload);
            out.extend_from_slice(&crc32_ieee(&crc_in).to_be_bytes());
            out
        };
        let row_bytes = (w as usize) * 4;
        let mut raw = Vec::with_capacity((row_bytes + 1) * (h as usize));
        for y in 0..(h as usize) {
            raw.push(0);
            raw.extend_from_slice(&rgba[y * row_bytes..(y + 1) * row_bytes]);
        }
        let z = zlib_stored(&raw);
        let mut png = PNG_SIG.to_vec();
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        png.extend_from_slice(&chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&chunk(b"IDAT", &z));
        png.extend_from_slice(&chunk(b"IEND", &[]));
        png
    }

    fn zlib_stored(raw: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78u8, 0x01u8];
        let mut pos = 0usize;
        loop {
            let rem = raw.len() - pos;
            let chunk = rem.min(65_535);
            let is_last = pos + chunk == raw.len();
            out.push(u8::from(is_last));
            let len = chunk as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(&raw[pos..pos + chunk]);
            pos += chunk;
            if is_last {
                break;
            }
        }
        out.extend_from_slice(&adler32(raw).to_be_bytes());
        out
    }

    fn build_ico_container(kind: u16, entries: &[(u8, u8, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        let mut offset = 6 + entries.len() * 16;
        for &(w, h, payload) in entries {
            out.push(w);
            out.push(h);
            out.push(0);
            out.push(0);
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&32u16.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&(offset as u32).to_le_bytes());
            offset += payload.len();
        }
        for &(_, _, payload) in entries {
            out.extend_from_slice(payload);
        }
        out
    }

    fn build_dib(
        w: u32,
        h: u32,
        bpp: u16,
        palette: &[[u8; 4]],
        xor_rows_bottom_up: &[Vec<u8>],
        and_rows_bottom_up: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut dib = vec![0u8; 40];
        dib[0..4].copy_from_slice(&40u32.to_le_bytes());
        dib[4..8].copy_from_slice(&(w as i32).to_le_bytes());
        dib[8..12].copy_from_slice(&((h * 2) as i32).to_le_bytes());
        dib[12..14].copy_from_slice(&1u16.to_le_bytes());
        dib[14..16].copy_from_slice(&bpp.to_le_bytes());
        dib[32..36].copy_from_slice(&(palette.len() as u32).to_le_bytes());
        for c in palette {
            dib.extend_from_slice(c);
        }
        for r in xor_rows_bottom_up {
            dib.extend_from_slice(r);
        }
        for r in and_rows_bottom_up {
            dib.extend_from_slice(r);
        }
        dib
    }

    fn encode_packbits(src: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < src.len() {
            let mut run = 1usize;
            while i + run < src.len() && src[i + run] == src[i] && run < 128 {
                run += 1;
            }
            if run >= 3 {
                out.push((-(run as i8 - 1)) as u8);
                out.push(src[i]);
                i += run;
            } else {
                let start = i;
                while i < src.len() && i - start < 128 {
                    if i + 2 < src.len() && src[i] == src[i + 1] && src[i] == src[i + 2] {
                        break;
                    }
                    i += 1;
                }
                let lit_len = i - start;
                out.push((lit_len - 1) as u8);
                out.extend_from_slice(&src[start..i]);
            }
        }
        out
    }

    fn encode_tiff_lzw(src: &[u8]) -> Vec<u8> {
        const CLEAR: u16 = 256;
        const EOI: u16 = 257;
        let mut code_width = 9u8;
        let mut next_code = 258u16;
        let mut bit_buf = 0u32;
        let mut bit_cnt = 0u8;
        let mut out = Vec::new();
        let mut push = |code: u16, width: u8| {
            bit_buf = (bit_buf << width) | u32::from(code);
            bit_cnt += width;
            while bit_cnt >= 8 {
                bit_cnt -= 8;
                out.push(((bit_buf >> bit_cnt) & 0xFF) as u8);
            }
        };
        let mut dict = std::collections::HashMap::<(u16, u8), u16>::new();
        push(CLEAR, code_width);
        if let Some((&first, rest)) = src.split_first() {
            let mut prefix = u16::from(first);
            for &sym in rest {
                if let Some(&existing) = dict.get(&(prefix, sym)) {
                    prefix = existing;
                } else {
                    push(prefix, code_width);
                    if next_code < 4095 {
                        dict.insert((prefix, sym), next_code);
                        next_code += 1;
                        if matches!(next_code, 512 | 1024 | 2048) {
                            code_width += 1;
                        }
                    } else {
                        push(CLEAR, code_width);
                        dict.clear();
                        code_width = 9;
                        next_code = 258;
                    }
                    prefix = u16::from(sym);
                }
            }
            push(prefix, code_width);
        }
        push(EOI, code_width);
        if bit_cnt > 0 {
            out.push(((bit_buf << (8 - bit_cnt)) & 0xFF) as u8);
        }
        out
    }

    fn apply_hor_pred_8(src: &[u8], rows: usize, row_bytes: usize, samples: usize) -> Vec<u8> {
        let mut out = src.to_vec();
        for r in 0..rows {
            let row = &mut out[r * row_bytes..(r + 1) * row_bytes];
            for c in (samples..row_bytes).rev() {
                row[c] = row[c].wrapping_sub(row[c - samples]);
            }
        }
        out
    }

    struct TiffBuilder {
        le: bool,
        buf: Vec<u8>,
        ifd_fixups: Vec<usize>,
        last_next_ifd: Option<usize>,
    }

    impl TiffBuilder {
        fn new(le: bool) -> Self {
            let mut buf = Vec::new();
            buf.extend_from_slice(if le { b"II\x2a\x00" } else { b"MM\x00\x2a" });
            buf.extend_from_slice(&0u32.to_le_bytes());
            Self {
                le,
                buf,
                ifd_fixups: Vec::new(),
                last_next_ifd: Some(4),
            }
        }

        fn push_u16(&mut self, v: u16) {
            self.buf.extend_from_slice(&if self.le {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            });
        }

        fn push_u32(&mut self, v: u32) {
            self.buf.extend_from_slice(&if self.le {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            });
        }

        fn patch_u32(&mut self, off: usize, v: u32) {
            let b = if self.le {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            };
            self.buf[off..off + 4].copy_from_slice(&b);
        }

        fn add_bytes(&mut self, data: &[u8]) -> usize {
            if self.buf.len() % 2 == 1 {
                self.buf.push(0);
            }
            let off = self.buf.len();
            self.buf.extend_from_slice(data);
            off
        }

        fn add_shorts(&mut self, vals: &[u16]) -> usize {
            if self.buf.len() % 2 == 1 {
                self.buf.push(0);
            }
            let off = self.buf.len();
            for &v in vals {
                self.push_u16(v);
            }
            off
        }

        fn add_longs(&mut self, vals: &[u32]) -> usize {
            if self.buf.len() % 2 == 1 {
                self.buf.push(0);
            }
            let off = self.buf.len();
            for &v in vals {
                self.push_u32(v);
            }
            off
        }

        fn add_rational(&mut self, num: u32, den: u32) -> usize {
            let off = self.buf.len();
            self.push_u32(num);
            self.push_u32(den);
            off
        }

        fn add_ifd(&mut self, mut entries: Vec<(u16, u16, u32, [u8; 4])>) {
            entries.sort_by_key(|e| e.0);
            if self.buf.len() % 2 == 1 {
                self.buf.push(0);
            }
            let ifd_off = self.buf.len() as u32;
            if let Some(prev) = self.last_next_ifd.take() {
                self.patch_u32(prev, ifd_off);
                self.ifd_fixups.push(prev);
            }
            self.push_u16(entries.len() as u16);
            for (tag, ftype, count, val) in entries {
                self.push_u16(tag);
                self.push_u16(ftype);
                self.push_u32(count);
                self.buf.extend_from_slice(&val);
            }
            let next_pos = self.buf.len();
            self.push_u32(0);
            self.last_next_ifd = Some(next_pos);
        }

        fn inline_u16(&self, v: u16) -> [u8; 4] {
            let b = if self.le {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            };
            [b[0], b[1], 0, 0]
        }

        fn inline_u32(&self, v: u32) -> [u8; 4] {
            if self.le {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            }
        }
    }

    // ---- ICO / CUR Tests ----

    #[test]
    fn ico_multiframe_dib_and_png_and_cur() {
        // Frame 0: 2x2 32-bit BGRA DIB with explicit alpha (top row red/green, bottom blue/transparent).
        let dib32 = build_dib(
            2,
            2,
            32,
            &[],
            &[
                vec![255, 0, 0, 255, 0, 0, 0, 0], // bottom row: blue, transparent
                vec![0, 0, 255, 255, 0, 255, 0, 128], // top row: red, half-green
            ],
            &[vec![0, 0, 0, 0], vec![0, 0, 0, 0]],
        );

        // Frame 1: 2x2 8-bit paletted DIB with AND mask (top-right transparent).
        let pal = [[255, 0, 0, 0], [0, 255, 0, 0], [0, 0, 255, 0]];
        let dib8 = build_dib(
            2,
            2,
            8,
            &pal,
            &[
                vec![2, 0, 0, 0], // bottom: idx 2 (red), idx 0 (blue)
                vec![1, 2, 0, 0], // top: idx 1 (green), idx 2 (masked out)
            ],
            &[
                vec![0x00, 0, 0, 0], // bottom: opaque, opaque
                vec![0x40, 0, 0, 0], // top: bit 0=0 (opaque), bit 1=1 (transparent)
            ],
        );

        // Frame 2: 2x2 32-bit DIB with all-zero XOR alpha -> falls back to AND mask!
        let dib32_zero_a = build_dib(
            2,
            2,
            32,
            &[],
            &[
                vec![10, 20, 30, 0, 40, 50, 60, 0],
                vec![70, 80, 90, 0, 100, 110, 120, 0],
            ],
            &[
                vec![0x80, 0, 0, 0], // bottom-left transparent
                vec![0x00, 0, 0, 0], // top opaque
            ],
        );

        // Frame 3: PNG-compressed 2x2 icon entry.
        let png_rgba = [
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 128,
        ];
        let png_entry = build_png_rgba(2, 2, &png_rgba);

        let ico = build_ico_container(
            1,
            &[
                (2, 2, &dib32),
                (2, 2, &dib8),
                (2, 2, &dib32_zero_a),
                (0, 0, &png_entry),
            ],
        );
        assert!(is_ico_or_cur(&ico));
        let frames = decode_ico(&ico).expect("decode multi-frame ICO");
        assert_eq!(frames.len(), 4);
        for f in &frames {
            assert_eq!(f.container, GUID_CONTAINER_FORMAT_ICO);
            assert_eq!(f.format, WicPixelFormat::Bgra32);
        }

        // Verify frame 0 (32bpp DIB flipped top-down).
        assert_eq!(
            frames[0].pixels,
            [0, 0, 255, 255, 0, 255, 0, 128, 255, 0, 0, 255, 0, 0, 0, 0]
        );
        // Verify frame 1 (8bpp paletted + AND mask).
        assert_eq!(
            frames[1].pixels,
            [0, 255, 0, 255, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0, 0, 255]
        );
        // Verify frame 2 (32bpp zero alpha -> AND mask fallback).
        assert_eq!(frames[2].pixels[3], 255);
        assert_eq!(frames[2].pixels[7], 255);
        assert_eq!(frames[2].pixels[11], 0);
        assert_eq!(frames[2].pixels[15], 255);
        // Verify frame 3 (PNG converted to BGRA).
        assert_eq!(
            frames[3].pixels,
            [0, 0, 255, 255, 0, 255, 0, 255, 255, 0, 0, 255, 0, 255, 255, 128]
        );

        // CUR type=2 container.
        let cur = build_ico_container(2, &[(2, 2, &dib32)]);
        assert!(is_ico_or_cur(&cur));
        let cur_frames = decode_ico(&cur).expect("decode CUR");
        assert_eq!(cur_frames.len(), 1);
        assert_eq!(cur_frames[0].pixels, frames[0].pixels);
    }

    #[test]
    fn ico_rejects_overlap_truncation_and_bomb() {
        let dib = build_dib(1, 1, 32, &[], &[vec![1, 2, 3, 255]], &[vec![0, 0, 0, 0]]);
        // Overlapping entries.
        let mut overlap = build_ico_container(1, &[(1, 1, &dib), (1, 1, &dib)]);
        let off0 = u32::from_le_bytes([overlap[18], overlap[19], overlap[20], overlap[21]]);
        overlap[34..38].copy_from_slice(&off0.to_le_bytes());
        assert!(decode_ico(&overlap).is_err());

        // Truncation sweep.
        let valid = build_ico_container(1, &[(1, 1, &dib)]);
        for cut in 0..valid.len() - 1 {
            assert!(decode_ico(&valid[..cut]).is_err());
        }

        // > 64 frames rejected.
        let mut too_many = vec![0u8; 6];
        too_many[2..4].copy_from_slice(&1u16.to_le_bytes());
        too_many[4..6].copy_from_slice(&65u16.to_le_bytes());
        assert_eq!(decode_ico(&too_many), Err(E_OUTOFMEMORY));
    }

    // ---- TIFF Tests ----

    #[test]
    fn tiff_le_and_be_uncompressed_rgb_rgba_gray_palette_dpi() {
        // Page 0 (LE): 2x2 RGB uncompressed, 300x150 DPI (inch).
        let mut tb = TiffBuilder::new(true);
        let rgb = [255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
        let rgb_off = tb.add_bytes(&rgb);
        let bps3 = tb.add_shorts(&[8, 8, 8]);
        let xres = tb.add_rational(300, 1);
        let yres = tb.add_rational(150, 1);
        tb.add_ifd(vec![
            (256, 4, 1, tb.inline_u32(2)),
            (257, 4, 1, tb.inline_u32(2)),
            (258, 3, 3, tb.inline_u32(bps3 as u32)),
            (259, 3, 1, tb.inline_u16(1)),
            (262, 3, 1, tb.inline_u16(2)),
            (273, 4, 1, tb.inline_u32(rgb_off as u32)),
            (277, 3, 1, tb.inline_u16(3)),
            (278, 4, 1, tb.inline_u32(2)),
            (279, 4, 1, tb.inline_u32(rgb.len() as u32)),
            (282, 5, 1, tb.inline_u32(xres as u32)),
            (283, 5, 1, tb.inline_u32(yres as u32)),
            (296, 3, 1, tb.inline_u16(2)),
        ]);

        // Page 1 (LE): 2x2 Palette (1bpp? No, 8bpp ColorMap with 16-bit scaled values), cm unit.
        let idxs = [0u8, 1, 1, 0];
        let idx_off = tb.add_bytes(&idxs);
        let mut cmap = vec![0u16; 256 * 3];
        cmap[0] = 0xFF00; // index 0 red
        cmap[256 + 1] = 0x8000; // index 1 green=128
        cmap[512 + 1] = 0xFF00; // index 1 blue=255
        let cmap_off = tb.add_shorts(&cmap);
        let cm_res = tb.add_rational(100, 1); // 100 px/cm = 254 DPI
        tb.add_ifd(vec![
            (256, 4, 1, tb.inline_u32(2)),
            (257, 4, 1, tb.inline_u32(2)),
            (258, 3, 1, tb.inline_u16(8)),
            (259, 3, 1, tb.inline_u16(1)),
            (262, 3, 1, tb.inline_u16(3)),
            (273, 4, 1, tb.inline_u32(idx_off as u32)),
            (277, 3, 1, tb.inline_u16(1)),
            (278, 4, 1, tb.inline_u32(2)),
            (279, 4, 1, tb.inline_u32(idxs.len() as u32)),
            (282, 5, 1, tb.inline_u32(cm_res as u32)),
            (283, 5, 1, tb.inline_u32(cm_res as u32)),
            (296, 3, 1, tb.inline_u16(3)),
            (320, 3, (cmap.len()) as u32, tb.inline_u32(cmap_off as u32)),
        ]);

        let pages = decode_tiff_with_dpi(&tb.buf).expect("decode multi-page LE TIFF");
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[0].0.format, WicPixelFormat::Rgb24);
        assert_eq!(pages[0].0.pixels, rgb);
        assert!((pages[0].1 - 300.0).abs() < 1e-6);
        assert!((pages[0].2 - 150.0).abs() < 1e-6);
        assert_eq!(pages[1].0.format, WicPixelFormat::Rgb24);
        assert_eq!(
            pages[1].0.pixels,
            [255, 0, 0, 0, 128, 255, 0, 128, 255, 255, 0, 0]
        );
        assert!((pages[1].1 - 254.0).abs() < 1e-6);

        // Big-endian MM 16-bit RGBA with ExtraSamples=2 (straight alpha).
        let mut be = TiffBuilder::new(false);
        let rgba16_vals: [u16; 8] = [
            0xAA00, 0xBB00, 0xCC00, 0xFF00, 0x1100, 0x2200, 0x3300, 0x8000,
        ];
        let mut rgba16_bytes = Vec::new();
        for v in rgba16_vals {
            rgba16_bytes.extend_from_slice(&v.to_be_bytes());
        }
        let off = be.add_bytes(&rgba16_bytes);
        let bps4 = be.add_shorts(&[16, 16, 16, 16]);
        be.add_ifd(vec![
            (256, 4, 1, be.inline_u32(2)),
            (257, 4, 1, be.inline_u32(1)),
            (258, 3, 4, be.inline_u32(bps4 as u32)),
            (259, 3, 1, be.inline_u16(1)),
            (262, 3, 1, be.inline_u16(2)),
            (273, 4, 1, be.inline_u32(off as u32)),
            (277, 3, 1, be.inline_u16(4)),
            (278, 4, 1, be.inline_u32(1)),
            (279, 4, 1, be.inline_u32(rgba16_bytes.len() as u32)),
            (338, 3, 1, be.inline_u16(2)),
        ]);
        let be_pages = decode_tiff(&be.buf).expect("decode BE 16-bit RGBA TIFF");
        assert_eq!(be_pages.len(), 1);
        assert_eq!(be_pages[0].format, WicPixelFormat::Rgba32);
        assert_eq!(
            be_pages[0].pixels,
            [0xAA, 0xBB, 0xCC, 0xFF, 0x11, 0x22, 0x33, 0x80]
        );
    }

    #[test]
    fn tiff_packbits_deflate_lzw_with_predictor_tiled_and_planar() {
        let img: [u8; 4 * 4 * 3] = [
            10, 20, 30, 12, 22, 32, 14, 24, 34, 16, 26, 36, 50, 60, 70, 50, 60, 70, 50, 60, 70, 50,
            60, 70, 90, 100, 110, 95, 105, 115, 100, 110, 120, 105, 115, 125, 200, 210, 220, 200,
            210, 220, 200, 210, 220, 200, 210, 220,
        ];

        // 1. PackBits (32773)
        let pb = encode_packbits(&img);
        let mut t_pb = TiffBuilder::new(true);
        let off = t_pb.add_bytes(&pb);
        let bps = t_pb.add_shorts(&[8, 8, 8]);
        t_pb.add_ifd(vec![
            (256, 4, 1, t_pb.inline_u32(4)),
            (257, 4, 1, t_pb.inline_u32(4)),
            (258, 3, 3, t_pb.inline_u32(bps as u32)),
            (259, 3, 1, t_pb.inline_u16(32773)),
            (262, 3, 1, t_pb.inline_u16(2)),
            (273, 4, 1, t_pb.inline_u32(off as u32)),
            (277, 3, 1, t_pb.inline_u16(3)),
            (278, 4, 1, t_pb.inline_u32(4)),
            (279, 4, 1, t_pb.inline_u32(pb.len() as u32)),
        ]);
        assert_eq!(decode_tiff(&t_pb.buf).expect("PackBits")[0].pixels, img);

        // 2. Deflate (8) with Predictor=2 (horizontal differencing)
        let pred = apply_hor_pred_8(&img, 4, 12, 3);
        let z = zlib_stored(&pred);
        let mut t_def = TiffBuilder::new(true);
        let off = t_def.add_bytes(&z);
        let bps = t_def.add_shorts(&[8, 8, 8]);
        t_def.add_ifd(vec![
            (256, 4, 1, t_def.inline_u32(4)),
            (257, 4, 1, t_def.inline_u32(4)),
            (258, 3, 3, t_def.inline_u32(bps as u32)),
            (259, 3, 1, t_def.inline_u16(8)),
            (262, 3, 1, t_def.inline_u16(2)),
            (273, 4, 1, t_def.inline_u32(off as u32)),
            (277, 3, 1, t_def.inline_u16(3)),
            (278, 4, 1, t_def.inline_u32(4)),
            (279, 4, 1, t_def.inline_u32(z.len() as u32)),
            (317, 3, 1, t_def.inline_u16(2)),
        ]);
        assert_eq!(
            decode_tiff(&t_def.buf).expect("Deflate+pred")[0].pixels,
            img
        );

        // 3. LZW (5) with Predictor=2 + early-change-by-1 stress (large buffer > 2048 codes)
        let mut big = vec![0u8; 64 * 64];
        let mut st = 0x9E37_79B9u32;
        for b in &mut big {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = ((st >> 24) & 0x0F) as u8;
        }
        let big_pred = apply_hor_pred_8(&big, 64, 64, 1);
        let lzw = encode_tiff_lzw(&big_pred);
        let mut t_lzw = TiffBuilder::new(false);
        let off = t_lzw.add_bytes(&lzw);
        t_lzw.add_ifd(vec![
            (256, 4, 1, t_lzw.inline_u32(64)),
            (257, 4, 1, t_lzw.inline_u32(64)),
            (258, 3, 1, t_lzw.inline_u16(8)),
            (259, 3, 1, t_lzw.inline_u16(5)),
            (262, 3, 1, t_lzw.inline_u16(1)),
            (273, 4, 1, t_lzw.inline_u32(off as u32)),
            (277, 3, 1, t_lzw.inline_u16(1)),
            (278, 4, 1, t_lzw.inline_u32(64)),
            (279, 4, 1, t_lzw.inline_u32(lzw.len() as u32)),
            (317, 3, 1, t_lzw.inline_u16(2)),
        ]);
        assert_eq!(decode_tiff(&t_lzw.buf).expect("LZW+pred BE")[0].pixels, big);

        // 4. Tiled layout (3x3 image in 2x2 tiles, right/bottom edge padded)
        let rgb3x3 = [
            1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27,
        ];
        let tile0 = [1u8, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15];
        let tile1 = [7u8, 8, 9, 0, 0, 0, 16, 17, 18, 0, 0, 0];
        let tile2 = [19u8, 20, 21, 22, 23, 24, 0, 0, 0, 0, 0, 0];
        let tile3 = [25u8, 26, 27, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut t_tile = TiffBuilder::new(true);
        let o0 = t_tile.add_bytes(&tile0) as u32;
        let o1 = t_tile.add_bytes(&tile1) as u32;
        let o2 = t_tile.add_bytes(&tile2) as u32;
        let o3 = t_tile.add_bytes(&tile3) as u32;
        let toffs = t_tile.add_longs(&[o0, o1, o2, o3]) as u32;
        let tcnts = t_tile.add_longs(&[12, 12, 12, 12]) as u32;
        let bps = t_tile.add_shorts(&[8, 8, 8]) as u32;
        t_tile.add_ifd(vec![
            (256, 4, 1, t_tile.inline_u32(3)),
            (257, 4, 1, t_tile.inline_u32(3)),
            (258, 3, 3, t_tile.inline_u32(bps)),
            (259, 3, 1, t_tile.inline_u16(1)),
            (262, 3, 1, t_tile.inline_u16(2)),
            (277, 3, 1, t_tile.inline_u16(3)),
            (322, 4, 1, t_tile.inline_u32(2)),
            (323, 4, 1, t_tile.inline_u32(2)),
            (324, 4, 4, t_tile.inline_u32(toffs)),
            (325, 4, 4, t_tile.inline_u32(tcnts)),
        ]);
        assert_eq!(decode_tiff(&t_tile.buf).expect("tiled")[0].pixels, rgb3x3);

        // 5. PlanarConfiguration=2 (R, G, B planes)
        let r_plane = [1u8, 4, 7, 10];
        let g_plane = [2u8, 5, 8, 11];
        let b_plane = [3u8, 6, 9, 12];
        let mut t_pl = TiffBuilder::new(true);
        let rp = t_pl.add_bytes(&r_plane) as u32;
        let gp = t_pl.add_bytes(&g_plane) as u32;
        let bp = t_pl.add_bytes(&b_plane) as u32;
        let poffs = t_pl.add_longs(&[rp, gp, bp]) as u32;
        let pcnts = t_pl.add_longs(&[4, 4, 4]) as u32;
        let bps = t_pl.add_shorts(&[8, 8, 8]) as u32;
        t_pl.add_ifd(vec![
            (256, 4, 1, t_pl.inline_u32(2)),
            (257, 4, 1, t_pl.inline_u32(2)),
            (258, 3, 3, t_pl.inline_u32(bps)),
            (259, 3, 1, t_pl.inline_u16(1)),
            (262, 3, 1, t_pl.inline_u16(2)),
            (273, 4, 3, t_pl.inline_u32(poffs)),
            (277, 3, 1, t_pl.inline_u16(3)),
            (278, 4, 1, t_pl.inline_u32(2)),
            (279, 4, 3, t_pl.inline_u32(pcnts)),
            (284, 3, 1, t_pl.inline_u16(2)),
        ]);
        assert_eq!(
            decode_tiff(&t_pl.buf).expect("planar")[0].pixels,
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        );
    }

    #[test]
    fn tiff_rejects_cycle_unsupported_compression_and_truncation() {
        // IFD cycle: IFD at offset 8 points back to 8.
        let mut cyc = TiffBuilder::new(true);
        let px = cyc.add_bytes(&[0u8; 1]);
        cyc.add_ifd(vec![
            (256, 4, 1, cyc.inline_u32(1)),
            (257, 4, 1, cyc.inline_u32(1)),
            (258, 3, 1, cyc.inline_u16(8)),
            (259, 3, 1, cyc.inline_u16(1)),
            (262, 3, 1, cyc.inline_u16(1)),
            (273, 4, 1, cyc.inline_u32(px as u32)),
            (277, 3, 1, cyc.inline_u16(1)),
            (278, 4, 1, cyc.inline_u32(1)),
            (279, 4, 1, cyc.inline_u32(1)),
        ]);
        let next_pos = cyc.last_next_ifd.unwrap();
        let first_ifd = u32::from_le_bytes([cyc.buf[4], cyc.buf[5], cyc.buf[6], cyc.buf[7]]);
        cyc.patch_u32(next_pos, first_ifd);
        assert_eq!(decode_tiff(&cyc.buf), Err(WINCODEC_ERR_BADHEADER));

        // Unsupported compression (CCITT Group 4 = 4).
        let mut ccitt = TiffBuilder::new(true);
        let px = ccitt.add_bytes(&[0u8; 1]);
        ccitt.add_ifd(vec![
            (256, 4, 1, ccitt.inline_u32(1)),
            (257, 4, 1, ccitt.inline_u32(1)),
            (258, 3, 1, ccitt.inline_u16(8)),
            (259, 3, 1, ccitt.inline_u16(4)),
            (262, 3, 1, ccitt.inline_u16(1)),
            (273, 4, 1, ccitt.inline_u32(px as u32)),
            (277, 3, 1, ccitt.inline_u16(1)),
            (278, 4, 1, ccitt.inline_u32(1)),
            (279, 4, 1, ccitt.inline_u32(1)),
        ]);
        assert_eq!(
            decode_tiff(&ccitt.buf),
            Err(WINCODEC_ERR_UNSUPPORTEDOPERATION)
        );

        // Truncation sweep on valid 1x1 WhiteIsZero TIFF.
        let mut valid = TiffBuilder::new(true);
        let px = valid.add_bytes(&[0u8; 1]);
        valid.add_ifd(vec![
            (256, 4, 1, valid.inline_u32(1)),
            (257, 4, 1, valid.inline_u32(1)),
            (258, 3, 1, valid.inline_u16(8)),
            (259, 3, 1, valid.inline_u16(1)),
            (262, 3, 1, valid.inline_u16(0)),
            (273, 4, 1, valid.inline_u32(px as u32)),
            (277, 3, 1, valid.inline_u16(1)),
            (278, 4, 1, valid.inline_u32(1)),
            (279, 4, 1, valid.inline_u32(1)),
        ]);
        assert_eq!(
            decode_tiff(&valid.buf).expect("WhiteIsZero")[0].pixels,
            [255]
        );
        for cut in 0..valid.buf.len() - 1 {
            assert!(decode_tiff(&valid.buf[..cut]).is_err());
        }
    }

    #[test]
    fn ico_1bit_4bit_24bit_dib_and_dim_cap() {
        // 1-bit 2x1: left=0 (black), right=1 (white), right masked transparent.
        let dib1 = build_dib(
            2,
            1,
            1,
            &[[0, 0, 0, 0], [255, 255, 255, 0]],
            &[vec![0x40, 0, 0, 0]], // bit0=0, bit1=1
            &[vec![0x40, 0, 0, 0]], // bit0=0 (opaque), bit1=1 (transparent)
        );
        // 4-bit 2x1: left=1 (green), right=2 (red), both opaque.
        let dib4 = build_dib(
            2,
            1,
            4,
            &[[0, 0, 0, 0], [0, 255, 0, 0], [0, 0, 255, 0]],
            &[vec![0x12, 0, 0, 0]],
            &[vec![0x00, 0, 0, 0]],
        );
        // 24-bit 1x1: BGR [10, 20, 30], opaque.
        let dib24 = build_dib(
            1,
            1,
            24,
            &[],
            &[vec![10, 20, 30, 0]],
            &[vec![0x00, 0, 0, 0]],
        );
        let ico = build_ico_container(1, &[(2, 1, &dib1), (2, 1, &dib4), (1, 1, &dib24)]);
        let frames = decode_ico(&ico).expect("decode 1/4/24-bit ICO");
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[0].pixels, [0, 0, 0, 255, 255, 255, 255, 0]);
        assert_eq!(frames[1].pixels, [0, 255, 0, 255, 0, 0, 255, 255]);
        assert_eq!(frames[2].pixels, [10, 20, 30, 255]);

        // Dimension > ICO_MAX_DIM rejected.
        let bad_dib = build_dib(ICO_MAX_DIM + 1, 1, 32, &[], &[], &[]);
        assert_eq!(decode_ico_dib(&bad_dib), Err(WINCODEC_ERR_BADIMAGE));
    }

    #[test]
    fn tiff_16bit_predictor_and_deflate_lzw_plain_and_subbyte() {
        // 16-bit LE RGB with Predictor=2 (horizontal differencing in native u16 units).
        let row_px: [u16; 6] = [0x1000, 0x2000, 0x3000, 0x1500, 0x1800, 0x4000];
        let mut pred_bytes = Vec::new();
        for s in 0..6 {
            let v = if s < 3 {
                row_px[s]
            } else {
                row_px[s].wrapping_sub(row_px[s - 3])
            };
            pred_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let z = zlib_stored(&pred_bytes);
        let mut t16 = TiffBuilder::new(true);
        let off = t16.add_bytes(&z);
        let bps3 = t16.add_shorts(&[16, 16, 16]);
        t16.add_ifd(vec![
            (256, 4, 1, t16.inline_u32(2)),
            (257, 4, 1, t16.inline_u32(1)),
            (258, 3, 3, t16.inline_u32(bps3 as u32)),
            (259, 3, 1, t16.inline_u16(8)),
            (262, 3, 1, t16.inline_u16(2)),
            (273, 4, 1, t16.inline_u32(off as u32)),
            (277, 3, 1, t16.inline_u16(3)),
            (278, 4, 1, t16.inline_u32(1)),
            (279, 4, 1, t16.inline_u32(z.len() as u32)),
            (317, 3, 1, t16.inline_u16(2)),
        ]);
        assert_eq!(
            decode_tiff(&t16.buf).expect("16-bit LE pred2")[0].pixels,
            [0x10, 0x20, 0x30, 0x15, 0x18, 0x40]
        );

        // Deflate (32946) without predictor + LZW (5) without predictor.
        let gray = [10u8, 20, 30, 40, 10, 20, 30, 40];
        let z_plain = zlib_stored(&gray);
        let mut t_z = TiffBuilder::new(true);
        let off = t_z.add_bytes(&z_plain);
        t_z.add_ifd(vec![
            (256, 4, 1, t_z.inline_u32(4)),
            (257, 4, 1, t_z.inline_u32(2)),
            (258, 3, 1, t_z.inline_u16(8)),
            (259, 3, 1, t_z.inline_u16(32946)),
            (262, 3, 1, t_z.inline_u16(1)),
            (273, 4, 1, t_z.inline_u32(off as u32)),
            (277, 3, 1, t_z.inline_u16(1)),
            (278, 4, 1, t_z.inline_u32(2)),
            (279, 4, 1, t_z.inline_u32(z_plain.len() as u32)),
        ]);
        assert_eq!(
            decode_tiff(&t_z.buf).expect("Deflate 32946")[0].pixels,
            gray
        );

        let lzw_plain = encode_tiff_lzw(&gray);
        let mut t_lzw = TiffBuilder::new(true);
        let off = t_lzw.add_bytes(&lzw_plain);
        t_lzw.add_ifd(vec![
            (256, 4, 1, t_lzw.inline_u32(4)),
            (257, 4, 1, t_lzw.inline_u32(2)),
            (258, 3, 1, t_lzw.inline_u16(8)),
            (259, 3, 1, t_lzw.inline_u16(5)),
            (262, 3, 1, t_lzw.inline_u16(1)),
            (273, 4, 1, t_lzw.inline_u32(off as u32)),
            (277, 3, 1, t_lzw.inline_u16(1)),
            (278, 4, 1, t_lzw.inline_u32(2)),
            (279, 4, 1, t_lzw.inline_u32(lzw_plain.len() as u32)),
        ]);
        assert_eq!(decode_tiff(&t_lzw.buf).expect("LZW plain")[0].pixels, gray);

        // 4-bit palette TIFF (2 pixels: idx 1, idx 2).
        let mut t4 = TiffBuilder::new(true);
        let px_off = t4.add_bytes(&[0x12]);
        let mut cmap = vec![0u16; 16 * 3];
        cmap[1] = 0xFF00; // idx 1 = red
        cmap[16 + 2] = 0xCC00; // idx 2 = green=0xCC
        let cmap_off = t4.add_shorts(&cmap);
        t4.add_ifd(vec![
            (256, 4, 1, t4.inline_u32(2)),
            (257, 4, 1, t4.inline_u32(1)),
            (258, 3, 1, t4.inline_u16(4)),
            (259, 3, 1, t4.inline_u16(1)),
            (262, 3, 1, t4.inline_u16(3)),
            (273, 4, 1, t4.inline_u32(px_off as u32)),
            (277, 3, 1, t4.inline_u16(1)),
            (278, 4, 1, t4.inline_u32(1)),
            (279, 4, 1, t4.inline_u32(1)),
            (320, 3, cmap.len() as u32, t4.inline_u32(cmap_off as u32)),
        ]);
        assert_eq!(
            decode_tiff(&t4.buf).expect("4-bit palette TIFF")[0].pixels,
            [255, 0, 0, 0, 0xCC, 0]
        );
    }
}
