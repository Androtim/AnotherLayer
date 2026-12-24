//! Pure-Rust GIF87a / GIF89a decoder for WIC (`windowscodecs.dll`).
//!
//! Supports:
//! - GIF87a and GIF89a headers + Logical Screen Descriptor
//! - Global and Local Color Tables
//! - Graphic Control Extension (transparency + disposal methods 0/1/2/3 + delay)
//! - Non-interlaced and 4-pass interlaced image descriptors
//! - Sub-block reassembly and variable-width LZW decompression (min code size 2..=8,
//!   clear/EOI codes, deferred clear code safety)
//! - Multi-frame animation compositing into `32bppRGBA` with strict dimension,
//!   frame-count, and total decoded memory bounds

use crate::d3d12_com::E_OUTOFMEMORY;
use crate::wic_com::{
    validate_image_dims, DecodedImage, WicPixelFormat, GUID_CONTAINER_FORMAT_GIF,
    WIC_MAX_DECODED_BYTES, WIC_MAX_IMAGE_DIM, WIC_MAX_INPUT_BYTES, WINCODEC_ERR_BADHEADER,
    WINCODEC_ERR_BADIMAGE,
};

/// Maximum number of frames accepted from a single GIF stream.
pub const GIF_MAX_FRAMES: usize = 4096;

#[derive(Clone, Copy, Default)]
struct GraphicControl {
    disposal: u8,
    transparent_idx: Option<u8>,
    _delay_cs: u16,
}

fn read_sub_blocks(data: &[u8], pos: &mut usize, collect: bool) -> Result<Vec<u8>, i32> {
    let mut out = Vec::new();
    loop {
        if *pos >= data.len() {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let block_len = usize::from(data[*pos]);
        *pos += 1;
        if block_len == 0 {
            break;
        }
        if data.len().saturating_sub(*pos) < block_len {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        if collect {
            if out.len().saturating_add(block_len) > WIC_MAX_INPUT_BYTES {
                return Err(E_OUTOFMEMORY);
            }
            out.extend_from_slice(&data[*pos..*pos + block_len]);
        }
        *pos += block_len;
    }
    Ok(out)
}

#[inline]
fn read_lzw_bits_lsb(data: &[u8], bit_pos: &mut usize, width: u8) -> Result<u16, i32> {
    let total_bits = data.len().saturating_mul(8);
    let need = usize::from(width);
    if bit_pos
        .checked_add(need)
        .map_or(true, |end| end > total_bits)
    {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let mut val = 0u32;
    for i in 0..need {
        let bp = *bit_pos + i;
        let bit = (u32::from(data[bp >> 3]) >> (bp & 7)) & 1;
        val |= bit << i;
    }
    *bit_pos += need;
    Ok(val as u16)
}

fn decompress_lzw(
    lzw_data: &[u8],
    min_code_size: u8,
    expected_pixels: usize,
) -> Result<Vec<u8>, i32> {
    if !(2..=8).contains(&min_code_size) {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    if expected_pixels == 0 {
        return Ok(Vec::new());
    }
    let clear_code = 1u16 << min_code_size;
    let eoi_code = clear_code + 1;

    let mut code_size = min_code_size + 1;
    let mut next_code = eoi_code + 1;
    let mut prev_code: Option<u16> = None;

    const NO_PREFIX: u16 = u16::MAX;
    let mut prefix = [NO_PREFIX; 4096];
    let mut suffix = [0u8; 4096];
    let mut first_char = [0u8; 4096];
    for i in 0..usize::from(clear_code) {
        suffix[i] = i as u8;
        first_char[i] = i as u8;
    }

    let initial_cap = expected_pixels
        .min(lzw_data.len().saturating_mul(8).max(4096))
        .min(1024 * 1024);
    let mut out = Vec::with_capacity(initial_cap);
    let mut stack = [0u8; 4096];
    let mut bit_pos = 0usize;

    while out.len() < expected_pixels {
        let code = read_lzw_bits_lsb(lzw_data, &mut bit_pos, code_size)?;
        if code == clear_code {
            code_size = min_code_size + 1;
            next_code = eoi_code + 1;
            prev_code = None;
            continue;
        }
        if code == eoi_code {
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
            } else if code == next_code {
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

            let remaining = expected_pixels - out.len();
            let take = stack_len.min(remaining);
            for i in 0..take {
                out.push(stack[stack_len - 1 - i]);
            }

            if next_code < 4096 {
                let idx = usize::from(next_code);
                prefix[idx] = prev;
                suffix[idx] = k;
                first_char[idx] = first_char[usize::from(prev)];
                next_code += 1;
                if next_code == (1u16 << code_size) && code_size < 12 {
                    code_size += 1;
                }
            }
            prev_code = Some(code);
        } else {
            if code >= clear_code {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            out.push(code as u8);
            prev_code = Some(code);
        }
    }

    if out.len() < expected_pixels {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    Ok(out)
}

fn deinterlace_rows(indices: &[u8], width: usize, height: usize) -> Result<Vec<u8>, i32> {
    const PASSES: [(usize, usize); 4] = [(0, 8), (4, 8), (2, 4), (1, 2)];
    let total = width.checked_mul(height).ok_or(E_OUTOFMEMORY)?;
    if indices.len() < total {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let mut out = vec![0u8; total];
    let mut src_row = 0usize;
    for &(start, step) in &PASSES {
        let mut dst_y = start;
        while dst_y < height {
            let src_off = src_row * width;
            let dst_off = dst_y * width;
            out[dst_off..dst_off + width].copy_from_slice(&indices[src_off..src_off + width]);
            src_row += 1;
            dst_y += step;
        }
    }
    Ok(out)
}

fn parse_color_table(data: &[u8], pos: &mut usize, count: usize) -> Result<Vec<[u8; 3]>, i32> {
    let byte_len = count.checked_mul(3).ok_or(WINCODEC_ERR_BADHEADER)?;
    if data.len().saturating_sub(*pos) < byte_len {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let table = data[*pos..*pos + byte_len]
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    *pos += byte_len;
    Ok(table)
}

/// Decodes all frames of a GIF87a or GIF89a image into `32bppRGBA` [`DecodedImage`] frames.
pub fn decode_gif(data: &[u8]) -> Result<Vec<DecodedImage>, i32> {
    if data.len() > WIC_MAX_INPUT_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    if data.len() < 13 || (&data[0..6] != b"GIF87a" && &data[0..6] != b"GIF89a") {
        return Err(WINCODEC_ERR_BADHEADER);
    }

    let canvas_w = u32::from(u16::from_le_bytes([data[6], data[7]]));
    let canvas_h = u32::from(u16::from_le_bytes([data[8], data[9]]));
    let lsd_packed = data[10];
    let _bg_color_index = data[11];
    let _pixel_aspect = data[12];
    let canvas_bytes = validate_image_dims(canvas_w, canvas_h, 4)?;

    let mut pos = 13usize;
    let gct = if (lsd_packed & 0x80) != 0 {
        let count = 1usize << (usize::from(lsd_packed & 0x07) + 1);
        Some(parse_color_table(data, &mut pos, count)?)
    } else {
        None
    };

    let mut canvas = vec![0u8; canvas_bytes];
    let mut gce = GraphicControl::default();
    let mut frames: Vec<DecodedImage> = Vec::new();
    let mut cumulative_bytes = 0usize;
    let mut cumulative_lzw_pixels = 0usize;

    while pos < data.len() {
        let introducer = data[pos];
        pos += 1;

        match introducer {
            0x3B => break, // Trailer
            0x21 => {
                // Extension block
                if pos >= data.len() {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                let label = data[pos];
                pos += 1;
                if label == 0xF9 {
                    if pos >= data.len() {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                    let block_size = usize::from(data[pos]);
                    pos += 1;
                    if data.len().saturating_sub(pos) < block_size {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                    if block_size == 4 {
                        let packed = data[pos];
                        let delay_cs = u16::from_le_bytes([data[pos + 1], data[pos + 2]]);
                        let trans = data[pos + 3];
                        gce = GraphicControl {
                            disposal: (packed >> 2) & 0x07,
                            transparent_idx: if (packed & 0x01) != 0 {
                                Some(trans)
                            } else {
                                None
                            },
                            _delay_cs: delay_cs,
                        };
                    }
                    pos += block_size;
                    let _ = read_sub_blocks(data, &mut pos, false)?;
                } else {
                    let _ = read_sub_blocks(data, &mut pos, false)?;
                }
            }
            0x2C => {
                // Image Descriptor
                if frames.len() >= GIF_MAX_FRAMES {
                    return Err(E_OUTOFMEMORY);
                }
                cumulative_bytes = cumulative_bytes
                    .checked_add(canvas_bytes)
                    .ok_or(E_OUTOFMEMORY)?;
                if cumulative_bytes > WIC_MAX_DECODED_BYTES {
                    return Err(E_OUTOFMEMORY);
                }

                if data.len().saturating_sub(pos) < 9 {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                let left = usize::from(u16::from_le_bytes([data[pos], data[pos + 1]]));
                let top = usize::from(u16::from_le_bytes([data[pos + 2], data[pos + 3]]));
                let img_w = usize::from(u16::from_le_bytes([data[pos + 4], data[pos + 5]]));
                let img_h = usize::from(u16::from_le_bytes([data[pos + 6], data[pos + 7]]));
                let packed = data[pos + 8];
                pos += 9;

                if img_w == 0
                    || img_h == 0
                    || img_w > WIC_MAX_IMAGE_DIM as usize
                    || img_h > WIC_MAX_IMAGE_DIM as usize
                {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                let expected_pixels = img_w.checked_mul(img_h).ok_or(E_OUTOFMEMORY)?;
                if expected_pixels
                    .checked_mul(4)
                    .map_or(true, |b| b > WIC_MAX_DECODED_BYTES)
                {
                    return Err(E_OUTOFMEMORY);
                }
                cumulative_lzw_pixels = cumulative_lzw_pixels
                    .checked_add(expected_pixels)
                    .ok_or(E_OUTOFMEMORY)?;
                if cumulative_lzw_pixels > WIC_MAX_DECODED_BYTES {
                    return Err(E_OUTOFMEMORY);
                }

                let lct = if (packed & 0x80) != 0 {
                    let count = 1usize << (usize::from(packed & 0x07) + 1);
                    Some(parse_color_table(data, &mut pos, count)?)
                } else {
                    None
                };
                let color_table = lct
                    .as_deref()
                    .or(gct.as_deref())
                    .ok_or(WINCODEC_ERR_BADIMAGE)?;

                if pos >= data.len() {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                let min_code_size = data[pos];
                pos += 1;
                let lzw_data = read_sub_blocks(data, &mut pos, true)?;
                let raw_indices = decompress_lzw(&lzw_data, min_code_size, expected_pixels)?;
                let indices = if (packed & 0x40) != 0 {
                    deinterlace_rows(&raw_indices, img_w, img_h)?
                } else {
                    raw_indices
                };

                let prev_canvas = if gce.disposal == 3 {
                    Some(canvas.clone())
                } else {
                    None
                };

                let cw = canvas_w as usize;
                let ch = canvas_h as usize;
                for iy in 0..img_h {
                    let Some(cy) = top.checked_add(iy) else {
                        break;
                    };
                    if cy >= ch {
                        break;
                    }
                    for ix in 0..img_w {
                        let Some(cx) = left.checked_add(ix) else {
                            break;
                        };
                        if cx >= cw {
                            break;
                        }
                        let idx = indices[iy * img_w + ix];
                        if gce.transparent_idx == Some(idx) {
                            continue;
                        }
                        let rgb = color_table
                            .get(usize::from(idx))
                            .ok_or(WINCODEC_ERR_BADIMAGE)?;
                        let off = (cy * cw + cx) * 4;
                        canvas[off] = rgb[0];
                        canvas[off + 1] = rgb[1];
                        canvas[off + 2] = rgb[2];
                        canvas[off + 3] = 255;
                    }
                }

                frames.push(DecodedImage {
                    width: canvas_w,
                    height: canvas_h,
                    format: WicPixelFormat::Rgba32,
                    container: GUID_CONTAINER_FORMAT_GIF,
                    pixels: canvas.clone(),
                });

                match gce.disposal {
                    2 => {
                        for iy in 0..img_h {
                            let Some(cy) = top.checked_add(iy) else {
                                break;
                            };
                            if cy >= ch {
                                break;
                            }
                            for ix in 0..img_w {
                                let Some(cx) = left.checked_add(ix) else {
                                    break;
                                };
                                if cx >= cw {
                                    break;
                                }
                                let off = (cy * cw + cx) * 4;
                                canvas[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
                            }
                        }
                    }
                    3 => {
                        if let Some(prev) = prev_canvas {
                            canvas = prev;
                        }
                    }
                    _ => {}
                }
                gce = GraphicControl::default();
            }
            _ => return Err(WINCODEC_ERR_BADIMAGE),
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

    const GIF_87A_12X12: &[u8] = &[
        0x47, 0x49, 0x46, 0x38, 0x37, 0x61, 0x0C, 0x00, 0x0C, 0x00, 0x81, 0x00, 0x00, 0xFF, 0x00,
        0x00, 0x00, 0xFF, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0x00, 0x2C, 0x00, 0x00, 0x00, 0x00,
        0x0C, 0x00, 0x0C, 0x00, 0x00, 0x08, 0x2D, 0x00, 0x01, 0x04, 0x10, 0x30, 0x40, 0x20, 0x41,
        0x83, 0x03, 0x06, 0x16, 0x54, 0x88, 0x10, 0xC0, 0x41, 0x86, 0x10, 0x17, 0x3E, 0x9C, 0xD8,
        0x10, 0x22, 0x41, 0x8B, 0x12, 0x0B, 0x4E, 0xCC, 0x28, 0x90, 0xA3, 0xC5, 0x8A, 0x1B, 0x31,
        0x36, 0xDC, 0x58, 0xD1, 0xE3, 0xC4, 0x80, 0x00, 0x3B,
    ];

    fn lzw_encode_gif(indices: &[u8], min_code_size: u8, defer_clear: bool) -> Vec<u8> {
        let clear = 1u16 << min_code_size;
        let eoi = clear + 1;
        let mut code_size = min_code_size + 1;
        let mut next_code = eoi + 1;

        let mut bit_buf = 0u32;
        let mut bit_cnt = 0u8;
        let mut stream = Vec::new();
        let mut push_code = |code: u16, width: u8| {
            bit_buf |= u32::from(code) << bit_cnt;
            bit_cnt += width;
            while bit_cnt >= 8 {
                stream.push((bit_buf & 0xFF) as u8);
                bit_buf >>= 8;
                bit_cnt -= 8;
            }
        };

        let mut dict: std::collections::HashMap<(u16, u8), u16> = std::collections::HashMap::new();
        push_code(clear, code_size);

        if let Some((&first, rest)) = indices.split_first() {
            let mut prefix = u16::from(first);
            for &sym in rest {
                if let Some(&existing) = dict.get(&(prefix, sym)) {
                    prefix = existing;
                } else {
                    push_code(prefix, code_size);
                    if next_code < 4096 {
                        dict.insert((prefix, sym), next_code);
                        next_code += 1;
                        if next_code > (1u16 << code_size) && code_size < 12 {
                            code_size += 1;
                        }
                    } else if !defer_clear {
                        push_code(clear, code_size);
                        dict.clear();
                        code_size = min_code_size + 1;
                        next_code = eoi + 1;
                    }
                    prefix = u16::from(sym);
                }
            }
            push_code(prefix, code_size);
        }
        push_code(eoi, code_size);
        if bit_cnt > 0 {
            stream.push((bit_buf & 0xFF) as u8);
        }

        // Split into GIF sub-blocks (max 255 bytes each) + 0x00 terminator.
        let mut blocks = Vec::new();
        for chunk in stream.chunks(255) {
            blocks.push(chunk.len() as u8);
            blocks.extend_from_slice(chunk);
        }
        blocks.push(0);
        blocks
    }

    #[test]
    fn gif87a_decode_exact_pixels() {
        let frames = decode_gif(GIF_87A_12X12).expect("decode GIF87a");
        assert_eq!(frames.len(), 1);
        let f = &frames[0];
        assert_eq!((f.width, f.height), (12, 12));
        assert_eq!(f.format, WicPixelFormat::Rgba32);
        let pal = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ];
        for y in 0..12usize {
            for x in 0..12usize {
                let off = (y * 12 + x) * 4;
                assert_eq!(&f.pixels[off..off + 4], &pal[(x + y) % 4]);
            }
        }
    }

    #[test]
    fn gif89a_multiframe_transparency_disposal_lct_and_interlace() {
        let mut gif = Vec::new();
        // Header + LSD: 4x10 canvas, GCT present (4 entries)
        gif.extend_from_slice(b"GIF89a");
        gif.extend_from_slice(&4u16.to_le_bytes());
        gif.extend_from_slice(&10u16.to_le_bytes());
        gif.extend_from_slice(&[0x81, 0, 0]);
        // GCT: 0=Red, 1=Green, 2=Blue, 3=White
        gif.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);

        // Frame 0: GCE disposal=1 (keep), no transparency. Interlaced 4x10 filled with row index % 4.
        gif.extend_from_slice(&[0x21, 0xF9, 4, 0x04, 10, 0, 0, 0]);
        gif.extend_from_slice(&[0x2C]);
        gif.extend_from_slice(&0u16.to_le_bytes());
        gif.extend_from_slice(&0u16.to_le_bytes());
        gif.extend_from_slice(&4u16.to_le_bytes());
        gif.extend_from_slice(&10u16.to_le_bytes());
        gif.push(0x40); // interlaced, no LCT
        let mut interlaced_rows = Vec::new();
        for &(start, step) in &[(0usize, 8usize), (4, 8), (2, 4), (1, 2)] {
            let mut y = start;
            while y < 10 {
                interlaced_rows.extend_from_slice(&[(y % 4) as u8; 4]);
                y += step;
            }
        }
        gif.push(2); // min code size
        gif.extend_from_slice(&lzw_encode_gif(&interlaced_rows, 2, false));

        // Frame 1: GCE disposal=2 (restore to bg/transparent), transparent=0.
        // Uses LCT (2 entries: 0=unused, 1=Cyan [0,255,255]) at (1, 2), size 2x2: [0, 1, 1, 0].
        gif.extend_from_slice(&[0x21, 0xF9, 4, 0x09, 5, 0, 0, 0]);
        gif.extend_from_slice(&[0x2C]);
        gif.extend_from_slice(&1u16.to_le_bytes());
        gif.extend_from_slice(&2u16.to_le_bytes());
        gif.extend_from_slice(&2u16.to_le_bytes());
        gif.extend_from_slice(&2u16.to_le_bytes());
        gif.push(0x80); // LCT 2 entries
        gif.extend_from_slice(&[0, 0, 0, 0, 255, 255]);
        gif.push(2);
        gif.extend_from_slice(&lzw_encode_gif(&[0, 1, 1, 0], 2, false));

        // Frame 2: GCE disposal=3 (restore to previous), no transparency.
        // 1x1 at (1, 2) with index 3 (White). Should inherit disposal=2 cleared background at (1..3, 2..4)!
        gif.extend_from_slice(&[0x21, 0xF9, 4, 0x0C, 5, 0, 0, 0]);
        gif.extend_from_slice(&[0x2C]);
        gif.extend_from_slice(&1u16.to_le_bytes());
        gif.extend_from_slice(&2u16.to_le_bytes());
        gif.extend_from_slice(&1u16.to_le_bytes());
        gif.extend_from_slice(&1u16.to_le_bytes());
        gif.push(0x00);
        gif.push(2);
        gif.extend_from_slice(&lzw_encode_gif(&[3], 2, false));
        gif.push(0x3B);

        let frames = decode_gif(&gif).expect("decode animated GIF89a");
        assert_eq!(frames.len(), 3);

        // Verify Frame 0 interlaced row decoding across all 4 passes:
        let pal = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 255, 255],
        ];
        for y in 0..10usize {
            assert_eq!(&frames[0].pixels[y * 16..y * 16 + 4], &pal[y % 4]);
        }

        // Frame 1: (1,2) transparent (keeps row 2 blue [0,0,255,255]), (2,2) Cyan [0,255,255,255].
        let p1_12 = (2 * 4 + 1) * 4;
        let p1_22 = (2 * 4 + 2) * 4;
        assert_eq!(&frames[1].pixels[p1_12..p1_12 + 4], &[0, 0, 255, 255]);
        assert_eq!(&frames[1].pixels[p1_22..p1_22 + 4], &[0, 255, 255, 255]);

        // Frame 2: after Frame 1 disposal=2 cleared (1..3, 2..4), Frame 2 sets (1,2)=White, while (2,2) is cleared [0,0,0,0].
        assert_eq!(&frames[2].pixels[p1_12..p1_12 + 4], &[255, 255, 255, 255]);
        assert_eq!(&frames[2].pixels[p1_22..p1_22 + 4], &[0, 0, 0, 0]);
    }

    #[test]
    fn gif_lzw_deferred_clear_code_and_bounds() {
        // Generate > 10,000 pixels of pseudo-random pattern with 4 colors so LZW fills 4096 entries
        // and continues decoding with deferred clear code at 12-bit code size.
        let mut pixels = Vec::with_capacity(12_000);
        let mut state = 0x1234_5678u32;
        for _ in 0..12_000 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            pixels.push(((state >> 24) & 3) as u8);
        }
        let encoded = lzw_encode_gif(&pixels, 2, true);
        let mut lzw_raw = Vec::new();
        let mut pos = 0usize;
        while pos < encoded.len() {
            let n = usize::from(encoded[pos]);
            pos += 1;
            if n == 0 {
                break;
            }
            lzw_raw.extend_from_slice(&encoded[pos..pos + n]);
            pos += n;
        }
        let decoded = decompress_lzw(&lzw_raw, 2, pixels.len()).expect("deferred clear LZW");
        assert_eq!(decoded, pixels);

        // Bomb & malformed input checks (zero panics).
        let mut bomb = GIF_87A_12X12.to_vec();
        bomb[6..8].copy_from_slice(&20_000u16.to_le_bytes());
        bomb[8..10].copy_from_slice(&20_000u16.to_le_bytes());
        assert_eq!(decode_gif(&bomb), Err(WINCODEC_ERR_BADIMAGE));

        for cut in 0..GIF_87A_12X12.len() - 1 {
            assert!(decode_gif(&GIF_87A_12X12[..cut]).is_err());
        }
    }
}
