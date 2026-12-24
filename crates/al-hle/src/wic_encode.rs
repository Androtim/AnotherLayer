//! Pure-Rust BMP and PNG encoders for WIC (`IWICBitmapEncoder` / `IWICBitmapFrameEncode`).
//!
//! Emits:
//! - 24-bit `BGR` or 32-bit `BGRA` bottom-up Windows BMP (`BITMAPFILEHEADER` + `BITMAPINFOHEADER`)
//! - 8-bit Grayscale (`color_type=0`), 8-bit RGB (`color_type=2`), or 8-bit RGBA (`color_type=6`)
//!   PNG using `al_shader::crc32_ieee`, `wic_com::adler32`, and RFC 1950/1951 stored DEFLATE blocks.

use crate::d3d12_com::E_OUTOFMEMORY;
use crate::wic_com::{
    adler32, validate_image_dims, DecodedImage, WicPixelFormat, GUID_CONTAINER_FORMAT_BMP,
    GUID_CONTAINER_FORMAT_PNG, WINCODEC_ERR_COMPONENTNOTFOUND,
};
use al_shader::crc32_ieee;

/// Encodes a [`DecodedImage`] as a standard 24-bit or 32-bit bottom-up Windows BMP.
pub fn encode_bmp(image: &DecodedImage) -> Result<Vec<u8>, i32> {
    let expected_in =
        validate_image_dims(image.width, image.height, image.format.bytes_per_pixel())?;
    if image.pixels.len() < expected_in {
        return Err(crate::wic_com::WINCODEC_ERR_BADIMAGE);
    }
    let target_fmt = match image.format {
        WicPixelFormat::Gray8 | WicPixelFormat::Rgb24 | WicPixelFormat::Bgr24 => {
            WicPixelFormat::Bgr24
        }
        WicPixelFormat::Rgba32 | WicPixelFormat::Bgra32 | WicPixelFormat::Pbgra32 => {
            WicPixelFormat::Bgra32
        }
    };
    let converted = if image.format == target_fmt {
        None
    } else {
        Some(image.convert(target_fmt)?)
    };
    let src = converted.as_ref().unwrap_or(image);
    let bpp = target_fmt.bytes_per_pixel();
    let expected_src = validate_image_dims(src.width, src.height, bpp)?;
    if src.pixels.len() < expected_src {
        return Err(crate::wic_com::WINCODEC_ERR_BADIMAGE);
    }

    let w = src.width as usize;
    let h = src.height as usize;
    let row_bytes = w.checked_mul(bpp).ok_or(E_OUTOFMEMORY)?;
    let file_stride = row_bytes.checked_add(3).ok_or(E_OUTOFMEMORY)? & !3;
    let pixel_bytes = file_stride.checked_mul(h).ok_or(E_OUTOFMEMORY)?;
    let file_size = 54usize.checked_add(pixel_bytes).ok_or(E_OUTOFMEMORY)?;
    let file_size_u32 = u32::try_from(file_size).map_err(|_| E_OUTOFMEMORY)?;
    let pixel_bytes_u32 = u32::try_from(pixel_bytes).map_err(|_| E_OUTOFMEMORY)?;

    let mut out = vec![0u8; file_size];
    out[0..2].copy_from_slice(b"BM");
    out[2..6].copy_from_slice(&file_size_u32.to_le_bytes());
    out[10..14].copy_from_slice(&54u32.to_le_bytes());
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&(src.width as i32).to_le_bytes());
    out[22..26].copy_from_slice(&(src.height as i32).to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&((bpp * 8) as u16).to_le_bytes());
    out[34..38].copy_from_slice(&pixel_bytes_u32.to_le_bytes());

    for y in 0..h {
        let src_row = h - 1 - y;
        let src_off = src_row * row_bytes;
        let dst_off = 54 + y * file_stride;
        out[dst_off..dst_off + row_bytes]
            .copy_from_slice(&src.pixels[src_off..src_off + row_bytes]);
    }

    Ok(out)
}

fn push_png_chunk(out: &mut Vec<u8>, ctype: &[u8; 4], payload: &[u8]) -> Result<(), i32> {
    let len_u32 = u32::try_from(payload.len()).map_err(|_| E_OUTOFMEMORY)?;
    out.extend_from_slice(&len_u32.to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(ctype);
    out.extend_from_slice(payload);
    let crc = crc32_ieee(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
    Ok(())
}

fn encode_zlib_stored(raw: &[u8]) -> Result<Vec<u8>, i32> {
    let block_count = raw.len().div_ceil(65_535).max(1);
    let overhead = block_count
        .checked_mul(5)
        .and_then(|n| n.checked_add(6))
        .ok_or(E_OUTOFMEMORY)?;
    let cap = raw.len().checked_add(overhead).ok_or(E_OUTOFMEMORY)?;
    let mut zlib = Vec::with_capacity(cap);
    zlib.push(0x78); // CMF: DEFLATE, 32 KiB window
    zlib.push(0x01); // FLG: FCHECK (0x7801 % 31 == 0)

    let mut pos = 0usize;
    loop {
        let rem = raw.len() - pos;
        let chunk = rem.min(65_535);
        let is_last = pos + chunk == raw.len();
        zlib.push(u8::from(is_last));
        let len = chunk as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw[pos..pos + chunk]);
        pos += chunk;
        if is_last {
            break;
        }
    }

    zlib.extend_from_slice(&adler32(raw).to_be_bytes());
    Ok(zlib)
}

/// Encodes a [`DecodedImage`] as a valid 8-bit Grayscale, RGB, or RGBA PNG.
pub fn encode_png(image: &DecodedImage) -> Result<Vec<u8>, i32> {
    let expected_in =
        validate_image_dims(image.width, image.height, image.format.bytes_per_pixel())?;
    if image.pixels.len() < expected_in {
        return Err(crate::wic_com::WINCODEC_ERR_BADIMAGE);
    }
    let (target_fmt, color_type) = match image.format {
        WicPixelFormat::Gray8 => (WicPixelFormat::Gray8, 0u8),
        WicPixelFormat::Rgb24 | WicPixelFormat::Bgr24 => (WicPixelFormat::Rgb24, 2u8),
        WicPixelFormat::Rgba32 | WicPixelFormat::Bgra32 | WicPixelFormat::Pbgra32 => {
            (WicPixelFormat::Rgba32, 6u8)
        }
    };
    let converted = if image.format == target_fmt {
        None
    } else {
        Some(image.convert(target_fmt)?)
    };
    let src = converted.as_ref().unwrap_or(image);
    let bpp = target_fmt.bytes_per_pixel();
    let expected_src = validate_image_dims(src.width, src.height, bpp)?;
    if src.pixels.len() < expected_src {
        return Err(crate::wic_com::WINCODEC_ERR_BADIMAGE);
    }

    let w = src.width as usize;
    let h = src.height as usize;
    let row_bytes = w.checked_mul(bpp).ok_or(E_OUTOFMEMORY)?;
    let raw_len = row_bytes
        .checked_add(1)
        .and_then(|s| s.checked_mul(h))
        .ok_or(E_OUTOFMEMORY)?;
    let mut raw_scanlines = Vec::with_capacity(raw_len);
    for y in 0..h {
        raw_scanlines.push(0u8); // Filter type 0 (None)
        let off = y * row_bytes;
        raw_scanlines.extend_from_slice(&src.pixels[off..off + row_bytes]);
    }

    let zlib = encode_zlib_stored(&raw_scanlines)?;

    let png_cap = zlib.len().checked_add(57).ok_or(E_OUTOFMEMORY)?;
    let mut png = Vec::with_capacity(png_cap);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&src.width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&src.height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = color_type;
    push_png_chunk(&mut png, b"IHDR", &ihdr)?;
    push_png_chunk(&mut png, b"IDAT", &zlib)?;
    push_png_chunk(&mut png, b"IEND", &[])?;

    Ok(png)
}

/// Encodes a [`DecodedImage`] to the requested WIC container format (`BMP` or `PNG`).
pub fn encode_image_bytes(
    container: &crate::d3d12_com::Guid,
    image: &DecodedImage,
) -> Result<Vec<u8>, i32> {
    if *container == GUID_CONTAINER_FORMAT_BMP {
        encode_bmp(image)
    } else if *container == GUID_CONTAINER_FORMAT_PNG {
        encode_png(image)
    } else {
        Err(WINCODEC_ERR_COMPONENTNOTFOUND)
    }
}
