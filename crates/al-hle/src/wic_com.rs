//! Pure-Rust, sandboxed Windows Imaging Component (`windowscodecs.dll`) COM
//! implementation (`IWICImagingFactory`, `IWICImagingFactory2`, `IWICBitmapDecoder`,
//! `IWICBitmapFrameDecode`, `IWICBitmapSource`, `IWICBitmap`, `IWICFormatConverter`,
//! `IWICBitmapEncoder`, `IWICBitmapFrameEncode`)
//! with zero-dependency pure-Rust BMP, TGA, PNG, baseline JPEG (`SOF0`), GIF87a/GIF89a,
//! ICO/CUR, baseline TIFF, and WebP (`VP8L` lossless RFC 9649, `VP8 ` lossy RFC 6386,
//! and `ALPH` alpha) decoders plus BMP and PNG encoders.
//!
//! Written strictly from public specifications (Microsoft `wincodec.h`, ITU-T T.81 JPEG,
//! GIF87a/GIF89a, PNG 1.2, TIFF 6.0, Windows ICO/CUR, RFC 9649 WebP Lossless,
//! RFC 6386 VP8 Data Format, WebP Container Specification,
//! RFC 1950 zlib, RFC 1951 DEFLATE, Truevision TGA, Windows BMP) using Rust `std` only.

#[path = "wic_webp.rs"]
mod wic_webp;

use crate::d3d12_com::{
    Guid, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_OUTOFMEMORY, E_POINTER, IID_IUNKNOWN, S_OK,
};
use crate::vfs::VfsRouter;
use crate::win64_os_ext::{default_os_ext, read_guid_unaligned, read_wstr_bounded};
use al_core::{ErrorKind, FlightRecorder, HleCallDisposition};
use al_shader::crc32_ieee;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::io::Read;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

const WINDOWSCODECS_DLL: &str = "windowscodecs.dll";
const WIC_COM_MAGIC: u64 = 0x414C_5749_4343_4F4D;
const MIN_VALID_GUEST_PTR: usize = 0x10000;

/// Maximum accepted image width or height in pixels (anti-decompression-bomb bound).
pub const WIC_MAX_IMAGE_DIM: u32 = 16_384;
/// Maximum accepted input file/stream byte size (64 MiB).
pub const WIC_MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
/// Maximum decoded pixel buffer size in bytes (64 MiB).
pub const WIC_MAX_DECODED_BYTES: usize = 64 * 1024 * 1024;

// ---- WIC HRESULT Error Constants (`wincodec.h` / `winerror.h`) ----

pub const S_FALSE: i32 = 1;
pub const HRESULT_FILE_NOT_FOUND: i32 = 0x8007_0002u32 as i32;
pub const HRESULT_ACCESS_DENIED: i32 = 0x8007_0005u32 as i32;

pub const WINCODEC_ERR_ALREADYLOCKED: i32 = 0x8898_2F03u32 as i32;
pub const WINCODEC_ERR_WRONGSTATE: i32 = 0x8898_2F04u32 as i32;
pub const WINCODEC_ERR_PALETTEUNAVAILABLE: i32 = 0x8898_2F45u32 as i32;
pub const WINCODEC_ERR_CODECNOTHUMBNAIL: i32 = 0x8898_2F44u32 as i32;
pub const WINCODEC_ERR_COMPONENTNOTFOUND: i32 = 0x8898_2F50u32 as i32;
pub const WINCODEC_ERR_BADIMAGE: i32 = 0x8898_2F60u32 as i32;
pub const WINCODEC_ERR_BADHEADER: i32 = 0x8898_2F61u32 as i32;
pub const WINCODEC_ERR_FRAMEMISSING: i32 = 0x8898_2F62u32 as i32;
pub const WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT: i32 = 0x8898_2F80u32 as i32;
pub const WINCODEC_ERR_UNSUPPORTEDOPERATION: i32 = 0x8898_2F81u32 as i32;
pub const WINCODEC_ERR_INSUFFICIENTBUFFER: i32 = 0x8898_2F8Cu32 as i32;

// ---- WIC CLSIDs, IIDs, Container GUIDs, and Pixel Format GUIDs (`wincodec.h`) ----

/// `CLSID_WICImagingFactory` (`CACAF262-9370-4615-A13B-9F5539DA4C0A`).
pub const CLSID_WIC_IMAGING_FACTORY: Guid = Guid::new(
    0xCACA_F262,
    0x9370,
    0x4615,
    [0xA1, 0x3B, 0x9F, 0x55, 0x39, 0xDA, 0x4C, 0x0A],
);
/// `CLSID_WICImagingFactory2` (`317D06E8-5F24-433D-BDF7-79CE68D8ABC2`, `wincodec.h`).
pub const CLSID_WIC_IMAGING_FACTORY2: Guid = Guid::new(
    0x317D_06E8,
    0x5F24,
    0x433D,
    [0xBD, 0xF7, 0x79, 0xCE, 0x68, 0xD8, 0xAB, 0xC2],
);
/// `CLSID_WICGifDecoder` (`381DDA3C-9CE9-4834-A23E-1F98F8FC52BE`).
pub const CLSID_WIC_GIF_DECODER: Guid = Guid::new(
    0x381D_DA3C,
    0x9CE9,
    0x4834,
    [0xA2, 0x3E, 0x1F, 0x98, 0xF8, 0xFC, 0x52, 0xBE],
);
/// `CLSID_WICIcoDecoder` (`C61BFCDF-2E0F-4AAD-A8D7-E06BAFEBCDFE`).
pub const CLSID_WIC_ICO_DECODER: Guid = Guid::new(
    0xC61B_FCDF,
    0x2E0F,
    0x4AAD,
    [0xA8, 0xD7, 0xE0, 0x6B, 0xAF, 0xEB, 0xCD, 0xFE],
);
/// `CLSID_WICTiffDecoder` (`B54E85D9-FE23-499F-8B88-6ACEA713752B`, `wincodec.h`).
pub const CLSID_WIC_TIFF_DECODER: Guid = Guid::new(
    0xB54E_85D9,
    0xFE23,
    0x499F,
    [0x8B, 0x88, 0x6A, 0xCE, 0xA7, 0x13, 0x75, 0x2B],
);
/// `CLSID_WICWebpDecoder` (`7693E886-51C9-4070-8419-9F70738EC8FA`).
pub const CLSID_WIC_WEBP_DECODER: Guid = Guid::new(
    0x7693_E886,
    0x51C9,
    0x4070,
    [0x84, 0x19, 0x9F, 0x70, 0x73, 0x8E, 0xC8, 0xFA],
);

/// `IID_IWICImagingFactory` (`EC5EC8A9-C395-4314-9C77-54D7A935FF70`).
pub const IID_IWIC_IMAGING_FACTORY: Guid = Guid::new(
    0xEC5E_C8A9,
    0xC395,
    0x4314,
    [0x9C, 0x77, 0x54, 0xD7, 0xA9, 0x35, 0xFF, 0x70],
);
/// `IID_IWICImagingFactory2` (`7B816B45-1996-4476-B132-DE9E247C8AF0`).
pub const IID_IWIC_IMAGING_FACTORY2: Guid = Guid::new(
    0x7B81_6B45,
    0x1996,
    0x4476,
    [0xB1, 0x32, 0xDE, 0x9E, 0x24, 0x7C, 0x8A, 0xF0],
);
/// `IID_IWICBitmapDecoder` (`9EDDE9E7-8DEE-47EA-99DF-E6FAF2ED44BF`).
pub const IID_IWIC_BITMAP_DECODER: Guid = Guid::new(
    0x9EDD_E9E7,
    0x8DEE,
    0x47EA,
    [0x99, 0xDF, 0xE6, 0xFA, 0xF2, 0xED, 0x44, 0xBF],
);
/// `IID_IWICBitmapSource` (`00000120-A8F2-4877-BA0A-FD2B6645FB94`).
pub const IID_IWIC_BITMAP_SOURCE: Guid = Guid::new(
    0x0000_0120,
    0xA8F2,
    0x4877,
    [0xBA, 0x0A, 0xFD, 0x2B, 0x66, 0x45, 0xFB, 0x94],
);
/// `IID_IWICBitmapFrameDecode` (`3B16811B-6A43-4EC9-A813-3D930C13B940`).
pub const IID_IWIC_BITMAP_FRAME_DECODE: Guid = Guid::new(
    0x3B16_811B,
    0x6A43,
    0x4EC9,
    [0xA8, 0x13, 0x3D, 0x93, 0x0C, 0x13, 0xB9, 0x40],
);
/// `IID_IWICBitmap` (`00000121-A8F2-4877-BA0A-FD2B6645FB94`).
pub const IID_IWIC_BITMAP: Guid = Guid::new(
    0x0000_0121,
    0xA8F2,
    0x4877,
    [0xBA, 0x0A, 0xFD, 0x2B, 0x66, 0x45, 0xFB, 0x94],
);
/// `IID_IWICBitmapLock` (`00000123-A8F2-4877-BA0A-FD2B6645FB94`).
pub const IID_IWIC_BITMAP_LOCK: Guid = Guid::new(
    0x0000_0123,
    0xA8F2,
    0x4877,
    [0xBA, 0x0A, 0xFD, 0x2B, 0x66, 0x45, 0xFB, 0x94],
);

/// `WICBitmapLockFlags` (`wincodec.h`).
pub const WIC_BITMAP_LOCK_READ: u32 = 0x0000_0001;
pub const WIC_BITMAP_LOCK_WRITE: u32 = 0x0000_0002;
/// `IID_IWICFormatConverter` (`00000301-A8F2-4877-BA0A-FD2B6645FB94`).
pub const IID_IWIC_FORMAT_CONVERTER: Guid = Guid::new(
    0x0000_0301,
    0xA8F2,
    0x4877,
    [0xBA, 0x0A, 0xFD, 0x2B, 0x66, 0x45, 0xFB, 0x94],
);
/// `IID_IWICBitmapScaler` (`00000302-A8F2-4877-BA0A-FD2B6645FB94`).
pub const IID_IWIC_BITMAP_SCALER: Guid = Guid::new(
    0x0000_0302,
    0xA8F2,
    0x4877,
    [0xBA, 0x0A, 0xFD, 0x2B, 0x66, 0x45, 0xFB, 0x94],
);
/// `IID_IWICBitmapClipper` (`E4FBCF03-223D-4E81-9333-D635556DD1B5`).
pub const IID_IWIC_BITMAP_CLIPPER: Guid = Guid::new(
    0xE4FB_CF03,
    0x223D,
    0x4E81,
    [0x93, 0x33, 0xD6, 0x35, 0x55, 0x6D, 0xD1, 0xB5],
);
/// `IID_IWICBitmapFlipRotator` (`5009834F-2D6A-41CE-9E1B-17C5AFF7A782`).
pub const IID_IWIC_BITMAP_FLIP_ROTATOR: Guid = Guid::new(
    0x5009_834F,
    0x2D6A,
    0x41CE,
    [0x9E, 0x1B, 0x17, 0xC5, 0xAF, 0xF7, 0xA7, 0x82],
);

/// `WICBitmapTransformOptions` flags (`wincodec.h`).
pub const WIC_BITMAP_TRANSFORM_ROTATE_0: u32 = 0x00;
pub const WIC_BITMAP_TRANSFORM_ROTATE_90: u32 = 0x01;
pub const WIC_BITMAP_TRANSFORM_ROTATE_180: u32 = 0x02;
pub const WIC_BITMAP_TRANSFORM_ROTATE_270: u32 = 0x03;
pub const WIC_BITMAP_TRANSFORM_FLIP_HORIZONTAL: u32 = 0x08;
pub const WIC_BITMAP_TRANSFORM_FLIP_VERTICAL: u32 = 0x10;
const WIC_BITMAP_TRANSFORM_VALID_MASK: u32 = WIC_BITMAP_TRANSFORM_ROTATE_270
    | WIC_BITMAP_TRANSFORM_FLIP_HORIZONTAL
    | WIC_BITMAP_TRANSFORM_FLIP_VERTICAL;
/// `IID_IWICBitmapEncoder` (`00000103-A8F2-4877-BA0A-FD2B6645FB94`).
pub const IID_IWIC_BITMAP_ENCODER: Guid = Guid::new(
    0x0000_0103,
    0xA8F2,
    0x4877,
    [0xBA, 0x0A, 0xFD, 0x2B, 0x66, 0x45, 0xFB, 0x94],
);
/// `IID_IWICBitmapFrameEncode` (`00000105-A8F2-4877-BA0A-FD2B6645FB94`).
pub const IID_IWIC_BITMAP_FRAME_ENCODE: Guid = Guid::new(
    0x0000_0105,
    0xA8F2,
    0x4877,
    [0xBA, 0x0A, 0xFD, 0x2B, 0x66, 0x45, 0xFB, 0x94],
);
/// `IID_ISequentialStream` (`0C733A30-2A1C-11CE-ADE5-00AA0044773D`).
pub const IID_ISEQUENTIAL_STREAM: Guid = Guid::new(
    0x0C73_3A30,
    0x2A1C,
    0x11CE,
    [0xAD, 0xE5, 0x00, 0xAA, 0x00, 0x44, 0x77, 0x3D],
);
/// `IID_IStream` (`0000000C-0000-0000-C000-000000000046`).
pub const IID_ISTREAM: Guid = Guid::new(
    0x0000_000C,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
/// `IID_IWICStream` (`135FF860-22B7-4DDF-B0F6-218F4F299A43`).
pub const IID_IWIC_STREAM: Guid = Guid::new(
    0x135F_F860,
    0x22B7,
    0x4DDF,
    [0xB0, 0xF6, 0x21, 0x8F, 0x4F, 0x29, 0x9A, 0x43],
);

/// `GUID_ContainerFormatBmp` (`0AF1D87E-FCFE-4188-BDEB-A7906471CBE3`).
pub const GUID_CONTAINER_FORMAT_BMP: Guid = Guid::new(
    0x0AF1_D87E,
    0xFCFE,
    0x4188,
    [0xBD, 0xEB, 0xA7, 0x90, 0x64, 0x71, 0xCB, 0xE3],
);
/// `GUID_ContainerFormatPng` (`1B7CFAF4-713F-473C-BBCD-6137425FAEAF`).
pub const GUID_CONTAINER_FORMAT_PNG: Guid = Guid::new(
    0x1B7C_FAF4,
    0x713F,
    0x473C,
    [0xBB, 0xCD, 0x61, 0x37, 0x42, 0x5F, 0xAE, 0xAF],
);
/// `GUID_ContainerFormatJpeg` (`19E4A5AA-5662-4FC5-A0C0-1758028E1057`).
pub const GUID_CONTAINER_FORMAT_JPEG: Guid = Guid::new(
    0x19E4_A5AA,
    0x5662,
    0x4FC5,
    [0xA0, 0xC0, 0x17, 0x58, 0x02, 0x8E, 0x10, 0x57],
);
/// `GUID_ContainerFormatGif` (`1F8A5601-7D4D-4CBD-9C82-1BC8D4EEB9A5`).
pub const GUID_CONTAINER_FORMAT_GIF: Guid = Guid::new(
    0x1F8A_5601,
    0x7D4D,
    0x4CBD,
    [0x9C, 0x82, 0x1B, 0xC8, 0xD4, 0xEE, 0xB9, 0xA5],
);
/// `GUID_ContainerFormatIco` (`A3A860C4-338F-4C17-919A-FBA4B5628F21`).
pub const GUID_CONTAINER_FORMAT_ICO: Guid = Guid::new(
    0xA3A8_60C4,
    0x338F,
    0x4C17,
    [0x91, 0x9A, 0xFB, 0xA4, 0xB5, 0x62, 0x8F, 0x21],
);
/// `GUID_ContainerFormatTiff` (`163BCC30-E2E9-4F0B-961D-A3E9FDB788A3`).
pub const GUID_CONTAINER_FORMAT_TIFF: Guid = Guid::new(
    0x163B_CC30,
    0xE2E9,
    0x4F0B,
    [0x96, 0x1D, 0xA3, 0xE9, 0xFD, 0xB7, 0x88, 0xA3],
);
/// `GUID_ContainerFormatWebp` (`E094B0E2-67F2-45B3-B0EA-115337CA7CF3`).
pub const GUID_CONTAINER_FORMAT_WEBP: Guid = Guid::new(
    0xE094_B0E2,
    0x67F2,
    0x45B3,
    [0xB0, 0xEA, 0x11, 0x53, 0x37, 0xCA, 0x7C, 0xF3],
);
/// Container format GUID for TGA streams decoded by AnotherLayer WIC.
pub const GUID_CONTAINER_FORMAT_TGA: Guid = Guid::new(
    0x414C_5447,
    0x4100,
    0x4000,
    [0x80, 0x00, 0x57, 0x49, 0x43, 0x54, 0x47, 0x41],
);

/// `GUID_WICPixelFormat8bppGray` (`6FDDC324-4E03-4BFE-B185-3D77768DC908`).
pub const GUID_WIC_PIXEL_FORMAT_8BPP_GRAY: Guid = Guid::new(
    0x6FDD_C324,
    0x4E03,
    0x4BFE,
    [0xB1, 0x85, 0x3D, 0x77, 0x76, 0x8D, 0xC9, 0x08],
);
/// `GUID_WICPixelFormat24bppBGR` (`6FDDC324-4E03-4BFE-B185-3D77768DC90C`).
pub const GUID_WIC_PIXEL_FORMAT_24BPP_BGR: Guid = Guid::new(
    0x6FDD_C324,
    0x4E03,
    0x4BFE,
    [0xB1, 0x85, 0x3D, 0x77, 0x76, 0x8D, 0xC9, 0x0C],
);
/// `GUID_WICPixelFormat24bppRGB` (`6FDDC324-4E03-4BFE-B185-3D77768DC90D`).
pub const GUID_WIC_PIXEL_FORMAT_24BPP_RGB: Guid = Guid::new(
    0x6FDD_C324,
    0x4E03,
    0x4BFE,
    [0xB1, 0x85, 0x3D, 0x77, 0x76, 0x8D, 0xC9, 0x0D],
);
/// `GUID_WICPixelFormat32bppBGRA` (`6FDDC324-4E03-4BFE-B185-3D77768DC90F`).
pub const GUID_WIC_PIXEL_FORMAT_32BPP_BGRA: Guid = Guid::new(
    0x6FDD_C324,
    0x4E03,
    0x4BFE,
    [0xB1, 0x85, 0x3D, 0x77, 0x76, 0x8D, 0xC9, 0x0F],
);
/// `GUID_WICPixelFormat32bppPBGRA` (`6FDDC324-4E03-4BFE-B185-3D77768DC910`).
pub const GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA: Guid = Guid::new(
    0x6FDD_C324,
    0x4E03,
    0x4BFE,
    [0xB1, 0x85, 0x3D, 0x77, 0x76, 0x8D, 0xC9, 0x10],
);
/// `GUID_WICPixelFormat32bppRGBA` (`F5C7AD2D-6A8D-43DD-A7A8-A29935261AE9`).
pub const GUID_WIC_PIXEL_FORMAT_32BPP_RGBA: Guid = Guid::new(
    0xF5C7_AD2D,
    0x6A8D,
    0x43DD,
    [0xA7, 0xA8, 0xA2, 0x99, 0x35, 0x26, 0x1A, 0xE9],
);
/// `GUID_WICPixelFormat48bppRGB` (`6FDDC324-4E03-4BFE-B185-3D77768DC915`).
pub const GUID_WIC_PIXEL_FORMAT_48BPP_RGB: Guid = Guid::new(
    0x6FDD_C324,
    0x4E03,
    0x4BFE,
    [0xB1, 0x85, 0x3D, 0x77, 0x76, 0x8D, 0xC9, 0x15],
);
/// `GUID_WICPixelFormat64bppRGBA` (`6FDDC324-4E03-4BFE-B185-3D77768DC916`).
pub const GUID_WIC_PIXEL_FORMAT_64BPP_RGBA: Guid = Guid::new(
    0x6FDD_C324,
    0x4E03,
    0x4BFE,
    [0xB1, 0x85, 0x3D, 0x77, 0x76, 0x8D, 0xC9, 0x16],
);
/// `GUID_WICPixelFormat128bppRGBAFloat` (`6FDDC324-4E03-4BFE-B185-3D77768DC919`).
pub const GUID_WIC_PIXEL_FORMAT_128BPP_RGBA_FLOAT: Guid = Guid::new(
    0x6FDD_C324,
    0x4E03,
    0x4BFE,
    [0xB1, 0x85, 0x3D, 0x77, 0x76, 0x8D, 0xC9, 0x19],
);

/// `WICBitmapInterpolationMode` constants (`wincodec.h`).
pub const WIC_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR: u32 = 0;
pub const WIC_BITMAP_INTERPOLATION_MODE_LINEAR: u32 = 1;
pub const WIC_BITMAP_INTERPOLATION_MODE_CUBIC: u32 = 2;
pub const WIC_BITMAP_INTERPOLATION_MODE_FANT: u32 = 3;
pub const WIC_BITMAP_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC: u32 = 4;

/// `WICRect` (`wincodec.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WicRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Supported WIC pixel formats for decoding and format conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WicPixelFormat {
    Gray8,
    Rgb24,
    Bgr24,
    Rgba32,
    Bgra32,
    Pbgra32,
}

impl WicPixelFormat {
    /// Maps a WIC pixel format GUID to [`WicPixelFormat`].
    #[must_use]
    pub fn from_guid(guid: &Guid) -> Option<Self> {
        if *guid == GUID_WIC_PIXEL_FORMAT_8BPP_GRAY {
            Some(Self::Gray8)
        } else if *guid == GUID_WIC_PIXEL_FORMAT_24BPP_RGB {
            Some(Self::Rgb24)
        } else if *guid == GUID_WIC_PIXEL_FORMAT_24BPP_BGR {
            Some(Self::Bgr24)
        } else if *guid == GUID_WIC_PIXEL_FORMAT_32BPP_RGBA {
            Some(Self::Rgba32)
        } else if *guid == GUID_WIC_PIXEL_FORMAT_32BPP_BGRA {
            Some(Self::Bgra32)
        } else if *guid == GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA {
            Some(Self::Pbgra32)
        } else {
            None
        }
    }

    /// Returns the WIC pixel format GUID.
    #[must_use]
    pub const fn to_guid(self) -> Guid {
        match self {
            Self::Gray8 => GUID_WIC_PIXEL_FORMAT_8BPP_GRAY,
            Self::Rgb24 => GUID_WIC_PIXEL_FORMAT_24BPP_RGB,
            Self::Bgr24 => GUID_WIC_PIXEL_FORMAT_24BPP_BGR,
            Self::Rgba32 => GUID_WIC_PIXEL_FORMAT_32BPP_RGBA,
            Self::Bgra32 => GUID_WIC_PIXEL_FORMAT_32BPP_BGRA,
            Self::Pbgra32 => GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA,
        }
    }

    /// Bytes per pixel.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Gray8 => 1,
            Self::Rgb24 | Self::Bgr24 => 3,
            Self::Rgba32 | Self::Bgra32 | Self::Pbgra32 => 4,
        }
    }
}

/// Extended pixel format set including high-bit-depth and floating-point formats
/// supported by `IWICFormatConverter`, `IWICBitmap`, `IWICBitmapScaler`,
/// `IWICBitmapClipper`, `IWICBitmapFlipRotator`, and the 16-bit PNG decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WicExtPixelFormat {
    Base(WicPixelFormat),
    /// 16-bit unsigned integer R, G, B (little-endian, 6 bytes/pixel).
    Rgb48,
    /// 16-bit unsigned integer R, G, B, A (little-endian, 8 bytes/pixel).
    Rgba64,
    /// 32-bit IEEE-754 float R, G, B, A (little-endian, 16 bytes/pixel).
    Rgba128Float,
}

impl WicExtPixelFormat {
    fn from_guid(guid: &Guid) -> Option<Self> {
        if let Some(base) = WicPixelFormat::from_guid(guid) {
            Some(Self::Base(base))
        } else if *guid == GUID_WIC_PIXEL_FORMAT_48BPP_RGB {
            Some(Self::Rgb48)
        } else if *guid == GUID_WIC_PIXEL_FORMAT_64BPP_RGBA {
            Some(Self::Rgba64)
        } else if *guid == GUID_WIC_PIXEL_FORMAT_128BPP_RGBA_FLOAT {
            Some(Self::Rgba128Float)
        } else {
            None
        }
    }

    const fn to_guid(self) -> Guid {
        match self {
            Self::Base(base) => base.to_guid(),
            Self::Rgb48 => GUID_WIC_PIXEL_FORMAT_48BPP_RGB,
            Self::Rgba64 => GUID_WIC_PIXEL_FORMAT_64BPP_RGBA,
            Self::Rgba128Float => GUID_WIC_PIXEL_FORMAT_128BPP_RGBA_FLOAT,
        }
    }

    const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Base(base) => base.bytes_per_pixel(),
            Self::Rgb48 => 6,
            Self::Rgba64 => 8,
            Self::Rgba128Float => 16,
        }
    }
}

#[inline]
fn premul_u8(c: u8, a: u8) -> u8 {
    ((u16::from(c) * u16::from(a) + 127) / 255) as u8
}

#[inline]
fn unpremul_u8(c: u8, a: u8) -> u8 {
    if a == 0 {
        0
    } else if a == 255 {
        c
    } else {
        ((u16::from(c) * 255 + u16::from(a) / 2) / u16::from(a)).min(255) as u8
    }
}

#[inline]
fn u16_to_u8(c: u16) -> u8 {
    ((u32::from(c) + 128) / 257).min(255) as u8
}

#[inline]
fn u8_to_u16(c: u8) -> u16 {
    u16::from(c) * 257
}

#[inline]
fn f32_to_u16(v: f32) -> u16 {
    if v.is_nan() {
        0
    } else {
        (v.clamp(0.0, 1.0) * 65_535.0).round() as u16
    }
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    if v.is_nan() {
        0
    } else {
        (v.clamp(0.0, 1.0) * 255.0).round() as u8
    }
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn gray8_from_rgb8(r: u8, g: u8, b: u8) -> u8 {
    ((77 * u16::from(r) + 150 * u16::from(g) + 29 * u16::from(b) + 128) >> 8) as u8
}

/// High-bit-depth / floating-point image buffer (`48bppRGB`, `64bppRGBA`, `128bppRGBAFloat`).
#[derive(Debug, Clone)]
struct ExtImage {
    width: u32,
    height: u32,
    format: WicExtPixelFormat,
    container: Guid,
    pixels: Vec<u8>,
}

impl ExtImage {
    fn checked_stride(&self) -> Result<usize, i32> {
        (self.width as usize)
            .checked_mul(self.format.bytes_per_pixel())
            .ok_or(WINCODEC_ERR_BADIMAGE)
    }

    fn copy_pixels(
        &self,
        rect: Option<WicRect>,
        dst_stride: u32,
        dst: &mut [u8],
    ) -> Result<(), i32> {
        let (rx, ry, rw, rh) = validate_copy_rect(self.width, self.height, rect)?;
        let bpp = self.format.bytes_per_pixel();
        let src_stride = self.checked_stride()?;
        copy_packed_rows(
            &self.pixels,
            src_stride,
            bpp,
            rx,
            ry,
            rw,
            rh,
            dst_stride,
            dst,
        )
    }

    fn scale(&self, dst_width: u32, dst_height: u32, mode: u32) -> Result<Self, i32> {
        let bpp = self.format.bytes_per_pixel();
        let expected_src = validate_image_dims(self.width, self.height, bpp)?;
        if self.pixels.len() < expected_src {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let total = validate_image_dims(dst_width, dst_height, bpp)?;
        if dst_width == self.width && dst_height == self.height {
            return Ok(self.clone());
        }
        let sw = self.width as usize;
        let sh = self.height as usize;
        let dw = dst_width as usize;
        let dh = dst_height as usize;
        let mut out = vec![0u8; total];

        if mode == WIC_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR {
            for y in 0..dh {
                let sy =
                    (((y as f64 + 0.5) * (sh as f64 / dh as f64)).floor() as usize).min(sh - 1);
                for x in 0..dw {
                    let sx =
                        (((x as f64 + 0.5) * (sw as f64 / dw as f64)).floor() as usize).min(sw - 1);
                    let src_off = (sy * sw + sx) * bpp;
                    let dst_off = (y * dw + x) * bpp;
                    out[dst_off..dst_off + bpp]
                        .copy_from_slice(&self.pixels[src_off..src_off + bpp]);
                }
            }
            return Ok(Self {
                width: dst_width,
                height: dst_height,
                format: self.format,
                container: self.container,
                pixels: out,
            });
        }

        let (channels, is_float) = match self.format {
            WicExtPixelFormat::Rgb48 => (3usize, false),
            WicExtPixelFormat::Rgba64 => (4usize, false),
            WicExtPixelFormat::Rgba128Float => (4usize, true),
            WicExtPixelFormat::Base(_) => return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT),
        };
        let read_ch = |off: usize, c: usize| -> f64 {
            if is_float {
                f64::from(read_f32_le(&self.pixels, off + c * 4))
            } else {
                f64::from(read_u16_le(&self.pixels, off + c * 2))
            }
        };
        let write_ch = |dst: &mut [u8], off: usize, c: usize, val: f64| {
            if is_float {
                let v = val as f32;
                dst[off + c * 4..off + c * 4 + 4].copy_from_slice(&v.to_le_bytes());
            } else {
                let v = val.round().clamp(0.0, 65_535.0) as u16;
                dst[off + c * 2..off + c * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
        };

        let scale_x = sw as f64 / dw as f64;
        let scale_y = sh as f64 / dh as f64;
        if mode == WIC_BITMAP_INTERPOLATION_MODE_FANT && (dw < sw || dh < sh) {
            let read_ch_buf = |buf: &[u8], off: usize, c: usize| -> f64 {
                if is_float {
                    f32::from_le_bytes([
                        buf[off + c * 4],
                        buf[off + c * 4 + 1],
                        buf[off + c * 4 + 2],
                        buf[off + c * 4 + 3],
                    ]) as f64
                } else {
                    u16::from_le_bytes([buf[off + c * 2], buf[off + c * 2 + 1]]) as f64
                }
            };
            let pass_h =
                |src: &[u8], cur_sw: usize, cur_h: usize, cur_dw: usize, dst: &mut [u8]| {
                    if cur_dw == cur_sw {
                        dst.copy_from_slice(src);
                        return;
                    }
                    let sx_ratio = cur_sw as f64 / cur_dw as f64;
                    for y in 0..cur_h {
                        let row_src = y * cur_sw;
                        let row_dst = y * cur_dw;
                        if cur_dw < cur_sw {
                            for x in 0..cur_dw {
                                let x0 = x as f64 * sx_ratio;
                                let x1 = (x + 1) as f64 * sx_ratio;
                                let ix0 = x0.floor() as usize;
                                let ix1 = (x1.ceil() as usize).min(cur_sw);
                                let mut acc = [0.0f64; 4];
                                let mut wsum = 0.0f64;
                                for sx in ix0..ix1 {
                                    let wx = ((sx + 1) as f64).min(x1) - (sx as f64).max(x0);
                                    if wx <= 0.0 {
                                        continue;
                                    }
                                    let off = (row_src + sx) * bpp;
                                    for (c, acc_c) in acc.iter_mut().enumerate().take(channels) {
                                        *acc_c += read_ch_buf(src, off, c) * wx;
                                    }
                                    wsum += wx;
                                }
                                let dst_off = (row_dst + x) * bpp;
                                if wsum > 0.0 {
                                    for (c, &acc_c) in acc.iter().enumerate().take(channels) {
                                        write_ch(dst, dst_off, c, acc_c / wsum);
                                    }
                                }
                            }
                        } else {
                            for x in 0..cur_dw {
                                let fx = ((x as f64 + 0.5) * sx_ratio - 0.5)
                                    .clamp(0.0, (cur_sw - 1) as f64);
                                let x0 = fx.floor() as usize;
                                let x1 = (x0 + 1).min(cur_sw - 1);
                                let wx = fx - x0 as f64;
                                let o0 = (row_src + x0) * bpp;
                                let o1 = (row_src + x1) * bpp;
                                let dst_off = (row_dst + x) * bpp;
                                for c in 0..channels {
                                    let v = read_ch_buf(src, o0, c) * (1.0 - wx)
                                        + read_ch_buf(src, o1, c) * wx;
                                    write_ch(dst, dst_off, c, v);
                                }
                            }
                        }
                    }
                };
            let pass_v =
                |src: &[u8], cur_w: usize, cur_sh: usize, cur_dh: usize, dst: &mut [u8]| {
                    if cur_dh == cur_sh {
                        dst.copy_from_slice(src);
                        return;
                    }
                    let sy_ratio = cur_sh as f64 / cur_dh as f64;
                    if cur_dh < cur_sh {
                        for y in 0..cur_dh {
                            let y0 = y as f64 * sy_ratio;
                            let y1 = (y + 1) as f64 * sy_ratio;
                            let iy0 = y0.floor() as usize;
                            let iy1 = (y1.ceil() as usize).min(cur_sh);
                            for x in 0..cur_w {
                                let mut acc = [0.0f64; 4];
                                let mut wsum = 0.0f64;
                                for sy in iy0..iy1 {
                                    let wy = ((sy + 1) as f64).min(y1) - (sy as f64).max(y0);
                                    if wy <= 0.0 {
                                        continue;
                                    }
                                    let off = (sy * cur_w + x) * bpp;
                                    for (c, acc_c) in acc.iter_mut().enumerate().take(channels) {
                                        *acc_c += read_ch_buf(src, off, c) * wy;
                                    }
                                    wsum += wy;
                                }
                                let dst_off = (y * cur_w + x) * bpp;
                                if wsum > 0.0 {
                                    for (c, &acc_c) in acc.iter().enumerate().take(channels) {
                                        write_ch(dst, dst_off, c, acc_c / wsum);
                                    }
                                }
                            }
                        }
                    } else {
                        for y in 0..cur_dh {
                            let fy =
                                ((y as f64 + 0.5) * sy_ratio - 0.5).clamp(0.0, (cur_sh - 1) as f64);
                            let y0 = fy.floor() as usize;
                            let y1 = (y0 + 1).min(cur_sh - 1);
                            let wy = fy - y0 as f64;
                            for x in 0..cur_w {
                                let o0 = (y0 * cur_w + x) * bpp;
                                let o1 = (y1 * cur_w + x) * bpp;
                                let dst_off = (y * cur_w + x) * bpp;
                                for c in 0..channels {
                                    let v = read_ch_buf(src, o0, c) * (1.0 - wy)
                                        + read_ch_buf(src, o1, c) * wy;
                                    write_ch(dst, dst_off, c, v);
                                }
                            }
                        }
                    }
                };
            let src_pixels = &self.pixels[..expected_src];
            if (dw as u64) * (sh as u64) <= (sw as u64) * (dh as u64) {
                let mid_bytes = dw
                    .checked_mul(sh)
                    .and_then(|px| px.checked_mul(bpp))
                    .filter(|&b| b <= WIC_MAX_DECODED_BYTES)
                    .ok_or(E_OUTOFMEMORY)?;
                let mut mid = vec![0u8; mid_bytes];
                pass_h(src_pixels, sw, sh, dw, &mut mid);
                pass_v(&mid, dw, sh, dh, &mut out);
            } else {
                let mid_bytes = sw
                    .checked_mul(dh)
                    .and_then(|px| px.checked_mul(bpp))
                    .filter(|&b| b <= WIC_MAX_DECODED_BYTES)
                    .ok_or(E_OUTOFMEMORY)?;
                let mut mid = vec![0u8; mid_bytes];
                pass_v(src_pixels, sw, sh, dh, &mut mid);
                pass_h(&mid, sw, dh, dw, &mut out);
            }
        } else {
            for y in 0..dh {
                let fy = ((y as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f64);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(sh - 1);
                let wy = fy - y0 as f64;
                for x in 0..dw {
                    let fx = ((x as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f64);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(sw - 1);
                    let wx = fx - x0 as f64;
                    let o00 = (y0 * sw + x0) * bpp;
                    let o10 = (y0 * sw + x1) * bpp;
                    let o01 = (y1 * sw + x0) * bpp;
                    let o11 = (y1 * sw + x1) * bpp;
                    let dst_off = (y * dw + x) * bpp;
                    for c in 0..channels {
                        let top = read_ch(o00, c) * (1.0 - wx) + read_ch(o10, c) * wx;
                        let bot = read_ch(o01, c) * (1.0 - wx) + read_ch(o11, c) * wx;
                        write_ch(&mut out, dst_off, c, top * (1.0 - wy) + bot * wy);
                    }
                }
            }
        }

        Ok(Self {
            width: dst_width,
            height: dst_height,
            format: self.format,
            container: self.container,
            pixels: out,
        })
    }

    fn clip(&self, rect: WicRect) -> Result<Self, i32> {
        if rect.x < 0 || rect.y < 0 || rect.width <= 0 || rect.height <= 0 {
            return Err(E_INVALIDARG);
        }
        let x = rect.x as u32;
        let y = rect.y as u32;
        let w = rect.width as u32;
        let h = rect.height as u32;
        if x.checked_add(w).map_or(true, |e| e > self.width)
            || y.checked_add(h).map_or(true, |e| e > self.height)
        {
            return Err(E_INVALIDARG);
        }
        let bpp = self.format.bytes_per_pixel();
        let total = validate_image_dims(w, h, bpp)?;
        let dst_stride = w.checked_mul(bpp as u32).ok_or(E_OUTOFMEMORY)?;
        let mut out = vec![0u8; total];
        self.copy_pixels(Some(rect), dst_stride, &mut out)?;
        Ok(Self {
            width: w,
            height: h,
            format: self.format,
            container: self.container,
            pixels: out,
        })
    }

    fn flip_rotate(&self, options: u32) -> Result<Self, i32> {
        if (options & !WIC_BITMAP_TRANSFORM_VALID_MASK) != 0 {
            return Err(E_INVALIDARG);
        }
        let bpp = self.format.bytes_per_pixel();
        let expected_src = validate_image_dims(self.width, self.height, bpp)?;
        if self.pixels.len() < expected_src {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let rot = options & WIC_BITMAP_TRANSFORM_ROTATE_270;
        let flip_h = (options & WIC_BITMAP_TRANSFORM_FLIP_HORIZONTAL) != 0;
        let flip_v = (options & WIC_BITMAP_TRANSFORM_FLIP_VERTICAL) != 0;
        if rot == WIC_BITMAP_TRANSFORM_ROTATE_0 && !flip_h && !flip_v {
            return Ok(self.clone());
        }
        let sw = self.width as usize;
        let sh = self.height as usize;
        let (dst_w, dst_h) =
            if rot == WIC_BITMAP_TRANSFORM_ROTATE_90 || rot == WIC_BITMAP_TRANSFORM_ROTATE_270 {
                (self.height, self.width)
            } else {
                (self.width, self.height)
            };
        let dw = dst_w as usize;
        let dh = dst_h as usize;
        let total = validate_image_dims(dst_w, dst_h, bpp)?;
        let mut out = vec![0u8; total];
        for sy in 0..sh {
            for sx in 0..sw {
                let (mut dx, mut dy) = match rot {
                    WIC_BITMAP_TRANSFORM_ROTATE_90 => (sh - 1 - sy, sx),
                    WIC_BITMAP_TRANSFORM_ROTATE_180 => (sw - 1 - sx, sh - 1 - sy),
                    WIC_BITMAP_TRANSFORM_ROTATE_270 => (sy, sw - 1 - sx),
                    _ => (sx, sy),
                };
                if flip_h {
                    dx = dw - 1 - dx;
                }
                if flip_v {
                    dy = dh - 1 - dy;
                }
                let src_off = (sy * sw + sx) * bpp;
                let dst_off = (dy * dw + dx) * bpp;
                out[dst_off..dst_off + bpp].copy_from_slice(&self.pixels[src_off..src_off + bpp]);
            }
        }
        Ok(Self {
            width: dst_w,
            height: dst_h,
            format: self.format,
            container: self.container,
            pixels: out,
        })
    }
}

/// Unified image buffer inside `wic_com.rs` covering both 8-bit [`DecodedImage`]
/// and high-bit-depth / floating-point [`ExtImage`] buffers.
#[derive(Debug, Clone)]
enum WicBuffer {
    Base(Arc<DecodedImage>),
    HighDepth(Arc<ExtImage>),
}

impl WicBuffer {
    fn from_decoded(img: DecodedImage) -> Self {
        Self::Base(Arc::new(img))
    }

    fn width(&self) -> u32 {
        match self {
            Self::Base(img) => img.width,
            Self::HighDepth(img) => img.width,
        }
    }

    fn height(&self) -> u32 {
        match self {
            Self::Base(img) => img.height,
            Self::HighDepth(img) => img.height,
        }
    }

    fn format(&self) -> WicExtPixelFormat {
        match self {
            Self::Base(img) => WicExtPixelFormat::Base(img.format),
            Self::HighDepth(img) => img.format,
        }
    }

    fn container(&self) -> Guid {
        match self {
            Self::Base(img) => img.container,
            Self::HighDepth(img) => img.container,
        }
    }

    fn copy_pixels(
        &self,
        rect: Option<WicRect>,
        dst_stride: u32,
        dst: &mut [u8],
    ) -> Result<(), i32> {
        match self {
            Self::Base(img) => img.copy_pixels(rect, dst_stride, dst),
            Self::HighDepth(img) => img.copy_pixels(rect, dst_stride, dst),
        }
    }

    fn scale(&self, dst_width: u32, dst_height: u32, mode: u32) -> Result<Self, i32> {
        match self {
            Self::Base(img) => img
                .scale(dst_width, dst_height, mode)
                .map(Self::from_decoded),
            Self::HighDepth(img) => img
                .scale(dst_width, dst_height, mode)
                .map(|e| Self::HighDepth(Arc::new(e))),
        }
    }

    fn clip(&self, rect: WicRect) -> Result<Self, i32> {
        match self {
            Self::Base(img) => img.clip(rect).map(Self::from_decoded),
            Self::HighDepth(img) => img.clip(rect).map(|e| Self::HighDepth(Arc::new(e))),
        }
    }

    fn flip_rotate(&self, options: u32) -> Result<Self, i32> {
        match self {
            Self::Base(img) => img.flip_rotate(options).map(Self::from_decoded),
            Self::HighDepth(img) => img
                .flip_rotate(options)
                .map(|e| Self::HighDepth(Arc::new(e))),
        }
    }

    fn convert(&self, dst_format: WicExtPixelFormat) -> Result<Self, i32> {
        let src_format = self.format();
        if src_format == dst_format {
            return Ok(self.clone());
        }
        if let (Self::Base(src), WicExtPixelFormat::Base(dst_base)) = (self, dst_format) {
            return src.convert(dst_base).map(Self::from_decoded);
        }

        let width = self.width();
        let height = self.height();
        let container = self.container();
        let src_bpp = src_format.bytes_per_pixel();
        let expected_src = validate_image_dims(width, height, src_bpp)?;
        let out_bytes = validate_image_dims(width, height, dst_format.bytes_per_pixel())?;
        let raw_src_pixels: &[u8] = match self {
            Self::Base(img) => &img.pixels,
            Self::HighDepth(img) => &img.pixels,
        };
        if raw_src_pixels.len() < expected_src {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let src_pixels = &raw_src_pixels[..expected_src];
        let mut out = Vec::with_capacity(out_bytes);

        match (src_format, dst_format) {
            (WicExtPixelFormat::Rgb48, WicExtPixelFormat::Rgba64) => {
                for px in src_pixels.chunks_exact(6) {
                    out.extend_from_slice(px);
                    out.extend_from_slice(&u16::MAX.to_le_bytes());
                }
            }
            (WicExtPixelFormat::Rgba64, WicExtPixelFormat::Rgb48) => {
                for px in src_pixels.chunks_exact(8) {
                    out.extend_from_slice(&px[0..6]);
                }
            }
            (_, WicExtPixelFormat::Rgba128Float) => {
                for px in src_pixels.chunks_exact(src_bpp) {
                    let (r, g, b, a) = match src_format {
                        WicExtPixelFormat::Base(WicPixelFormat::Gray8) => {
                            let v = f32::from(px[0]) / 255.0;
                            (v, v, v, 1.0)
                        }
                        WicExtPixelFormat::Base(WicPixelFormat::Rgb24) => (
                            f32::from(px[0]) / 255.0,
                            f32::from(px[1]) / 255.0,
                            f32::from(px[2]) / 255.0,
                            1.0,
                        ),
                        WicExtPixelFormat::Base(WicPixelFormat::Bgr24) => (
                            f32::from(px[2]) / 255.0,
                            f32::from(px[1]) / 255.0,
                            f32::from(px[0]) / 255.0,
                            1.0,
                        ),
                        WicExtPixelFormat::Base(WicPixelFormat::Rgba32) => (
                            f32::from(px[0]) / 255.0,
                            f32::from(px[1]) / 255.0,
                            f32::from(px[2]) / 255.0,
                            f32::from(px[3]) / 255.0,
                        ),
                        WicExtPixelFormat::Base(WicPixelFormat::Bgra32) => (
                            f32::from(px[2]) / 255.0,
                            f32::from(px[1]) / 255.0,
                            f32::from(px[0]) / 255.0,
                            f32::from(px[3]) / 255.0,
                        ),
                        WicExtPixelFormat::Base(WicPixelFormat::Pbgra32) => {
                            let a = px[3];
                            (
                                f32::from(unpremul_u8(px[2], a)) / 255.0,
                                f32::from(unpremul_u8(px[1], a)) / 255.0,
                                f32::from(unpremul_u8(px[0], a)) / 255.0,
                                f32::from(a) / 255.0,
                            )
                        }
                        WicExtPixelFormat::Rgb48 => (
                            f32::from(read_u16_le(px, 0)) / 65_535.0,
                            f32::from(read_u16_le(px, 2)) / 65_535.0,
                            f32::from(read_u16_le(px, 4)) / 65_535.0,
                            1.0,
                        ),
                        WicExtPixelFormat::Rgba64 => (
                            f32::from(read_u16_le(px, 0)) / 65_535.0,
                            f32::from(read_u16_le(px, 2)) / 65_535.0,
                            f32::from(read_u16_le(px, 4)) / 65_535.0,
                            f32::from(read_u16_le(px, 6)) / 65_535.0,
                        ),
                        WicExtPixelFormat::Rgba128Float => (
                            read_f32_le(px, 0),
                            read_f32_le(px, 4),
                            read_f32_le(px, 8),
                            read_f32_le(px, 12),
                        ),
                    };
                    out.extend_from_slice(&r.to_le_bytes());
                    out.extend_from_slice(&g.to_le_bytes());
                    out.extend_from_slice(&b.to_le_bytes());
                    out.extend_from_slice(&a.to_le_bytes());
                }
            }
            (_, WicExtPixelFormat::Rgb48 | WicExtPixelFormat::Rgba64) => {
                for px in src_pixels.chunks_exact(src_bpp) {
                    let (r, g, b, a) = match src_format {
                        WicExtPixelFormat::Base(WicPixelFormat::Gray8) => {
                            let v = u8_to_u16(px[0]);
                            (v, v, v, u16::MAX)
                        }
                        WicExtPixelFormat::Base(WicPixelFormat::Rgb24) => (
                            u8_to_u16(px[0]),
                            u8_to_u16(px[1]),
                            u8_to_u16(px[2]),
                            u16::MAX,
                        ),
                        WicExtPixelFormat::Base(WicPixelFormat::Bgr24) => (
                            u8_to_u16(px[2]),
                            u8_to_u16(px[1]),
                            u8_to_u16(px[0]),
                            u16::MAX,
                        ),
                        WicExtPixelFormat::Base(WicPixelFormat::Rgba32) => (
                            u8_to_u16(px[0]),
                            u8_to_u16(px[1]),
                            u8_to_u16(px[2]),
                            u8_to_u16(px[3]),
                        ),
                        WicExtPixelFormat::Base(WicPixelFormat::Bgra32) => (
                            u8_to_u16(px[2]),
                            u8_to_u16(px[1]),
                            u8_to_u16(px[0]),
                            u8_to_u16(px[3]),
                        ),
                        WicExtPixelFormat::Base(WicPixelFormat::Pbgra32) => {
                            let a = px[3];
                            (
                                u8_to_u16(unpremul_u8(px[2], a)),
                                u8_to_u16(unpremul_u8(px[1], a)),
                                u8_to_u16(unpremul_u8(px[0], a)),
                                u8_to_u16(a),
                            )
                        }
                        WicExtPixelFormat::Rgb48 => (
                            read_u16_le(px, 0),
                            read_u16_le(px, 2),
                            read_u16_le(px, 4),
                            u16::MAX,
                        ),
                        WicExtPixelFormat::Rgba64 => (
                            read_u16_le(px, 0),
                            read_u16_le(px, 2),
                            read_u16_le(px, 4),
                            read_u16_le(px, 6),
                        ),
                        WicExtPixelFormat::Rgba128Float => (
                            f32_to_u16(read_f32_le(px, 0)),
                            f32_to_u16(read_f32_le(px, 4)),
                            f32_to_u16(read_f32_le(px, 8)),
                            f32_to_u16(read_f32_le(px, 12)),
                        ),
                    };
                    out.extend_from_slice(&r.to_le_bytes());
                    out.extend_from_slice(&g.to_le_bytes());
                    out.extend_from_slice(&b.to_le_bytes());
                    if dst_format == WicExtPixelFormat::Rgba64 {
                        out.extend_from_slice(&a.to_le_bytes());
                    }
                }
            }
            (_, WicExtPixelFormat::Base(dst_base)) => {
                for px in src_pixels.chunks_exact(src_bpp) {
                    let (r, g, b, a) = match src_format {
                        WicExtPixelFormat::Rgb48 => (
                            u16_to_u8(read_u16_le(px, 0)),
                            u16_to_u8(read_u16_le(px, 2)),
                            u16_to_u8(read_u16_le(px, 4)),
                            255,
                        ),
                        WicExtPixelFormat::Rgba64 => (
                            u16_to_u8(read_u16_le(px, 0)),
                            u16_to_u8(read_u16_le(px, 2)),
                            u16_to_u8(read_u16_le(px, 4)),
                            u16_to_u8(read_u16_le(px, 6)),
                        ),
                        WicExtPixelFormat::Rgba128Float => (
                            f32_to_u8(read_f32_le(px, 0)),
                            f32_to_u8(read_f32_le(px, 4)),
                            f32_to_u8(read_f32_le(px, 8)),
                            f32_to_u8(read_f32_le(px, 12)),
                        ),
                        WicExtPixelFormat::Base(_) => {
                            return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT)
                        }
                    };
                    match dst_base {
                        WicPixelFormat::Gray8 => out.push(gray8_from_rgb8(r, g, b)),
                        WicPixelFormat::Rgb24 => out.extend_from_slice(&[r, g, b]),
                        WicPixelFormat::Bgr24 => out.extend_from_slice(&[b, g, r]),
                        WicPixelFormat::Rgba32 => out.extend_from_slice(&[r, g, b, a]),
                        WicPixelFormat::Bgra32 => out.extend_from_slice(&[b, g, r, a]),
                        WicPixelFormat::Pbgra32 => {
                            out.extend_from_slice(&[
                                premul_u8(b, a),
                                premul_u8(g, a),
                                premul_u8(r, a),
                                a,
                            ]);
                        }
                    }
                }
                return Ok(Self::from_decoded(DecodedImage {
                    width,
                    height,
                    format: dst_base,
                    container,
                    pixels: out,
                }));
            }
        }

        match dst_format {
            WicExtPixelFormat::Base(dst_base) => Ok(Self::from_decoded(DecodedImage {
                width,
                height,
                format: dst_base,
                container,
                pixels: out,
            })),
            WicExtPixelFormat::Rgb48
            | WicExtPixelFormat::Rgba64
            | WicExtPixelFormat::Rgba128Float => Ok(Self::HighDepth(Arc::new(ExtImage {
                width,
                height,
                format: dst_format,
                container,
                pixels: out,
            }))),
        }
    }

    fn into_decoded_image(self) -> Result<DecodedImage, i32> {
        match self {
            Self::Base(img) => Ok((*img).clone()),
            Self::HighDepth(ref ext) => {
                let target = match ext.format {
                    WicExtPixelFormat::Rgb48 => WicPixelFormat::Rgb24,
                    WicExtPixelFormat::Rgba64 | WicExtPixelFormat::Rgba128Float => {
                        WicPixelFormat::Rgba32
                    }
                    WicExtPixelFormat::Base(base) => base,
                };
                self.to_decoded_image(target)
            }
        }
    }

    fn to_decoded_image(&self, target: WicPixelFormat) -> Result<DecodedImage, i32> {
        match self.convert(WicExtPixelFormat::Base(target))? {
            Self::Base(img) => Ok((*img).clone()),
            Self::HighDepth(_) => Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT),
        }
    }
}

fn validate_copy_rect(
    width: u32,
    height: u32,
    rect: Option<WicRect>,
) -> Result<(usize, usize, usize, usize), i32> {
    match rect {
        Some(r) => {
            if r.x < 0 || r.y < 0 || r.width < 0 || r.height < 0 {
                return Err(E_INVALIDARG);
            }
            let x = r.x as u32;
            let y = r.y as u32;
            let w = r.width as u32;
            let h = r.height as u32;
            if x.checked_add(w).map_or(true, |e| e > width)
                || y.checked_add(h).map_or(true, |e| e > height)
            {
                return Err(E_INVALIDARG);
            }
            Ok((x as usize, y as usize, w as usize, h as usize))
        }
        None => Ok((0, 0, width as usize, height as usize)),
    }
}

#[allow(clippy::too_many_arguments)]
fn copy_packed_rows(
    src_pixels: &[u8],
    src_stride: usize,
    bpp: usize,
    rx: usize,
    ry: usize,
    rw: usize,
    rh: usize,
    dst_stride: u32,
    dst: &mut [u8],
) -> Result<(), i32> {
    let copy_row_bytes = rw.checked_mul(bpp).ok_or(E_INVALIDARG)?;
    let dst_stride_usize = dst_stride as usize;
    if dst_stride_usize < copy_row_bytes {
        return Err(E_INVALIDARG);
    }
    if rh == 0 || rw == 0 {
        return Ok(());
    }
    let src_needed = ry
        .checked_add(rh - 1)
        .and_then(|last_row| last_row.checked_mul(src_stride))
        .and_then(|off| rx.checked_mul(bpp).and_then(|x_off| off.checked_add(x_off)))
        .and_then(|off| off.checked_add(copy_row_bytes))
        .ok_or(WINCODEC_ERR_BADIMAGE)?;
    if src_pixels.len() < src_needed {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let needed = (rh - 1)
        .checked_mul(dst_stride_usize)
        .and_then(|v| v.checked_add(copy_row_bytes))
        .ok_or(WINCODEC_ERR_INSUFFICIENTBUFFER)?;
    if dst.len() < needed {
        return Err(WINCODEC_ERR_INSUFFICIENTBUFFER);
    }
    for row in 0..rh {
        let src_off = (ry + row) * src_stride + rx * bpp;
        let dst_off = row * dst_stride_usize;
        dst[dst_off..dst_off + copy_row_bytes]
            .copy_from_slice(&src_pixels[src_off..src_off + copy_row_bytes]);
    }
    Ok(())
}

/// Decoded in-memory raster image buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub format: WicPixelFormat,
    pub container: Guid,
    pub pixels: Vec<u8>,
}

impl DecodedImage {
    /// Tightly packed row stride in bytes (`width * bytes_per_pixel`).
    #[must_use]
    pub fn stride(&self) -> usize {
        (self.width as usize).saturating_mul(self.format.bytes_per_pixel())
    }

    /// Copies the entire image or sub-rectangle `rect` into `dst` using `dst_stride`.
    pub fn copy_pixels(
        &self,
        rect: Option<WicRect>,
        dst_stride: u32,
        dst: &mut [u8],
    ) -> Result<(), i32> {
        let (rx, ry, rw, rh) = validate_copy_rect(self.width, self.height, rect)?;
        let bpp = self.format.bytes_per_pixel();
        let src_stride = (self.width as usize)
            .checked_mul(bpp)
            .ok_or(WINCODEC_ERR_BADIMAGE)?;
        copy_packed_rows(
            &self.pixels,
            src_stride,
            bpp,
            rx,
            ry,
            rw,
            rh,
            dst_stride,
            dst,
        )
    }

    /// Converts this image into `dst_format`.
    pub fn convert(&self, dst_format: WicPixelFormat) -> Result<Self, i32> {
        let src_bpp = self.format.bytes_per_pixel();
        let expected_src = validate_image_dims(self.width, self.height, src_bpp)?;
        if self.pixels.len() < expected_src {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        if self.format == dst_format {
            return Ok(self.clone());
        }
        let pixel_count = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or(E_OUTOFMEMORY)?;
        let out_bytes = pixel_count
            .checked_mul(dst_format.bytes_per_pixel())
            .ok_or(E_OUTOFMEMORY)?;
        if out_bytes > WIC_MAX_DECODED_BYTES {
            return Err(E_OUTOFMEMORY);
        }
        let mut out = Vec::with_capacity(out_bytes);

        for px in self.pixels[..expected_src].chunks_exact(src_bpp) {
            let (r, g, b, a) = match self.format {
                WicPixelFormat::Gray8 => (px[0], px[0], px[0], 255),
                WicPixelFormat::Rgb24 => (px[0], px[1], px[2], 255),
                WicPixelFormat::Bgr24 => (px[2], px[1], px[0], 255),
                WicPixelFormat::Rgba32 => (px[0], px[1], px[2], px[3]),
                WicPixelFormat::Bgra32 => (px[2], px[1], px[0], px[3]),
                WicPixelFormat::Pbgra32 => {
                    let a = px[3];
                    if a == 0 {
                        (0, 0, 0, 0)
                    } else {
                        (
                            unpremul_u8(px[2], a),
                            unpremul_u8(px[1], a),
                            unpremul_u8(px[0], a),
                            a,
                        )
                    }
                }
            };
            match dst_format {
                WicPixelFormat::Gray8 => out.push(gray8_from_rgb8(r, g, b)),
                WicPixelFormat::Rgb24 => out.extend_from_slice(&[r, g, b]),
                WicPixelFormat::Bgr24 => out.extend_from_slice(&[b, g, r]),
                WicPixelFormat::Rgba32 => out.extend_from_slice(&[r, g, b, a]),
                WicPixelFormat::Bgra32 => out.extend_from_slice(&[b, g, r, a]),
                WicPixelFormat::Pbgra32 => {
                    out.extend_from_slice(&[premul_u8(b, a), premul_u8(g, a), premul_u8(r, a), a]);
                }
            }
        }

        Ok(Self {
            width: self.width,
            height: self.height,
            format: dst_format,
            container: self.container,
            pixels: out,
        })
    }

    /// Scales this image to `dst_width` x `dst_height` using the requested
    /// `WICBitmapInterpolationMode` (`0` = NearestNeighbor, `1` = Linear,
    /// `2` = Cubic, `3` = Fant, `4` = HighQualityCubic).
    ///
    /// Uses box-area averaging when downscaling with Fant mode, nearest-neighbor
    /// sampling for mode `0`, and bilinear sampling otherwise.
    pub fn scale(&self, dst_width: u32, dst_height: u32, mode: u32) -> Result<Self, i32> {
        let bpp = self.format.bytes_per_pixel();
        let expected_src = validate_image_dims(self.width, self.height, bpp)?;
        if self.pixels.len() < expected_src {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let total = validate_image_dims(dst_width, dst_height, bpp)?;
        if dst_width == self.width && dst_height == self.height {
            return Ok(self.clone());
        }
        let sw = self.width as usize;
        let sh = self.height as usize;
        let dw = dst_width as usize;
        let dh = dst_height as usize;
        let mut out = vec![0u8; total];

        if mode == 0 {
            // NearestNeighbor
            for y in 0..dh {
                let sy = ((y as f64 + 0.5) * (sh as f64 / dh as f64)).floor() as usize;
                let sy = sy.min(sh - 1);
                for x in 0..dw {
                    let sx = ((x as f64 + 0.5) * (sw as f64 / dw as f64)).floor() as usize;
                    let sx = sx.min(sw - 1);
                    let src_off = (sy * sw + sx) * bpp;
                    let dst_off = (y * dw + x) * bpp;
                    out[dst_off..dst_off + bpp]
                        .copy_from_slice(&self.pixels[src_off..src_off + bpp]);
                }
            }
        } else if mode == 3 && (dw < sw || dh < sh) {
            // Separable 2-pass Fant box-area averaging for downscaling (with linear upscale on
            // the other axis when scaling anisotropically, preventing O(max(sw,dw)*max(sh,dh)) DoS).
            let pass_h =
                |src: &[u8], cur_sw: usize, cur_h: usize, cur_dw: usize, dst: &mut [u8]| {
                    if cur_dw == cur_sw {
                        dst.copy_from_slice(src);
                        return;
                    }
                    let sx_ratio = cur_sw as f64 / cur_dw as f64;
                    for y in 0..cur_h {
                        let row_src = y * cur_sw;
                        let row_dst = y * cur_dw;
                        if cur_dw < cur_sw {
                            for x in 0..cur_dw {
                                let x0 = x as f64 * sx_ratio;
                                let x1 = (x + 1) as f64 * sx_ratio;
                                let ix0 = x0.floor() as usize;
                                let ix1 = (x1.ceil() as usize).min(cur_sw);
                                let mut acc = [0.0f64; 4];
                                let mut wsum = 0.0f64;
                                for sx in ix0..ix1 {
                                    let wx = ((sx + 1) as f64).min(x1) - (sx as f64).max(x0);
                                    if wx <= 0.0 {
                                        continue;
                                    }
                                    let off = (row_src + sx) * bpp;
                                    for (acc_c, &src_c) in
                                        acc[..bpp].iter_mut().zip(&src[off..off + bpp])
                                    {
                                        *acc_c += src_c as f64 * wx;
                                    }
                                    wsum += wx;
                                }
                                let dst_off = (row_dst + x) * bpp;
                                if wsum > 0.0 {
                                    for (dst_c, &acc_c) in
                                        dst[dst_off..dst_off + bpp].iter_mut().zip(&acc[..bpp])
                                    {
                                        *dst_c = (acc_c / wsum).round().clamp(0.0, 255.0) as u8;
                                    }
                                }
                            }
                        } else {
                            for x in 0..cur_dw {
                                let fx = ((x as f64 + 0.5) * sx_ratio - 0.5)
                                    .clamp(0.0, (cur_sw - 1) as f64);
                                let x0 = fx.floor() as usize;
                                let x1 = (x0 + 1).min(cur_sw - 1);
                                let wx = fx - x0 as f64;
                                let o0 = (row_src + x0) * bpp;
                                let o1 = (row_src + x1) * bpp;
                                let dst_off = (row_dst + x) * bpp;
                                for c in 0..bpp {
                                    let v =
                                        src[o0 + c] as f64 * (1.0 - wx) + src[o1 + c] as f64 * wx;
                                    dst[dst_off + c] = v.round().clamp(0.0, 255.0) as u8;
                                }
                            }
                        }
                    }
                };
            let pass_v =
                |src: &[u8], cur_w: usize, cur_sh: usize, cur_dh: usize, dst: &mut [u8]| {
                    if cur_dh == cur_sh {
                        dst.copy_from_slice(src);
                        return;
                    }
                    let sy_ratio = cur_sh as f64 / cur_dh as f64;
                    if cur_dh < cur_sh {
                        for y in 0..cur_dh {
                            let y0 = y as f64 * sy_ratio;
                            let y1 = (y + 1) as f64 * sy_ratio;
                            let iy0 = y0.floor() as usize;
                            let iy1 = (y1.ceil() as usize).min(cur_sh);
                            for x in 0..cur_w {
                                let mut acc = [0.0f64; 4];
                                let mut wsum = 0.0f64;
                                for sy in iy0..iy1 {
                                    let wy = ((sy + 1) as f64).min(y1) - (sy as f64).max(y0);
                                    if wy <= 0.0 {
                                        continue;
                                    }
                                    let off = (sy * cur_w + x) * bpp;
                                    for (acc_c, &src_c) in
                                        acc[..bpp].iter_mut().zip(&src[off..off + bpp])
                                    {
                                        *acc_c += src_c as f64 * wy;
                                    }
                                    wsum += wy;
                                }
                                let dst_off = (y * cur_w + x) * bpp;
                                if wsum > 0.0 {
                                    for (dst_c, &acc_c) in
                                        dst[dst_off..dst_off + bpp].iter_mut().zip(&acc[..bpp])
                                    {
                                        *dst_c = (acc_c / wsum).round().clamp(0.0, 255.0) as u8;
                                    }
                                }
                            }
                        }
                    } else {
                        for y in 0..cur_dh {
                            let fy =
                                ((y as f64 + 0.5) * sy_ratio - 0.5).clamp(0.0, (cur_sh - 1) as f64);
                            let y0 = fy.floor() as usize;
                            let y1 = (y0 + 1).min(cur_sh - 1);
                            let wy = fy - y0 as f64;
                            for x in 0..cur_w {
                                let o0 = (y0 * cur_w + x) * bpp;
                                let o1 = (y1 * cur_w + x) * bpp;
                                let dst_off = (y * cur_w + x) * bpp;
                                for c in 0..bpp {
                                    let v =
                                        src[o0 + c] as f64 * (1.0 - wy) + src[o1 + c] as f64 * wy;
                                    dst[dst_off + c] = v.round().clamp(0.0, 255.0) as u8;
                                }
                            }
                        }
                    }
                };
            let src_pixels = &self.pixels[..expected_src];
            if (dw as u64) * (sh as u64) <= (sw as u64) * (dh as u64) {
                let mid_bytes = dw
                    .checked_mul(sh)
                    .and_then(|px| px.checked_mul(bpp))
                    .filter(|&b| b <= WIC_MAX_DECODED_BYTES)
                    .ok_or(E_OUTOFMEMORY)?;
                let mut mid = vec![0u8; mid_bytes];
                pass_h(src_pixels, sw, sh, dw, &mut mid);
                pass_v(&mid, dw, sh, dh, &mut out);
            } else {
                let mid_bytes = sw
                    .checked_mul(dh)
                    .and_then(|px| px.checked_mul(bpp))
                    .filter(|&b| b <= WIC_MAX_DECODED_BYTES)
                    .ok_or(E_OUTOFMEMORY)?;
                let mut mid = vec![0u8; mid_bytes];
                pass_v(src_pixels, sw, sh, dh, &mut mid);
                pass_h(&mid, sw, dh, dw, &mut out);
            }
        } else {
            // Bilinear interpolation (Linear, Cubic, HighQualityCubic, or Fant upscale)
            let scale_x = sw as f64 / dw as f64;
            let scale_y = sh as f64 / dh as f64;
            for y in 0..dh {
                let fy = ((y as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f64);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(sh - 1);
                let wy = fy - y0 as f64;
                for x in 0..dw {
                    let fx = ((x as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f64);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(sw - 1);
                    let wx = fx - x0 as f64;
                    let o00 = (y0 * sw + x0) * bpp;
                    let o10 = (y0 * sw + x1) * bpp;
                    let o01 = (y1 * sw + x0) * bpp;
                    let o11 = (y1 * sw + x1) * bpp;
                    let dst_off = (y * dw + x) * bpp;
                    for c in 0..bpp {
                        let top = self.pixels[o00 + c] as f64 * (1.0 - wx)
                            + self.pixels[o10 + c] as f64 * wx;
                        let bot = self.pixels[o01 + c] as f64 * (1.0 - wx)
                            + self.pixels[o11 + c] as f64 * wx;
                        out[dst_off + c] =
                            (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }

        Ok(Self {
            width: dst_width,
            height: dst_height,
            format: self.format,
            container: self.container,
            pixels: out,
        })
    }

    /// Crops a sub-rectangle `rect` from this image into a tightly packed buffer.
    pub fn clip(&self, rect: WicRect) -> Result<Self, i32> {
        if rect.x < 0 || rect.y < 0 || rect.width <= 0 || rect.height <= 0 {
            return Err(E_INVALIDARG);
        }
        let x = rect.x as u32;
        let y = rect.y as u32;
        let w = rect.width as u32;
        let h = rect.height as u32;
        if x.checked_add(w).map_or(true, |e| e > self.width)
            || y.checked_add(h).map_or(true, |e| e > self.height)
        {
            return Err(E_INVALIDARG);
        }
        let bpp = self.format.bytes_per_pixel();
        let total = validate_image_dims(w, h, bpp)?;
        let dst_stride = w.checked_mul(bpp as u32).ok_or(E_OUTOFMEMORY)?;
        let mut out = vec![0u8; total];
        self.copy_pixels(Some(rect), dst_stride, &mut out)?;
        Ok(Self {
            width: w,
            height: h,
            format: self.format,
            container: self.container,
            pixels: out,
        })
    }

    /// Applies `WICBitmapTransformOptions` (clockwise 90/180/270 rotation followed
    /// by optional horizontal/vertical flip) into a new image buffer.
    pub fn flip_rotate(&self, options: u32) -> Result<Self, i32> {
        if (options & !WIC_BITMAP_TRANSFORM_VALID_MASK) != 0 {
            return Err(E_INVALIDARG);
        }
        let bpp = self.format.bytes_per_pixel();
        let expected_src = validate_image_dims(self.width, self.height, bpp)?;
        if self.pixels.len() < expected_src {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let rot = options & WIC_BITMAP_TRANSFORM_ROTATE_270;
        let flip_h = (options & WIC_BITMAP_TRANSFORM_FLIP_HORIZONTAL) != 0;
        let flip_v = (options & WIC_BITMAP_TRANSFORM_FLIP_VERTICAL) != 0;

        if rot == WIC_BITMAP_TRANSFORM_ROTATE_0 && !flip_h && !flip_v {
            return Ok(self.clone());
        }

        let sw = self.width as usize;
        let sh = self.height as usize;
        let (dst_w, dst_h) =
            if rot == WIC_BITMAP_TRANSFORM_ROTATE_90 || rot == WIC_BITMAP_TRANSFORM_ROTATE_270 {
                (self.height, self.width)
            } else {
                (self.width, self.height)
            };
        let dw = dst_w as usize;
        let dh = dst_h as usize;
        let total = validate_image_dims(dst_w, dst_h, bpp)?;
        let mut out = vec![0u8; total];

        for sy in 0..sh {
            for sx in 0..sw {
                let (mut dx, mut dy) = match rot {
                    WIC_BITMAP_TRANSFORM_ROTATE_90 => (sh - 1 - sy, sx),
                    WIC_BITMAP_TRANSFORM_ROTATE_180 => (sw - 1 - sx, sh - 1 - sy),
                    WIC_BITMAP_TRANSFORM_ROTATE_270 => (sy, sw - 1 - sx),
                    _ => (sx, sy),
                };
                if flip_h {
                    dx = dw - 1 - dx;
                }
                if flip_v {
                    dy = dh - 1 - dy;
                }
                let src_off = (sy * sw + sx) * bpp;
                let dst_off = (dy * dw + dx) * bpp;
                out[dst_off..dst_off + bpp].copy_from_slice(&self.pixels[src_off..src_off + bpp]);
            }
        }

        Ok(Self {
            width: dst_w,
            height: dst_h,
            format: self.format,
            container: self.container,
            pixels: out,
        })
    }
}

pub(crate) fn validate_image_dims(width: u32, height: u32, max_bpp: usize) -> Result<usize, i32> {
    if width == 0 || height == 0 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    if width > WIC_MAX_IMAGE_DIM || height > WIC_MAX_IMAGE_DIM {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let total_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(max_bpp))
        .ok_or(E_OUTOFMEMORY)?;
    if total_bytes > WIC_MAX_DECODED_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    Ok(total_bytes)
}

// ---- Pure-Rust BMP Decoder ----

fn decode_bmp(data: &[u8]) -> Result<DecodedImage, i32> {
    if data.len() < 54 || &data[0..2] != b"BM" {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let bf_off_bits = u32::from_le_bytes([data[10], data[11], data[12], data[13]]) as usize;
    let bi_size = u32::from_le_bytes([data[14], data[15], data[16], data[17]]) as usize;
    if bi_size < 40
        || 14usize
            .checked_add(bi_size)
            .map_or(true, |e| e > data.len())
    {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let raw_w = i32::from_le_bytes([data[18], data[19], data[20], data[21]]);
    let raw_h = i32::from_le_bytes([data[22], data[23], data[24], data[25]]);
    let planes = u16::from_le_bytes([data[26], data[27]]);
    let bit_count = u16::from_le_bytes([data[28], data[29]]);
    let compression = u32::from_le_bytes([data[30], data[31], data[32], data[33]]);

    if raw_w <= 0 || raw_h == 0 || raw_h == i32::MIN || planes != 1 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let width = raw_w as u32;
    let top_down = raw_h < 0;
    let height = raw_h.unsigned_abs();

    let (format, bpp) = match (bit_count, compression) {
        (24, 0) => (WicPixelFormat::Bgr24, 3usize),
        (32, 0) => (WicPixelFormat::Bgra32, 4usize),
        (32, 3) => {
            // BI_BITFIELDS (3): accept standard V3/V4/V5 masks or trailing 12/16-byte masks.
            let mask_off = 54usize;
            if data.len() < mask_off + 12 {
                return Err(WINCODEC_ERR_BADHEADER);
            }
            let r_mask = u32::from_le_bytes([
                data[mask_off],
                data[mask_off + 1],
                data[mask_off + 2],
                data[mask_off + 3],
            ]);
            let g_mask = u32::from_le_bytes([
                data[mask_off + 4],
                data[mask_off + 5],
                data[mask_off + 6],
                data[mask_off + 7],
            ]);
            let b_mask = u32::from_le_bytes([
                data[mask_off + 8],
                data[mask_off + 9],
                data[mask_off + 10],
                data[mask_off + 11],
            ]);
            if r_mask == 0x00FF_0000 && g_mask == 0x0000_FF00 && b_mask == 0x0000_00FF {
                (WicPixelFormat::Bgra32, 4usize)
            } else if r_mask == 0x0000_00FF && g_mask == 0x0000_FF00 && b_mask == 0x00FF_0000 {
                (WicPixelFormat::Rgba32, 4usize)
            } else {
                return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
            }
        }
        (24 | 32, _) => return Err(WINCODEC_ERR_BADHEADER),
        _ => return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT),
    };

    let out_len = validate_image_dims(width, height, bpp)?;
    let row_bytes = (width as usize).checked_mul(bpp).ok_or(E_OUTOFMEMORY)?;
    let file_stride = row_bytes.checked_add(3).ok_or(E_OUTOFMEMORY)? & !3;
    let total_file_bytes = file_stride
        .checked_mul(height as usize)
        .ok_or(E_OUTOFMEMORY)?;
    let min_off = if bit_count == 32 && compression == 3 {
        (14 + bi_size).max(66)
    } else {
        14 + bi_size
    };
    if bf_off_bits < min_off
        || bf_off_bits
            .checked_add(total_file_bytes)
            .map_or(true, |e| e > data.len())
    {
        return Err(WINCODEC_ERR_BADIMAGE);
    }

    let mut pixels = vec![0u8; out_len];
    for y in 0..(height as usize) {
        let src_row = if top_down {
            y
        } else {
            (height as usize) - 1 - y
        };
        let src_off = bf_off_bits + src_row * file_stride;
        let dst_off = y * row_bytes;
        pixels[dst_off..dst_off + row_bytes].copy_from_slice(&data[src_off..src_off + row_bytes]);
    }

    Ok(DecodedImage {
        width,
        height,
        format,
        container: GUID_CONTAINER_FORMAT_BMP,
        pixels,
    })
}

// ---- Pure-Rust TGA Decoder ----

fn decode_tga(data: &[u8]) -> Result<DecodedImage, i32> {
    if data.len() < 18 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let id_len = usize::from(data[0]);
    let color_map_type = data[1];
    let image_type = data[2];
    let width = u32::from(u16::from_le_bytes([data[12], data[13]]));
    let height = u32::from(u16::from_le_bytes([data[14], data[15]]));
    let pixel_depth = data[16];
    let descriptor = data[17];

    if color_map_type != 0 || image_type != 2 {
        return Err(WINCODEC_ERR_BADHEADER);
    }
    let (format, bpp) = match pixel_depth {
        24 => (WicPixelFormat::Bgr24, 3usize),
        32 => (WicPixelFormat::Bgra32, 4usize),
        _ => return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT),
    };
    let out_len = validate_image_dims(width, height, bpp)?;
    let pixel_off = 18usize + id_len;
    if pixel_off
        .checked_add(out_len)
        .map_or(true, |e| e > data.len())
    {
        return Err(WINCODEC_ERR_BADIMAGE);
    }

    let top_origin = (descriptor & 0x20) != 0;
    let right_origin = (descriptor & 0x10) != 0;
    let row_bytes = (width as usize) * bpp;
    let mut pixels = vec![0u8; out_len];

    for y in 0..(height as usize) {
        let src_row = if top_origin {
            y
        } else {
            (height as usize) - 1 - y
        };
        let src_off = pixel_off + src_row * row_bytes;
        let dst_off = y * row_bytes;
        if !right_origin {
            pixels[dst_off..dst_off + row_bytes]
                .copy_from_slice(&data[src_off..src_off + row_bytes]);
        } else {
            for x in 0..(width as usize) {
                let sx = (width as usize) - 1 - x;
                pixels[dst_off + x * bpp..dst_off + (x + 1) * bpp]
                    .copy_from_slice(&data[src_off + sx * bpp..src_off + (sx + 1) * bpp]);
            }
        }
    }

    Ok(DecodedImage {
        width,
        height,
        format,
        container: GUID_CONTAINER_FORMAT_TGA,
        pixels,
    })
}

// ---- Pure-Rust zlib (RFC 1950) + DEFLATE (RFC 1951) Inflater ----

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u8,
}

impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline]
    fn ensure_bits(&mut self, n: u8) -> Result<(), i32> {
        while self.bit_cnt < n {
            if self.byte_pos >= self.data.len() {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            self.bit_buf |= u64::from(self.data[self.byte_pos]) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u8) -> Result<u32, i32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure_bits(n)?;
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_to_byte(&mut self) {
        let discard = self.bit_cnt & 7;
        self.bit_buf >>= discard;
        self.bit_cnt -= discard;
    }

    fn read_aligned_u16_le(&mut self) -> Result<u16, i32> {
        self.align_to_byte();
        let lo = self.read_bits(8)? as u8;
        let hi = self.read_bits(8)? as u8;
        Ok(u16::from_le_bytes([lo, hi]))
    }

    fn read_aligned_bytes(&mut self, len: usize, out: &mut Vec<u8>) -> Result<(), i32> {
        self.align_to_byte();
        let mut rem = len;
        while rem > 0 && self.bit_cnt >= 8 {
            out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            rem -= 1;
        }
        if rem > 0 {
            if self
                .byte_pos
                .checked_add(rem)
                .map_or(true, |end| end > self.data.len())
            {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            out.extend_from_slice(&self.data[self.byte_pos..self.byte_pos + rem]);
            self.byte_pos += rem;
        }
        Ok(())
    }

    fn remaining_aligned_slice(&mut self) -> &'a [u8] {
        self.align_to_byte();
        let buffered_bytes = usize::from(self.bit_cnt / 8);
        self.byte_pos -= buffered_bytes;
        self.bit_buf = 0;
        self.bit_cnt = 0;
        &self.data[self.byte_pos..]
    }
}

const MAX_HUFFMAN_BITS: usize = 15;

struct HuffmanTable {
    counts: [u16; MAX_HUFFMAN_BITS + 1],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn build(lengths: &[u8]) -> Result<Self, i32> {
        let mut counts = [0u16; MAX_HUFFMAN_BITS + 1];
        for &len in lengths {
            let l = usize::from(len);
            if l > MAX_HUFFMAN_BITS {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
            counts[l] = counts[l].checked_add(1).ok_or(WINCODEC_ERR_BADIMAGE)?;
        }

        let mut left = 1i32;
        for &cnt in &counts[1..] {
            left <<= 1;
            left -= i32::from(cnt);
            if left < 0 {
                return Err(WINCODEC_ERR_BADIMAGE);
            }
        }

        let mut offsets = [0u16; MAX_HUFFMAN_BITS + 1];
        let mut total = 0u16;
        for len in 1..=MAX_HUFFMAN_BITS {
            offsets[len] = total;
            total = total
                .checked_add(counts[len])
                .ok_or(WINCODEC_ERR_BADIMAGE)?;
        }

        let mut symbols = vec![0u16; usize::from(total)];
        for (sym, &len) in lengths.iter().enumerate() {
            let l = usize::from(len);
            if l != 0 {
                symbols[usize::from(offsets[l])] = sym as u16;
                offsets[l] += 1;
            }
        }

        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, bits: &mut BitReader<'_>) -> Result<u16, i32> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=MAX_HUFFMAN_BITS {
            code |= bits.read_bits(1)? as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return self
                    .symbols
                    .get(index + (code - first) as usize)
                    .copied()
                    .ok_or(WINCODEC_ERR_BADIMAGE);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(WINCODEC_ERR_BADIMAGE)
    }
}

fn fixed_huffman_tables() -> (&'static HuffmanTable, &'static HuffmanTable) {
    static FIXED: OnceLock<(HuffmanTable, HuffmanTable)> = OnceLock::new();
    let (lit, dist) = FIXED.get_or_init(|| {
        let mut lit_lens = [0u8; 288];
        lit_lens[0..144].fill(8);
        lit_lens[144..256].fill(9);
        lit_lens[256..280].fill(7);
        lit_lens[280..288].fill(8);
        let dist_lens = [5u8; 32];
        (
            HuffmanTable::build(&lit_lens).expect("valid fixed literal table"),
            HuffmanTable::build(&dist_lens).expect("valid fixed distance table"),
        )
    });
    (lit, dist)
}

pub(crate) fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    (s2 << 16) | s1
}

pub(crate) fn inflate_zlib_bounded(zlib: &[u8], expected_len: usize) -> Result<Vec<u8>, i32> {
    if zlib.len() < 6 {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 || (flg & 0x20) != 0 {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return Err(WINCODEC_ERR_BADIMAGE);
    }

    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut bits = BitReader::new(&zlib[2..]);
    let initial_cap = expected_len
        .min(zlib.len().saturating_mul(8).max(4096))
        .min(WIC_MAX_DECODED_BYTES);
    let mut out = Vec::with_capacity(initial_cap);

    loop {
        let bfinal = bits.read_bits(1)?;
        let btype = bits.read_bits(2)?;
        match btype {
            0 => {
                let len = bits.read_aligned_u16_le()?;
                let nlen = bits.read_aligned_u16_le()?;
                if len != !nlen {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                let len_usize = usize::from(len);
                if out.len().saturating_add(len_usize) > expected_len {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                bits.read_aligned_bytes(len_usize, &mut out)?;
            }
            1 | 2 => {
                let owned_tables;
                let (lit_table, dist_table) = if btype == 1 {
                    fixed_huffman_tables()
                } else {
                    let hlit = bits.read_bits(5)? as usize + 257;
                    let hdist = bits.read_bits(5)? as usize + 1;
                    let hclen = bits.read_bits(4)? as usize + 4;
                    if hlit > 286 || hdist > 30 {
                        return Err(WINCODEC_ERR_BADIMAGE);
                    }
                    let mut cl_lens = [0u8; 19];
                    for &slot in &CL_ORDER[..hclen] {
                        cl_lens[slot] = bits.read_bits(3)? as u8;
                    }
                    let cl_table = HuffmanTable::build(&cl_lens)?;
                    let total_lens = hlit + hdist;
                    let mut lens = Vec::with_capacity(total_lens);
                    while lens.len() < total_lens {
                        let sym = cl_table.decode(&mut bits)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last().ok_or(WINCODEC_ERR_BADIMAGE)?;
                                let rep = bits.read_bits(2)? as usize + 3;
                                if lens.len() + rep > total_lens {
                                    return Err(WINCODEC_ERR_BADIMAGE);
                                }
                                lens.resize(lens.len() + rep, prev);
                            }
                            17 => {
                                let rep = bits.read_bits(3)? as usize + 3;
                                if lens.len() + rep > total_lens {
                                    return Err(WINCODEC_ERR_BADIMAGE);
                                }
                                lens.resize(lens.len() + rep, 0);
                            }
                            18 => {
                                let rep = bits.read_bits(7)? as usize + 11;
                                if lens.len() + rep > total_lens {
                                    return Err(WINCODEC_ERR_BADIMAGE);
                                }
                                lens.resize(lens.len() + rep, 0);
                            }
                            _ => return Err(WINCODEC_ERR_BADIMAGE),
                        }
                    }
                    let lt = HuffmanTable::build(&lens[..hlit])?;
                    let dt = HuffmanTable::build(&lens[hlit..])?;
                    owned_tables = (lt, dt);
                    (&owned_tables.0, &owned_tables.1)
                };

                loop {
                    let sym = lit_table.decode(&mut bits)?;
                    match sym {
                        0..=255 => {
                            if out.len() >= expected_len {
                                return Err(WINCODEC_ERR_BADIMAGE);
                            }
                            out.push(sym as u8);
                        }
                        256 => break,
                        257..=285 => {
                            let lidx = usize::from(sym - 257);
                            let length = LEN_BASE[lidx] + bits.read_bits(LEN_EXTRA[lidx])? as usize;
                            let dsym = usize::from(dist_table.decode(&mut bits)?);
                            if dsym >= DIST_BASE.len() {
                                return Err(WINCODEC_ERR_BADIMAGE);
                            }
                            let dist = DIST_BASE[dsym] + bits.read_bits(DIST_EXTRA[dsym])? as usize;
                            if dist == 0
                                || dist > out.len()
                                || out.len().saturating_add(length) > expected_len
                            {
                                return Err(WINCODEC_ERR_BADIMAGE);
                            }
                            for _ in 0..length {
                                let b = out[out.len() - dist];
                                out.push(b);
                            }
                        }
                        _ => return Err(WINCODEC_ERR_BADIMAGE),
                    }
                }
            }
            _ => return Err(WINCODEC_ERR_BADIMAGE),
        }
        if bfinal == 1 {
            break;
        }
    }

    if out.len() != expected_len {
        return Err(WINCODEC_ERR_BADIMAGE);
    }

    let trailer = bits.remaining_aligned_slice();
    if trailer.len() < 4 {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    let expected_adler = u32::from_be_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    if adler32(&out) != expected_adler {
        return Err(WINCODEC_ERR_BADIMAGE);
    }

    Ok(out)
}

// ---- Pure-Rust PNG Decoder ----

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let p = i32::from(a) + i32::from(b) - i32::from(c);
    let pa = (p - i32::from(a)).abs();
    let pb = (p - i32::from(b)).abs();
    let pc = (p - i32::from(c)).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn decode_png_ext(data: &[u8]) -> Result<WicBuffer, i32> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if data.len() < 8 || &data[0..8] != PNG_SIG {
        return Err(WINCODEC_ERR_BADHEADER);
    }

    let mut pos = 8usize;
    let mut ihdr: Option<(u32, u32, u8, u8)> = None;
    let mut palette: Option<Vec<[u8; 3]>> = None;
    let mut trns: Option<Vec<u8>> = None;
    let mut idat = Vec::new();
    let mut saw_iend = false;

    while pos.checked_add(12).is_some_and(|end| end <= data.len()) {
        let len =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let ctype = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let payload_start = pos + 8;
        let payload_end = payload_start
            .checked_add(len)
            .ok_or(WINCODEC_ERR_BADIMAGE)?;
        let crc_end = payload_end.checked_add(4).ok_or(WINCODEC_ERR_BADIMAGE)?;
        if crc_end > data.len() {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let expected_crc = u32::from_be_bytes([
            data[payload_end],
            data[payload_end + 1],
            data[payload_end + 2],
            data[payload_end + 3],
        ]);
        if crc32_ieee(&data[pos + 4..payload_end]) != expected_crc {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        let payload = &data[payload_start..payload_end];

        match &ctype {
            b"IHDR" => {
                if ihdr.is_some() || payload.len() != 13 {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                let width = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                let height = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                let bit_depth = payload[8];
                let color_type = payload[9];
                let compression = payload[10];
                let filter_method = payload[11];
                let interlace = payload[12];
                if compression != 0 || filter_method != 0 {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                if interlace != 0 {
                    return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
                }
                if color_type == 3 && bit_depth == 16 {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                if !matches!(
                    (bit_depth, color_type),
                    (8, 0 | 2 | 3 | 4 | 6) | (16, 0 | 2 | 4 | 6)
                ) {
                    return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT);
                }
                let max_bpp = if bit_depth == 16 {
                    match color_type {
                        0 | 2 => 6,
                        _ => 8,
                    }
                } else {
                    4
                };
                let _ = validate_image_dims(width, height, max_bpp)?;
                ihdr = Some((width, height, bit_depth, color_type));
            }
            b"PLTE" => {
                if ihdr.is_none()
                    || palette.is_some()
                    || !idat.is_empty()
                    || payload.is_empty()
                    || payload.len() % 3 != 0
                    || payload.len() > 768
                {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                let entries = payload
                    .chunks_exact(3)
                    .map(|c| [c[0], c[1], c[2]])
                    .collect();
                palette = Some(entries);
            }
            b"tRNS" => {
                if ihdr.is_none() || payload.len() > 256 {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                trns = Some(payload.to_vec());
            }
            b"IDAT" => {
                if ihdr.is_none() {
                    return Err(WINCODEC_ERR_BADHEADER);
                }
                if idat.len().saturating_add(payload.len()) > WIC_MAX_INPUT_BYTES {
                    return Err(E_OUTOFMEMORY);
                }
                idat.extend_from_slice(payload);
            }
            b"IEND" => {
                if len != 0 {
                    return Err(WINCODEC_ERR_BADIMAGE);
                }
                saw_iend = true;
                break;
            }
            _ => {}
        }
        pos = crc_end;
    }

    let Some((width, height, bit_depth, color_type)) = ihdr else {
        return Err(WINCODEC_ERR_BADHEADER);
    };
    if !saw_iend || idat.is_empty() {
        return Err(WINCODEC_ERR_BADIMAGE);
    }
    if color_type == 3 && palette.is_none() {
        return Err(WINCODEC_ERR_BADHEADER);
    }

    let bytes_per_sample = usize::from(bit_depth / 8);
    let bpp = match color_type {
        0 | 3 => bytes_per_sample,
        4 => 2 * bytes_per_sample,
        2 => 3 * bytes_per_sample,
        6 => 4 * bytes_per_sample,
        _ => return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT),
    };
    let row_bytes = (width as usize).checked_mul(bpp).ok_or(E_OUTOFMEMORY)?;
    let scanline_stride = row_bytes.checked_add(1).ok_or(E_OUTOFMEMORY)?;
    let expected_raw = scanline_stride
        .checked_mul(height as usize)
        .ok_or(E_OUTOFMEMORY)?;
    if expected_raw > WIC_MAX_DECODED_BYTES.saturating_add(height as usize) {
        return Err(E_OUTOFMEMORY);
    }

    let raw = inflate_zlib_bounded(&idat, expected_raw)?;

    // Unfilter all scanlines in-place into `unfiltered`.
    let unfiltered_len = row_bytes
        .checked_mul(height as usize)
        .ok_or(E_OUTOFMEMORY)?;
    let mut unfiltered = vec![0u8; unfiltered_len];
    for y in 0..(height as usize) {
        let src_base = y * scanline_stride;
        let filter = raw[src_base];
        let src_row = &raw[src_base + 1..src_base + 1 + row_bytes];
        let dst_off = y * row_bytes;
        let (prev_slice, curr_row) = unfiltered.split_at_mut(dst_off);
        let curr = &mut curr_row[..row_bytes];
        let prev = if y > 0 {
            Some(&prev_slice[dst_off - row_bytes..dst_off])
        } else {
            None
        };

        match filter {
            0 => curr.copy_from_slice(src_row),
            1 => {
                for i in 0..row_bytes {
                    let a = if i >= bpp { curr[i - bpp] } else { 0 };
                    curr[i] = src_row[i].wrapping_add(a);
                }
            }
            2 => {
                for i in 0..row_bytes {
                    let b = prev.map_or(0, |p| p[i]);
                    curr[i] = src_row[i].wrapping_add(b);
                }
            }
            3 => {
                for i in 0..row_bytes {
                    let a = if i >= bpp { curr[i - bpp] } else { 0 };
                    let b = prev.map_or(0, |p| p[i]);
                    let avg = ((u16::from(a) + u16::from(b)) >> 1) as u8;
                    curr[i] = src_row[i].wrapping_add(avg);
                }
            }
            4 => {
                for i in 0..row_bytes {
                    let a = if i >= bpp { curr[i - bpp] } else { 0 };
                    let b = prev.map_or(0, |p| p[i]);
                    let c = if i >= bpp {
                        prev.map_or(0, |p| p[i - bpp])
                    } else {
                        0
                    };
                    curr[i] = src_row[i].wrapping_add(paeth_predictor(a, b, c));
                }
            }
            _ => return Err(WINCODEC_ERR_BADIMAGE),
        }
    }

    if bit_depth == 16 {
        let pixel_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or(E_OUTOFMEMORY)?;
        return match color_type {
            0 => {
                let out_len = pixel_count.checked_mul(6).ok_or(E_OUTOFMEMORY)?;
                if out_len > WIC_MAX_DECODED_BYTES {
                    return Err(E_OUTOFMEMORY);
                }
                let mut rgb48 = Vec::with_capacity(out_len);
                for g_be in unfiltered.chunks_exact(2) {
                    let g_le = [g_be[1], g_be[0]];
                    rgb48.extend_from_slice(&g_le);
                    rgb48.extend_from_slice(&g_le);
                    rgb48.extend_from_slice(&g_le);
                }
                Ok(WicBuffer::HighDepth(Arc::new(ExtImage {
                    width,
                    height,
                    format: WicExtPixelFormat::Rgb48,
                    container: GUID_CONTAINER_FORMAT_PNG,
                    pixels: rgb48,
                })))
            }
            2 => {
                let mut rgb48 = Vec::with_capacity(unfiltered.len());
                for ch in unfiltered.chunks_exact(2) {
                    rgb48.push(ch[1]);
                    rgb48.push(ch[0]);
                }
                Ok(WicBuffer::HighDepth(Arc::new(ExtImage {
                    width,
                    height,
                    format: WicExtPixelFormat::Rgb48,
                    container: GUID_CONTAINER_FORMAT_PNG,
                    pixels: rgb48,
                })))
            }
            4 => {
                let out_len = pixel_count.checked_mul(8).ok_or(E_OUTOFMEMORY)?;
                if out_len > WIC_MAX_DECODED_BYTES {
                    return Err(E_OUTOFMEMORY);
                }
                let mut rgba64 = Vec::with_capacity(out_len);
                for ga in unfiltered.chunks_exact(4) {
                    let g_le = [ga[1], ga[0]];
                    let a_le = [ga[3], ga[2]];
                    rgba64.extend_from_slice(&g_le);
                    rgba64.extend_from_slice(&g_le);
                    rgba64.extend_from_slice(&g_le);
                    rgba64.extend_from_slice(&a_le);
                }
                Ok(WicBuffer::HighDepth(Arc::new(ExtImage {
                    width,
                    height,
                    format: WicExtPixelFormat::Rgba64,
                    container: GUID_CONTAINER_FORMAT_PNG,
                    pixels: rgba64,
                })))
            }
            6 => {
                let mut rgba64 = Vec::with_capacity(unfiltered.len());
                for ch in unfiltered.chunks_exact(2) {
                    rgba64.push(ch[1]);
                    rgba64.push(ch[0]);
                }
                Ok(WicBuffer::HighDepth(Arc::new(ExtImage {
                    width,
                    height,
                    format: WicExtPixelFormat::Rgba64,
                    container: GUID_CONTAINER_FORMAT_PNG,
                    pixels: rgba64,
                })))
            }
            _ => Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT),
        };
    }

    let (format, pixels) = match color_type {
        0 => (WicPixelFormat::Gray8, unfiltered),
        2 => (WicPixelFormat::Rgb24, unfiltered),
        6 => (WicPixelFormat::Rgba32, unfiltered),
        4 => {
            let mut rgba = Vec::with_capacity((width as usize) * (height as usize) * 4);
            for ga in unfiltered.chunks_exact(2) {
                rgba.extend_from_slice(&[ga[0], ga[0], ga[0], ga[1]]);
            }
            (WicPixelFormat::Rgba32, rgba)
        }
        3 => {
            let pal = palette.as_deref().ok_or(WINCODEC_ERR_BADHEADER)?;
            if let Some(alpha_tbl) = trns.as_deref() {
                let mut rgba = Vec::with_capacity((width as usize) * (height as usize) * 4);
                for &idx in &unfiltered {
                    let rgb = pal.get(usize::from(idx)).ok_or(WINCODEC_ERR_BADIMAGE)?;
                    let alpha = alpha_tbl.get(usize::from(idx)).copied().unwrap_or(255);
                    rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], alpha]);
                }
                (WicPixelFormat::Rgba32, rgba)
            } else {
                let mut rgb_out = Vec::with_capacity((width as usize) * (height as usize) * 3);
                for &idx in &unfiltered {
                    let rgb = pal.get(usize::from(idx)).ok_or(WINCODEC_ERR_BADIMAGE)?;
                    rgb_out.extend_from_slice(rgb);
                }
                (WicPixelFormat::Rgb24, rgb_out)
            }
        }
        _ => return Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT),
    };

    Ok(WicBuffer::from_decoded(DecodedImage {
        width,
        height,
        format,
        container: GUID_CONTAINER_FORMAT_PNG,
        pixels,
    }))
}

pub(crate) fn decode_png(data: &[u8]) -> Result<DecodedImage, i32> {
    decode_png_ext(data)?.into_decoded_image()
}

/// Decoded image frame paired with its horizontal and vertical DPI.
pub type DecodedFrameWithDpi = (DecodedImage, f64, f64);

fn decode_image_frames_with_dpi_ext(data: &[u8]) -> Result<(Guid, Vec<StoredExtFrame>), i32> {
    if data.len() > WIC_MAX_INPUT_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Ok((
            GUID_CONTAINER_FORMAT_PNG,
            vec![(decode_png_ext(data)?, 96.0, 96.0)],
        ))
    } else {
        let (container, frames) = decode_image_frames_with_dpi(data)?;
        Ok((
            container,
            frames
                .into_iter()
                .map(|(img, dx, dy)| (WicBuffer::from_decoded(img), dx, dy))
                .collect(),
        ))
    }
}

/// Decodes BMP, PNG, baseline JPEG (`SOF0`), GIF87a/GIF89a, ICO/CUR, TIFF, or TGA bytes
/// along with per-frame `(dpi_x, dpi_y)` values.
pub fn decode_image_frames_with_dpi(data: &[u8]) -> Result<(Guid, Vec<DecodedFrameWithDpi>), i32> {
    if data.len() > WIC_MAX_INPUT_BYTES {
        return Err(E_OUTOFMEMORY);
    }
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Ok((
            GUID_CONTAINER_FORMAT_PNG,
            vec![(decode_png(data)?, 96.0, 96.0)],
        ))
    } else if data.starts_with(b"BM") {
        Ok((
            GUID_CONTAINER_FORMAT_BMP,
            vec![(decode_bmp(data)?, 96.0, 96.0)],
        ))
    } else if data.starts_with(&[0xFF, 0xD8]) {
        Ok((
            GUID_CONTAINER_FORMAT_JPEG,
            vec![(crate::wic_jpeg::decode_jpeg(data)?, 96.0, 96.0)],
        ))
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        let frames = crate::wic_gif::decode_gif(data)?
            .into_iter()
            .map(|img| (img, 96.0, 96.0))
            .collect();
        Ok((GUID_CONTAINER_FORMAT_GIF, frames))
    } else if crate::wic_ico_tiff::is_tiff(data) {
        Ok((
            GUID_CONTAINER_FORMAT_TIFF,
            crate::wic_ico_tiff::decode_tiff_with_dpi(data)?,
        ))
    } else if crate::wic_ico_tiff::is_ico_or_cur(data) {
        let frames = crate::wic_ico_tiff::decode_ico(data)?
            .into_iter()
            .map(|img| (img, 96.0, 96.0))
            .collect();
        Ok((GUID_CONTAINER_FORMAT_ICO, frames))
    } else if wic_webp::is_webp(data) {
        let frames = wic_webp::decode_webp(data)?
            .into_iter()
            .map(|img| (img, 96.0, 96.0))
            .collect();
        Ok((GUID_CONTAINER_FORMAT_WEBP, frames))
    } else if data.len() >= 18 && data[1] == 0 && data[2] == 2 && matches!(data[16], 24 | 32) {
        Ok((
            GUID_CONTAINER_FORMAT_TGA,
            vec![(decode_tga(data)?, 96.0, 96.0)],
        ))
    } else {
        Err(WINCODEC_ERR_COMPONENTNOTFOUND)
    }
}

/// Decodes BMP, PNG, baseline JPEG (`SOF0`), GIF87a/GIF89a (all frames), ICO/CUR, TIFF, or TGA bytes.
pub fn decode_image_frames(data: &[u8]) -> Result<(Guid, Vec<DecodedImage>), i32> {
    let (container, frames) = decode_image_frames_with_dpi(data)?;
    Ok((
        container,
        frames.into_iter().map(|(img, _, _)| img).collect(),
    ))
}

/// Decodes BMP, PNG, baseline JPEG (`SOF0`), GIF87a/GIF89a (frame 0), ICO/CUR (frame 0),
/// TIFF (page 0), or TGA bytes into a [`DecodedImage`].
pub fn decode_image_bytes(data: &[u8]) -> Result<DecodedImage, i32> {
    let (_container, frames) = decode_image_frames(data)?;
    frames.into_iter().next().ok_or(WINCODEC_ERR_BADIMAGE)
}

fn is_supported_decoder_container(guid: &Guid) -> bool {
    *guid == GUID_CONTAINER_FORMAT_BMP
        || *guid == GUID_CONTAINER_FORMAT_PNG
        || *guid == GUID_CONTAINER_FORMAT_JPEG
        || *guid == GUID_CONTAINER_FORMAT_GIF
        || *guid == GUID_CONTAINER_FORMAT_ICO
        || *guid == GUID_CONTAINER_FORMAT_TIFF
        || *guid == GUID_CONTAINER_FORMAT_WEBP
        || *guid == GUID_CONTAINER_FORMAT_TGA
}

// ---- WIC State & Tracked COM Objects ----

#[derive(Debug, Default)]
struct WicTracker {
    live: Mutex<BTreeSet<usize>>,
}

impl WicTracker {
    fn register(&self, ptr: *mut WicComObject) {
        self.live
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(ptr as usize);
    }

    fn unregister(&self, ptr: *mut WicComObject) {
        self.live
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&(ptr as usize));
    }

    fn count(&self) -> usize {
        self.live
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

/// Thread-safe WIC runtime state holding VFS sandbox routing, telemetry recorder, and COM object tracker.
#[derive(Debug)]
pub struct WicState {
    attached_vfs: RwLock<Option<Arc<VfsRouter>>>,
    attached_recorder: RwLock<Option<Arc<FlightRecorder>>>,
    tracker: Arc<WicTracker>,
}

impl Default for WicState {
    fn default() -> Self {
        Self::new()
    }
}

impl WicState {
    /// Creates an isolated WIC state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            attached_vfs: RwLock::new(None),
            attached_recorder: RwLock::new(None),
            tracker: Arc::new(WicTracker::default()),
        }
    }

    /// Attaches a sandboxed [`VfsRouter`] for `CreateDecoderFromFilename`.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        *self
            .attached_vfs
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(vfs);
    }

    /// Returns a snapshot of the attached [`VfsRouter`].
    #[must_use]
    pub fn vfs(&self) -> Option<Arc<VfsRouter>> {
        self.attached_vfs
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Attaches an optional [`FlightRecorder`].
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Detaches runtime-scoped recorder hooks.
    pub fn detach_runtime_hooks(&self) {
        *self
            .attached_recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    fn record_call(&self, sym: &str) {
        if let Some(rec) = self
            .attached_recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            rec.record_hle_call(WINDOWSCODECS_DLL, sym, HleCallDisposition::Handled);
        }
    }

    /// Number of currently live WIC COM objects allocated via this state.
    #[must_use]
    pub fn active_object_count(&self) -> usize {
        self.tracker.count()
    }

    /// Creates an `IWICImagingFactory` COM object bound to this state's VFS and tracker.
    ///
    /// # Safety
    /// `pp_factory` must be writable when non-null.
    pub unsafe fn create_factory(&self, pp_factory: *mut *mut c_void) -> i32 {
        if pp_factory.is_null() || (pp_factory as usize) < MIN_VALID_GUEST_PTR {
            return E_POINTER;
        }
        unsafe { ptr::write_unaligned(pp_factory, ptr::null_mut()) };
        let factory = WicFactoryState {
            vfs: self.vfs(),
            tracker: Arc::clone(&self.tracker),
        };
        let obj = alloc_wic_com(WicPayload::Factory(Arc::new(factory)), Some(&self.tracker));
        unsafe { ptr::write_unaligned(pp_factory, obj.cast()) };
        S_OK
    }
}

#[derive(Debug)]
struct WicFactoryState {
    vfs: Option<Arc<VfsRouter>>,
    tracker: Arc<WicTracker>,
}

#[derive(Debug)]
struct WicDecoderState {
    container: Guid,
    expected_container: Option<Guid>,
    initialized: AtomicBool,
    frames: Mutex<Vec<StoredExtFrame>>,
    tracker: Arc<WicTracker>,
}

type StoredExtFrame = (WicBuffer, f64, f64);

#[derive(Debug)]
struct WicConverterState {
    converted: Mutex<Option<StoredExtFrame>>,
}

#[derive(Debug)]
struct WicScalerState {
    scaled: Mutex<Option<StoredExtFrame>>,
}

#[derive(Debug)]
struct WicClipperState {
    clipped: Mutex<Option<StoredExtFrame>>,
}

#[derive(Debug)]
struct WicFlipRotatorState {
    transformed: Mutex<Option<StoredExtFrame>>,
}

#[derive(Debug)]
struct SendStreamPtr(*mut c_void);
unsafe impl Send for SendStreamPtr {}
unsafe impl Sync for SendStreamPtr {}

impl Drop for SendStreamPtr {
    fn drop(&mut self) {
        if is_valid_guest_ptr(self.0) {
            type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
            let vtbl = unsafe { *self.0.cast::<*const *const c_void>() };
            if let Some(rel_ptr) = unsafe { read_guest_vtable_slot(vtbl, 2) } {
                let rel: FnRelease = unsafe { std::mem::transmute_copy(&rel_ptr) };
                let _ = unsafe { rel(self.0) };
            }
        }
    }
}

#[derive(Debug, Default)]
struct FrameEncodeInner {
    initialized: bool,
    width: u32,
    height: u32,
    format: Option<WicPixelFormat>,
    pixels: Vec<u8>,
    lines_written: u32,
    committed: bool,
}

#[derive(Debug)]
struct EncoderInner {
    stream: Option<SendStreamPtr>,
    frame: Option<Arc<Mutex<FrameEncodeInner>>>,
    committing: bool,
    committed: bool,
}

#[derive(Debug)]
struct WicEncoderState {
    container: Guid,
    inner: Mutex<EncoderInner>,
    tracker: Arc<WicTracker>,
}

#[derive(Debug)]
struct WicFrameEncodeState {
    container: Guid,
    inner: Arc<Mutex<FrameEncodeInner>>,
}

struct WicStreamInner {
    data: Vec<u8>,
    pos: usize,
    initialized: bool,
    write_path: Option<std::path::PathBuf>,
    dirty: bool,
}

fn flush_wic_stream(inner: &mut WicStreamInner) -> Result<(), i32> {
    if !inner.dirty {
        return Ok(());
    }
    let Some(path) = inner.write_path.as_ref() else {
        inner.dirty = false;
        return Ok(());
    };
    if let Err(err) = std::fs::write(path, &inner.data) {
        return Err(if err.kind() == std::io::ErrorKind::PermissionDenied {
            HRESULT_ACCESS_DENIED
        } else {
            HRESULT_FILE_NOT_FOUND
        });
    }
    inner.dirty = false;
    Ok(())
}

struct WicStreamState {
    vfs: Option<Arc<VfsRouter>>,
    inner: Mutex<WicStreamInner>,
}

impl Drop for WicStreamState {
    fn drop(&mut self) {
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = flush_wic_stream(&mut inner);
    }
}

struct WicBitmapInner {
    image: WicBuffer,
    dpi_x: f64,
    dpi_y: f64,
    active_read_locks: u32,
    active_write_locks: u32,
}

struct WicBitmapState {
    inner: Mutex<WicBitmapInner>,
}

impl WicBitmapState {
    fn new(image: WicBuffer) -> Self {
        Self {
            inner: Mutex::new(WicBitmapInner {
                image,
                dpi_x: 96.0,
                dpi_y: 96.0,
                active_read_locks: 0,
                active_write_locks: 0,
            }),
        }
    }
}

struct WicBitmapLockState {
    parent: Arc<WicBitmapState>,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    stride: u32,
    format: WicExtPixelFormat,
    flags: u32,
    staging: Mutex<Vec<u8>>,
}

impl Drop for WicBitmapLockState {
    fn drop(&mut self) {
        let is_write = (self.flags & WIC_BITMAP_LOCK_WRITE) != 0;
        let is_read = (self.flags & WIC_BITMAP_LOCK_READ) != 0;
        let mut parent = self
            .parent
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if is_write {
            parent.active_write_locks = parent.active_write_locks.saturating_sub(1);
        } else if is_read {
            parent.active_read_locks = parent.active_read_locks.saturating_sub(1);
        }
        if !is_write {
            return;
        }
        let staging = self
            .staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bpp = self.format.bytes_per_pixel();
        let copy_row_bytes = (self.width as usize).saturating_mul(bpp);
        let lock_stride = self.stride as usize;
        let (dst_w, dst_pixels) = match &mut parent.image {
            WicBuffer::Base(img) => {
                if WicExtPixelFormat::Base(img.format) != self.format {
                    return;
                }
                let dst = Arc::make_mut(img);
                (dst.width as usize, &mut dst.pixels)
            }
            WicBuffer::HighDepth(img) => {
                if img.format != self.format {
                    return;
                }
                let dst = Arc::make_mut(img);
                (dst.width as usize, &mut dst.pixels)
            }
        };
        let dst_stride = dst_w.saturating_mul(bpp);
        for row in 0..(self.height as usize) {
            let src_off = row * lock_stride;
            let dst_y = (self.y as usize) + row;
            let dst_off = dst_y * dst_stride + (self.x as usize) * bpp;
            if src_off + copy_row_bytes <= staging.len()
                && dst_off + copy_row_bytes <= dst_pixels.len()
            {
                dst_pixels[dst_off..dst_off + copy_row_bytes]
                    .copy_from_slice(&staging[src_off..src_off + copy_row_bytes]);
            }
        }
    }
}

#[derive(Clone)]
enum WicPayload {
    Factory(Arc<WicFactoryState>),
    Decoder(Arc<WicDecoderState>),
    FrameDecode(WicBuffer, f64, f64),
    Bitmap(Arc<WicBitmapState>),
    BitmapLock(Arc<WicBitmapLockState>),
    FormatConverter(Arc<WicConverterState>),
    BitmapScaler(Arc<WicScalerState>),
    BitmapClipper(Arc<WicClipperState>),
    BitmapFlipRotator(Arc<WicFlipRotatorState>),
    Encoder(Arc<WicEncoderState>),
    FrameEncode(Arc<WicFrameEncodeState>),
    Stream(Arc<WicStreamState>),
}

/// Binary Win64 COM object wrapper for WIC interfaces (`lpVtbl` at offset 0).
#[repr(C)]
pub struct WicComObject {
    pub lp_vtbl: *const *const c_void,
    magic: u64,
    ref_count: AtomicU32,
    payload: WicPayload,
    tracker: Option<Arc<WicTracker>>,
}

fn vtable_for(payload: &WicPayload) -> *const *const c_void {
    match payload {
        WicPayload::Factory(_) => factory_vtable(),
        WicPayload::Decoder(_) => decoder_vtable(),
        WicPayload::FrameDecode(..) => frame_decode_vtable(),
        WicPayload::Bitmap(_) => bitmap_vtable(),
        WicPayload::BitmapLock(_) => bitmap_lock_vtable(),
        WicPayload::FormatConverter(_) => converter_vtable(),
        WicPayload::BitmapScaler(_) => scaler_vtable(),
        WicPayload::BitmapClipper(_) => clipper_vtable(),
        WicPayload::BitmapFlipRotator(_) => flip_rotator_vtable(),
        WicPayload::Encoder(_) => encoder_vtable(),
        WicPayload::FrameEncode(_) => frame_encode_vtable(),
        WicPayload::Stream(_) => stream_vtable(),
    }
}

fn alloc_wic_com(payload: WicPayload, tracker: Option<&Arc<WicTracker>>) -> *mut WicComObject {
    let vtbl = vtable_for(&payload);
    let obj = Box::into_raw(Box::new(WicComObject {
        lp_vtbl: vtbl,
        magic: WIC_COM_MAGIC,
        ref_count: AtomicU32::new(1),
        payload,
        tracker: tracker.map(Arc::clone),
    }));
    if let Some(tr) = tracker {
        tr.register(obj);
    }
    obj
}

#[inline]
fn is_valid_guest_ptr<T>(ptr: *const T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

#[inline]
fn is_valid_guest_mut_ptr<T>(ptr: *mut T) -> bool {
    !ptr.is_null() && (ptr as usize) >= MIN_VALID_GUEST_PTR
}

unsafe fn valid_wic_obj<'a>(this: *mut WicComObject) -> Option<&'a WicComObject> {
    if !is_valid_guest_mut_ptr(this) {
        return None;
    }
    let obj = unsafe { &*this };
    if obj.magic != WIC_COM_MAGIC {
        return None;
    }
    Some(obj)
}

unsafe fn init_out_ptr<T>(out: *mut *mut T) -> Result<(), i32> {
    if !is_valid_guest_mut_ptr(out) {
        return Err(E_POINTER);
    }
    unsafe { ptr::write_unaligned(out, ptr::null_mut()) };
    Ok(())
}

fn read_file_bounded(path: &std::path::Path, max_bytes: usize) -> Result<Vec<u8>, i32> {
    let file = std::fs::File::open(path).map_err(|_| HRESULT_FILE_NOT_FOUND)?;
    let mut buf = Vec::new();
    file.take(max_bytes as u64 + 1)
        .read_to_end(&mut buf)
        .map_err(|_| HRESULT_FILE_NOT_FOUND)?;
    if buf.len() > max_bytes {
        return Err(E_OUTOFMEMORY);
    }
    Ok(buf)
}

fn saturating_inc_ref(ref_count: &AtomicU32) -> u32 {
    let mut cur = ref_count.load(Ordering::Relaxed);
    loop {
        if cur == u32::MAX {
            return u32::MAX;
        }
        let next = cur + 1;
        match ref_count.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(observed) => cur = observed,
        }
    }
}

// ---- `IUnknown` Common Methods ----

unsafe extern "win64" fn wic_query_interface(
    this: *mut WicComObject,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(ppv) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let Some(iid) = (unsafe { read_guid_unaligned(riid) }) else {
        return E_INVALIDARG;
    };
    let supported = if iid == IID_IUNKNOWN {
        true
    } else {
        match &obj.payload {
            WicPayload::Factory(_) => {
                iid == IID_IWIC_IMAGING_FACTORY || iid == IID_IWIC_IMAGING_FACTORY2
            }
            WicPayload::Decoder(_) => iid == IID_IWIC_BITMAP_DECODER,
            WicPayload::FrameDecode(..) => {
                iid == IID_IWIC_BITMAP_SOURCE || iid == IID_IWIC_BITMAP_FRAME_DECODE
            }
            WicPayload::Bitmap(_) => iid == IID_IWIC_BITMAP_SOURCE || iid == IID_IWIC_BITMAP,
            WicPayload::BitmapLock(_) => iid == IID_IWIC_BITMAP_LOCK,
            WicPayload::FormatConverter(_) => {
                iid == IID_IWIC_BITMAP_SOURCE || iid == IID_IWIC_FORMAT_CONVERTER
            }
            WicPayload::BitmapScaler(_) => {
                iid == IID_IWIC_BITMAP_SOURCE || iid == IID_IWIC_BITMAP_SCALER
            }
            WicPayload::BitmapClipper(_) => {
                iid == IID_IWIC_BITMAP_SOURCE || iid == IID_IWIC_BITMAP_CLIPPER
            }
            WicPayload::BitmapFlipRotator(_) => {
                iid == IID_IWIC_BITMAP_SOURCE || iid == IID_IWIC_BITMAP_FLIP_ROTATOR
            }
            WicPayload::Encoder(_) => iid == IID_IWIC_BITMAP_ENCODER,
            WicPayload::FrameEncode(_) => iid == IID_IWIC_BITMAP_FRAME_ENCODE,
            WicPayload::Stream(_) => {
                iid == IID_ISEQUENTIAL_STREAM || iid == IID_ISTREAM || iid == IID_IWIC_STREAM
            }
        }
    };
    if supported {
        let _ = saturating_inc_ref(&obj.ref_count);
        unsafe { ptr::write_unaligned(ppv, this.cast()) };
        S_OK
    } else {
        E_NOINTERFACE
    }
}

unsafe extern "win64" fn wic_add_ref(this: *mut WicComObject) -> u32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return 0;
    };
    saturating_inc_ref(&obj.ref_count)
}

#[inline]
unsafe fn read_guest_vtable_slot(vtbl: *const *const c_void, slot: usize) -> Option<*const c_void> {
    if !is_valid_guest_ptr(vtbl) {
        return None;
    }
    let fn_ptr = unsafe { ptr::read_unaligned(vtbl.add(slot)) };
    is_valid_guest_ptr(fn_ptr).then_some(fn_ptr)
}

unsafe extern "win64" fn wic_release(this: *mut WicComObject) -> u32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return 0;
    };
    loop {
        let cur = obj.ref_count.load(Ordering::Acquire);
        if cur == 0 {
            return 0;
        }
        if cur == u32::MAX {
            return u32::MAX;
        }
        match obj
            .ref_count
            .compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => {
                if cur == 1 {
                    if let Some(tr) = &obj.tracker {
                        tr.unregister(this);
                    }
                    unsafe {
                        let mut boxed = Box::from_raw(this);
                        boxed.magic = 0;
                        drop(boxed);
                    }
                    return 0;
                }
                return cur - 1;
            }
            Err(_) => continue,
        }
    }
}

// ---- `IStream` Guest Reader Helper ----

unsafe fn read_all_from_istream(stream: *mut c_void) -> Result<Vec<u8>, i32> {
    if !is_valid_guest_ptr(stream) {
        return Err(E_INVALIDARG);
    }
    type FnStreamRead = unsafe extern "win64" fn(*mut c_void, *mut u8, u32, *mut u32) -> i32;
    type FnStreamSeek = unsafe extern "win64" fn(*mut c_void, i64, u32, *mut u64) -> i32;

    let vtbl = unsafe { *stream.cast::<*const *const c_void>() };
    let Some(read_ptr) = (unsafe { read_guest_vtable_slot(vtbl, 3) }) else {
        return Err(E_INVALIDARG);
    };
    let read_fn: FnStreamRead = unsafe { std::mem::transmute_copy(&read_ptr) };

    // Best-effort seek to start (ignore if stream is non-seekable or lacks Seek slot).
    if let Some(seek_ptr) = unsafe { read_guest_vtable_slot(vtbl, 5) } {
        let seek_fn: FnStreamSeek = unsafe { std::mem::transmute_copy(&seek_ptr) };
        let _ = unsafe { seek_fn(stream, 0, 0, ptr::null_mut()) };
    }

    let mut data = Vec::new();
    let mut chunk = vec![0u8; 65_536];
    loop {
        let mut got = 0u32;
        let hr = unsafe { read_fn(stream, chunk.as_mut_ptr(), chunk.len() as u32, &mut got) };
        if hr < 0 {
            return Err(hr);
        }
        let n = (got as usize).min(chunk.len());
        if n > 0 {
            if data.len().saturating_add(n) > WIC_MAX_INPUT_BYTES {
                return Err(E_OUTOFMEMORY);
            }
            data.extend_from_slice(&chunk[..n]);
        }
        if n == 0 || hr == S_FALSE {
            break;
        }
    }
    Ok(data)
}

unsafe fn write_all_to_istream(stream: *mut c_void, data: &[u8]) -> Result<(), i32> {
    if !is_valid_guest_ptr(stream) {
        return Err(E_INVALIDARG);
    }
    type FnStreamWrite = unsafe extern "win64" fn(*mut c_void, *const u8, u32, *mut u32) -> i32;
    let vtbl = unsafe { *stream.cast::<*const *const c_void>() };
    let Some(write_ptr) = (unsafe { read_guest_vtable_slot(vtbl, 4) }) else {
        return Err(E_INVALIDARG);
    };
    let write_fn: FnStreamWrite = unsafe { std::mem::transmute_copy(&write_ptr) };
    let mut off = 0usize;
    while off < data.len() {
        let chunk = (data.len() - off).min(u32::MAX as usize) as u32;
        let mut written = 0u32;
        let hr = unsafe { write_fn(stream, data.as_ptr().add(off), chunk, &mut written) };
        if hr < 0 {
            return Err(hr);
        }
        if written == 0 {
            return Err(WINCODEC_ERR_BADIMAGE);
        }
        off += (written as usize).min(chunk as usize);
    }
    Ok(())
}

// ---- `IWICBitmapSource` Helper for Reading Any Guest/Local Source ----

unsafe fn read_bitmap_source(source: *mut c_void) -> Result<WicBuffer, i32> {
    if !is_valid_guest_ptr(source) {
        return Err(E_INVALIDARG);
    }
    if let Some(obj) = unsafe { valid_wic_obj(source.cast()) } {
        return buffer_of_source(obj);
    }

    type FnGetSize = unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32;
    type FnGetPixelFormat = unsafe extern "win64" fn(*mut c_void, *mut Guid) -> i32;
    type FnCopyPixels =
        unsafe extern "win64" fn(*mut c_void, *const WicRect, u32, u32, *mut u8) -> i32;

    let vtbl = unsafe { *source.cast::<*const *const c_void>() };
    let (Some(get_size_ptr), Some(get_fmt_ptr), Some(copy_pixels_ptr)) = (
        unsafe { read_guest_vtable_slot(vtbl, 3) },
        unsafe { read_guest_vtable_slot(vtbl, 4) },
        unsafe { read_guest_vtable_slot(vtbl, 7) },
    ) else {
        return Err(E_INVALIDARG);
    };
    let get_size: FnGetSize = unsafe { std::mem::transmute_copy(&get_size_ptr) };
    let get_fmt: FnGetPixelFormat = unsafe { std::mem::transmute_copy(&get_fmt_ptr) };
    let copy_pixels: FnCopyPixels = unsafe { std::mem::transmute_copy(&copy_pixels_ptr) };

    let mut width = 0u32;
    let mut height = 0u32;
    let hr = unsafe { get_size(source, &mut width, &mut height) };
    if hr < 0 {
        return Err(hr);
    }
    let mut fmt_guid = Guid::new(0, 0, 0, [0; 8]);
    let hr = unsafe { get_fmt(source, &mut fmt_guid) };
    if hr < 0 {
        return Err(hr);
    }
    let format =
        WicExtPixelFormat::from_guid(&fmt_guid).ok_or(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT)?;
    let total_bytes = validate_image_dims(width, height, format.bytes_per_pixel())?;
    let stride = (width as usize) * format.bytes_per_pixel();
    let mut pixels = vec![0u8; total_bytes];
    if total_bytes > 0 {
        let hr = unsafe {
            copy_pixels(
                source,
                ptr::null(),
                stride as u32,
                total_bytes as u32,
                pixels.as_mut_ptr(),
            )
        };
        if hr < 0 {
            return Err(hr);
        }
    }
    match format {
        WicExtPixelFormat::Base(base) => Ok(WicBuffer::from_decoded(DecodedImage {
            width,
            height,
            format: base,
            container: Guid::new(0, 0, 0, [0; 8]),
            pixels,
        })),
        WicExtPixelFormat::Rgb48 | WicExtPixelFormat::Rgba64 | WicExtPixelFormat::Rgba128Float => {
            Ok(WicBuffer::HighDepth(Arc::new(ExtImage {
                width,
                height,
                format,
                container: Guid::new(0, 0, 0, [0; 8]),
                pixels,
            })))
        }
    }
}

// ---- `IWICImagingFactory` / `IWICImagingFactory2` Methods ----

unsafe extern "win64" fn wic_factory_create_decoder_from_filename(
    this: *mut WicComObject,
    wz_filename: *const u16,
    _pguid_vendor: *const Guid,
    _dw_desired_access: u32,
    _metadata_options: u32,
    pp_decoder: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_decoder) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Factory(fac) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let Some(path) = (unsafe { read_wstr_bounded(wz_filename, 4096) }) else {
        return E_INVALIDARG;
    };
    if path.is_empty() {
        return E_INVALIDARG;
    }
    let Some(vfs) = fac.vfs.as_deref() else {
        return HRESULT_ACCESS_DENIED;
    };
    let host_path = match vfs.resolve_guest_path(&path) {
        Ok((_, p)) => p,
        Err(err) => {
            return if err.kind() == ErrorKind::PolicyViolation {
                HRESULT_ACCESS_DENIED
            } else {
                HRESULT_FILE_NOT_FOUND
            };
        }
    };
    let bytes = match read_file_bounded(&host_path, WIC_MAX_INPUT_BYTES) {
        Ok(b) => b,
        Err(hr) => return hr,
    };
    let (container, decoded_frames) = match decode_image_frames_with_dpi_ext(&bytes) {
        Ok(res) => res,
        Err(hr) => return hr,
    };
    let dec = Arc::new(WicDecoderState {
        container,
        expected_container: None,
        initialized: AtomicBool::new(true),
        frames: Mutex::new(decoded_frames),
        tracker: Arc::clone(&fac.tracker),
    });
    let dec_obj = alloc_wic_com(WicPayload::Decoder(dec), Some(&fac.tracker));
    unsafe { ptr::write_unaligned(pp_decoder, dec_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_factory_create_decoder_from_file_handle(
    this: *mut WicComObject,
    h_file: usize,
    _pguid_vendor: *const Guid,
    _metadata_options: u32,
    pp_decoder: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_decoder) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Factory(fac) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if h_file == 0 || h_file == usize::MAX {
        return E_INVALIDARG;
    }
    let Some(vfs) = fac.vfs.as_deref() else {
        return HRESULT_ACCESS_DENIED;
    };
    let (host_path, size) = match vfs.resolve_open_handle(crate::vfs::VfsHandle(h_file as u64)) {
        Ok(info) => info,
        Err(err) => {
            return if err.kind() == ErrorKind::PolicyViolation {
                HRESULT_ACCESS_DENIED
            } else {
                HRESULT_FILE_NOT_FOUND
            };
        }
    };
    if size > WIC_MAX_INPUT_BYTES as u64 {
        return E_OUTOFMEMORY;
    }
    let bytes = match read_file_bounded(&host_path, WIC_MAX_INPUT_BYTES) {
        Ok(b) => b,
        Err(hr) => return hr,
    };
    let (container, decoded_frames) = match decode_image_frames_with_dpi_ext(&bytes) {
        Ok(res) => res,
        Err(hr) => return hr,
    };
    let dec = Arc::new(WicDecoderState {
        container,
        expected_container: None,
        initialized: AtomicBool::new(true),
        frames: Mutex::new(decoded_frames),
        tracker: Arc::clone(&fac.tracker),
    });
    let dec_obj = alloc_wic_com(WicPayload::Decoder(dec), Some(&fac.tracker));
    unsafe { ptr::write_unaligned(pp_decoder, dec_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_factory_create_decoder(
    this: *mut WicComObject,
    guid_container_format: *const Guid,
    _pguid_vendor: *const Guid,
    pp_decoder: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_decoder) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Factory(fac) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let Some(container) = (unsafe { read_guid_unaligned(guid_container_format) }) else {
        return E_INVALIDARG;
    };
    if !is_supported_decoder_container(&container) {
        return WINCODEC_ERR_COMPONENTNOTFOUND;
    }
    let dec = Arc::new(WicDecoderState {
        container,
        expected_container: Some(container),
        initialized: AtomicBool::new(false),
        frames: Mutex::new(Vec::new()),
        tracker: Arc::clone(&fac.tracker),
    });
    let dec_obj = alloc_wic_com(WicPayload::Decoder(dec), Some(&fac.tracker));
    unsafe { ptr::write_unaligned(pp_decoder, dec_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_factory_create_decoder_from_stream(
    this: *mut WicComObject,
    p_istream: *mut c_void,
    _pguid_vendor: *const Guid,
    _metadata_options: u32,
    pp_decoder: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_decoder) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Factory(fac) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let bytes = match unsafe { read_all_from_istream(p_istream) } {
        Ok(b) => b,
        Err(hr) => return hr,
    };
    let (container, decoded_frames) = match decode_image_frames_with_dpi_ext(&bytes) {
        Ok(res) => res,
        Err(hr) => return hr,
    };
    let dec = Arc::new(WicDecoderState {
        container,
        expected_container: None,
        initialized: AtomicBool::new(true),
        frames: Mutex::new(decoded_frames),
        tracker: Arc::clone(&fac.tracker),
    });
    let dec_obj = alloc_wic_com(WicPayload::Decoder(dec), Some(&fac.tracker));
    unsafe { ptr::write_unaligned(pp_decoder, dec_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_factory_create_encoder(
    this: *mut WicComObject,
    guid_container_format: *const Guid,
    _pguid_vendor: *const Guid,
    pp_encoder: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_encoder) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Factory(fac) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let Some(container) = (unsafe { read_guid_unaligned(guid_container_format) }) else {
        return E_INVALIDARG;
    };
    if container != GUID_CONTAINER_FORMAT_BMP && container != GUID_CONTAINER_FORMAT_PNG {
        return WINCODEC_ERR_COMPONENTNOTFOUND;
    }
    let enc = Arc::new(WicEncoderState {
        container,
        inner: Mutex::new(EncoderInner {
            stream: None,
            frame: None,
            committing: false,
            committed: false,
        }),
        tracker: Arc::clone(&fac.tracker),
    });
    let enc_obj = alloc_wic_com(WicPayload::Encoder(enc), Some(&fac.tracker));
    unsafe { ptr::write_unaligned(pp_encoder, enc_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_factory_create_format_converter(
    this: *mut WicComObject,
    pp_converter: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_converter) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Factory(fac) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let conv = Arc::new(WicConverterState {
        converted: Mutex::new(None),
    });
    let conv_obj = alloc_wic_com(WicPayload::FormatConverter(conv), Some(&fac.tracker));
    unsafe { ptr::write_unaligned(pp_converter, conv_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_factory_create_bitmap_scaler(
    this: *mut WicComObject,
    pp_scaler: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_scaler) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Factory(fac) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let scaler = Arc::new(WicScalerState {
        scaled: Mutex::new(None),
    });
    let scaler_obj = alloc_wic_com(WicPayload::BitmapScaler(scaler), Some(&fac.tracker));
    unsafe { ptr::write_unaligned(pp_scaler, scaler_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_factory_create_bitmap_clipper(
    this: *mut WicComObject,
    pp_clipper: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_clipper) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Factory(fac) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let clipper = Arc::new(WicClipperState {
        clipped: Mutex::new(None),
    });
    let clipper_obj = alloc_wic_com(WicPayload::BitmapClipper(clipper), Some(&fac.tracker));
    unsafe { ptr::write_unaligned(pp_clipper, clipper_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_factory_create_bitmap_flip_rotator(
    this: *mut WicComObject,
    pp_flip_rotator: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_flip_rotator) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Factory(fac) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let fr = Arc::new(WicFlipRotatorState {
        transformed: Mutex::new(None),
    });
    let fr_obj = alloc_wic_com(WicPayload::BitmapFlipRotator(fr), Some(&fac.tracker));
    unsafe { ptr::write_unaligned(pp_flip_rotator, fr_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_factory_create_bitmap_from_memory(
    this: *mut WicComObject,
    ui_width: u32,
    ui_height: u32,
    pixel_format: *const Guid,
    cb_stride: u32,
    cb_buffer_size: u32,
    pb_buffer: *const u8,
    pp_bitmap: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_bitmap) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Factory(fac) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let Some(fmt_guid) = (unsafe { read_guid_unaligned(pixel_format) }) else {
        return E_INVALIDARG;
    };
    let Some(format) = WicExtPixelFormat::from_guid(&fmt_guid) else {
        return WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT;
    };
    let bpp = format.bytes_per_pixel();
    let total_bytes = match validate_image_dims(ui_width, ui_height, bpp) {
        Ok(b) => b,
        Err(hr) => return hr,
    };
    if !is_valid_guest_ptr(pb_buffer) {
        return E_POINTER;
    }
    let row_bytes = (ui_width as usize) * bpp;
    let src_stride = cb_stride as usize;
    if src_stride < row_bytes {
        return E_INVALIDARG;
    }
    let min_src = (ui_height as usize - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(row_bytes));
    if min_src.map_or(true, |req| (cb_buffer_size as usize) < req) {
        return WINCODEC_ERR_INSUFFICIENTBUFFER;
    }

    let mut pixels = vec![0u8; total_bytes];
    let src_slice = unsafe { std::slice::from_raw_parts(pb_buffer, cb_buffer_size as usize) };
    for y in 0..(ui_height as usize) {
        let src_off = y * src_stride;
        let dst_off = y * row_bytes;
        pixels[dst_off..dst_off + row_bytes]
            .copy_from_slice(&src_slice[src_off..src_off + row_bytes]);
    }

    let bmp = match format {
        WicExtPixelFormat::Base(base) => WicBuffer::from_decoded(DecodedImage {
            width: ui_width,
            height: ui_height,
            format: base,
            container: Guid::new(0, 0, 0, [0; 8]),
            pixels,
        }),
        WicExtPixelFormat::Rgb48 | WicExtPixelFormat::Rgba64 | WicExtPixelFormat::Rgba128Float => {
            WicBuffer::HighDepth(Arc::new(ExtImage {
                width: ui_width,
                height: ui_height,
                format,
                container: Guid::new(0, 0, 0, [0; 8]),
                pixels,
            }))
        }
    };
    let bmp_obj = alloc_wic_com(
        WicPayload::Bitmap(Arc::new(WicBitmapState::new(bmp))),
        Some(&fac.tracker),
    );
    unsafe { ptr::write_unaligned(pp_bitmap, bmp_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_factory_not_impl_3(
    _this: *mut WicComObject,
    _a: *const c_void,
    _b: *const c_void,
    _c: *mut *mut c_void,
) -> i32 {
    E_NOTIMPL
}

unsafe extern "win64" fn wic_factory_not_impl_2(
    _this: *mut WicComObject,
    _a: *const c_void,
    _b: *mut *mut c_void,
) -> i32 {
    E_NOTIMPL
}

unsafe extern "win64" fn wic_factory_not_impl_1(
    _this: *mut WicComObject,
    _a: *mut *mut c_void,
) -> i32 {
    E_NOTIMPL
}

unsafe extern "win64" fn wic_factory_not_impl_4(
    _this: *mut WicComObject,
    _a: usize,
    _b: *const c_void,
    _c: u32,
    _d: *mut *mut c_void,
) -> i32 {
    E_NOTIMPL
}

unsafe extern "win64" fn wic_factory_create_bitmap(
    this: *mut WicComObject,
    ui_width: u32,
    ui_height: u32,
    pixel_format: *const Guid,
    option: u32,
    pp_bitmap: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_bitmap) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Factory(fac) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if option > 2 {
        return E_INVALIDARG;
    }
    let Some(fmt_guid) = (unsafe { read_guid_unaligned(pixel_format) }) else {
        return E_INVALIDARG;
    };
    let Some(format) = WicExtPixelFormat::from_guid(&fmt_guid) else {
        return WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT;
    };
    let bpp = format.bytes_per_pixel();
    let total_bytes = match validate_image_dims(ui_width, ui_height, bpp) {
        Ok(b) => b,
        Err(hr) => return hr,
    };
    let bmp = match format {
        WicExtPixelFormat::Base(base) => WicBuffer::from_decoded(DecodedImage {
            width: ui_width,
            height: ui_height,
            format: base,
            container: Guid::new(0, 0, 0, [0; 8]),
            pixels: vec![0u8; total_bytes],
        }),
        WicExtPixelFormat::Rgb48 | WicExtPixelFormat::Rgba64 | WicExtPixelFormat::Rgba128Float => {
            WicBuffer::HighDepth(Arc::new(ExtImage {
                width: ui_width,
                height: ui_height,
                format,
                container: Guid::new(0, 0, 0, [0; 8]),
                pixels: vec![0u8; total_bytes],
            }))
        }
    };
    let bmp_obj = alloc_wic_com(
        WicPayload::Bitmap(Arc::new(WicBitmapState::new(bmp))),
        Some(&fac.tracker),
    );
    unsafe { ptr::write_unaligned(pp_bitmap, bmp_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_factory_create_bitmap_rect_not_impl(
    _this: *mut WicComObject,
    _src: *mut c_void,
    _x: u32,
    _y: u32,
    _w: u32,
    _h: u32,
    _pp: *mut *mut c_void,
) -> i32 {
    E_NOTIMPL
}

// ---- `IWICBitmapDecoder` Methods ----

unsafe extern "win64" fn wic_decoder_query_capability(
    _this: *mut WicComObject,
    _p_istream: *mut c_void,
    pdw_cap: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pdw_cap) {
        return E_POINTER;
    }
    unsafe { ptr::write_unaligned(pdw_cap, 1) }; // WICBitmapDecoderCapabilitySameEncoder
    S_OK
}

unsafe extern "win64" fn wic_decoder_initialize(
    this: *mut WicComObject,
    p_istream: *mut c_void,
    _cache_options: u32,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Decoder(dec) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if dec.initialized.load(Ordering::Acquire) {
        return if dec.expected_container.is_some() {
            WINCODEC_ERR_WRONGSTATE
        } else {
            S_OK
        };
    }
    let bytes = match unsafe { read_all_from_istream(p_istream) } {
        Ok(b) => b,
        Err(hr) => return hr,
    };
    let (detected, decoded_frames) = match decode_image_frames_with_dpi_ext(&bytes) {
        Ok(res) => res,
        Err(hr) => return hr,
    };
    if let Some(expected) = dec.expected_container {
        if detected != expected {
            return WINCODEC_ERR_BADHEADER;
        }
    }
    let mut frames_guard = dec
        .frames
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if dec.initialized.load(Ordering::Acquire) {
        return WINCODEC_ERR_WRONGSTATE;
    }
    *frames_guard = decoded_frames;
    dec.initialized.store(true, Ordering::Release);
    S_OK
}

unsafe extern "win64" fn wic_decoder_get_container_format(
    this: *mut WicComObject,
    p_guid: *mut Guid,
) -> i32 {
    if !is_valid_guest_mut_ptr(p_guid) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Decoder(dec) = &obj.payload else {
        return E_NOINTERFACE;
    };
    unsafe { ptr::write_unaligned(p_guid, dec.container) };
    S_OK
}

unsafe extern "win64" fn wic_decoder_get_frame_count(
    this: *mut WicComObject,
    p_count: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(p_count) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Decoder(dec) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let frames = dec
        .frames
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    unsafe { ptr::write_unaligned(p_count, frames.len() as u32) };
    S_OK
}

unsafe extern "win64" fn wic_decoder_get_frame(
    this: *mut WicComObject,
    index: u32,
    pp_frame: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_frame) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Decoder(dec) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let (frame_img, dpi_x, dpi_y) = {
        let frames = dec
            .frames
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some((img, dx, dy)) = frames.get(index as usize) else {
            return WINCODEC_ERR_FRAMEMISSING;
        };
        (img.clone(), *dx, *dy)
    };
    let frame_obj = alloc_wic_com(
        WicPayload::FrameDecode(frame_img, dpi_x, dpi_y),
        Some(&dec.tracker),
    );
    unsafe { ptr::write_unaligned(pp_frame, frame_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_decoder_copy_palette(
    _this: *mut WicComObject,
    _p_pal: *mut c_void,
) -> i32 {
    WINCODEC_ERR_PALETTEUNAVAILABLE
}

unsafe extern "win64" fn wic_decoder_get_thumbnail(
    _this: *mut WicComObject,
    pp_thumb: *mut *mut c_void,
) -> i32 {
    if is_valid_guest_mut_ptr(pp_thumb) {
        unsafe { ptr::write_unaligned(pp_thumb, ptr::null_mut()) };
    }
    WINCODEC_ERR_CODECNOTHUMBNAIL
}

unsafe extern "win64" fn wic_decoder_get_color_contexts(
    _this: *mut WicComObject,
    _count: u32,
    _pp_ctx: *mut *mut c_void,
    pc_actual: *mut u32,
) -> i32 {
    if is_valid_guest_mut_ptr(pc_actual) {
        unsafe { ptr::write_unaligned(pc_actual, 0) };
    }
    S_OK
}

// ---- `IWICBitmapSource` / `IWICBitmapFrameDecode` / `IWICBitmap` / `IWICFormatConverter` ----

fn image_and_dpi_of_source(obj: &WicComObject) -> Result<StoredExtFrame, i32> {
    match &obj.payload {
        WicPayload::FrameDecode(img, dx, dy) => Ok((img.clone(), *dx, *dy)),
        WicPayload::Bitmap(bmp) => {
            let inner = bmp
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Ok((inner.image.clone(), inner.dpi_x, inner.dpi_y))
        }
        WicPayload::FormatConverter(conv) => conv
            .converted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|(img, dx, dy)| (img.clone(), *dx, *dy))
            .ok_or(WINCODEC_ERR_WRONGSTATE),
        WicPayload::BitmapScaler(scaler) => scaler
            .scaled
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|(img, dx, dy)| (img.clone(), *dx, *dy))
            .ok_or(WINCODEC_ERR_WRONGSTATE),
        WicPayload::BitmapClipper(clipper) => clipper
            .clipped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|(img, dx, dy)| (img.clone(), *dx, *dy))
            .ok_or(WINCODEC_ERR_WRONGSTATE),
        WicPayload::BitmapFlipRotator(fr) => fr
            .transformed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|(img, dx, dy)| (img.clone(), *dx, *dy))
            .ok_or(WINCODEC_ERR_WRONGSTATE),
        _ => Err(E_NOINTERFACE),
    }
}

fn buffer_of_source(obj: &WicComObject) -> Result<WicBuffer, i32> {
    image_and_dpi_of_source(obj).map(|(img, _, _)| img)
}

unsafe extern "win64" fn wic_source_get_size(
    this: *mut WicComObject,
    pui_width: *mut u32,
    pui_height: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pui_width) || !is_valid_guest_mut_ptr(pui_height) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let img = match buffer_of_source(obj) {
        Ok(i) => i,
        Err(hr) => return hr,
    };
    unsafe {
        ptr::write_unaligned(pui_width, img.width());
        ptr::write_unaligned(pui_height, img.height());
    }
    S_OK
}

unsafe extern "win64" fn wic_source_get_pixel_format(
    this: *mut WicComObject,
    p_pixel_format: *mut Guid,
) -> i32 {
    if !is_valid_guest_mut_ptr(p_pixel_format) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let img = match buffer_of_source(obj) {
        Ok(i) => i,
        Err(hr) => return hr,
    };
    unsafe { ptr::write_unaligned(p_pixel_format, img.format().to_guid()) };
    S_OK
}

unsafe extern "win64" fn wic_source_get_resolution(
    this: *mut WicComObject,
    p_dpi_x: *mut f64,
    p_dpi_y: *mut f64,
) -> i32 {
    if !is_valid_guest_mut_ptr(p_dpi_x) || !is_valid_guest_mut_ptr(p_dpi_y) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let (_, dpi_x, dpi_y) = match image_and_dpi_of_source(obj) {
        Ok(res) => res,
        Err(hr) => return hr,
    };
    unsafe {
        ptr::write_unaligned(p_dpi_x, dpi_x);
        ptr::write_unaligned(p_dpi_y, dpi_y);
    }
    S_OK
}

unsafe extern "win64" fn wic_source_copy_pixels(
    this: *mut WicComObject,
    prc: *const WicRect,
    cb_stride: u32,
    cb_buffer_size: u32,
    pb_buffer: *mut u8,
) -> i32 {
    if !is_valid_guest_mut_ptr(pb_buffer) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let img = match buffer_of_source(obj) {
        Ok(i) => i,
        Err(hr) => return hr,
    };
    let rect = if prc.is_null() {
        None
    } else if is_valid_guest_ptr(prc) {
        Some(unsafe { ptr::read_unaligned(prc) })
    } else {
        return E_INVALIDARG;
    };
    let dst = unsafe { std::slice::from_raw_parts_mut(pb_buffer, cb_buffer_size as usize) };
    match img.copy_pixels(rect, cb_stride, dst) {
        Ok(()) => S_OK,
        Err(hr) => hr,
    }
}

unsafe extern "win64" fn wic_converter_initialize(
    this: *mut WicComObject,
    p_source: *mut c_void,
    dst_format: *const Guid,
    _dither: u32,
    _p_palette: *mut c_void,
    _alpha_threshold_percent: f64,
    _palette_translate: u32,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::FormatConverter(conv) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let Some(dst_guid) = (unsafe { read_guid_unaligned(dst_format) }) else {
        return E_INVALIDARG;
    };
    let Some(dst_fmt) = WicExtPixelFormat::from_guid(&dst_guid) else {
        return WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT;
    };
    {
        let guard = conv
            .converted
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_some() {
            return WINCODEC_ERR_WRONGSTATE;
        }
    }
    let (src_img, src_dx, src_dy) = if let Some(src_obj) = unsafe { valid_wic_obj(p_source.cast()) }
    {
        match image_and_dpi_of_source(src_obj) {
            Ok(res) => res,
            Err(hr) => return hr,
        }
    } else {
        match unsafe { read_bitmap_source(p_source) } {
            Ok(img) => (img, 96.0, 96.0),
            Err(hr) => return hr,
        }
    };
    let converted = match src_img.convert(dst_fmt) {
        Ok(img) => img,
        Err(hr) => return hr,
    };
    let mut guard = conv
        .converted
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.is_some() {
        return WINCODEC_ERR_WRONGSTATE;
    }
    *guard = Some((converted, src_dx, src_dy));
    S_OK
}

unsafe extern "win64" fn wic_converter_can_convert(
    _this: *mut WicComObject,
    src_format: *const Guid,
    dst_format: *const Guid,
    pf_can_convert: *mut i32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pf_can_convert) {
        return E_POINTER;
    }
    let Some(src_guid) = (unsafe { read_guid_unaligned(src_format) }) else {
        return E_INVALIDARG;
    };
    let Some(dst_guid) = (unsafe { read_guid_unaligned(dst_format) }) else {
        return E_INVALIDARG;
    };
    let ok = WicExtPixelFormat::from_guid(&src_guid).is_some()
        && WicExtPixelFormat::from_guid(&dst_guid).is_some();
    unsafe { ptr::write_unaligned(pf_can_convert, i32::from(ok)) };
    S_OK
}

unsafe extern "win64" fn wic_scaler_initialize(
    this: *mut WicComObject,
    p_source: *mut c_void,
    ui_width: u32,
    ui_height: u32,
    mode: u32,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::BitmapScaler(scaler) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if !is_valid_guest_ptr(p_source) {
        return E_INVALIDARG;
    }
    if ui_width == 0 || ui_height == 0 {
        return E_INVALIDARG;
    }
    if mode > WIC_BITMAP_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC {
        return E_INVALIDARG;
    }
    {
        let guard = scaler
            .scaled
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_some() {
            return WINCODEC_ERR_WRONGSTATE;
        }
    }
    let (src_img, src_dx, src_dy) = if let Some(src_obj) = unsafe { valid_wic_obj(p_source.cast()) }
    {
        match image_and_dpi_of_source(src_obj) {
            Ok(res) => res,
            Err(hr) => return hr,
        }
    } else {
        match unsafe { read_bitmap_source(p_source) } {
            Ok(img) => (img, 96.0, 96.0),
            Err(hr) => return hr,
        }
    };
    let scaled = match src_img.scale(ui_width, ui_height, mode) {
        Ok(img) => img,
        Err(hr) => return hr,
    };
    let mut guard = scaler
        .scaled
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.is_some() {
        return WINCODEC_ERR_WRONGSTATE;
    }
    *guard = Some((scaled, src_dx, src_dy));
    S_OK
}

unsafe extern "win64" fn wic_clipper_initialize(
    this: *mut WicComObject,
    p_source: *mut c_void,
    prc: *const WicRect,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::BitmapClipper(clipper) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if !is_valid_guest_ptr(p_source) {
        return E_INVALIDARG;
    }
    if !is_valid_guest_ptr(prc) {
        return E_INVALIDARG;
    }
    {
        let guard = clipper
            .clipped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_some() {
            return WINCODEC_ERR_WRONGSTATE;
        }
    }
    let rect = unsafe { ptr::read_unaligned(prc) };
    let (src_img, src_dx, src_dy) = if let Some(src_obj) = unsafe { valid_wic_obj(p_source.cast()) }
    {
        match image_and_dpi_of_source(src_obj) {
            Ok(res) => res,
            Err(hr) => return hr,
        }
    } else {
        match unsafe { read_bitmap_source(p_source) } {
            Ok(img) => (img, 96.0, 96.0),
            Err(hr) => return hr,
        }
    };
    let clipped = match src_img.clip(rect) {
        Ok(img) => img,
        Err(hr) => return hr,
    };
    let mut guard = clipper
        .clipped
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.is_some() {
        return WINCODEC_ERR_WRONGSTATE;
    }
    *guard = Some((clipped, src_dx, src_dy));
    S_OK
}

unsafe extern "win64" fn wic_flip_rotator_initialize(
    this: *mut WicComObject,
    p_source: *mut c_void,
    options: u32,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::BitmapFlipRotator(fr) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if !is_valid_guest_ptr(p_source) {
        return E_INVALIDARG;
    }
    if (options & !WIC_BITMAP_TRANSFORM_VALID_MASK) != 0 {
        return E_INVALIDARG;
    }
    {
        let guard = fr
            .transformed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_some() {
            return WINCODEC_ERR_WRONGSTATE;
        }
    }
    let (src_img, src_dx, src_dy) = if let Some(src_obj) = unsafe { valid_wic_obj(p_source.cast()) }
    {
        match image_and_dpi_of_source(src_obj) {
            Ok(res) => res,
            Err(hr) => return hr,
        }
    } else {
        match unsafe { read_bitmap_source(p_source) } {
            Ok(img) => (img, 96.0, 96.0),
            Err(hr) => return hr,
        }
    };
    let transformed = match src_img.flip_rotate(options) {
        Ok(img) => img,
        Err(hr) => return hr,
    };
    let mut guard = fr
        .transformed
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.is_some() {
        return WINCODEC_ERR_WRONGSTATE;
    }
    *guard = Some((transformed, src_dx, src_dy));
    S_OK
}

unsafe extern "win64" fn wic_bitmap_lock(
    this: *mut WicComObject,
    prc: *const WicRect,
    flags: u32,
    pp_lock: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_lock) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Bitmap(bmp) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let valid_flags = WIC_BITMAP_LOCK_READ | WIC_BITMAP_LOCK_WRITE;
    if flags == 0 || (flags & !valid_flags) != 0 {
        return E_INVALIDARG;
    }
    let is_write = (flags & WIC_BITMAP_LOCK_WRITE) != 0;
    let (x, y, width, height, format, stride, staging) = {
        let mut inner = bmp
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if is_write {
            if inner.active_write_locks > 0 || inner.active_read_locks > 0 {
                return WINCODEC_ERR_ALREADYLOCKED;
            }
        } else if inner.active_write_locks > 0 {
            return WINCODEC_ERR_ALREADYLOCKED;
        }
        let img = &inner.image;
        let img_w = img.width();
        let img_h = img.height();
        let img_fmt = img.format();
        let (rx, ry, rw, rh) = if prc.is_null() {
            (0u32, 0u32, img_w, img_h)
        } else if !is_valid_guest_ptr(prc) {
            return E_INVALIDARG;
        } else {
            let rect = unsafe { ptr::read_unaligned(prc) };
            if rect.x < 0 || rect.y < 0 || rect.width <= 0 || rect.height <= 0 {
                return E_INVALIDARG;
            }
            let x = rect.x as u32;
            let y = rect.y as u32;
            let w = rect.width as u32;
            let h = rect.height as u32;
            let Some(right) = x.checked_add(w) else {
                return E_INVALIDARG;
            };
            let Some(bottom) = y.checked_add(h) else {
                return E_INVALIDARG;
            };
            if right > img_w || bottom > img_h {
                return E_INVALIDARG;
            }
            (x, y, w, h)
        };
        let bpp = img_fmt.bytes_per_pixel();
        let Some(lock_stride_usize) = (rw as usize).checked_mul(bpp) else {
            return E_INVALIDARG;
        };
        let Ok(lock_stride) = u32::try_from(lock_stride_usize) else {
            return E_INVALIDARG;
        };
        let Some(total_bytes) = lock_stride_usize.checked_mul(rh as usize) else {
            return E_INVALIDARG;
        };
        if total_bytes > WIC_MAX_DECODED_BYTES {
            return E_OUTOFMEMORY;
        }
        let mut buf = vec![0u8; total_bytes];
        let src_pixels: &[u8] = match img {
            WicBuffer::Base(b) => &b.pixels,
            WicBuffer::HighDepth(h) => &h.pixels,
        };
        let src_stride = (img_w as usize).saturating_mul(bpp);
        for row in 0..(rh as usize) {
            let src_off = ((ry as usize) + row) * src_stride + (rx as usize) * bpp;
            let dst_off = row * lock_stride_usize;
            if src_off + lock_stride_usize <= src_pixels.len() {
                buf[dst_off..dst_off + lock_stride_usize]
                    .copy_from_slice(&src_pixels[src_off..src_off + lock_stride_usize]);
            }
        }
        if is_write {
            inner.active_write_locks = inner.active_write_locks.saturating_add(1);
        } else {
            inner.active_read_locks = inner.active_read_locks.saturating_add(1);
        }
        (rx, ry, rw, rh, img_fmt, lock_stride, buf)
    };
    let lock_state = Arc::new(WicBitmapLockState {
        parent: Arc::clone(bmp),
        x,
        y,
        width,
        height,
        stride,
        format,
        flags,
        staging: Mutex::new(staging),
    });
    let lock_obj = alloc_wic_com(WicPayload::BitmapLock(lock_state), obj.tracker.as_ref());
    unsafe { ptr::write_unaligned(pp_lock, lock_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_bitmap_lock_get_size(
    this: *mut WicComObject,
    pui_width: *mut u32,
    pui_height: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pui_width) || !is_valid_guest_mut_ptr(pui_height) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::BitmapLock(lock) = &obj.payload else {
        return E_NOINTERFACE;
    };
    unsafe {
        ptr::write_unaligned(pui_width, lock.width);
        ptr::write_unaligned(pui_height, lock.height);
    }
    S_OK
}

unsafe extern "win64" fn wic_bitmap_lock_get_stride(
    this: *mut WicComObject,
    pcb_stride: *mut u32,
) -> i32 {
    if !is_valid_guest_mut_ptr(pcb_stride) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::BitmapLock(lock) = &obj.payload else {
        return E_NOINTERFACE;
    };
    unsafe { ptr::write_unaligned(pcb_stride, lock.stride) };
    S_OK
}

unsafe extern "win64" fn wic_bitmap_lock_get_data_pointer(
    this: *mut WicComObject,
    pcb_buffer_size: *mut u32,
    ppb_data: *mut *mut u8,
) -> i32 {
    if !is_valid_guest_mut_ptr(pcb_buffer_size) || !is_valid_guest_mut_ptr(ppb_data) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::BitmapLock(lock) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let mut staging = lock
        .staging
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let len = u32::try_from(staging.len()).unwrap_or(u32::MAX);
    let ptr = staging.as_mut_ptr();
    unsafe {
        ptr::write_unaligned(pcb_buffer_size, len);
        ptr::write_unaligned(ppb_data, ptr);
    }
    S_OK
}

unsafe extern "win64" fn wic_bitmap_lock_get_pixel_format(
    this: *mut WicComObject,
    p_pixel_format: *mut Guid,
) -> i32 {
    if !is_valid_guest_mut_ptr(p_pixel_format) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::BitmapLock(lock) = &obj.payload else {
        return E_NOINTERFACE;
    };
    unsafe { ptr::write_unaligned(p_pixel_format, lock.format.to_guid()) };
    S_OK
}

unsafe extern "win64" fn wic_bitmap_set_palette(
    _this: *mut WicComObject,
    _p_pal: *mut c_void,
) -> i32 {
    E_NOTIMPL
}

unsafe extern "win64" fn wic_bitmap_set_resolution(
    this: *mut WicComObject,
    dpi_x: f64,
    dpi_y: f64,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Bitmap(bmp) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if !dpi_x.is_finite() || !dpi_y.is_finite() || dpi_x <= 0.0 || dpi_y <= 0.0 {
        return E_INVALIDARG;
    }
    let mut inner = bmp
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    inner.dpi_x = dpi_x;
    inner.dpi_y = dpi_y;
    S_OK
}

unsafe extern "win64" fn wic_frame_encode_set_resolution(
    this: *mut WicComObject,
    dpi_x: f64,
    dpi_y: f64,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::FrameEncode(frame_state) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if !dpi_x.is_finite() || !dpi_y.is_finite() || dpi_x <= 0.0 || dpi_y <= 0.0 {
        return E_INVALIDARG;
    }
    let inner = frame_state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !inner.initialized || inner.committed {
        return WINCODEC_ERR_WRONGSTATE;
    }
    S_OK
}

// ---- `IWICBitmapEncoder` & `IWICBitmapFrameEncode` Methods ----

unsafe extern "win64" fn wic_encoder_initialize(
    this: *mut WicComObject,
    p_istream: *mut c_void,
    _cache_option: u32,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Encoder(enc) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if !is_valid_guest_ptr(p_istream) {
        return E_INVALIDARG;
    }
    let mut inner = enc
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if inner.stream.is_some() || inner.committed {
        return WINCODEC_ERR_WRONGSTATE;
    }
    type FnAddRef = unsafe extern "win64" fn(*mut c_void) -> u32;
    let vtbl = unsafe { *p_istream.cast::<*const *const c_void>() };
    let Some(add_ref_ptr) = (unsafe { read_guest_vtable_slot(vtbl, 1) }) else {
        return E_INVALIDARG;
    };
    let add_ref: FnAddRef = unsafe { std::mem::transmute_copy(&add_ref_ptr) };
    let _ = unsafe { add_ref(p_istream) };
    inner.stream = Some(SendStreamPtr(p_istream));
    S_OK
}

unsafe extern "win64" fn wic_encoder_get_container_format(
    this: *mut WicComObject,
    p_guid: *mut Guid,
) -> i32 {
    if !is_valid_guest_mut_ptr(p_guid) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Encoder(enc) = &obj.payload else {
        return E_NOINTERFACE;
    };
    unsafe { ptr::write_unaligned(p_guid, enc.container) };
    S_OK
}

unsafe extern "win64" fn wic_encoder_set_color_contexts(
    _this: *mut WicComObject,
    _count: u32,
    _pp_ctx: *mut *mut c_void,
) -> i32 {
    E_NOTIMPL
}

unsafe extern "win64" fn wic_encoder_set_source_not_impl(
    _this: *mut WicComObject,
    _p_src: *mut c_void,
) -> i32 {
    E_NOTIMPL
}

unsafe extern "win64" fn wic_encoder_create_new_frame(
    this: *mut WicComObject,
    pp_frame_encode: *mut *mut c_void,
    pp_encoder_options: *mut *mut c_void,
) -> i32 {
    if is_valid_guest_mut_ptr(pp_encoder_options) {
        unsafe { ptr::write_unaligned(pp_encoder_options, ptr::null_mut()) };
    }
    if unsafe { init_out_ptr(pp_frame_encode) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Encoder(enc) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let mut inner = enc
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if inner.stream.is_none() || inner.committed || inner.frame.is_some() {
        return WINCODEC_ERR_WRONGSTATE;
    }
    let frame_inner = Arc::new(Mutex::new(FrameEncodeInner::default()));
    inner.frame = Some(Arc::clone(&frame_inner));
    let frame_state = Arc::new(WicFrameEncodeState {
        container: enc.container,
        inner: frame_inner,
    });
    let frame_obj = alloc_wic_com(WicPayload::FrameEncode(frame_state), Some(&enc.tracker));
    unsafe { ptr::write_unaligned(pp_frame_encode, frame_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_encoder_commit(this: *mut WicComObject) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Encoder(enc) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let (stream_ptr, frame_arc) = {
        let mut inner = enc
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(ref stm) = inner.stream else {
            return WINCODEC_ERR_WRONGSTATE;
        };
        if inner.committed || inner.committing {
            return WINCODEC_ERR_WRONGSTATE;
        }
        let Some(ref frame) = inner.frame else {
            return WINCODEC_ERR_FRAMEMISSING;
        };
        let stream_ptr = stm.0;
        let frame_arc = Arc::clone(frame);
        inner.committing = true;
        (stream_ptr, frame_arc)
    };

    let image = {
        let frame = frame_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !frame.committed || frame.width == 0 || frame.height == 0 {
            enc.inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .committing = false;
            return WINCODEC_ERR_WRONGSTATE;
        }
        let Some(format) = frame.format else {
            enc.inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .committing = false;
            return WINCODEC_ERR_WRONGSTATE;
        };
        DecodedImage {
            width: frame.width,
            height: frame.height,
            format,
            container: enc.container,
            pixels: frame.pixels.clone(),
        }
    };

    let encoded = match crate::wic_encode::encode_image_bytes(&enc.container, &image) {
        Ok(bytes) => bytes,
        Err(hr) => {
            enc.inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .committing = false;
            return hr;
        }
    };
    let write_res = unsafe { write_all_to_istream(stream_ptr, &encoded) };
    let mut inner = enc
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    inner.committing = false;
    inner.committed = true;
    match write_res {
        Ok(()) => S_OK,
        Err(hr) => hr,
    }
}

unsafe extern "win64" fn wic_frame_encode_initialize(
    this: *mut WicComObject,
    _p_encoder_options: *mut c_void,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::FrameEncode(frame_state) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let mut inner = frame_state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if inner.initialized || inner.committed {
        return WINCODEC_ERR_WRONGSTATE;
    }
    inner.initialized = true;
    S_OK
}

unsafe extern "win64" fn wic_frame_encode_set_size(
    this: *mut WicComObject,
    ui_width: u32,
    ui_height: u32,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::FrameEncode(frame_state) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if let Err(hr) = validate_image_dims(ui_width, ui_height, 4) {
        return hr;
    }
    let mut inner = frame_state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !inner.initialized || inner.committed || inner.lines_written > 0 {
        return WINCODEC_ERR_WRONGSTATE;
    }
    inner.width = ui_width;
    inner.height = ui_height;
    S_OK
}

unsafe extern "win64" fn wic_frame_encode_set_pixel_format(
    this: *mut WicComObject,
    p_pixel_format: *mut Guid,
) -> i32 {
    if !is_valid_guest_mut_ptr(p_pixel_format) {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::FrameEncode(frame_state) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let Some(req_guid) = (unsafe { read_guid_unaligned(p_pixel_format) }) else {
        return E_INVALIDARG;
    };
    let mut inner = frame_state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !inner.initialized || inner.committed || inner.lines_written > 0 {
        return WINCODEC_ERR_WRONGSTATE;
    }
    let chosen = WicPixelFormat::from_guid(&req_guid).unwrap_or_else(|| {
        if frame_state.container == GUID_CONTAINER_FORMAT_BMP {
            WicPixelFormat::Bgra32
        } else {
            WicPixelFormat::Rgba32
        }
    });
    inner.format = Some(chosen);
    unsafe { ptr::write_unaligned(p_pixel_format, chosen.to_guid()) };
    S_OK
}

unsafe extern "win64" fn wic_frame_encode_write_pixels(
    this: *mut WicComObject,
    line_count: u32,
    cb_stride: u32,
    cb_buffer_size: u32,
    pb_pixels: *const u8,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::FrameEncode(frame_state) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let mut inner = frame_state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !inner.initialized || inner.committed || inner.width == 0 || inner.height == 0 {
        return WINCODEC_ERR_WRONGSTATE;
    }
    if line_count == 0 {
        return S_OK;
    }
    if !is_valid_guest_ptr(pb_pixels) {
        return E_POINTER;
    }
    let fmt = inner.format.unwrap_or_else(|| {
        if frame_state.container == GUID_CONTAINER_FORMAT_BMP {
            WicPixelFormat::Bgra32
        } else {
            WicPixelFormat::Rgba32
        }
    });
    let bpp = fmt.bytes_per_pixel();
    let row_bytes = (inner.width as usize) * bpp;
    let src_stride = cb_stride as usize;
    if src_stride < row_bytes {
        return E_INVALIDARG;
    }
    if inner
        .lines_written
        .checked_add(line_count)
        .map_or(true, |next| next > inner.height)
    {
        return E_INVALIDARG;
    }
    let min_src = (line_count as usize - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(row_bytes));
    if min_src.map_or(true, |req| (cb_buffer_size as usize) < req) {
        return WINCODEC_ERR_INSUFFICIENTBUFFER;
    }

    let total_bytes = match validate_image_dims(inner.width, inner.height, bpp) {
        Ok(b) => b,
        Err(hr) => return hr,
    };
    inner.format = Some(fmt);
    if inner.pixels.len() != total_bytes {
        inner.pixels.resize(total_bytes, 0);
    }
    let src_slice = unsafe { std::slice::from_raw_parts(pb_pixels, cb_buffer_size as usize) };
    let base_line = inner.lines_written as usize;
    for row in 0..(line_count as usize) {
        let src_off = row * src_stride;
        let dst_off = (base_line + row) * row_bytes;
        inner.pixels[dst_off..dst_off + row_bytes]
            .copy_from_slice(&src_slice[src_off..src_off + row_bytes]);
    }
    inner.lines_written += line_count;
    S_OK
}

unsafe extern "win64" fn wic_frame_encode_write_source(
    this: *mut WicComObject,
    p_bitmap_source: *mut c_void,
    prc: *const WicRect,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::FrameEncode(frame_state) = &obj.payload else {
        return E_NOINTERFACE;
    };
    {
        let inner = frame_state
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !inner.initialized || inner.committed || inner.lines_written > 0 {
            return WINCODEC_ERR_WRONGSTATE;
        }
    }

    let mut src_img = match unsafe { read_bitmap_source(p_bitmap_source) } {
        Ok(img) => img,
        Err(hr) => return hr,
    };
    if !prc.is_null() {
        if !is_valid_guest_ptr(prc) {
            return E_INVALIDARG;
        }
        let rect = unsafe { ptr::read_unaligned(prc) };
        src_img = match src_img.clip(rect) {
            Ok(img) => img,
            Err(hr) => return hr,
        };
    }

    let mut inner = frame_state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !inner.initialized || inner.committed || inner.lines_written > 0 {
        return WINCODEC_ERR_WRONGSTATE;
    }
    let (target_w, target_h) = if inner.width == 0 && inner.height == 0 {
        (src_img.width(), src_img.height())
    } else if inner.width != src_img.width() || inner.height != src_img.height() {
        return E_INVALIDARG;
    } else {
        (inner.width, inner.height)
    };
    let converted = match inner.format {
        Some(target_fmt) => src_img.to_decoded_image(target_fmt),
        None => src_img.into_decoded_image(),
    };
    let converted = match converted {
        Ok(img) => img,
        Err(hr) => return hr,
    };
    inner.width = target_w;
    inner.height = target_h;
    inner.format = Some(converted.format);
    inner.pixels = converted.pixels;
    inner.lines_written = inner.height;
    S_OK
}

unsafe extern "win64" fn wic_frame_encode_commit(this: *mut WicComObject) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::FrameEncode(frame_state) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let mut inner = frame_state
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !inner.initialized
        || inner.committed
        || inner.width == 0
        || inner.height == 0
        || inner.lines_written != inner.height
        || inner.format.is_none()
    {
        return WINCODEC_ERR_WRONGSTATE;
    }
    inner.committed = true;
    S_OK
}

// ---- COM Vtables ----

fn stream_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 18]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            wic_query_interface as *const () as usize, // 0 QueryInterface
            wic_add_ref as *const () as usize,         // 1 AddRef
            wic_release as *const () as usize,         // 2 Release
            wic_stream_read as *const () as usize,     // 3 ISequentialStream::Read
            wic_stream_write as *const () as usize,    // 4 ISequentialStream::Write
            wic_stream_seek as *const () as usize,     // 5 IStream::Seek
            wic_stream_set_size as *const () as usize, // 6 IStream::SetSize
            wic_stream_copy_to as *const () as usize,  // 7 IStream::CopyTo
            wic_stream_commit as *const () as usize,   // 8 IStream::Commit
            wic_stream_revert as *const () as usize,   // 9 IStream::Revert
            wic_stream_lock_stub as *const () as usize, // 10 IStream::LockRegion
            wic_stream_lock_stub as *const () as usize, // 11 IStream::UnlockRegion
            wic_stream_stat as *const () as usize,     // 12 IStream::Stat
            wic_stream_clone as *const () as usize,    // 13 IStream::Clone
            wic_stream_init_from_istream as *const () as usize, // 14 InitializeFromIStream
            wic_stream_init_from_filename as *const () as usize, // 15 InitializeFromFilename
            wic_stream_init_from_memory as *const () as usize, // 16 InitializeFromMemory
            wic_stream_init_from_istream_region as *const () as usize, // 17 InitializeFromIStreamRegion
        ]
    });
    table.as_ptr().cast()
}

unsafe extern "win64" fn wic_factory_create_stream(
    this: *mut WicComObject,
    pp_stream: *mut *mut c_void,
) -> i32 {
    if unsafe { init_out_ptr(pp_stream) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Factory(fac) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let state = Arc::new(WicStreamState {
        vfs: fac.vfs.clone(),
        inner: Mutex::new(WicStreamInner {
            data: Vec::new(),
            pos: 0,
            initialized: false,
            write_path: None,
            dirty: false,
        }),
    });
    let stream_obj = alloc_wic_com(WicPayload::Stream(state), obj.tracker.as_ref());
    unsafe { ptr::write_unaligned(pp_stream, stream_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_stream_read(
    this: *mut WicComObject,
    pv: *mut u8,
    cb: u32,
    pcb_read: *mut u32,
) -> i32 {
    if is_valid_guest_mut_ptr(pcb_read) {
        unsafe { ptr::write_unaligned(pcb_read, 0) };
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Stream(st) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if cb > 0 && !is_valid_guest_mut_ptr(pv) {
        return E_POINTER;
    }
    let mut inner = st
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !inner.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    let avail = inner.data.len().saturating_sub(inner.pos);
    let to_read = (cb as usize).min(avail);
    if to_read > 0 {
        unsafe { ptr::copy_nonoverlapping(inner.data.as_ptr().add(inner.pos), pv, to_read) };
        inner.pos += to_read;
    }
    if is_valid_guest_mut_ptr(pcb_read) {
        unsafe { ptr::write_unaligned(pcb_read, to_read as u32) };
    }
    if to_read < cb as usize {
        S_FALSE
    } else {
        S_OK
    }
}

unsafe extern "win64" fn wic_stream_write(
    this: *mut WicComObject,
    pv: *const u8,
    cb: u32,
    pcb_written: *mut u32,
) -> i32 {
    if is_valid_guest_mut_ptr(pcb_written) {
        unsafe { ptr::write_unaligned(pcb_written, 0) };
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Stream(st) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if cb > 0 && !is_valid_guest_ptr(pv) {
        return E_POINTER;
    }
    let mut inner = st
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !inner.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    if cb == 0 {
        return S_OK;
    }
    let end = match inner.pos.checked_add(cb as usize) {
        Some(e) if e <= WIC_MAX_INPUT_BYTES => e,
        _ => return E_OUTOFMEMORY,
    };
    if end > inner.data.len() {
        inner.data.resize(end, 0);
    }
    let src = unsafe { std::slice::from_raw_parts(pv, cb as usize) };
    let pos = inner.pos;
    inner.data[pos..end].copy_from_slice(src);
    inner.pos = end;
    inner.dirty = true;
    if is_valid_guest_mut_ptr(pcb_written) {
        unsafe { ptr::write_unaligned(pcb_written, cb) };
    }
    S_OK
}

unsafe extern "win64" fn wic_stream_seek(
    this: *mut WicComObject,
    dlib_move: i64,
    dw_origin: u32,
    plib_new_position: *mut u64,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Stream(st) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let mut inner = st
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !inner.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    let base: i128 = match dw_origin {
        0 => 0,                        // STREAM_SEEK_SET
        1 => inner.pos as i128,        // STREAM_SEEK_CUR
        2 => inner.data.len() as i128, // STREAM_SEEK_END
        _ => return E_INVALIDARG,
    };
    let next = base + i128::from(dlib_move);
    if next < 0 || next > WIC_MAX_INPUT_BYTES as i128 {
        return E_INVALIDARG;
    }
    inner.pos = next as usize;
    if is_valid_guest_mut_ptr(plib_new_position) {
        unsafe { ptr::write_unaligned(plib_new_position, inner.pos as u64) };
    }
    S_OK
}

unsafe extern "win64" fn wic_stream_set_size(this: *mut WicComObject, lib_new_size: u64) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Stream(st) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if lib_new_size > WIC_MAX_INPUT_BYTES as u64 {
        return E_OUTOFMEMORY;
    }
    let mut inner = st
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !inner.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    inner.data.resize(lib_new_size as usize, 0);
    if inner.pos > inner.data.len() {
        inner.pos = inner.data.len();
    }
    inner.dirty = true;
    S_OK
}

unsafe extern "win64" fn wic_stream_copy_to(
    this: *mut WicComObject,
    pstm: *mut c_void,
    cb: u64,
    pcb_read: *mut u64,
    pcb_written: *mut u64,
) -> i32 {
    if is_valid_guest_mut_ptr(pcb_read) {
        unsafe { ptr::write_unaligned(pcb_read, 0) };
    }
    if is_valid_guest_mut_ptr(pcb_written) {
        unsafe { ptr::write_unaligned(pcb_written, 0) };
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Stream(st) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if !is_valid_guest_ptr(pstm) {
        return E_POINTER;
    }
    let slice = {
        let mut inner = st
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !inner.initialized {
            return WINCODEC_ERR_WRONGSTATE;
        }
        let avail = inner.data.len().saturating_sub(inner.pos);
        let n = (cb.min(avail as u64)) as usize;
        let out = inner.data[inner.pos..inner.pos + n].to_vec();
        inner.pos += n;
        out
    };
    if let Err(hr) = unsafe { write_all_to_istream(pstm, &slice) } {
        return hr;
    }
    if is_valid_guest_mut_ptr(pcb_read) {
        unsafe { ptr::write_unaligned(pcb_read, slice.len() as u64) };
    }
    if is_valid_guest_mut_ptr(pcb_written) {
        unsafe { ptr::write_unaligned(pcb_written, slice.len() as u64) };
    }
    S_OK
}

unsafe extern "win64" fn wic_stream_commit(this: *mut WicComObject, _flags: u32) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Stream(st) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let mut inner = st
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match flush_wic_stream(&mut inner) {
        Ok(()) => S_OK,
        Err(hr) => hr,
    }
}

unsafe extern "win64" fn wic_stream_revert(_this: *mut WicComObject) -> i32 {
    S_OK
}

unsafe extern "win64" fn wic_stream_lock_stub(
    _this: *mut WicComObject,
    _offset: u64,
    _cb: u64,
    _lock_type: u32,
) -> i32 {
    S_OK
}

unsafe extern "win64" fn wic_stream_stat(
    this: *mut WicComObject,
    pstatstg: *mut u8,
    _grf_stat_flag: u32,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Stream(st) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if !is_valid_guest_mut_ptr(pstatstg) {
        return E_POINTER;
    }
    let inner = st
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !inner.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    // STATSTG x64 is 80 bytes: type @ 8 (STGTY_STREAM=2), cbSize @ 16 (u64).
    unsafe {
        ptr::write_bytes(pstatstg, 0, 80);
        ptr::write_unaligned(pstatstg.add(8).cast::<u32>(), 2);
        ptr::write_unaligned(pstatstg.add(16).cast::<u64>(), inner.data.len() as u64);
    }
    S_OK
}

unsafe extern "win64" fn wic_stream_clone(this: *mut WicComObject, ppstm: *mut *mut c_void) -> i32 {
    if unsafe { init_out_ptr(ppstm) }.is_err() {
        return E_POINTER;
    }
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Stream(st) = &obj.payload else {
        return E_NOINTERFACE;
    };
    let inner = st
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let cloned = Arc::new(WicStreamState {
        vfs: st.vfs.clone(),
        inner: Mutex::new(WicStreamInner {
            data: inner.data.clone(),
            pos: inner.pos,
            initialized: inner.initialized,
            write_path: None,
            dirty: false,
        }),
    });
    let out_obj = alloc_wic_com(WicPayload::Stream(cloned), obj.tracker.as_ref());
    unsafe { ptr::write_unaligned(ppstm, out_obj.cast()) };
    S_OK
}

unsafe extern "win64" fn wic_stream_init_from_istream(
    this: *mut WicComObject,
    p_istream: *mut c_void,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Stream(st) = &obj.payload else {
        return E_NOINTERFACE;
    };
    {
        let inner = st
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.initialized {
            return WINCODEC_ERR_WRONGSTATE;
        }
    }
    let data = match unsafe { read_all_from_istream(p_istream) } {
        Ok(d) => d,
        Err(hr) => return hr,
    };
    let mut inner = st
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if inner.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    inner.data = data;
    inner.pos = 0;
    inner.initialized = true;
    inner.write_path = None;
    inner.dirty = false;
    S_OK
}

unsafe extern "win64" fn wic_stream_init_from_filename(
    this: *mut WicComObject,
    wz_filename: *const u16,
    dw_desired_access: u32,
) -> i32 {
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const GENERIC_READ: u32 = 0x8000_0000;

    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Stream(st) = &obj.payload else {
        return E_NOINTERFACE;
    };
    {
        let inner = st
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.initialized {
            return WINCODEC_ERR_WRONGSTATE;
        }
    }
    let Some(path) = (unsafe { read_wstr_bounded(wz_filename, 4096) }) else {
        return E_INVALIDARG;
    };
    if path.is_empty() {
        return E_INVALIDARG;
    }
    let Some(vfs) = st.vfs.as_deref() else {
        return HRESULT_ACCESS_DENIED;
    };
    let host_path = match vfs.resolve_guest_path(&path) {
        Ok((_, p)) => p,
        Err(err) => {
            return if err.kind() == ErrorKind::PolicyViolation {
                HRESULT_ACCESS_DENIED
            } else {
                HRESULT_FILE_NOT_FOUND
            };
        }
    };
    let wants_write = (dw_desired_access & GENERIC_WRITE) != 0;
    let wants_read = (dw_desired_access & GENERIC_READ) != 0;
    if wants_write {
        if let Some(parent) = host_path.parent() {
            if !parent.as_os_str().is_empty() && !parent.is_dir() {
                return HRESULT_FILE_NOT_FOUND;
            }
        }
        let data = if wants_read {
            match read_file_bounded(&host_path, WIC_MAX_INPUT_BYTES) {
                Ok(d) => d,
                Err(E_OUTOFMEMORY) => return E_OUTOFMEMORY,
                Err(_) => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let mut inner = st
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.initialized {
            return WINCODEC_ERR_WRONGSTATE;
        }
        inner.data = data;
        inner.pos = 0;
        inner.initialized = true;
        inner.write_path = Some(host_path);
        inner.dirty = false;
        return S_OK;
    }
    let data = match read_file_bounded(&host_path, WIC_MAX_INPUT_BYTES) {
        Ok(d) => d,
        Err(hr) => return hr,
    };
    let mut inner = st
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if inner.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    inner.data = data;
    inner.pos = 0;
    inner.initialized = true;
    inner.write_path = None;
    inner.dirty = false;
    S_OK
}

unsafe extern "win64" fn wic_stream_init_from_memory(
    this: *mut WicComObject,
    pb_buffer: *const u8,
    cb_buffer_size: u32,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Stream(st) = &obj.payload else {
        return E_NOINTERFACE;
    };
    if cb_buffer_size as usize > WIC_MAX_INPUT_BYTES {
        return E_OUTOFMEMORY;
    }
    if cb_buffer_size > 0 && !is_valid_guest_ptr(pb_buffer) {
        return E_INVALIDARG;
    }
    {
        let inner = st
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.initialized {
            return WINCODEC_ERR_WRONGSTATE;
        }
    }
    let data = if cb_buffer_size == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(pb_buffer, cb_buffer_size as usize) }.to_vec()
    };
    let mut inner = st
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if inner.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    inner.data = data;
    inner.pos = 0;
    inner.initialized = true;
    inner.write_path = None;
    inner.dirty = false;
    S_OK
}

unsafe extern "win64" fn wic_stream_init_from_istream_region(
    this: *mut WicComObject,
    p_istream: *mut c_void,
    ul_offset: u64,
    ul_max_size: u64,
) -> i32 {
    let Some(obj) = (unsafe { valid_wic_obj(this) }) else {
        return E_INVALIDARG;
    };
    let WicPayload::Stream(st) = &obj.payload else {
        return E_NOINTERFACE;
    };
    {
        let inner = st
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.initialized {
            return WINCODEC_ERR_WRONGSTATE;
        }
    }
    let all = match unsafe { read_all_from_istream(p_istream) } {
        Ok(d) => d,
        Err(hr) => return hr,
    };
    let start = ul_offset.min(all.len() as u64) as usize;
    let end = start
        .saturating_add(ul_max_size.min(all.len() as u64) as usize)
        .min(all.len());
    let mut inner = st
        .inner
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if inner.initialized {
        return WINCODEC_ERR_WRONGSTATE;
    }
    inner.data = all[start..end].to_vec();
    inner.pos = 0;
    inner.initialized = true;
    inner.write_path = None;
    inner.dirty = false;
    S_OK
}

fn factory_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 29]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            wic_query_interface as *const () as usize, // 0
            wic_add_ref as *const () as usize,         // 1
            wic_release as *const () as usize,         // 2
            wic_factory_create_decoder_from_filename as *const () as usize, // 3
            wic_factory_create_decoder_from_stream as *const () as usize, // 4
            wic_factory_create_decoder_from_file_handle as *const () as usize, // 5 CreateDecoderFromFileHandle
            wic_factory_not_impl_2 as *const () as usize, // 6 CreateComponentInfo
            wic_factory_create_decoder as *const () as usize, // 7 CreateDecoder
            wic_factory_create_encoder as *const () as usize, // 8 CreateEncoder
            wic_factory_not_impl_1 as *const () as usize, // 9 CreatePalette
            wic_factory_create_format_converter as *const () as usize, // 10
            wic_factory_create_bitmap_scaler as *const () as usize, // 11 CreateBitmapScaler
            wic_factory_create_bitmap_clipper as *const () as usize, // 12 CreateBitmapClipper
            wic_factory_create_bitmap_flip_rotator as *const () as usize, // 13 CreateBitmapFlipRotator
            wic_factory_create_stream as *const () as usize,              // 14 CreateStream
            wic_factory_not_impl_1 as *const () as usize,                 // 15 CreateColorContext
            wic_factory_not_impl_1 as *const () as usize, // 16 CreateColorTransformer
            wic_factory_create_bitmap as *const () as usize, // 17 CreateBitmap
            wic_factory_not_impl_3 as *const () as usize, // 18 CreateBitmapFromSource
            wic_factory_create_bitmap_rect_not_impl as *const () as usize, // 19 CreateBitmapFromSourceRect
            wic_factory_create_bitmap_from_memory as *const () as usize,   // 20
            wic_factory_not_impl_4 as *const () as usize, // 21 CreateBitmapFromHBITMAP
            wic_factory_not_impl_2 as *const () as usize, // 22 CreateBitmapFromHICON
            wic_factory_not_impl_3 as *const () as usize, // 23 CreateComponentEnumerator
            wic_factory_not_impl_2 as *const () as usize, // 24 CreateFastMetadataEncoderFromDecoder
            wic_factory_not_impl_2 as *const () as usize, // 25 CreateFastMetadataEncoderFromFrameDecode
            wic_factory_not_impl_3 as *const () as usize, // 26 CreateQueryWriter
            wic_factory_not_impl_3 as *const () as usize, // 27 CreateQueryWriterFromReader
            wic_factory_not_impl_3 as *const () as usize, // 28 IWICImagingFactory2::CreateImageEncoder
        ]
    });
    table.as_ptr().cast()
}

fn decoder_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 14]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            wic_query_interface as *const () as usize,              // 0
            wic_add_ref as *const () as usize,                      // 1
            wic_release as *const () as usize,                      // 2
            wic_decoder_query_capability as *const () as usize,     // 3
            wic_decoder_initialize as *const () as usize,           // 4
            wic_decoder_get_container_format as *const () as usize, // 5
            wic_factory_not_impl_1 as *const () as usize,           // 6 GetDecoderInfo
            wic_decoder_copy_palette as *const () as usize,         // 7
            wic_factory_not_impl_1 as *const () as usize,           // 8 GetMetadataQueryReader
            wic_decoder_get_thumbnail as *const () as usize,        // 9 GetPreview
            wic_decoder_get_color_contexts as *const () as usize,   // 10
            wic_decoder_get_thumbnail as *const () as usize,        // 11 GetThumbnail
            wic_decoder_get_frame_count as *const () as usize,      // 12
            wic_decoder_get_frame as *const () as usize,            // 13
        ]
    });
    table.as_ptr().cast()
}

fn frame_decode_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 11]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            wic_query_interface as *const () as usize,            // 0
            wic_add_ref as *const () as usize,                    // 1
            wic_release as *const () as usize,                    // 2
            wic_source_get_size as *const () as usize,            // 3
            wic_source_get_pixel_format as *const () as usize,    // 4
            wic_source_get_resolution as *const () as usize,      // 5
            wic_decoder_copy_palette as *const () as usize,       // 6
            wic_source_copy_pixels as *const () as usize,         // 7
            wic_factory_not_impl_1 as *const () as usize,         // 8 GetMetadataQueryReader
            wic_decoder_get_color_contexts as *const () as usize, // 9
            wic_decoder_get_thumbnail as *const () as usize,      // 10
        ]
    });
    table.as_ptr().cast()
}

fn bitmap_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 11]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            wic_query_interface as *const () as usize,         // 0
            wic_add_ref as *const () as usize,                 // 1
            wic_release as *const () as usize,                 // 2
            wic_source_get_size as *const () as usize,         // 3
            wic_source_get_pixel_format as *const () as usize, // 4
            wic_source_get_resolution as *const () as usize,   // 5
            wic_decoder_copy_palette as *const () as usize,    // 6
            wic_source_copy_pixels as *const () as usize,      // 7
            wic_bitmap_lock as *const () as usize,             // 8 Lock
            wic_bitmap_set_palette as *const () as usize,      // 9 SetPalette
            wic_bitmap_set_resolution as *const () as usize,   // 10 SetResolution
        ]
    });
    table.as_ptr().cast()
}

fn bitmap_lock_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 7]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            wic_query_interface as *const () as usize,              // 0
            wic_add_ref as *const () as usize,                      // 1
            wic_release as *const () as usize,                      // 2
            wic_bitmap_lock_get_size as *const () as usize,         // 3 GetSize
            wic_bitmap_lock_get_stride as *const () as usize,       // 4 GetStride
            wic_bitmap_lock_get_data_pointer as *const () as usize, // 5 GetDataPointer
            wic_bitmap_lock_get_pixel_format as *const () as usize, // 6 GetPixelFormat
        ]
    });
    table.as_ptr().cast()
}

fn converter_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 10]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            wic_query_interface as *const () as usize,         // 0
            wic_add_ref as *const () as usize,                 // 1
            wic_release as *const () as usize,                 // 2
            wic_source_get_size as *const () as usize,         // 3
            wic_source_get_pixel_format as *const () as usize, // 4
            wic_source_get_resolution as *const () as usize,   // 5
            wic_decoder_copy_palette as *const () as usize,    // 6
            wic_source_copy_pixels as *const () as usize,      // 7
            wic_converter_initialize as *const () as usize,    // 8
            wic_converter_can_convert as *const () as usize,   // 9
        ]
    });
    table.as_ptr().cast()
}

fn scaler_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 9]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            wic_query_interface as *const () as usize,         // 0
            wic_add_ref as *const () as usize,                 // 1
            wic_release as *const () as usize,                 // 2
            wic_source_get_size as *const () as usize,         // 3
            wic_source_get_pixel_format as *const () as usize, // 4
            wic_source_get_resolution as *const () as usize,   // 5
            wic_decoder_copy_palette as *const () as usize,    // 6
            wic_source_copy_pixels as *const () as usize,      // 7
            wic_scaler_initialize as *const () as usize,       // 8
        ]
    });
    table.as_ptr().cast()
}

fn clipper_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 9]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            wic_query_interface as *const () as usize,         // 0
            wic_add_ref as *const () as usize,                 // 1
            wic_release as *const () as usize,                 // 2
            wic_source_get_size as *const () as usize,         // 3
            wic_source_get_pixel_format as *const () as usize, // 4
            wic_source_get_resolution as *const () as usize,   // 5
            wic_decoder_copy_palette as *const () as usize,    // 6
            wic_source_copy_pixels as *const () as usize,      // 7
            wic_clipper_initialize as *const () as usize,      // 8
        ]
    });
    table.as_ptr().cast()
}

fn flip_rotator_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 9]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            wic_query_interface as *const () as usize,         // 0
            wic_add_ref as *const () as usize,                 // 1
            wic_release as *const () as usize,                 // 2
            wic_source_get_size as *const () as usize,         // 3
            wic_source_get_pixel_format as *const () as usize, // 4
            wic_source_get_resolution as *const () as usize,   // 5
            wic_decoder_copy_palette as *const () as usize,    // 6
            wic_source_copy_pixels as *const () as usize,      // 7
            wic_flip_rotator_initialize as *const () as usize, // 8
        ]
    });
    table.as_ptr().cast()
}

fn encoder_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 13]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            wic_query_interface as *const () as usize,              // 0
            wic_add_ref as *const () as usize,                      // 1
            wic_release as *const () as usize,                      // 2
            wic_encoder_initialize as *const () as usize,           // 3 Initialize
            wic_encoder_get_container_format as *const () as usize, // 4 GetContainerFormat
            wic_factory_not_impl_1 as *const () as usize,           // 5 GetEncoderInfo
            wic_encoder_set_color_contexts as *const () as usize,   // 6 SetColorContexts
            wic_bitmap_set_palette as *const () as usize,           // 7 SetPalette
            wic_encoder_set_source_not_impl as *const () as usize,  // 8 SetThumbnail
            wic_encoder_set_source_not_impl as *const () as usize,  // 9 SetPreview
            wic_encoder_create_new_frame as *const () as usize,     // 10 CreateNewFrame
            wic_encoder_commit as *const () as usize,               // 11 Commit
            wic_factory_not_impl_1 as *const () as usize,           // 12 GetMetadataQueryWriter
        ]
    });
    table.as_ptr().cast()
}

fn frame_encode_vtable() -> *const *const c_void {
    static VTABLE: OnceLock<[usize; 14]> = OnceLock::new();
    let table = VTABLE.get_or_init(|| {
        [
            wic_query_interface as *const () as usize,             // 0
            wic_add_ref as *const () as usize,                     // 1
            wic_release as *const () as usize,                     // 2
            wic_frame_encode_initialize as *const () as usize,     // 3 Initialize
            wic_frame_encode_set_size as *const () as usize,       // 4 SetSize
            wic_frame_encode_set_resolution as *const () as usize, // 5 SetResolution
            wic_frame_encode_set_pixel_format as *const () as usize, // 6 SetPixelFormat
            wic_encoder_set_color_contexts as *const () as usize,  // 7 SetColorContexts
            wic_bitmap_set_palette as *const () as usize,          // 8 SetPalette
            wic_encoder_set_source_not_impl as *const () as usize, // 9 SetThumbnail
            wic_frame_encode_write_pixels as *const () as usize,   // 10 WritePixels
            wic_frame_encode_write_source as *const () as usize,   // 11 WriteSource
            wic_frame_encode_commit as *const () as usize,         // 12 Commit
            wic_factory_not_impl_1 as *const () as usize,          // 13 GetMetadataQueryWriter
        ]
    });
    table.as_ptr().cast()
}

// ---- `CoCreateInstance` & `windowscodecs.dll` Win64 Exports ----

/// Routes `CoCreateInstance` for `CLSID_WICImagingFactory`, `CLSID_WICImagingFactory2`,
/// `CLSID_WICGifDecoder`, `CLSID_WICIcoDecoder`, `CLSID_WICTiffDecoder`, and
/// `CLSID_WICWebpDecoder`.
///
/// Returns `Some(hr)` when `clsid` matches a registered WIC CLSID, or `None` otherwise.
///
/// # Safety
/// When `ppv` is non-null and in guest address space, it must be writable.
pub unsafe fn try_co_create_wic_factory(
    clsid: &Guid,
    p_unk_outer: *mut c_void,
    riid: &Guid,
    ppv: *mut *mut c_void,
) -> Option<i32> {
    if *clsid == CLSID_WIC_GIF_DECODER
        || *clsid == CLSID_WIC_ICO_DECODER
        || *clsid == CLSID_WIC_TIFF_DECODER
        || *clsid == CLSID_WIC_WEBP_DECODER
    {
        if !is_valid_guest_mut_ptr(ppv) {
            return Some(E_POINTER);
        }
        unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
        if !p_unk_outer.is_null() {
            return Some(super::win64_os_ext::CLASS_E_NOAGGREGATION);
        }
        if *riid != IID_IUNKNOWN && *riid != IID_IWIC_BITMAP_DECODER {
            return Some(E_NOINTERFACE);
        }
        let (container, label) = if *clsid == CLSID_WIC_GIF_DECODER {
            (
                GUID_CONTAINER_FORMAT_GIF,
                "CoCreateInstance(CLSID_WICGifDecoder)",
            )
        } else if *clsid == CLSID_WIC_ICO_DECODER {
            (
                GUID_CONTAINER_FORMAT_ICO,
                "CoCreateInstance(CLSID_WICIcoDecoder)",
            )
        } else if *clsid == CLSID_WIC_TIFF_DECODER {
            (
                GUID_CONTAINER_FORMAT_TIFF,
                "CoCreateInstance(CLSID_WICTiffDecoder)",
            )
        } else {
            (
                GUID_CONTAINER_FORMAT_WEBP,
                "CoCreateInstance(CLSID_WICWebpDecoder)",
            )
        };
        let state = &default_os_ext().wic;
        state.record_call(label);
        let dec = Arc::new(WicDecoderState {
            container,
            expected_container: Some(container),
            initialized: AtomicBool::new(false),
            frames: Mutex::new(Vec::new()),
            tracker: Arc::clone(&state.tracker),
        });
        let dec_obj = alloc_wic_com(WicPayload::Decoder(dec), Some(&state.tracker));
        unsafe { ptr::write_unaligned(ppv, dec_obj.cast()) };
        return Some(S_OK);
    }
    if *clsid != CLSID_WIC_IMAGING_FACTORY && *clsid != CLSID_WIC_IMAGING_FACTORY2 {
        return None;
    }
    if !is_valid_guest_mut_ptr(ppv) {
        return Some(E_POINTER);
    }
    unsafe { ptr::write_unaligned(ppv, ptr::null_mut()) };
    if !p_unk_outer.is_null() {
        return Some(super::win64_os_ext::CLASS_E_NOAGGREGATION);
    }
    if *riid != IID_IUNKNOWN
        && *riid != IID_IWIC_IMAGING_FACTORY
        && *riid != IID_IWIC_IMAGING_FACTORY2
    {
        return Some(E_NOINTERFACE);
    }
    let state = &default_os_ext().wic;
    state.record_call("CoCreateInstance(CLSID_WICImagingFactory)");
    Some(unsafe { state.create_factory(ppv) })
}

/// `windowscodecs.dll!WICCreateImagingFactory_Proxy`.
///
/// # Safety
/// `pp_factory` must be a valid writable pointer.
pub unsafe extern "win64" fn hle_wic_create_imaging_factory_proxy(
    _sdk_version: u32,
    pp_factory: *mut *mut c_void,
) -> i32 {
    let state = &default_os_ext().wic;
    state.record_call("WICCreateImagingFactory_Proxy");
    unsafe { state.create_factory(pp_factory) }
}

/// `windowscodecs.dll!WICConvertBitmapSource`.
///
/// # Safety
/// `dst_format`, `p_src`, and `pp_dst` must be valid guest pointers.
pub unsafe extern "win64" fn hle_wic_convert_bitmap_source(
    dst_format: *const Guid,
    p_src: *mut c_void,
    pp_dst: *mut *mut c_void,
) -> i32 {
    let state = &default_os_ext().wic;
    state.record_call("WICConvertBitmapSource");
    if unsafe { init_out_ptr(pp_dst) }.is_err() {
        return E_POINTER;
    }
    let Some(dst_guid) = (unsafe { read_guid_unaligned(dst_format) }) else {
        return E_INVALIDARG;
    };
    let Some(dst_fmt) = WicExtPixelFormat::from_guid(&dst_guid) else {
        return WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT;
    };
    let src_img = match unsafe { read_bitmap_source(p_src) } {
        Ok(img) => img,
        Err(hr) => return hr,
    };
    let converted = match src_img.convert(dst_fmt) {
        Ok(img) => img,
        Err(hr) => return hr,
    };
    let bmp_obj = alloc_wic_com(
        WicPayload::Bitmap(Arc::new(WicBitmapState::new(converted))),
        Some(&state.tracker),
    );
    unsafe { ptr::write_unaligned(pp_dst, bmp_obj.cast()) };
    S_OK
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `windowscodecs.dll`.
#[must_use]
pub fn lookup_export(sym: &str) -> Option<u64> {
    let addr = match sym {
        "WICCreateImagingFactory_Proxy" => {
            hle_wic_create_imaging_factory_proxy as *const () as usize
        }
        "WICConvertBitmapSource" => hle_wic_convert_bitmap_source as *const () as usize,
        _ => return None,
    };
    Some(addr as u64)
}

/// Helper to keep unused `NonNull` import warning away if needed.
#[allow(dead_code)]
fn _non_null_check(p: *mut WicComObject) -> Option<NonNull<WicComObject>> {
    NonNull::new(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::win64_os_ext::{lock_global_os_ext_for_test, lookup_win64_os_export};

    unsafe fn vslot<T: Copy>(obj: *mut c_void, idx: usize) -> T {
        let vtbl = *obj.cast::<*const *const c_void>();
        std::mem::transmute_copy(&*vtbl.add(idx))
    }

    type FnQi = unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
    type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
    type FnCreateDecFile = unsafe extern "win64" fn(
        *mut c_void,
        *const u16,
        *const Guid,
        u32,
        u32,
        *mut *mut c_void,
    ) -> i32;
    type FnCreateDecStream = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        *const Guid,
        u32,
        *mut *mut c_void,
    ) -> i32;
    type FnCreateFmtConv = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
    type FnCreateBmpMem = unsafe extern "win64" fn(
        *mut c_void,
        u32,
        u32,
        *const Guid,
        u32,
        u32,
        *const u8,
        *mut *mut c_void,
    ) -> i32;
    type FnGetContainer = unsafe extern "win64" fn(*mut c_void, *mut Guid) -> i32;
    type FnGetFrameCount = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;
    type FnGetFrame = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type FnGetSize = unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32;
    type FnGetFmt = unsafe extern "win64" fn(*mut c_void, *mut Guid) -> i32;
    type FnCopyPixels =
        unsafe extern "win64" fn(*mut c_void, *const WicRect, u32, u32, *mut u8) -> i32;
    type FnConvInit = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        *const Guid,
        u32,
        *mut c_void,
        f64,
        u32,
    ) -> i32;
    type FnCanConvert =
        unsafe extern "win64" fn(*mut c_void, *const Guid, *const Guid, *mut i32) -> i32;

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn build_bmp(width: u32, height: i32, bpp: u16, rows: &[Vec<u8>]) -> Vec<u8> {
        let abs_h = height.unsigned_abs() as usize;
        let row_bytes = (width as usize) * usize::from(bpp / 8);
        let stride = (row_bytes + 3) & !3;
        let pixel_size = stride * abs_h;
        let file_size = 54 + pixel_size;
        let mut out = vec![0u8; file_size];
        out[0..2].copy_from_slice(b"BM");
        out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
        out[10..14].copy_from_slice(&54u32.to_le_bytes());
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&(width as i32).to_le_bytes());
        out[22..26].copy_from_slice(&height.to_le_bytes());
        out[26..28].copy_from_slice(&1u16.to_le_bytes());
        out[28..30].copy_from_slice(&bpp.to_le_bytes());
        for (idx, row) in rows.iter().enumerate() {
            let off = 54 + idx * stride;
            out[off..off + row_bytes].copy_from_slice(&row[..row_bytes]);
        }
        out
    }

    fn build_tga(width: u16, height: u16, bpp: u8, top_origin: bool, pixels: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; 18];
        out[2] = 2;
        out[12..14].copy_from_slice(&width.to_le_bytes());
        out[14..16].copy_from_slice(&height.to_le_bytes());
        out[16] = bpp;
        out[17] = if top_origin { 0x20 } else { 0x00 };
        out.extend_from_slice(pixels);
        out
    }

    fn png_chunk(ctype: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + payload.len());
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(ctype);
        out.extend_from_slice(payload);
        let mut crc_input = Vec::with_capacity(4 + payload.len());
        crc_input.extend_from_slice(ctype);
        crc_input.extend_from_slice(payload);
        out.extend_from_slice(&crc32_ieee(&crc_input).to_be_bytes());
        out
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

    fn zlib_fixed_literal_only(raw: &[u8]) -> Vec<u8> {
        // Emit a BTYPE=1 (fixed Huffman) block with 8-bit/9-bit literal codes and EOB=256 (7-bit 0000000).
        let mut bits: Vec<u8> = Vec::new();
        let mut bit_buf = 0u32;
        let mut bit_cnt = 0u8;
        let mut push_bits_lsb = |val: u32, n: u8| {
            bit_buf |= val << bit_cnt;
            bit_cnt += n;
            while bit_cnt >= 8 {
                bits.push((bit_buf & 0xFF) as u8);
                bit_buf >>= 8;
                bit_cnt -= 8;
            }
        };
        let push_huff = |code: u32, n: u8, push: &mut dyn FnMut(u32, u8)| {
            // Canonical Huffman codes are MSB-first in the stream.
            for shift in (0..n).rev() {
                push((code >> shift) & 1, 1);
            }
        };
        push_bits_lsb(1, 1); // BFINAL = 1
        push_bits_lsb(1, 2); // BTYPE = 01 (fixed Huffman)
        for &b in raw {
            let sym = u32::from(b);
            if sym <= 143 {
                push_huff(0x30 + sym, 8, &mut push_bits_lsb);
            } else {
                push_huff(0x190 + (sym - 144), 9, &mut push_bits_lsb);
            }
        }
        push_huff(0, 7, &mut push_bits_lsb); // EOB 256 = 7-bit 0
        if bit_cnt > 0 {
            bits.push((bit_buf & 0xFF) as u8);
        }
        let mut out = vec![0x78u8, 0x01u8];
        out.extend_from_slice(&bits);
        out.extend_from_slice(&adler32(raw).to_be_bytes());
        out
    }

    fn build_png_raw(
        width: u32,
        height: u32,
        color_type: u8,
        plte: Option<&[[u8; 3]]>,
        trns: Option<&[u8]>,
        idat_zlib: &[u8],
    ) -> Vec<u8> {
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
        png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        if let Some(p) = plte {
            let mut buf = Vec::with_capacity(p.len() * 3);
            for rgb in p {
                buf.extend_from_slice(rgb);
            }
            png.extend_from_slice(&png_chunk(b"PLTE", &buf));
        }
        if let Some(t) = trns {
            png.extend_from_slice(&png_chunk(b"tRNS", t));
        }
        png.extend_from_slice(&png_chunk(b"IDAT", idat_zlib));
        png.extend_from_slice(&png_chunk(b"IEND", &[]));
        png
    }

    #[test]
    fn bmp_top_down_and_bottom_up_and_tga_decode() {
        // 2x2 24-bit bottom-up BMP (with 2-byte row stride padding per row: 2*3=6 -> 8).
        let row_bottom = vec![0x10, 0x20, 0x30, 0x40, 0x50, 0x60]; // row y=1 in image
        let row_top = vec![0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF]; // row y=0 in image
        let bmp24 = build_bmp(2, 2, 24, &[row_bottom.clone(), row_top.clone()]);
        let img24 = decode_image_bytes(&bmp24).expect("decode bottom-up 24bpp bmp");
        assert_eq!(img24.width, 2);
        assert_eq!(img24.height, 2);
        assert_eq!(img24.format, WicPixelFormat::Bgr24);
        assert_eq!(img24.container, GUID_CONTAINER_FORMAT_BMP);
        assert_eq!(&img24.pixels[0..6], &row_top[..]);
        assert_eq!(&img24.pixels[6..12], &row_bottom[..]);

        // 2x2 32-bit top-down BMP.
        let r0 = vec![1, 2, 3, 255, 4, 5, 6, 128];
        let r1 = vec![7, 8, 9, 64, 10, 11, 12, 0];
        let bmp32 = build_bmp(2, -2, 32, &[r0.clone(), r1.clone()]);
        let img32 = decode_image_bytes(&bmp32).expect("decode top-down 32bpp bmp");
        assert_eq!(img32.format, WicPixelFormat::Bgra32);
        assert_eq!(&img32.pixels[0..8], &r0[..]);
        assert_eq!(&img32.pixels[8..16], &r1[..]);

        // 2x2 32-bit bottom-left TGA and 24-bit top-left TGA.
        let tga32 = build_tga(2, 2, 32, false, &[r1.clone(), r0.clone()].concat());
        let dec_tga32 = decode_image_bytes(&tga32).expect("decode bottom-left tga");
        assert_eq!(dec_tga32.format, WicPixelFormat::Bgra32);
        assert_eq!(dec_tga32.container, GUID_CONTAINER_FORMAT_TGA);
        assert_eq!(&dec_tga32.pixels[0..8], &r0[..]);
        assert_eq!(&dec_tga32.pixels[8..16], &r1[..]);

        let tga24 = build_tga(
            2,
            2,
            24,
            true,
            &[row_top.clone(), row_bottom.clone()].concat(),
        );
        let dec_tga24 = decode_image_bytes(&tga24).expect("decode top-left 24bpp tga");
        assert_eq!(dec_tga24.format, WicPixelFormat::Bgr24);
        assert_eq!(&dec_tga24.pixels[0..6], &row_top[..]);
    }

    #[test]
    fn png_filters_palette_trns_dynamic_huffman_crc_and_bomb_rejection() {
        // 1. All 5 scanline filters (None=0, Sub=1, Up=2, Avg=3, Paeth=4) on a 2x5 RGB PNG.
        // Target pixels per row (2 pixels * 3 bytes = 6 bytes):
        let expected_rows: [[u8; 6]; 5] = [
            [10, 20, 30, 40, 50, 60],  // filter 0 None
            [15, 25, 35, 50, 70, 90],  // filter 1 Sub
            [20, 30, 40, 60, 80, 100], // filter 2 Up
            [30, 40, 50, 70, 90, 110], // filter 3 Average
            [12, 34, 56, 78, 90, 120], // filter 4 Paeth
        ];
        let mut raw_scanlines = Vec::new();
        for y in 0..5usize {
            let filter = y as u8;
            raw_scanlines.push(filter);
            for i in 0..6usize {
                let a = if i >= 3 { expected_rows[y][i - 3] } else { 0 };
                let b = if y > 0 { expected_rows[y - 1][i] } else { 0 };
                let c = if y > 0 && i >= 3 {
                    expected_rows[y - 1][i - 3]
                } else {
                    0
                };
                let pred = match filter {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => ((u16::from(a) + u16::from(b)) >> 1) as u8,
                    4 => paeth_predictor(a, b, c),
                    _ => unreachable!(),
                };
                raw_scanlines.push(expected_rows[y][i].wrapping_sub(pred));
            }
        }
        let png_filtered = build_png_raw(
            2,
            5,
            2,
            None,
            None,
            &zlib_fixed_literal_only(&raw_scanlines),
        );
        let dec_filtered =
            decode_image_bytes(&png_filtered).expect("decode filtered png (fixed huffman)");
        assert_eq!(dec_filtered.width, 2);
        assert_eq!(dec_filtered.height, 5);
        assert_eq!(dec_filtered.format, WicPixelFormat::Rgb24);
        assert_eq!(dec_filtered.pixels, expected_rows.concat());

        // 2. Dynamic Huffman PNG produced by `al_rhi::encode_png_rgba8` (verify dynamic/stored round-trip).
        let src_rgba = vec![
            255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 64, 255, 255, 255, 0,
        ];
        let encoded_png = al_rhi::encode_png_rgba8(&src_rgba, 2, 2);
        let dec_rgba = decode_image_bytes(&encoded_png).expect("decode rgba png");
        assert_eq!(dec_rgba.format, WicPixelFormat::Rgba32);
        assert_eq!(dec_rgba.pixels, src_rgba);

        // 3. Indexed PLTE + tRNS PNG.
        let pal = [[255, 0, 0], [0, 255, 0], [0, 0, 255]];
        let trns_tbl = [10u8, 200u8]; // index 2 defaults to alpha=255
        let idx_raw = [0u8, 0, 1, 2]; // 3x1 indexed image with filter 0
        let png_idx = build_png_raw(3, 1, 3, Some(&pal), Some(&trns_tbl), &zlib_stored(&idx_raw));
        let dec_idx = decode_image_bytes(&png_idx).expect("decode PLTE+tRNS png");
        assert_eq!(dec_idx.format, WicPixelFormat::Rgba32);
        assert_eq!(
            dec_idx.pixels,
            vec![255, 0, 0, 10, 0, 255, 0, 200, 0, 0, 255, 255]
        );

        // 4. Grayscale + Alpha (color_type=4) and Grayscale (color_type=0).
        let png_ga = build_png_raw(2, 1, 4, None, None, &zlib_stored(&[0, 100, 50, 200, 150]));
        let dec_ga = decode_image_bytes(&png_ga).expect("decode gray+alpha png");
        assert_eq!(dec_ga.format, WicPixelFormat::Rgba32);
        assert_eq!(dec_ga.pixels, vec![100, 100, 100, 50, 200, 200, 200, 150]);

        let png_gray = build_png_raw(2, 1, 0, None, None, &zlib_stored(&[0, 42, 200]));
        let dec_gray = decode_image_bytes(&png_gray).expect("decode gray png");
        assert_eq!(dec_gray.format, WicPixelFormat::Gray8);
        assert_eq!(dec_gray.pixels, vec![42, 200]);

        // 5. CRC mismatch rejection.
        let mut bad_crc = png_idx.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0xFF;
        assert_eq!(decode_image_bytes(&bad_crc), Err(WINCODEC_ERR_BADIMAGE));

        // 6. Decompression bomb dimension rejection (claims 100_000 x 100_000 in IHDR).
        let bomb_png = build_png_raw(
            100_000,
            100_000,
            6,
            None,
            None,
            &zlib_stored(&[0, 0, 0, 0, 0]),
        );
        assert_eq!(decode_image_bytes(&bomb_png), Err(WINCODEC_ERR_BADIMAGE));

        // 7. Dynamic Huffman (BTYPE=2) handcrafted stream: 1x1 RGB = [9, 8, 7].
        // Build a minimal valid BTYPE=2 block: HLIT=257 (0), HDIST=1 (0), HCLEN=4 (0 -> CL_ORDER[0..4]=[16,17,18,0]).
        // Give symbol 0 (in cl_lens) code length 1? Wait: single symbol cannot have length 1 alone unless two symbols,
        // so give CL[0] (code 0) length 1 and CL[16] (not used) length 1 -> wait: CL_ORDER[0..4] = [16,17,18,0] ->
        // set cl_lens[16]=1 (code 0), cl_lens[0]=1 (code 1)! Wait: to encode literal code lengths 0..=256 where
        // 4 literals (0, 7, 8, 9, 256) need codes, easiest is cl_lens[0]=2, cl_lens[17]=2, cl_lens[18]=2, cl_lens[8]=2 (or 3).
        // Let's test BTYPE=2 with CL lengths: [16:2, 17:2, 18:2, 0:2] ->Wait: 4 symbols of length 2 cover all 2-bit codes:
        // CL[0]=00, CL[16]=01, CL[17]=10, CL[18]=11 (note: canonical order by symbol: 0->00, 16->01, 17->10, 18->11!).
        // Then encode litlen_lens[0..257] = [0]=2, [7]=2, [8]=2, [9]=2, [256]=2? 5 symbols of len 2 overflows;
        // use len 3 for 8 symbols! Wait: 0,7,8,9,256 + 1,2,3 = 8 symbols of length 3 -> sum(2^-3)*8 = 1!
        // Wait: even simpler: litlen_lens[0]=3, [7]=3, [8]=3, [9]=3, [256]=2, [1]=3, [2]=3 -> 6*1/8 + 1/4 = 1!
        let mut d_bits = Vec::new();
        let mut dbuf = 0u32;
        let mut dcnt = 0u8;
        let mut push_d = |val: u32, n: u8| {
            dbuf |= val << dcnt;
            dcnt += n;
            while dcnt >= 8 {
                d_bits.push((dbuf & 0xFF) as u8);
                dbuf >>= 8;
                dcnt -= 8;
            }
        };
        let push_msb = |code: u32, n: u8, push: &mut dyn FnMut(u32, u8)| {
            for shift in (0..n).rev() {
                push((code >> shift) & 1, 1);
            }
        };
        push_d(1, 1); // BFINAL=1
        push_d(2, 2); // BTYPE=10 (dynamic)
        push_d(0, 5); // HLIT = 257
        push_d(0, 5); // HDIST = 1
        push_d(15, 4); // HCLEN = 19 (all 19 CL symbols)
                       // CL_ORDER: [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
                       // Give sym 2(0b000), 3(0b001), 17(0b010), 18(0b011) len 2 -> wait: 4 syms of len 2:
                       // Put len=2 for symbols 2, 3, 17, 18! Canonical codes: 2->00, 3->01, 17->10, 18->11.
        for &cl_sym in &[
            16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
        ] {
            let l = if matches!(cl_sym, 2 | 3 | 17 | 18) {
                2
            } else {
                0
            };
            push_d(l, 3);
        }
        // Encode 257 litlen lengths:
        // 0: len 3, 1: len 3, 2: len 3, 3..=6: 0 (4 zeros via 17: 3+1), 7: len 3, 8: len 3, 9: len 3,
        // 10..=255: 0 (246 zeros = 138 via 18+127, then 108 via 18+97), 256: len 2.
        push_msb(0b01, 2, &mut push_d); // lit 0 -> len 3
        push_msb(0b01, 2, &mut push_d); // lit 1 -> len 3
        push_msb(0b01, 2, &mut push_d); // lit 2 -> len 3
        push_msb(0b10, 2, &mut push_d); // CL 17
        push_d(1, 3); // 3 + 1 = 4 zeros (3..=6)
        push_msb(0b01, 2, &mut push_d); // lit 7 -> len 3
        push_msb(0b01, 2, &mut push_d); // lit 8 -> len 3
        push_msb(0b01, 2, &mut push_d); // lit 9 -> len 3
        push_msb(0b11, 2, &mut push_d); // CL 18
        push_d(127, 7); // 11 + 127 = 138 zeros
        push_msb(0b11, 2, &mut push_d); // CL 18
        push_d(97, 7); // 11 + 97 = 108 zeros (total 246 zeros -> 10..=255)
        push_msb(0b00, 2, &mut push_d); // lit 256 -> len 2
                                        // 1 dist length (0 -> unused): Wait! An empty dist tree is allowed in dynamic Huffman (or 1 dummy code len 2? No, unused dist=0 needs no dist codes, wait: canonical check left=1 is valid with 0 codes!).
        push_msb(0b00, 2, &mut push_d); // dist 0 -> len 2? No, dist_lens[0]=0 -> wait: CL doesn't have sym 0! Use sym 2 -> dist[0]=2 (valid incomplete tree!).
                                        // Canonical litlen codes:
                                        // len 2: 256 -> 00
                                        // len 3: 0 -> 010, 1 -> 011, 2 -> 100, 7 -> 101, 8 -> 110, 9 -> 111
                                        // Raw scanline for 1x1 RGB [9, 8, 7] with filter 0: [0, 9, 8, 7]
        push_msb(0b010, 3, &mut push_d); // 0
        push_msb(0b111, 3, &mut push_d); // 9
        push_msb(0b110, 3, &mut push_d); // 8
        push_msb(0b101, 3, &mut push_d); // 7
        push_msb(0b00, 2, &mut push_d); // 256 EOB
        if dcnt > 0 {
            d_bits.push((dbuf & 0xFF) as u8);
        }
        let mut dyn_zlib = vec![0x78u8, 0x01u8];
        dyn_zlib.extend_from_slice(&d_bits);
        dyn_zlib.extend_from_slice(&adler32(&[0, 9, 8, 7]).to_be_bytes());
        let png_dyn = build_png_raw(1, 1, 2, None, None, &dyn_zlib);
        let dec_dyn = decode_image_bytes(&png_dyn).expect("decode dynamic huffman png");
        assert_eq!(dec_dyn.format, WicPixelFormat::Rgb24);
        assert_eq!(dec_dyn.pixels, vec![9, 8, 7]);
    }

    #[test]
    fn wic_com_converter_stream_vfs_sandbox_and_exports() {
        let _os_ext_guard = lock_global_os_ext_for_test();

        assert!(
            lookup_win64_os_export("windowscodecs.dll", "WICCreateImagingFactory_Proxy").is_some()
        );
        assert!(lookup_win64_os_export("windowscodecs.dll", "WICConvertBitmapSource").is_some());

        // Set up isolated temp dir mounted into default_os_ext VFS for CreateDecoderFromFilename + traversal test.
        let tmp_dir = std::env::temp_dir().join(format!(
            "al_wic_vfs_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
        let png_bytes = al_rhi::encode_png_rgba8(&[200, 100, 50, 128, 10, 20, 30, 255], 2, 1);
        std::fs::write(tmp_dir.join("sprite.png"), &png_bytes).expect("write png");

        let vfs = Arc::new(VfsRouter::default());
        vfs.mount_root("W:\\", &tmp_dir).expect("mount W:\\");
        default_os_ext().attach_vfs(vfs);

        unsafe {
            // 1. Obtain factory via CoCreateInstance(CLSID_WICImagingFactory2).
            let co_create: unsafe extern "win64" fn(
                *const Guid,
                *mut c_void,
                u32,
                *const Guid,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(
                lookup_win64_os_export("ole32.dll", "CoCreateInstance").unwrap() as usize,
            );
            let mut factory: *mut c_void = ptr::null_mut();
            assert_eq!(
                co_create(
                    &CLSID_WIC_IMAGING_FACTORY2,
                    ptr::null_mut(),
                    1,
                    &IID_IWIC_IMAGING_FACTORY2,
                    &mut factory,
                ),
                S_OK
            );
            assert!(!factory.is_null());

            let create_from_file: FnCreateDecFile = vslot(factory, 3);
            let create_from_stream: FnCreateDecStream = vslot(factory, 4);
            let create_conv: FnCreateFmtConv = vslot(factory, 10);
            let create_bmp_mem: FnCreateBmpMem = vslot(factory, 20);
            let rel_fac: FnRelease = vslot(factory, 2);

            // 2. Sandbox traversal rejection.
            let bad_path = wide_z("W:\\..\\secret.png");
            let mut bad_dec: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_from_file(factory, bad_path.as_ptr(), ptr::null(), 0, 0, &mut bad_dec),
                HRESULT_ACCESS_DENIED
            );
            assert!(bad_dec.is_null());

            // 3. Valid sandboxed file decode -> frame -> format convert 32bppRGBA -> 32bppPBGRA.
            let ok_path = wide_z("W:\\sprite.png");
            let mut dec: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_from_file(factory, ok_path.as_ptr(), ptr::null(), 0, 0, &mut dec),
                S_OK
            );
            let get_container: FnGetContainer = vslot(dec, 5);
            let get_fcount: FnGetFrameCount = vslot(dec, 12);
            let get_frame: FnGetFrame = vslot(dec, 13);
            let rel_dec: FnRelease = vslot(dec, 2);

            let mut cont = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(get_container(dec, &mut cont), S_OK);
            assert_eq!(cont, GUID_CONTAINER_FORMAT_PNG);
            let mut fcount = 0u32;
            assert_eq!(get_fcount(dec, &mut fcount), S_OK);
            assert_eq!(fcount, 1);

            let mut frame: *mut c_void = ptr::null_mut();
            assert_eq!(get_frame(dec, 0, &mut frame), S_OK);
            assert_eq!(rel_dec(dec), 0);

            let mut conv: *mut c_void = ptr::null_mut();
            assert_eq!(create_conv(factory, &mut conv), S_OK);
            let can_conv: FnCanConvert = vslot(conv, 9);
            let mut can = 0i32;
            assert_eq!(
                can_conv(
                    conv,
                    &GUID_WIC_PIXEL_FORMAT_24BPP_RGB,
                    &GUID_WIC_PIXEL_FORMAT_32BPP_BGRA,
                    &mut can,
                ),
                S_OK
            );
            assert_eq!(can, 1);

            let conv_init: FnConvInit = vslot(conv, 8);
            assert_eq!(
                conv_init(
                    conv,
                    frame,
                    &GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA,
                    0,
                    ptr::null_mut(),
                    0.0,
                    0,
                ),
                S_OK
            );
            let get_sz: FnGetSize = vslot(conv, 3);
            let get_fmt: FnGetFmt = vslot(conv, 4);
            let copy_px: FnCopyPixels = vslot(conv, 7);
            let rel_conv: FnRelease = vslot(conv, 2);
            let rel_frame: FnRelease = vslot(frame, 2);

            let (mut w, mut h) = (0u32, 0u32);
            assert_eq!(get_sz(conv, &mut w, &mut h), S_OK);
            assert_eq!((w, h), (2, 1));
            let mut pfmt = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(get_fmt(conv, &mut pfmt), S_OK);
            assert_eq!(pfmt, GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA);

            let mut pbgra = [0u8; 8];
            assert_eq!(copy_px(conv, ptr::null(), 8, 8, pbgra.as_mut_ptr()), S_OK);
            // Pixel 0: RGBA (200, 100, 50, 128) -> PBGRA ((50*128+127)/255=25, (100*128+127)/255=50, (200*128+127)/255=100, 128)
            assert_eq!(pbgra[0..4], [25, 50, 100, 128]);
            assert_eq!(pbgra[4..8], [30, 20, 10, 255]);
            assert_eq!(rel_conv(conv), 0);
            assert_eq!(rel_frame(frame), 0);

            // 4. CreateBitmapFromMemory (24bppRGB) + WICConvertBitmapSource -> 32bppBGRA.
            let rgb_src = [200u8, 100, 50, 10, 20, 30];
            let mut bmp: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_bmp_mem(
                    factory,
                    2,
                    1,
                    &GUID_WIC_PIXEL_FORMAT_24BPP_RGB,
                    6,
                    6,
                    rgb_src.as_ptr(),
                    &mut bmp,
                ),
                S_OK
            );
            let mut bgra_src: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_wic_convert_bitmap_source(
                    &GUID_WIC_PIXEL_FORMAT_32BPP_BGRA,
                    bmp,
                    &mut bgra_src,
                ),
                S_OK
            );
            let bgra_copy: FnCopyPixels = vslot(bgra_src, 7);
            let mut bgra_out = [0u8; 8];
            assert_eq!(
                bgra_copy(bgra_src, ptr::null(), 8, 8, bgra_out.as_mut_ptr()),
                S_OK
            );
            assert_eq!(bgra_out, [50, 100, 200, 255, 30, 20, 10, 255]);
            let rel_src: FnRelease = vslot(bgra_src, 2);
            let rel_bmp: FnRelease = vslot(bmp, 2);
            assert_eq!(rel_src(bgra_src), 0);
            assert_eq!(rel_bmp(bmp), 0);

            // 5. CreateDecoderFromStream using ole32!CreateStreamOnHGlobal + IStream::Write.
            let create_stream: unsafe extern "win64" fn(*mut c_void, i32, *mut *mut c_void) -> i32 =
                std::mem::transmute(
                    lookup_win64_os_export("ole32.dll", "CreateStreamOnHGlobal").unwrap() as usize,
                );
            let bmp_bytes = build_bmp(1, 1, 24, &[vec![7, 8, 9]]);
            let mut istm: *mut c_void = ptr::null_mut();
            assert_eq!(create_stream(ptr::null_mut(), 1, &mut istm), S_OK);
            let stm_write: unsafe extern "win64" fn(*mut c_void, *const u8, u32, *mut u32) -> i32 =
                vslot(istm, 4);
            let mut written = 0u32;
            assert_eq!(
                stm_write(
                    istm,
                    bmp_bytes.as_ptr(),
                    bmp_bytes.len() as u32,
                    &mut written
                ),
                S_OK
            );
            assert_eq!(written as usize, bmp_bytes.len());
            let mut stream_dec: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_from_stream(factory, istm, ptr::null(), 0, &mut stream_dec),
                S_OK
            );
            let rel_stm: FnRelease = vslot(istm, 2);
            assert_eq!(rel_stm(istm), 0);
            let qi_dec: FnQi = vslot(stream_dec, 0);
            let mut qi_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(
                qi_dec(stream_dec, &IID_IWIC_BITMAP_DECODER, &mut qi_ptr),
                S_OK
            );
            let rel_sdec: FnRelease = vslot(stream_dec, 2);
            assert_eq!(rel_sdec(qi_ptr), 1);
            assert_eq!(rel_sdec(stream_dec), 0);

            // 6. WICCreateImagingFactory_Proxy export smoke test.
            let proxy_fn: unsafe extern "win64" fn(u32, *mut *mut c_void) -> i32 =
                std::mem::transmute(
                    lookup_win64_os_export("windowscodecs.dll", "WICCreateImagingFactory_Proxy")
                        .unwrap() as usize,
                );
            let mut fac2: *mut c_void = ptr::null_mut();
            assert_eq!(proxy_fn(0x0236, &mut fac2), S_OK);
            assert_eq!(rel_fac(fac2), 0);
            assert_eq!(rel_fac(factory), 0);
        }

        default_os_ext().wic.detach_runtime_hooks();
        assert_eq!(default_os_ext().wic.active_object_count(), 0);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn wic_com_encoder_roundtrip_and_jpeg_gif_multiframe() {
        let _os_ext_guard = lock_global_os_ext_for_test();

        unsafe {
            let co_create: unsafe extern "win64" fn(
                *const Guid,
                *mut c_void,
                u32,
                *const Guid,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(
                lookup_win64_os_export("ole32.dll", "CoCreateInstance").unwrap() as usize,
            );
            let create_stream: unsafe extern "win64" fn(*mut c_void, i32, *mut *mut c_void) -> i32 =
                std::mem::transmute(
                    lookup_win64_os_export("ole32.dll", "CreateStreamOnHGlobal").unwrap() as usize,
                );

            let mut factory: *mut c_void = ptr::null_mut();
            assert_eq!(
                co_create(
                    &CLSID_WIC_IMAGING_FACTORY,
                    ptr::null_mut(),
                    1,
                    &IID_IWIC_IMAGING_FACTORY,
                    &mut factory,
                ),
                S_OK
            );

            type FnCreateEncoder = unsafe extern "win64" fn(
                *mut c_void,
                *const Guid,
                *const Guid,
                *mut *mut c_void,
            ) -> i32;
            type FnEncInit = unsafe extern "win64" fn(*mut c_void, *mut c_void, u32) -> i32;
            type FnEncNewFrame =
                unsafe extern "win64" fn(*mut c_void, *mut *mut c_void, *mut *mut c_void) -> i32;
            type FnEncCommit = unsafe extern "win64" fn(*mut c_void) -> i32;
            type FnFrameInit = unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32;
            type FnFrameSetSize = unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32;
            type FnFrameSetFmt = unsafe extern "win64" fn(*mut c_void, *mut Guid) -> i32;
            type FnFrameWritePixels =
                unsafe extern "win64" fn(*mut c_void, u32, u32, u32, *const u8) -> i32;
            type FnFrameWriteSource =
                unsafe extern "win64" fn(*mut c_void, *mut c_void, *const WicRect) -> i32;
            type FnFrameCommit = unsafe extern "win64" fn(*mut c_void) -> i32;

            let create_dec_stream: FnCreateDecStream = vslot(factory, 4);
            let create_enc: FnCreateEncoder = vslot(factory, 8);
            let create_bmp_mem: FnCreateBmpMem = vslot(factory, 20);
            let rel_fac: FnRelease = vslot(factory, 2);

            // 1. Encode 3x2 24bppBGR BMP via WritePixels (1 line at a time with padded stride).
            let mut bmp_stm: *mut c_void = ptr::null_mut();
            assert_eq!(create_stream(ptr::null_mut(), 1, &mut bmp_stm), S_OK);
            let mut bmp_enc: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_enc(
                    factory,
                    &GUID_CONTAINER_FORMAT_BMP,
                    ptr::null(),
                    &mut bmp_enc
                ),
                S_OK
            );
            let enc_init: FnEncInit = vslot(bmp_enc, 3);
            let enc_new_frame: FnEncNewFrame = vslot(bmp_enc, 10);
            let enc_commit: FnEncCommit = vslot(bmp_enc, 11);
            let rel_enc: FnRelease = vslot(bmp_enc, 2);
            assert_eq!(enc_init(bmp_enc, bmp_stm, 0), S_OK);

            let mut frame_enc: *mut c_void = ptr::null_mut();
            assert_eq!(
                enc_new_frame(bmp_enc, &mut frame_enc, ptr::null_mut()),
                S_OK
            );
            let fe_init: FnFrameInit = vslot(frame_enc, 3);
            let fe_size: FnFrameSetSize = vslot(frame_enc, 4);
            let fe_fmt: FnFrameSetFmt = vslot(frame_enc, 6);
            let fe_write_px: FnFrameWritePixels = vslot(frame_enc, 10);
            let fe_commit: FnFrameCommit = vslot(frame_enc, 12);
            let rel_fe: FnRelease = vslot(frame_enc, 2);

            assert_eq!(fe_init(frame_enc, ptr::null_mut()), S_OK);
            assert_eq!(fe_size(frame_enc, 3, 2), S_OK);
            let mut bgr_fmt = GUID_WIC_PIXEL_FORMAT_24BPP_BGR;
            assert_eq!(fe_fmt(frame_enc, &mut bgr_fmt), S_OK);
            let row0 = [10u8, 20, 30, 40, 50, 60, 70, 80, 90, 0xAA, 0xBB, 0xCC];
            let row1 = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 0xDD, 0xEE, 0xFF];
            assert_eq!(fe_write_px(frame_enc, 1, 12, 12, row0.as_ptr()), S_OK);
            assert_eq!(fe_write_px(frame_enc, 1, 12, 12, row1.as_ptr()), S_OK);
            assert_eq!(fe_commit(frame_enc), S_OK);
            assert_eq!(enc_commit(bmp_enc), S_OK);
            assert_eq!(rel_fe(frame_enc), 0);
            assert_eq!(rel_enc(bmp_enc), 0);

            // Decode BMP back from stream
            let mut bmp_dec: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_dec_stream(factory, bmp_stm, ptr::null(), 0, &mut bmp_dec),
                S_OK
            );
            let mut bmp_frame: *mut c_void = ptr::null_mut();
            let dec_get_frame: FnGetFrame = vslot(bmp_dec, 13);
            assert_eq!(dec_get_frame(bmp_dec, 0, &mut bmp_frame), S_OK);
            let copy_px: FnCopyPixels = vslot(bmp_frame, 7);
            let mut decoded_bmp = [0u8; 18];
            assert_eq!(
                copy_px(bmp_frame, ptr::null(), 9, 18, decoded_bmp.as_mut_ptr()),
                S_OK
            );
            assert_eq!(&decoded_bmp[0..9], &row0[0..9]);
            assert_eq!(&decoded_bmp[9..18], &row1[0..9]);
            let rel_obj: FnRelease = vslot(bmp_frame, 2);
            assert_eq!(rel_obj(bmp_frame), 0);
            assert_eq!(rel_obj(bmp_dec), 0);
            let rel_stm: FnRelease = vslot(bmp_stm, 2);
            assert_eq!(rel_stm(bmp_stm), 0);

            // 2. Encode 2x2 sub-rect from 3x2 RGBA bitmap into PNG via WriteSource + Commit.
            let src_rgba = [
                10, 20, 30, 255, 40, 50, 60, 200, 70, 80, 90, 150, 100, 110, 120, 100, 130, 140,
                150, 50, 160, 170, 180, 0,
            ];
            let mut src_bmp: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_bmp_mem(
                    factory,
                    3,
                    2,
                    &GUID_WIC_PIXEL_FORMAT_32BPP_RGBA,
                    12,
                    24,
                    src_rgba.as_ptr(),
                    &mut src_bmp,
                ),
                S_OK
            );
            let mut png_stm: *mut c_void = ptr::null_mut();
            assert_eq!(create_stream(ptr::null_mut(), 1, &mut png_stm), S_OK);
            let mut png_enc: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_enc(
                    factory,
                    &GUID_CONTAINER_FORMAT_PNG,
                    ptr::null(),
                    &mut png_enc
                ),
                S_OK
            );
            assert_eq!(enc_init(png_enc, png_stm, 0), S_OK);
            let mut png_fe: *mut c_void = ptr::null_mut();
            assert_eq!(enc_new_frame(png_enc, &mut png_fe, ptr::null_mut()), S_OK);
            assert_eq!(fe_init(png_fe, ptr::null_mut()), S_OK);
            let fe_write_src: FnFrameWriteSource = vslot(png_fe, 11);
            let crop = WicRect {
                x: 1,
                y: 0,
                width: 2,
                height: 2,
            };
            assert_eq!(fe_write_src(png_fe, src_bmp, &crop), S_OK);
            assert_eq!(fe_commit(png_fe), S_OK);
            assert_eq!(enc_commit(png_enc), S_OK);
            assert_eq!(rel_obj(png_fe), 0);
            assert_eq!(rel_obj(png_enc), 0);
            assert_eq!(rel_obj(src_bmp), 0);

            let mut png_dec: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_dec_stream(factory, png_stm, ptr::null(), 0, &mut png_dec),
                S_OK
            );
            let mut png_cont = Guid::new(0, 0, 0, [0; 8]);
            let get_cont: FnGetContainer = vslot(png_dec, 5);
            assert_eq!(get_cont(png_dec, &mut png_cont), S_OK);
            assert_eq!(png_cont, GUID_CONTAINER_FORMAT_PNG);
            let mut png_frame: *mut c_void = ptr::null_mut();
            assert_eq!(dec_get_frame(png_dec, 0, &mut png_frame), S_OK);
            let get_sz: FnGetSize = vslot(png_frame, 3);
            let (mut pw, mut ph) = (0u32, 0u32);
            assert_eq!(get_sz(png_frame, &mut pw, &mut ph), S_OK);
            assert_eq!((pw, ph), (2, 2));
            let mut out_rgba = [0u8; 16];
            assert_eq!(
                copy_px(png_frame, ptr::null(), 8, 16, out_rgba.as_mut_ptr()),
                S_OK
            );
            assert_eq!(
                out_rgba,
                [40, 50, 60, 200, 70, 80, 90, 150, 130, 140, 150, 50, 160, 170, 180, 0]
            );
            assert_eq!(rel_obj(png_frame), 0);
            assert_eq!(rel_obj(png_dec), 0);
            assert_eq!(rel_stm(png_stm), 0);

            // 3. Multi-frame GIF via IWICBitmapDecoder::GetFrameCount + GetFrame(0..2).
            let gif_2frame: &[u8] = &[
                // GIF89a 1x1, GCT 2 colors (Red, Blue)
                0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 1, 0, 1, 0, 0x80, 0, 0, 255, 0, 0, 0, 0, 255,
                // Frame 0: index 0 (Red), min_code=2, clear(4)=100, 0=000, eoi(5)=101 -> bits 0b101_000_100 = 0x44, 0x01
                0x2C, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 0x44, 0x01, 0,
                // Frame 1: index 1 (Blue), clear(4)=100, 1=001, eoi(5)=101 -> bits 0b101_001_100 = 0x4C, 0x01
                0x2C, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 2, 0x4C, 0x01, 0, 0x3B,
            ];
            let mut gif_stm: *mut c_void = ptr::null_mut();
            assert_eq!(create_stream(ptr::null_mut(), 1, &mut gif_stm), S_OK);
            let stm_write: unsafe extern "win64" fn(*mut c_void, *const u8, u32, *mut u32) -> i32 =
                vslot(gif_stm, 4);
            let mut written = 0u32;
            assert_eq!(
                stm_write(
                    gif_stm,
                    gif_2frame.as_ptr(),
                    gif_2frame.len() as u32,
                    &mut written
                ),
                S_OK
            );
            let mut gif_dec: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_dec_stream(factory, gif_stm, ptr::null(), 0, &mut gif_dec),
                S_OK
            );
            assert_eq!(rel_stm(gif_stm), 0);

            let mut gif_cont = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(get_cont(gif_dec, &mut gif_cont), S_OK);
            assert_eq!(gif_cont, GUID_CONTAINER_FORMAT_GIF);
            let get_fc: FnGetFrameCount = vslot(gif_dec, 12);
            let mut fcount = 0u32;
            assert_eq!(get_fc(gif_dec, &mut fcount), S_OK);
            assert_eq!(fcount, 2);

            let mut f0: *mut c_void = ptr::null_mut();
            let mut f1: *mut c_void = ptr::null_mut();
            let mut f2: *mut c_void = ptr::null_mut();
            assert_eq!(dec_get_frame(gif_dec, 0, &mut f0), S_OK);
            assert_eq!(dec_get_frame(gif_dec, 1, &mut f1), S_OK);
            assert_eq!(
                dec_get_frame(gif_dec, 2, &mut f2),
                WINCODEC_ERR_FRAMEMISSING
            );
            let mut px0 = [0u8; 4];
            let mut px1 = [0u8; 4];
            assert_eq!(copy_px(f0, ptr::null(), 4, 4, px0.as_mut_ptr()), S_OK);
            assert_eq!(copy_px(f1, ptr::null(), 4, 4, px1.as_mut_ptr()), S_OK);
            assert_eq!(px0, [255, 0, 0, 255]);
            assert_eq!(px1, [0, 0, 255, 255]);
            assert_eq!(rel_obj(f0), 0);
            assert_eq!(rel_obj(f1), 0);
            assert_eq!(rel_obj(gif_dec), 0);

            // 4. Baseline JPEG via CreateDecoderFromStream -> GetContainerFormat == GUID_CONTAINER_FORMAT_JPEG.
            let mut jpg_bytes = Vec::new();
            jpg_bytes.extend_from_slice(&[0xFF, 0xD8]);
            jpg_bytes.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
            jpg_bytes.extend_from_slice(&[1u8; 64]);
            jpg_bytes.extend_from_slice(&[
                0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00, 0xFF,
                0xC4, 0x00, 0x14, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF,
                0xC4, 0x00, 0x14, 0x10, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF,
                0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0x00, 0xFF, 0xD9,
            ]);
            let mut jpg_stm: *mut c_void = ptr::null_mut();
            assert_eq!(create_stream(ptr::null_mut(), 1, &mut jpg_stm), S_OK);
            let mut jpg_written = 0u32;
            assert_eq!(
                stm_write(
                    jpg_stm,
                    jpg_bytes.as_ptr(),
                    jpg_bytes.len() as u32,
                    &mut jpg_written
                ),
                S_OK
            );
            let mut jpg_dec: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_dec_stream(factory, jpg_stm, ptr::null(), 0, &mut jpg_dec),
                S_OK
            );
            assert_eq!(rel_stm(jpg_stm), 0);
            let mut jpg_cont = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(get_cont(jpg_dec, &mut jpg_cont), S_OK);
            assert_eq!(jpg_cont, GUID_CONTAINER_FORMAT_JPEG);
            let mut jpg_f: *mut c_void = ptr::null_mut();
            assert_eq!(dec_get_frame(jpg_dec, 0, &mut jpg_f), S_OK);
            let mut jpg_px = [0u8; 64];
            assert_eq!(
                copy_px(jpg_f, ptr::null(), 8, 64, jpg_px.as_mut_ptr()),
                S_OK
            );
            assert_eq!(jpg_px, [128u8; 64]);
            assert_eq!(rel_obj(jpg_f), 0);
            assert_eq!(rel_obj(jpg_dec), 0);
            assert_eq!(rel_fac(factory), 0);
        }

        assert_eq!(default_os_ext().wic.active_object_count(), 0);
    }

    #[test]
    fn wic_com_ico_and_tiff_stream_clsid_filename_and_file_handle() {
        let _global_guard = lock_global_os_ext_for_test();
        assert_eq!(default_os_ext().wic.active_object_count(), 0);

        type FnCreateDecByFmt = unsafe extern "win64" fn(
            *mut c_void,
            *const Guid,
            *const Guid,
            *mut *mut c_void,
        ) -> i32;
        type FnCreateDecFromHandle =
            unsafe extern "win64" fn(*mut c_void, usize, *const Guid, u32, *mut *mut c_void) -> i32;
        type FnDecInit = unsafe extern "win64" fn(*mut c_void, *mut c_void, u32) -> i32;
        type FnGetRes = unsafe extern "win64" fn(*mut c_void, *mut f64, *mut f64) -> i32;

        // Build a 2-entry ICO (1x1 32bpp DIB red, 1x1 32bpp DIB blue).
        let make_dib1x1 = |b: u8, g: u8, r: u8, a: u8| -> Vec<u8> {
            let mut d = vec![0u8; 40];
            d[0..4].copy_from_slice(&40u32.to_le_bytes());
            d[4..8].copy_from_slice(&1i32.to_le_bytes());
            d[8..12].copy_from_slice(&2i32.to_le_bytes());
            d[12..14].copy_from_slice(&1u16.to_le_bytes());
            d[14..16].copy_from_slice(&32u16.to_le_bytes());
            d.extend_from_slice(&[b, g, r, a, 0, 0, 0, 0]);
            d
        };
        let d0 = make_dib1x1(0, 0, 255, 255);
        let d1 = make_dib1x1(255, 0, 0, 255);
        let mut ico = vec![0u8, 0, 1, 0, 2, 0];
        let off0 = 6 + 32;
        let off1 = off0 + d0.len();
        ico.extend_from_slice(&[1, 1, 0, 0, 1, 0, 32, 0]);
        ico.extend_from_slice(&(d0.len() as u32).to_le_bytes());
        ico.extend_from_slice(&(off0 as u32).to_le_bytes());
        ico.extend_from_slice(&[1, 1, 0, 0, 1, 0, 32, 0]);
        ico.extend_from_slice(&(d1.len() as u32).to_le_bytes());
        ico.extend_from_slice(&(off1 as u32).to_le_bytes());
        ico.extend_from_slice(&d0);
        ico.extend_from_slice(&d1);

        // Build a 1-page LE TIFF (2x1 RGB uncompressed, 240x120 DPI).
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II\x2a\x00");
        tiff.extend_from_slice(&8u32.to_le_bytes());
        let ifd_entries: [(u16, u16, u32, [u8; 4]); 11] = [
            (256, 4, 1, 2u32.to_le_bytes()),
            (257, 4, 1, 1u32.to_le_bytes()),
            (258, 3, 3, 146u32.to_le_bytes()),
            (259, 3, 1, [1, 0, 0, 0]),
            (262, 3, 1, [2, 0, 0, 0]),
            (273, 4, 1, 152u32.to_le_bytes()),
            (277, 3, 1, [3, 0, 0, 0]),
            (278, 4, 1, 1u32.to_le_bytes()),
            (279, 4, 1, 6u32.to_le_bytes()),
            (282, 5, 1, 158u32.to_le_bytes()),
            (283, 5, 1, 166u32.to_le_bytes()),
        ];
        tiff.extend_from_slice(&(ifd_entries.len() as u16).to_le_bytes());
        for (tag, ft, cnt, val) in ifd_entries {
            tiff.extend_from_slice(&tag.to_le_bytes());
            tiff.extend_from_slice(&ft.to_le_bytes());
            tiff.extend_from_slice(&cnt.to_le_bytes());
            tiff.extend_from_slice(&val);
        }
        tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0 (offset 142..146)
        assert_eq!(tiff.len(), 146);
        for v in [8u16, 8, 8] {
            tiff.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(tiff.len(), 152);
        tiff.extend_from_slice(&[255, 0, 0, 0, 255, 128]);
        assert_eq!(tiff.len(), 158);
        tiff.extend_from_slice(&240u32.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&120u32.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());

        // Create temporary directory for VFS filename & file handle tests.
        let tmp_dir =
            std::env::temp_dir().join(format!("al_wic_ico_tiff_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
        std::fs::write(tmp_dir.join("test.ico"), &ico).expect("write test.ico");
        std::fs::write(tmp_dir.join("test.tiff"), &tiff).expect("write test.tiff");

        let vfs = Arc::new(VfsRouter::new(Arc::new(std::sync::atomic::AtomicU64::new(
            0x2000,
        ))));
        vfs.mount_root("T:\\", &tmp_dir).expect("mount vfs");
        let rec = al_core::FlightRecorder::new(al_core::ProvenanceMetadata::new(
            "wic-ico-tiff-unit",
            "AnotherLayer",
            "dev",
            al_core::HostCpuFeatures::default(),
            false,
            al_core::RunKind::SyntheticUnitHarness,
        ));
        let h_tiff = vfs
            .create_file("T:\\test.tiff", true, &rec)
            .expect("open test.tiff");
        default_os_ext().wic.attach_vfs(Arc::clone(&vfs));

        let create_stream_on_hglobal: unsafe extern "win64" fn(
            *mut c_void,
            i32,
            *mut *mut c_void,
        ) -> i32 = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("ole32.dll", "CreateStreamOnHGlobal").unwrap() as usize,
            )
        };
        let make_stream = |bytes: &[u8]| -> *mut c_void {
            let mut stm: *mut c_void = ptr::null_mut();
            unsafe {
                assert_eq!(create_stream_on_hglobal(ptr::null_mut(), 1, &mut stm), S_OK);
                let stm_write: unsafe extern "win64" fn(
                    *mut c_void,
                    *const u8,
                    u32,
                    *mut u32,
                ) -> i32 = vslot(stm, 4);
                let mut written = 0u32;
                assert_eq!(
                    stm_write(stm, bytes.as_ptr(), bytes.len() as u32, &mut written),
                    S_OK
                );
            }
            stm
        };

        unsafe {
            let mut factory: *mut c_void = ptr::null_mut();
            assert_eq!(hle_wic_create_imaging_factory_proxy(0, &mut factory), S_OK);
            let rel: FnRelease = vslot(factory, 2);
            let dec_from_file: FnCreateDecFile = vslot(factory, 3);
            let dec_from_stream: FnCreateDecStream = vslot(factory, 4);
            let dec_from_handle: FnCreateDecFromHandle = vslot(factory, 5);
            let dec_by_fmt: FnCreateDecByFmt = vslot(factory, 7);
            let create_conv: FnCreateFmtConv = vslot(factory, 10);

            // 1. Auto-detect multi-frame ICO from stream.
            let ico_stm = make_stream(&ico);
            assert!(!ico_stm.is_null());
            let mut ico_dec: *mut c_void = ptr::null_mut();
            assert_eq!(
                dec_from_stream(factory, ico_stm, ptr::null(), 0, &mut ico_dec),
                S_OK
            );
            let get_cont: FnGetContainer = vslot(ico_dec, 5);
            let get_fc: FnGetFrameCount = vslot(ico_dec, 12);
            let get_frame: FnGetFrame = vslot(ico_dec, 13);
            let mut cont = Guid::new(0, 0, 0, [0; 8]);
            assert_eq!(get_cont(ico_dec, &mut cont), S_OK);
            assert_eq!(cont, GUID_CONTAINER_FORMAT_ICO);
            let mut fc = 0u32;
            assert_eq!(get_fc(ico_dec, &mut fc), S_OK);
            assert_eq!(fc, 2);
            let mut f1: *mut c_void = ptr::null_mut();
            assert_eq!(get_frame(ico_dec, 1, &mut f1), S_OK);
            let copy_px: FnCopyPixels = vslot(f1, 7);
            let mut px = [0u8; 4];
            assert_eq!(copy_px(f1, ptr::null(), 4, 4, px.as_mut_ptr()), S_OK);
            assert_eq!(px, [255, 0, 0, 255]);
            assert_eq!(rel(f1), 0);
            assert_eq!(rel(ico_dec), 0);
            let rel_stm: FnRelease = vslot(ico_stm, 2);
            assert_eq!(rel_stm(ico_stm), 0);

            // 2. Auto-detect TIFF from file handle, verify DPI + format conversion.
            let mut tiff_dec: *mut c_void = ptr::null_mut();
            assert_eq!(
                dec_from_handle(factory, h_tiff.0 as usize, ptr::null(), 0, &mut tiff_dec),
                S_OK
            );
            assert_eq!(get_cont(tiff_dec, &mut cont), S_OK);
            assert_eq!(cont, GUID_CONTAINER_FORMAT_TIFF);
            let mut tf0: *mut c_void = ptr::null_mut();
            assert_eq!(get_frame(tiff_dec, 0, &mut tf0), S_OK);
            let get_res: FnGetRes = vslot(tf0, 5);
            let (mut dx, mut dy) = (0.0f64, 0.0f64);
            assert_eq!(get_res(tf0, &mut dx, &mut dy), S_OK);
            assert!((dx - 240.0).abs() < 1e-6);
            assert!((dy - 120.0).abs() < 1e-6);

            let mut conv: *mut c_void = ptr::null_mut();
            assert_eq!(create_conv(factory, &mut conv), S_OK);
            let conv_init: FnConvInit = vslot(conv, 8);
            assert_eq!(
                conv_init(
                    conv,
                    tf0,
                    &GUID_WIC_PIXEL_FORMAT_32BPP_BGRA,
                    0,
                    ptr::null_mut(),
                    0.0,
                    0
                ),
                S_OK
            );
            let mut bgra = [0u8; 8];
            let conv_copy: FnCopyPixels = vslot(conv, 7);
            assert_eq!(conv_copy(conv, ptr::null(), 8, 8, bgra.as_mut_ptr()), S_OK);
            assert_eq!(bgra, [0, 0, 255, 255, 128, 255, 0, 255]);
            let conv_res: FnGetRes = vslot(conv, 5);
            let (mut cdx, mut cdy) = (0.0f64, 0.0f64);
            assert_eq!(conv_res(conv, &mut cdx, &mut cdy), S_OK);
            assert!((cdx - 240.0).abs() < 1e-6);
            assert!((cdy - 120.0).abs() < 1e-6);
            assert_eq!(rel(conv), 0);
            assert_eq!(rel(tf0), 0);
            assert_eq!(rel(tiff_dec), 0);

            // 3. CreateDecoderFromFilename for ICO.
            let wpath = wide_z("T:\\test.ico");
            let mut fdec: *mut c_void = ptr::null_mut();
            assert_eq!(
                dec_from_file(factory, wpath.as_ptr(), ptr::null(), 0, 0, &mut fdec),
                S_OK
            );
            assert_eq!(get_cont(fdec, &mut cont), S_OK);
            assert_eq!(cont, GUID_CONTAINER_FORMAT_ICO);
            assert_eq!(rel(fdec), 0);

            // 4. CreateDecoder(GUID_ContainerFormatTiff) + Initialize + mismatch + double-init.
            let mut cdec: *mut c_void = ptr::null_mut();
            assert_eq!(
                dec_by_fmt(factory, &GUID_CONTAINER_FORMAT_TIFF, ptr::null(), &mut cdec),
                S_OK
            );
            let dec_init: FnDecInit = vslot(cdec, 4);
            let bad_stm = make_stream(&ico);
            assert_eq!(dec_init(cdec, bad_stm, 0), WINCODEC_ERR_BADHEADER);
            assert_eq!(rel_stm(bad_stm), 0);
            let ok_stm = make_stream(&tiff);
            assert_eq!(dec_init(cdec, ok_stm, 0), S_OK);
            assert_eq!(dec_init(cdec, ok_stm, 0), WINCODEC_ERR_WRONGSTATE);
            assert_eq!(rel_stm(ok_stm), 0);
            assert_eq!(rel(cdec), 0);

            // 5. CoCreateInstance via CLSID_WIC_ICO_DECODER & CLSID_WIC_TIFF_DECODER.
            let mut clsid_ico: *mut c_void = ptr::null_mut();
            assert_eq!(
                try_co_create_wic_factory(
                    &CLSID_WIC_ICO_DECODER,
                    ptr::null_mut(),
                    &IID_IWIC_BITMAP_DECODER,
                    &mut clsid_ico,
                ),
                Some(S_OK)
            );
            let ico_s2 = make_stream(&ico);
            assert_eq!(dec_init(clsid_ico, ico_s2, 0), S_OK);
            assert_eq!(rel_stm(ico_s2), 0);
            assert_eq!(rel(clsid_ico), 0);

            let mut clsid_tiff: *mut c_void = ptr::null_mut();
            assert_eq!(
                try_co_create_wic_factory(
                    &CLSID_WIC_TIFF_DECODER,
                    ptr::null_mut(),
                    &IID_IWIC_BITMAP_DECODER,
                    &mut clsid_tiff,
                ),
                Some(S_OK)
            );
            assert_eq!(rel(clsid_tiff), 0);

            assert_eq!(rel(factory), 0);
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
        assert_eq!(default_os_ext().wic.active_object_count(), 0);
    }

    #[test]
    fn wic_com_gif_clsid_and_codec_fuzz_safety() {
        let _global_guard = lock_global_os_ext_for_test();
        assert_eq!(default_os_ext().wic.active_object_count(), 0);
        let create_stream_on_hglobal: unsafe extern "win64" fn(
            *mut c_void,
            i32,
            *mut *mut c_void,
        ) -> i32 = unsafe {
            let addr =
                crate::win64_os_ext::lookup_win64_os_export("ole32.dll", "CreateStreamOnHGlobal")
                    .expect("CreateStreamOnHGlobal");
            std::mem::transmute(addr)
        };
        let make_stream = |bytes: &[u8]| -> *mut c_void {
            let mut stm: *mut c_void = ptr::null_mut();
            unsafe {
                assert_eq!(create_stream_on_hglobal(ptr::null_mut(), 1, &mut stm), S_OK);
                let stm_write: unsafe extern "win64" fn(
                    *mut c_void,
                    *const u8,
                    u32,
                    *mut u32,
                ) -> i32 = vslot(stm, 4);
                let mut written = 0u32;
                assert_eq!(
                    stm_write(stm, bytes.as_ptr(), bytes.len() as u32, &mut written),
                    S_OK
                );
            }
            stm
        };

        // 1. Minimal valid 2x1 GIF89a with transparency and verify CLSID_WICGifDecoder routing.
        // LZW min_code_size=2 (3-bit LSB-first codes: clear=4 (100), 0 (000), 1 (001), eoi=5 (101)).
        // Packed 12 bits: 0b1010_0100_0100 = 0x0A44 => bytes [0x44, 0x0A].
        let gif_valid: Vec<u8> = vec![
            b'G', b'I', b'F', b'8', b'9', b'a', 2, 0, 1, 0, 0x80, 0, 0, // LSD + 2-color GCT
            255, 0, 0, 0, 0, 255, // color 0 = red, color 1 = blue
            0x21, 0xF9, 4, 0x05, 0, 0, 1, 0, // GCE: disposal=1, transparent=1
            0x2C, 0, 0, 0, 0, 2, 0, 1, 0, 0, // Image Descriptor
            2, 2, 0x44, 0x0A, 0, // LZW data sub-block + terminator
            0x3B,
        ];

        unsafe {
            let mut dec: *mut c_void = ptr::null_mut();
            assert_eq!(
                try_co_create_wic_factory(
                    &CLSID_WIC_GIF_DECODER,
                    ptr::null_mut(),
                    &IID_IWIC_BITMAP_DECODER,
                    &mut dec,
                ),
                Some(S_OK)
            );
            type FnDecInit = unsafe extern "win64" fn(*mut c_void, *mut c_void, u32) -> i32;
            type FnDecCount = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;
            type FnDecFrame = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
            type FnRel = unsafe extern "win64" fn(*mut c_void) -> u32;
            type FnCopyPx =
                unsafe extern "win64" fn(*mut c_void, *const WicRect, u32, u32, *mut u8) -> i32;

            let dec_init: FnDecInit = vslot(dec, 4);
            let dec_count: FnDecCount = vslot(dec, 12);
            let dec_frame: FnDecFrame = vslot(dec, 13);
            let rel: FnRel = vslot(dec, 2);

            let stm = make_stream(&gif_valid);
            let rel_stm: FnRel = vslot(stm, 2);
            assert_eq!(dec_init(dec, stm, 0), S_OK);
            let mut nframes = 0u32;
            assert_eq!(dec_count(dec, &mut nframes), S_OK);
            assert_eq!(nframes, 1);

            let mut frame: *mut c_void = ptr::null_mut();
            assert_eq!(dec_frame(dec, 0, &mut frame), S_OK);
            let copy_px: FnCopyPx = vslot(frame, 7);
            let mut rgba = [0u8; 8];
            assert_eq!(copy_px(frame, ptr::null(), 8, 8, rgba.as_mut_ptr()), S_OK);
            assert_eq!(rgba, [255, 0, 0, 255, 0, 0, 0, 0]);
            let mut missing: *mut c_void = ptr::null_mut();
            assert_eq!(dec_frame(dec, 1, &mut missing), WINCODEC_ERR_FRAMEMISSING);
            assert!(missing.is_null());

            assert_eq!(rel(frame), 0);
            assert_eq!(rel_stm(stm), 0);
            assert_eq!(rel(dec), 0);
        }

        // 2. Deterministic malformed-input fuzz sweep for GIF, ICO, and WebP VP8L (zero panics).
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as u8
        };

        let prefixes: &[&[u8]] = &[
            b"GIF87a",
            b"GIF89a",
            &[0, 0, 1, 0, 1, 0],
            &[0, 0, 2, 0, 1, 0],
            b"RIFF\x20\x00\x00\x00WEBPVP8L\x14\x00\x00\x00\x2F",
            b"RIFF\x00\x00\x00\x00WEBPVP8 ",
        ];
        for &prefix in prefixes {
            for case in 0..64usize {
                let tail_len = (case * 7) % 96;
                let mut buf = prefix.to_vec();
                for _ in 0..tail_len {
                    buf.push(next_u8());
                }
                let _ = decode_image_frames_with_dpi(&buf);
            }
        }
        // Single-byte mutations on valid GIF89a header/body.
        for i in 0..gif_valid.len() {
            let mut mut_gif = gif_valid.clone();
            mut_gif[i] ^= 0xFF;
            let _ = decode_image_frames_with_dpi(&mut_gif);
        }
        // Empty and tiny buffers.
        for len in 0..16usize {
            let buf = vec![0xAAu8; len];
            let _ = decode_image_frames_with_dpi(&buf);
        }
        assert_eq!(default_os_ext().wic.active_object_count(), 0);
    }

    #[test]
    fn create_stream_initialize_from_memory_and_decode_bmp() {
        let _global_guard = lock_global_os_ext_for_test();
        let mut fac_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                try_co_create_wic_factory(
                    &CLSID_WIC_IMAGING_FACTORY,
                    ptr::null_mut(),
                    &IID_IWIC_IMAGING_FACTORY,
                    &mut fac_ptr,
                )
            },
            Some(S_OK)
        );
        let fac_vtbl = unsafe { *(fac_ptr.cast::<*const *const c_void>()) };
        let create_stream: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute_copy(&*fac_vtbl.add(14)) };
        let mut stm_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_stream(fac_ptr, &mut stm_ptr) }, S_OK);
        assert!(!stm_ptr.is_null());

        // QI for IStream & IWICStream succeeds.
        let stm_vtbl = unsafe { *(stm_ptr.cast::<*const *const c_void>()) };
        let qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute_copy(&*stm_vtbl.add(0)) };
        let mut s1: *mut c_void = ptr::null_mut();
        let mut s2: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { qi(stm_ptr, &IID_ISTREAM, &mut s1) }, S_OK);
        assert_eq!(unsafe { qi(stm_ptr, &IID_IWIC_STREAM, &mut s2) }, S_OK);

        // Minimal 1x1 24-bit BMP (58 bytes).
        let mut bmp = [0u8; 58];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[2..6].copy_from_slice(&58u32.to_le_bytes());
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&1i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&1i32.to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        bmp[54..57].copy_from_slice(&[0x11, 0x22, 0x33]); // B, G, R

        let init_mem: unsafe extern "win64" fn(*mut c_void, *const u8, u32) -> i32 =
            unsafe { std::mem::transmute_copy(&*stm_vtbl.add(16)) };
        assert_eq!(
            unsafe { init_mem(stm_ptr, bmp.as_ptr(), bmp.len() as u32) },
            S_OK
        );

        let create_dec: unsafe extern "win64" fn(
            *mut c_void,
            *mut c_void,
            *const Guid,
            u32,
            *mut *mut c_void,
        ) -> i32 = unsafe { std::mem::transmute_copy(&*fac_vtbl.add(4)) };
        let mut dec_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { create_dec(fac_ptr, stm_ptr, ptr::null(), 0, &mut dec_ptr) },
            S_OK
        );
        assert!(!dec_ptr.is_null());

        let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            unsafe { std::mem::transmute_copy(&*stm_vtbl.add(2)) };
        unsafe {
            release(dec_ptr);
            release(s2);
            release(s1);
            release(stm_ptr);
            release(fac_ptr);
        }
        assert_eq!(default_os_ext().wic.active_object_count(), 0);
    }

    #[test]
    fn wic_bitmap_scaler_com_fant_nearest_and_bilinear() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut fac_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { default_os_ext().wic.create_factory(&mut fac_ptr) },
            S_OK
        );
        let fac_vtbl = unsafe { *fac_ptr.cast::<*const *const c_void>() };

        // 4x4 quadrant BGRA image: TL=Red, TR=Green, BL=Blue, BR=Yellow
        let mut src = [0u8; 4 * 4 * 4];
        for y in 0..4usize {
            for x in 0..4usize {
                let c = match (x < 2, y < 2) {
                    (true, true) => [0u8, 0, 255, 255],
                    (false, true) => [0u8, 255, 0, 255],
                    (true, false) => [255u8, 0, 0, 255],
                    (false, false) => [0u8, 255, 255, 255],
                };
                let off = (y * 4 + x) * 4;
                src[off..off + 4].copy_from_slice(&c);
            }
        }

        let create_bmp: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            *const Guid,
            u32,
            u32,
            *const u8,
            *mut *mut c_void,
        ) -> i32 = unsafe { std::mem::transmute_copy(&*fac_vtbl.add(20)) };
        let mut bmp_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_bmp(
                    fac_ptr,
                    4,
                    4,
                    &GUID_WIC_PIXEL_FORMAT_32BPP_BGRA,
                    16,
                    src.len() as u32,
                    src.as_ptr(),
                    &mut bmp_ptr,
                )
            },
            S_OK
        );

        let create_scaler: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute_copy(&*fac_vtbl.add(11)) };
        let mut scaler_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_scaler(fac_ptr, &mut scaler_ptr) }, S_OK);
        assert!(!scaler_ptr.is_null());

        let sc_vtbl = unsafe { *scaler_ptr.cast::<*const *const c_void>() };
        let qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute_copy(&*sc_vtbl.add(0)) };
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            unsafe { std::mem::transmute_copy(&*sc_vtbl.add(2)) };
        let get_size: unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32 =
            unsafe { std::mem::transmute_copy(&*sc_vtbl.add(3)) };
        let copy_pixels: unsafe extern "win64" fn(
            *mut c_void,
            *const WicRect,
            u32,
            u32,
            *mut u8,
        ) -> i32 = unsafe { std::mem::transmute_copy(&*sc_vtbl.add(7)) };
        let init_scaler: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, u32) -> i32 =
            unsafe { std::mem::transmute_copy(&*sc_vtbl.add(8)) };

        // QueryInterface for IID_IWIC_BITMAP_SCALER succeeds
        let mut qi_out: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { qi(scaler_ptr, &IID_IWIC_BITMAP_SCALER, &mut qi_out) },
            S_OK
        );
        unsafe { release(qi_out) };

        // Fant downscale 4x4 -> 2x2
        assert_eq!(unsafe { init_scaler(scaler_ptr, bmp_ptr, 2, 2, 3) }, S_OK);
        let mut w = 0u32;
        let mut h = 0u32;
        assert_eq!(unsafe { get_size(scaler_ptr, &mut w, &mut h) }, S_OK);
        assert_eq!((w, h), (2, 2));

        let mut dst = [0u8; 2 * 2 * 4];
        assert_eq!(
            unsafe {
                copy_pixels(
                    scaler_ptr,
                    ptr::null(),
                    8,
                    dst.len() as u32,
                    dst.as_mut_ptr(),
                )
            },
            S_OK
        );
        assert_eq!(&dst[0..4], &[0, 0, 255, 255]); // TL red
        assert_eq!(&dst[4..8], &[0, 255, 0, 255]); // TR green
        assert_eq!(&dst[8..12], &[255, 0, 0, 255]); // BL blue
        assert_eq!(&dst[12..16], &[0, 255, 255, 255]); // BR yellow

        // Re-initializing returns WINCODEC_ERR_WRONGSTATE
        assert_eq!(
            unsafe { init_scaler(scaler_ptr, bmp_ptr, 2, 2, 0) },
            WINCODEC_ERR_WRONGSTATE
        );

        unsafe {
            release(scaler_ptr);
            release(bmp_ptr);
            release(fac_ptr);
        }
        assert_eq!(default_os_ext().wic.active_object_count(), 0);
    }

    #[test]
    fn wic_com_clipper_and_flip_rotator_chain() {
        let _guard = crate::win64_os_ext::lock_global_os_ext_for_test();
        let mut fac_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { default_os_ext().wic.create_factory(&mut fac_ptr) },
            S_OK
        );
        let fac_vtbl = unsafe { *fac_ptr.cast::<*const *const c_void>() };
        let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
            unsafe { std::mem::transmute_copy(&*fac_vtbl.add(2)) };
        let create_clipper: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute_copy(&*fac_vtbl.add(12)) };
        let create_fr: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute_copy(&*fac_vtbl.add(13)) };
        let create_bmp: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            *const Guid,
            u32,
            u32,
            *const u8,
            *mut *mut c_void,
        ) -> i32 = unsafe { std::mem::transmute_copy(&*fac_vtbl.add(20)) };

        // 4x4 BGRA32: TL=Red, TR=Green, BL=Blue, BR=Yellow; white marker at (0,0)
        let r = [0u8, 0, 255, 255];
        let g = [0u8, 255, 0, 255];
        let b = [255u8, 0, 0, 255];
        let y = [0u8, 255, 255, 255];
        let w = [255u8, 255, 255, 255];
        let mut px = Vec::with_capacity(4 * 4 * 4);
        for row in [[w, r, g, g], [r, r, g, g], [b, b, y, y], [b, b, y, y]] {
            for p in row {
                px.extend_from_slice(&p);
            }
        }
        let mut bmp_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_bmp(
                    fac_ptr,
                    4,
                    4,
                    &GUID_WIC_PIXEL_FORMAT_32BPP_BGRA,
                    16,
                    px.len() as u32,
                    px.as_ptr(),
                    &mut bmp_ptr,
                )
            },
            S_OK
        );

        // Test clipper (TL 2x2)
        let mut clip_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_clipper(fac_ptr, &mut clip_ptr) }, S_OK);
        let c_vtbl = unsafe { *clip_ptr.cast::<*const *const c_void>() };
        let c_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute_copy(&*c_vtbl.add(0)) };
        let c_get_size: unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32 =
            unsafe { std::mem::transmute_copy(&*c_vtbl.add(3)) };
        let c_copy: unsafe extern "win64" fn(
            *mut c_void,
            *const WicRect,
            u32,
            u32,
            *mut u8,
        ) -> i32 = unsafe { std::mem::transmute_copy(&*c_vtbl.add(7)) };
        let c_init: unsafe extern "win64" fn(*mut c_void, *mut c_void, *const WicRect) -> i32 =
            unsafe { std::mem::transmute_copy(&*c_vtbl.add(8)) };

        let mut qi_out: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { c_qi(clip_ptr, &IID_IWIC_BITMAP_CLIPPER, &mut qi_out) },
            S_OK
        );
        unsafe { release(qi_out) };

        // Out-of-bounds clip rejected
        let bad_rc = WicRect {
            x: 3,
            y: 0,
            width: 2,
            height: 2,
        };
        assert_eq!(unsafe { c_init(clip_ptr, bmp_ptr, &bad_rc) }, E_INVALIDARG);

        let rc = WicRect {
            x: 0,
            y: 0,
            width: 2,
            height: 2,
        };
        assert_eq!(unsafe { c_init(clip_ptr, bmp_ptr, &rc) }, S_OK);
        assert_eq!(
            unsafe { c_init(clip_ptr, bmp_ptr, &rc) },
            WINCODEC_ERR_WRONGSTATE
        );

        let (mut cw, mut ch) = (0u32, 0u32);
        assert_eq!(unsafe { c_get_size(clip_ptr, &mut cw, &mut ch) }, S_OK);
        assert_eq!((cw, ch), (2, 2));

        let mut cbuf = [0u8; 16];
        assert_eq!(
            unsafe { c_copy(clip_ptr, ptr::null(), 8, 16, cbuf.as_mut_ptr()) },
            S_OK
        );
        assert_eq!(&cbuf[0..4], &w);
        assert_eq!(&cbuf[4..8], &r);

        // Chain FlipRotator (Rotate90) on clipped 2x2: (0,0) white -> (1,0)
        let mut fr_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_fr(fac_ptr, &mut fr_ptr) }, S_OK);
        let fr_vtbl = unsafe { *fr_ptr.cast::<*const *const c_void>() };
        let fr_qi: unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute_copy(&*fr_vtbl.add(0)) };
        let fr_copy: unsafe extern "win64" fn(
            *mut c_void,
            *const WicRect,
            u32,
            u32,
            *mut u8,
        ) -> i32 = unsafe { std::mem::transmute_copy(&*fr_vtbl.add(7)) };
        let fr_init: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32) -> i32 =
            unsafe { std::mem::transmute_copy(&*fr_vtbl.add(8)) };

        let mut fr_qi_out: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { fr_qi(fr_ptr, &IID_IWIC_BITMAP_FLIP_ROTATOR, &mut fr_qi_out) },
            S_OK
        );
        unsafe { release(fr_qi_out) };

        assert_eq!(unsafe { fr_init(fr_ptr, clip_ptr, 0x100) }, E_INVALIDARG);
        assert_eq!(
            unsafe { fr_init(fr_ptr, clip_ptr, WIC_BITMAP_TRANSFORM_ROTATE_90) },
            S_OK
        );
        assert_eq!(
            unsafe { fr_init(fr_ptr, clip_ptr, WIC_BITMAP_TRANSFORM_ROTATE_180) },
            WINCODEC_ERR_WRONGSTATE
        );

        let mut rbuf = [0u8; 16];
        assert_eq!(
            unsafe { fr_copy(fr_ptr, ptr::null(), 8, 16, rbuf.as_mut_ptr()) },
            S_OK
        );
        assert_eq!(&rbuf[0..4], &r); // BL -> TL
        assert_eq!(&rbuf[4..8], &w); // TL -> TR

        // Test unit-level non-square Rotate90/270 and FlipH/FlipV
        let src = DecodedImage {
            width: 4,
            height: 4,
            format: WicPixelFormat::Bgra32,
            container: GUID_CONTAINER_FORMAT_BMP,
            pixels: px,
        };
        let rot180 = src.flip_rotate(WIC_BITMAP_TRANSFORM_ROTATE_180).unwrap();
        assert_eq!(&rot180.pixels[(3 * 4 + 3) * 4..(3 * 4 + 4) * 4], &w);
        assert_eq!(&rot180.pixels[0..4], &y);
        let flip_hv = src
            .flip_rotate(WIC_BITMAP_TRANSFORM_FLIP_HORIZONTAL | WIC_BITMAP_TRANSFORM_FLIP_VERTICAL)
            .unwrap();
        assert_eq!(flip_hv, rot180);
        let rot270 = src.flip_rotate(WIC_BITMAP_TRANSFORM_ROTATE_270).unwrap();
        assert_eq!(&rot270.pixels[(3 * 4) * 4..(3 * 4 + 1) * 4], &w); // TL -> BL

        unsafe {
            release(fr_ptr);
            release(clip_ptr);
            release(bmp_ptr);
            release(fac_ptr);
        }
        assert_eq!(default_os_ext().wic.active_object_count(), 0);
    }

    #[test]
    fn entry633_create_bitmap_lock_and_stream_write() {
        let wic = WicState::new();
        let mut fac_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { wic.create_factory(&mut fac_ptr) }, S_OK);
        assert!(!fac_ptr.is_null());

        let release: unsafe extern "win64" fn(*mut c_void) -> u32 = unsafe {
            let vtbl = *fac_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(2))
        };
        let create_bmp: unsafe extern "win64" fn(
            *mut c_void,
            u32,
            u32,
            *const Guid,
            u32,
            *mut *mut c_void,
        ) -> i32 = unsafe {
            let vtbl = *fac_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(17))
        };
        let create_stream: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 = unsafe {
            let vtbl = *fac_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(14))
        };

        // Invalid cache option rejected
        let mut bad_bmp: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_bmp(
                    fac_ptr,
                    8,
                    8,
                    &GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA,
                    9,
                    &mut bad_bmp,
                )
            },
            E_INVALIDARG
        );

        // Create 4x4 PBGRA bitmap
        let mut bmp_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe {
                create_bmp(
                    fac_ptr,
                    4,
                    4,
                    &GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA,
                    2,
                    &mut bmp_ptr,
                )
            },
            S_OK
        );
        assert!(!bmp_ptr.is_null());

        let bmp_lock: unsafe extern "win64" fn(
            *mut c_void,
            *const WicRect,
            u32,
            *mut *mut c_void,
        ) -> i32 = unsafe {
            let vtbl = *bmp_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(8))
        };
        let bmp_set_res: unsafe extern "win64" fn(*mut c_void, f64, f64) -> i32 = unsafe {
            let vtbl = *bmp_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(10))
        };
        let bmp_get_res: unsafe extern "win64" fn(*mut c_void, *mut f64, *mut f64) -> i32 = unsafe {
            let vtbl = *bmp_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(5))
        };
        let bmp_copy: unsafe extern "win64" fn(
            *mut c_void,
            *const WicRect,
            u32,
            u32,
            *mut u8,
        ) -> i32 = unsafe {
            let vtbl = *bmp_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(7))
        };

        // Set/Get resolution round-trip
        assert_eq!(unsafe { bmp_set_res(bmp_ptr, 144.0, 192.0) }, S_OK);
        let (mut dx, mut dy) = (0.0, 0.0);
        assert_eq!(unsafe { bmp_get_res(bmp_ptr, &mut dx, &mut dy) }, S_OK);
        assert!((dx - 144.0).abs() < 1e-6 && (dy - 192.0).abs() < 1e-6);

        // Lock sub-rect (1, 1, 2, 2) for write
        let rc = WicRect {
            x: 1,
            y: 1,
            width: 2,
            height: 2,
        };
        let mut lock_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { bmp_lock(bmp_ptr, &rc, WIC_BITMAP_LOCK_WRITE, &mut lock_ptr) },
            S_OK
        );
        let lock_get_sz: unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32 = unsafe {
            let vtbl = *lock_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(3))
        };
        let lock_get_stride: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32 = unsafe {
            let vtbl = *lock_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(4))
        };
        let lock_get_data: unsafe extern "win64" fn(*mut c_void, *mut u32, *mut *mut u8) -> i32 = unsafe {
            let vtbl = *lock_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(5))
        };
        let lock_get_pf: unsafe extern "win64" fn(*mut c_void, *mut Guid) -> i32 = unsafe {
            let vtbl = *lock_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(6))
        };

        let (mut lw, mut lh, mut stride, mut bsz) = (0u32, 0u32, 0u32, 0u32);
        let mut data: *mut u8 = ptr::null_mut();
        let mut pf = Guid::new(0, 0, 0, [0; 8]);
        assert_eq!(unsafe { lock_get_sz(lock_ptr, &mut lw, &mut lh) }, S_OK);
        assert_eq!((lw, lh), (2, 2));
        assert_eq!(unsafe { lock_get_stride(lock_ptr, &mut stride) }, S_OK);
        assert_eq!(stride, 8);
        assert_eq!(
            unsafe { lock_get_data(lock_ptr, &mut bsz, &mut data) },
            S_OK
        );
        assert_eq!(bsz, 16);
        assert_eq!(unsafe { lock_get_pf(lock_ptr, &mut pf) }, S_OK);
        assert_eq!(pf, GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA);

        let pixel = [0x11u8, 0x22, 0x33, 0xFF];
        unsafe {
            ptr::copy_nonoverlapping(pixel.as_ptr(), data, 4);
            release(lock_ptr);
        }

        // Verify writeback committed into bitmap on unlock
        let mut out_px = [0u8; 64];
        assert_eq!(
            unsafe { bmp_copy(bmp_ptr, ptr::null(), 16, 64, out_px.as_mut_ptr()) },
            S_OK
        );
        assert_eq!(&out_px[0..4], &[0, 0, 0, 0]);
        assert_eq!(&out_px[20..24], &pixel);

        // Verify invalid lock flags rejected
        let mut bad_lock: *mut c_void = ptr::null_mut();
        assert_eq!(
            unsafe { bmp_lock(bmp_ptr, ptr::null(), 0, &mut bad_lock) },
            E_INVALIDARG
        );

        // Verify IWICStream::InitializeFromFilename(GENERIC_WRITE) writes to disk via VFS
        let tmp_dir = std::env::temp_dir().join(format!("al_wic_633_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let vfs = Arc::new(VfsRouter::new(Arc::new(std::sync::atomic::AtomicU64::new(
            1,
        ))));
        vfs.mount_root("W:\\", &tmp_dir).unwrap();
        let wic_vfs = WicState::new();
        wic_vfs.attach_vfs(vfs);
        let mut fac_vfs: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { wic_vfs.create_factory(&mut fac_vfs) }, S_OK);
        let mut stm_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { create_stream(fac_vfs, &mut stm_ptr) }, S_OK);
        let init_file: unsafe extern "win64" fn(*mut c_void, *const u16, u32) -> i32 = unsafe {
            let vtbl = *stm_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(15))
        };
        let stm_write: unsafe extern "win64" fn(*mut c_void, *const u8, u32, *mut u32) -> i32 = unsafe {
            let vtbl = *stm_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(4))
        };
        let stm_commit: unsafe extern "win64" fn(*mut c_void, u32) -> i32 = unsafe {
            let vtbl = *stm_ptr.cast::<*const *const c_void>();
            std::mem::transmute_copy(&*vtbl.add(8))
        };
        let guest_file: Vec<u16> = "W:\\out.bin\0".encode_utf16().collect();
        const GENERIC_WRITE: u32 = 0x4000_0000;
        assert_eq!(
            unsafe { init_file(stm_ptr, guest_file.as_ptr(), GENERIC_WRITE) },
            S_OK
        );
        let payload = b"wic-stream-write-ok";
        let mut written = 0u32;
        assert_eq!(
            unsafe {
                stm_write(
                    stm_ptr,
                    payload.as_ptr(),
                    payload.len() as u32,
                    &mut written,
                )
            },
            S_OK
        );
        assert_eq!(written as usize, payload.len());
        assert_eq!(unsafe { stm_commit(stm_ptr, 0) }, S_OK);
        assert_eq!(std::fs::read(tmp_dir.join("out.bin")).unwrap(), payload);

        unsafe {
            release(stm_ptr);
            release(fac_vfs);
            release(bmp_ptr);
            release(fac_ptr);
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
        assert_eq!(wic.active_object_count(), 0);
        assert_eq!(wic_vfs.active_object_count(), 0);
    }

    fn build_png_16bit(width: u32, height: u32, color_type: u8, raw_scanlines: &[u8]) -> Vec<u8> {
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[16, color_type, 0, 0, 0]);
        png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&png_chunk(b"IDAT", &zlib_stored(raw_scanlines)));
        png.extend_from_slice(&png_chunk(b"IEND", &[]));
        png
    }

    fn build_bmp_bitfields(
        width: u32,
        height: i32,
        masks: [u32; 3],
        bf_off_bits: u32,
        rows: &[Vec<u8>],
    ) -> Vec<u8> {
        let abs_h = height.unsigned_abs() as usize;
        let row_bytes = (width as usize) * 4;
        let header_len = bf_off_bits as usize;
        let file_size = header_len.max(66) + row_bytes * abs_h;
        let mut out = vec![0u8; file_size];
        out[0..2].copy_from_slice(b"BM");
        out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
        out[10..14].copy_from_slice(&bf_off_bits.to_le_bytes());
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&(width as i32).to_le_bytes());
        out[22..26].copy_from_slice(&height.to_le_bytes());
        out[26..28].copy_from_slice(&1u16.to_le_bytes());
        out[28..30].copy_from_slice(&32u16.to_le_bytes());
        out[30..34].copy_from_slice(&3u32.to_le_bytes()); // BI_BITFIELDS
        for (i, m) in masks.iter().enumerate() {
            let off = 54 + i * 4;
            out[off..off + 4].copy_from_slice(&m.to_le_bytes());
        }
        for (idx, row) in rows.iter().enumerate() {
            let off = header_len + idx * row_bytes;
            if off + row_bytes <= out.len() {
                out[off..off + row_bytes].copy_from_slice(&row[..row_bytes]);
            }
        }
        out
    }

    #[test]
    fn entry670_format_converter_high_bit_depth_and_premul_roundtrip() {
        let _global_guard = lock_global_os_ext_for_test();

        // Exhaustive 8-bit <-> 16-bit exact round-trip for all 256 byte values.
        for v in 0u8..=255 {
            assert_eq!(u16_to_u8(u8_to_u16(v)), v);
        }
        // Exhaustive 16-bit -> float -> 16-bit round-trip check across key steps.
        for v in (0u16..=65_535)
            .step_by(257)
            .chain([1, 32_767, 32_768, 65_534])
        {
            let f = f32::from(v) / 65_535.0;
            assert_eq!(f32_to_u16(f), v);
        }
        // Float clamping for NaN, infinities, and out-of-range HDR values.
        assert_eq!(f32_to_u16(f32::NAN), 0);
        assert_eq!(f32_to_u16(f32::NEG_INFINITY), 0);
        assert_eq!(f32_to_u16(-0.5), 0);
        assert_eq!(f32_to_u16(1.5), 65_535);
        assert_eq!(f32_to_u16(f32::INFINITY), 65_535);
        assert_eq!(f32_to_u8(f32::NAN), 0);
        assert_eq!(f32_to_u8(-0.25), 0);
        assert_eq!(f32_to_u8(2.0), 255);

        // Premultiplied alpha <-> straight BGRA/RGBA round-trip math.
        let bgra_src = [
            // B, G, R, A
            50u8, 100, 200, 255, // opaque
            50, 100, 200, 128, // half alpha
            255, 128, 0, 127, // odd alpha
            123, 45, 67, 0, // fully transparent
            200, 100, 50, 1, // near-zero alpha
        ];
        let bgra_img = DecodedImage {
            width: 5,
            height: 1,
            format: WicPixelFormat::Bgra32,
            container: Guid::new(0, 0, 0, [0; 8]),
            pixels: bgra_src.to_vec(),
        };
        let pbgra = bgra_img
            .convert(WicPixelFormat::Pbgra32)
            .expect("BGRA -> PBGRA");
        assert_eq!(&pbgra.pixels[0..4], &[50, 100, 200, 255]);
        assert_eq!(&pbgra.pixels[4..8], &[25, 50, 100, 128]);
        assert_eq!(&pbgra.pixels[8..12], &[127, 64, 0, 127]);
        assert_eq!(&pbgra.pixels[12..16], &[0, 0, 0, 0]);
        assert_eq!(&pbgra.pixels[16..20], &[1, 0, 0, 1]);

        let back_bgra = pbgra
            .convert(WicPixelFormat::Bgra32)
            .expect("PBGRA -> BGRA");
        assert_eq!(&back_bgra.pixels[0..4], &[50, 100, 200, 255]);
        assert_eq!(&back_bgra.pixels[4..8], &[50, 100, 199, 128]);
        assert_eq!(&back_bgra.pixels[8..12], &[255, 129, 0, 127]);
        assert_eq!(&back_bgra.pixels[12..16], &[0, 0, 0, 0]);
        assert_eq!(&back_bgra.pixels[16..20], &[255, 0, 0, 1]);

        // Straight RGBA <-> PBGRA round-trip.
        let rgba_from_pbgra = pbgra
            .convert(WicPixelFormat::Rgba32)
            .expect("PBGRA -> RGBA");
        assert_eq!(&rgba_from_pbgra.pixels[0..4], &[200, 100, 50, 255]);
        assert_eq!(&rgba_from_pbgra.pixels[4..8], &[199, 100, 50, 128]);
        assert_eq!(&rgba_from_pbgra.pixels[12..16], &[0, 0, 0, 0]);

        // Out-of-range premultiplied pixel (channel > alpha) clamps cleanly to 255.
        let oob_pbgra = DecodedImage {
            width: 1,
            height: 1,
            format: WicPixelFormat::Pbgra32,
            container: Guid::new(0, 0, 0, [0; 8]),
            pixels: vec![200, 150, 100, 50],
        };
        let oob_bgra = oob_pbgra.convert(WicPixelFormat::Bgra32).unwrap();
        assert_eq!(oob_bgra.pixels, vec![255, 255, 255, 50]);

        // COM-level tests for all 9 pixel formats (CanConvert, Initialize, CopyPixels, WICConvertBitmapSource, 16-bit PNG decode).
        let wic = WicState::new();
        let mut fac_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { wic.create_factory(&mut fac_ptr) }, S_OK);
        let fac_vtbl = unsafe { *fac_ptr.cast::<*const *const c_void>() };
        let release: FnRelease = unsafe { vslot(fac_ptr, 2) };
        let create_conv: FnCreateFmtConv = unsafe { vslot(fac_ptr, 10) };
        let create_bmp_mem: FnCreateBmpMem = unsafe { vslot(fac_ptr, 20) };
        let create_dec_stream: FnCreateDecStream = unsafe { vslot(fac_ptr, 4) };
        let create_stream: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute_copy(&*fac_vtbl.add(14)) };

        let all_guids = [
            GUID_WIC_PIXEL_FORMAT_8BPP_GRAY,
            GUID_WIC_PIXEL_FORMAT_24BPP_BGR,
            GUID_WIC_PIXEL_FORMAT_24BPP_RGB,
            GUID_WIC_PIXEL_FORMAT_32BPP_BGRA,
            GUID_WIC_PIXEL_FORMAT_32BPP_PBGRA,
            GUID_WIC_PIXEL_FORMAT_32BPP_RGBA,
            GUID_WIC_PIXEL_FORMAT_48BPP_RGB,
            GUID_WIC_PIXEL_FORMAT_64BPP_RGBA,
            GUID_WIC_PIXEL_FORMAT_128BPP_RGBA_FLOAT,
        ];
        let unknown_guid = Guid::new(0xDEAD_BEEF, 0, 0, [0; 8]);

        unsafe {
            let mut conv_probe: *mut c_void = ptr::null_mut();
            assert_eq!(create_conv(fac_ptr, &mut conv_probe), S_OK);
            let can_conv: FnCanConvert = vslot(conv_probe, 9);
            for src_g in &all_guids {
                for dst_g in &all_guids {
                    let mut can = 0i32;
                    assert_eq!(can_conv(conv_probe, src_g, dst_g, &mut can), S_OK);
                    assert_eq!(can, 1, "expected CanConvert=1 for all supported pairs");
                }
            }
            let mut can = 1i32;
            assert_eq!(
                can_conv(
                    conv_probe,
                    &GUID_WIC_PIXEL_FORMAT_64BPP_RGBA,
                    &unknown_guid,
                    &mut can
                ),
                S_OK
            );
            assert_eq!(can, 0);
            assert_eq!(release(conv_probe), 0);

            // 64bppRGBA -> 48bppRGB -> 128bppRGBAFloat -> 8bppGray -> 64bppRGBA.
            let mut rgba64_src = Vec::new();
            for ch in [10_000u16, 32_768, 50_000, 40_000] {
                rgba64_src.extend_from_slice(&ch.to_le_bytes());
            }
            let mut bmp64: *mut c_void = ptr::null_mut();
            assert_eq!(
                create_bmp_mem(
                    fac_ptr,
                    1,
                    1,
                    &GUID_WIC_PIXEL_FORMAT_64BPP_RGBA,
                    8,
                    8,
                    rgba64_src.as_ptr(),
                    &mut bmp64,
                ),
                S_OK
            );

            // 64bppRGBA -> 48bppRGB drops alpha with zero loss on R, G, B.
            let mut conv48: *mut c_void = ptr::null_mut();
            assert_eq!(create_conv(fac_ptr, &mut conv48), S_OK);
            let c48_init: FnConvInit = vslot(conv48, 8);
            let c48_fmt: FnGetFmt = vslot(conv48, 4);
            let c48_copy: FnCopyPixels = vslot(conv48, 7);
            assert_eq!(
                c48_init(
                    conv48,
                    bmp64,
                    &GUID_WIC_PIXEL_FORMAT_48BPP_RGB,
                    0,
                    ptr::null_mut(),
                    0.0,
                    0
                ),
                S_OK
            );
            let mut out_fmt = unknown_guid;
            assert_eq!(c48_fmt(conv48, &mut out_fmt), S_OK);
            assert_eq!(out_fmt, GUID_WIC_PIXEL_FORMAT_48BPP_RGB);
            let mut rgb48_out = [0u8; 6];
            assert_eq!(
                c48_copy(conv48, ptr::null(), 6, 6, rgb48_out.as_mut_ptr()),
                S_OK
            );
            assert_eq!(read_u16_le(&rgb48_out, 0), 10_000);
            assert_eq!(read_u16_le(&rgb48_out, 2), 32_768);
            assert_eq!(read_u16_le(&rgb48_out, 4), 50_000);

            // 64bppRGBA -> 128bppRGBAFloat -> 64bppRGBA exact round-trip via WICConvertBitmapSource.
            let mut float_src: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_wic_convert_bitmap_source(
                    &GUID_WIC_PIXEL_FORMAT_128BPP_RGBA_FLOAT,
                    bmp64,
                    &mut float_src
                ),
                S_OK
            );
            let float_copy: FnCopyPixels = vslot(float_src, 7);
            let mut float_out = [0u8; 16];
            assert_eq!(
                float_copy(float_src, ptr::null(), 16, 16, float_out.as_mut_ptr()),
                S_OK
            );
            assert!((read_f32_le(&float_out, 0) - 10_000.0 / 65_535.0).abs() < 1e-6);
            assert!((read_f32_le(&float_out, 4) - 32_768.0 / 65_535.0).abs() < 1e-6);
            assert!((read_f32_le(&float_out, 8) - 50_000.0 / 65_535.0).abs() < 1e-6);
            assert!((read_f32_le(&float_out, 12) - 40_000.0 / 65_535.0).abs() < 1e-6);

            let mut rt64: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_wic_convert_bitmap_source(
                    &GUID_WIC_PIXEL_FORMAT_64BPP_RGBA,
                    float_src,
                    &mut rt64
                ),
                S_OK
            );
            let rt64_copy: FnCopyPixels = vslot(rt64, 7);
            let mut rt64_out = [0u8; 8];
            assert_eq!(
                rt64_copy(rt64, ptr::null(), 8, 8, rt64_out.as_mut_ptr()),
                S_OK
            );
            assert_eq!(rt64_out, rgba64_src.as_slice());

            // 128bppRGBAFloat -> 8bppGray.
            let mut gray_src: *mut c_void = ptr::null_mut();
            assert_eq!(
                hle_wic_convert_bitmap_source(
                    &GUID_WIC_PIXEL_FORMAT_8BPP_GRAY,
                    float_src,
                    &mut gray_src
                ),
                S_OK
            );
            let gray_copy: FnCopyPixels = vslot(gray_src, 7);
            let mut gray_out = [0u8; 1];
            assert_eq!(
                gray_copy(gray_src, ptr::null(), 1, 1, gray_out.as_mut_ptr()),
                S_OK
            );
            let expected_gray =
                gray8_from_rgb8(u16_to_u8(10_000), u16_to_u8(32_768), u16_to_u8(50_000));
            assert_eq!(gray_out[0], expected_gray);

            // IWICBitmapLock read/write on 64bppRGBA bitmap.
            let bmp_lock: unsafe extern "win64" fn(
                *mut c_void,
                *const WicRect,
                u32,
                *mut *mut c_void,
            ) -> i32 = vslot(bmp64, 8);
            let mut lock_ptr: *mut c_void = ptr::null_mut();
            assert_eq!(
                bmp_lock(bmp64, ptr::null(), WIC_BITMAP_LOCK_WRITE, &mut lock_ptr),
                S_OK
            );
            let lock_pf: FnGetFmt = vslot(lock_ptr, 6);
            let lock_data: unsafe extern "win64" fn(*mut c_void, *mut u32, *mut *mut u8) -> i32 =
                vslot(lock_ptr, 5);
            let mut lpf = unknown_guid;
            assert_eq!(lock_pf(lock_ptr, &mut lpf), S_OK);
            assert_eq!(lpf, GUID_WIC_PIXEL_FORMAT_64BPP_RGBA);
            let mut bsz = 0u32;
            let mut dptr: *mut u8 = ptr::null_mut();
            assert_eq!(lock_data(lock_ptr, &mut bsz, &mut dptr), S_OK);
            assert_eq!(bsz, 8);
            let new_px = 60_000u16.to_le_bytes();
            ptr::copy_nonoverlapping(new_px.as_ptr(), dptr, 2);
            assert_eq!(release(lock_ptr), 0);
            let mut updated64 = [0u8; 8];
            let bmp64_copy: FnCopyPixels = vslot(bmp64, 7);
            assert_eq!(
                bmp64_copy(bmp64, ptr::null(), 8, 8, updated64.as_mut_ptr()),
                S_OK
            );
            assert_eq!(read_u16_le(&updated64, 0), 60_000);

            // 16-bit PNG decode end-to-end through COM (color_type=6 RGBA16 and color_type=2 RGB16 and 0 Gray16 and 4 GrayAlpha16).
            let png16_cases: &[(u8, Vec<u8>, Guid, Vec<u8>)] = &[
                (
                    6,
                    vec![0, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0],
                    GUID_WIC_PIXEL_FORMAT_64BPP_RGBA,
                    vec![0x34, 0x12, 0x78, 0x56, 0xBC, 0x9A, 0xF0, 0xDE],
                ),
                (
                    2,
                    vec![0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66],
                    GUID_WIC_PIXEL_FORMAT_48BPP_RGB,
                    vec![0x22, 0x11, 0x44, 0x33, 0x66, 0x55],
                ),
                (
                    0,
                    vec![0, 0xAB, 0xCD],
                    GUID_WIC_PIXEL_FORMAT_48BPP_RGB,
                    vec![0xCD, 0xAB, 0xCD, 0xAB, 0xCD, 0xAB],
                ),
                (
                    4,
                    vec![0, 0x12, 0x34, 0xFE, 0xDC],
                    GUID_WIC_PIXEL_FORMAT_64BPP_RGBA,
                    vec![0x34, 0x12, 0x34, 0x12, 0x34, 0x12, 0xDC, 0xFE],
                ),
            ];
            for (ct, raw, expected_guid, expected_le) in png16_cases {
                let png_bytes = build_png_16bit(1, 1, *ct, raw);
                let mut stm: *mut c_void = ptr::null_mut();
                assert_eq!(create_stream(fac_ptr, &mut stm), S_OK);
                let init_mem: unsafe extern "win64" fn(*mut c_void, *const u8, u32) -> i32 =
                    vslot(stm, 16);
                assert_eq!(
                    init_mem(stm, png_bytes.as_ptr(), png_bytes.len() as u32),
                    S_OK
                );
                let mut dec: *mut c_void = ptr::null_mut();
                assert_eq!(
                    create_dec_stream(fac_ptr, stm, ptr::null(), 0, &mut dec),
                    S_OK
                );
                let get_frame: FnGetFrame = vslot(dec, 13);
                let mut frame: *mut c_void = ptr::null_mut();
                assert_eq!(get_frame(dec, 0, &mut frame), S_OK);
                let f_fmt: FnGetFmt = vslot(frame, 4);
                let f_copy: FnCopyPixels = vslot(frame, 7);
                let mut got_fmt = unknown_guid;
                assert_eq!(f_fmt(frame, &mut got_fmt), S_OK);
                assert_eq!(got_fmt, *expected_guid);
                let mut got_px = vec![0u8; expected_le.len()];
                assert_eq!(
                    f_copy(
                        frame,
                        ptr::null(),
                        expected_le.len() as u32,
                        expected_le.len() as u32,
                        got_px.as_mut_ptr()
                    ),
                    S_OK
                );
                assert_eq!(got_px, *expected_le);
                assert_eq!(release(frame), 0);
                assert_eq!(release(dec), 0);
                assert_eq!(release(stm), 0);
            }

            // Invalid 16-bit indexed PNG (color_type=3, bit_depth=16) is rejected cleanly.
            let bad_idx16 = build_png_16bit(1, 1, 3, &[0, 0, 0]);
            assert_eq!(decode_png(&bad_idx16), Err(WINCODEC_ERR_BADHEADER));

            // 8-bit `decode_png` fallback accurately downsamples 16-bit RGBA PNG.
            let png16_rgba = build_png_16bit(
                1,
                1,
                6,
                &[0, 0xFF, 0xFF, 0x80, 0x80, 0x00, 0x00, 0x40, 0x40],
            );
            let down8 = decode_png(&png16_rgba).expect("decode_png 16-bit downsample");
            assert_eq!(down8.format, WicPixelFormat::Rgba32);
            assert_eq!(down8.pixels, vec![255, 128, 0, 64]);

            assert_eq!(release(gray_src), 0);
            assert_eq!(release(rt64), 0);
            assert_eq!(release(float_src), 0);
            assert_eq!(release(conv48), 0);
            assert_eq!(release(bmp64), 0);
            assert_eq!(release(fac_ptr), 0);
        }
        assert_eq!(wic.active_object_count(), 0);
    }

    #[test]
    fn entry670_bitmap_scaler_modes_edge_clamping_and_midpoints() {
        // 2x2 Gray8 image: [0, 100; 200, 255]
        let img = DecodedImage {
            width: 2,
            height: 2,
            format: WicPixelFormat::Gray8,
            container: GUID_CONTAINER_FORMAT_BMP,
            pixels: vec![0, 100, 200, 255],
        };

        // Upscale 2x2 -> 3x3 bilinear:
        // x=0 clamps to 0.0, x=1 is exact midpoint 0.5, x=2 clamps to 1.0!
        let lin = img
            .scale(3, 3, WIC_BITMAP_INTERPOLATION_MODE_LINEAR)
            .expect("bilinear 2x2->3x3");
        assert_eq!((lin.width, lin.height), (3, 3));
        assert_eq!(
            lin.pixels,
            vec![
                0, 50, 100, // y=0: left edge=0, mid=50, right edge=100
                100, 139,
                178, // y=1: left mid=100, center=(50+227.5)/2=138.75->139, right mid=177.5->178
                200, 228, 255, // y=2: left edge=200, mid=227.5->228, right edge=255
            ]
        );

        // Upscale 2x2 -> 4x4 NearestNeighbor.
        let nn = img
            .scale(4, 4, WIC_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR)
            .expect("nearest 2x2->4x4");
        assert_eq!(
            nn.pixels,
            vec![0, 0, 100, 100, 0, 0, 100, 100, 200, 200, 255, 255, 200, 200, 255, 255]
        );

        // Downscale 2x2 -> 1x1 Fant box average: (0 + 100 + 200 + 255) / 4 = 138.75 -> 139.
        let fant1 = img
            .scale(1, 1, WIC_BITMAP_INTERPOLATION_MODE_FANT)
            .expect("fant 2x2->1x1");
        assert_eq!(fant1.pixels, vec![139]);

        // Fractional Fant downscale 3x3 -> 2x2.
        let img3 = DecodedImage {
            width: 3,
            height: 3,
            format: WicPixelFormat::Gray8,
            container: GUID_CONTAINER_FORMAT_BMP,
            pixels: vec![0, 90, 180, 0, 90, 180, 0, 90, 180],
        };
        let fant2 = img3
            .scale(2, 2, WIC_BITMAP_INTERPOLATION_MODE_FANT)
            .expect("fant 3x3->2x2");
        // x0 spans [0, 1.5): weight 1.0*0 + 0.5*90 = 45 / 1.5 = 30.
        // x1 spans [1.5, 3.0): weight 0.5*90 + 1.0*180 = 225 / 1.5 = 150.
        assert_eq!(fant2.pixels, vec![30, 150, 30, 150]);

        // Mixed scale (downscale X, upscale Y) with Fant.
        let mixed = img3
            .scale(2, 4, WIC_BITMAP_INTERPOLATION_MODE_FANT)
            .expect("fant 3x3->2x4");
        assert_eq!((mixed.width, mixed.height), (2, 4));
        assert_eq!(mixed.pixels, vec![30, 150, 30, 150, 30, 150, 30, 150]);

        // 1x1 source upscaled to 3x2 clamps cleanly on all modes.
        let dot = DecodedImage {
            width: 1,
            height: 1,
            format: WicPixelFormat::Gray8,
            container: GUID_CONTAINER_FORMAT_BMP,
            pixels: vec![77],
        };
        for mode in [
            WIC_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR,
            WIC_BITMAP_INTERPOLATION_MODE_LINEAR,
            WIC_BITMAP_INTERPOLATION_MODE_FANT,
        ] {
            let up = dot.scale(3, 2, mode).unwrap();
            assert_eq!(up.pixels, vec![77; 6]);
        }

        // High-depth 128bppRGBAFloat scaling preserves sub-8-bit HDR precision.
        let mut float_px = Vec::with_capacity(2 * 16);
        for v in [0.0f32, 0.0, 0.0, 1.0, 2.0, 0.5, 0.25, 1.0] {
            float_px.extend_from_slice(&v.to_le_bytes());
        }
        let float_buf = WicBuffer::HighDepth(Arc::new(ExtImage {
            width: 2,
            height: 1,
            format: WicExtPixelFormat::Rgba128Float,
            container: Guid::new(0, 0, 0, [0; 8]),
            pixels: float_px,
        }));
        let scaled_float = float_buf
            .scale(3, 1, WIC_BITMAP_INTERPOLATION_MODE_LINEAR)
            .expect("float bilinear 2x1->3x1");
        let mut out_float = [0u8; 3 * 16];
        scaled_float.copy_pixels(None, 48, &mut out_float).unwrap();
        // Middle pixel at x=1 is exact midpoint (1.0, 0.25, 0.125, 1.0) — HDR > 1.0 preserved!
        assert!((read_f32_le(&out_float, 16) - 1.0).abs() < 1e-6);
        assert!((read_f32_le(&out_float, 20) - 0.25).abs() < 1e-6);
        assert!((read_f32_le(&out_float, 24) - 0.125).abs() < 1e-6);
        assert!((read_f32_le(&out_float, 32) - 2.0).abs() < 1e-6);

        // High-depth 64bppRGBA Fant downscale preserves 16-bit midpoint.
        let mut u16_px = Vec::with_capacity(2 * 8);
        for v in [100u16, 200, 300, 400, 102, 204, 306, 408] {
            u16_px.extend_from_slice(&v.to_le_bytes());
        }
        let u16_buf = WicBuffer::HighDepth(Arc::new(ExtImage {
            width: 2,
            height: 1,
            format: WicExtPixelFormat::Rgba64,
            container: Guid::new(0, 0, 0, [0; 8]),
            pixels: u16_px,
        }));
        let scaled_u16 = u16_buf
            .scale(1, 1, WIC_BITMAP_INTERPOLATION_MODE_FANT)
            .expect("u16 fant 2x1->1x1");
        let mut out_u16 = [0u8; 8];
        scaled_u16.copy_pixels(None, 8, &mut out_u16).unwrap();
        assert_eq!(read_u16_le(&out_u16, 0), 101);
        assert_eq!(read_u16_le(&out_u16, 2), 202);
        assert_eq!(read_u16_le(&out_u16, 4), 303);
        assert_eq!(read_u16_le(&out_u16, 6), 404);

        // COM scaler validation errors (zero dims, invalid mode, oversize dims).
        let wic = WicState::new();
        let mut fac_ptr: *mut c_void = ptr::null_mut();
        assert_eq!(unsafe { wic.create_factory(&mut fac_ptr) }, S_OK);
        unsafe {
            let release: FnRelease = vslot(fac_ptr, 2);
            let create_bmp_mem: FnCreateBmpMem = vslot(fac_ptr, 20);
            let create_scaler: unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32 =
                vslot(fac_ptr, 11);
            let mut bmp: *mut c_void = ptr::null_mut();
            let px = [10u8, 20, 30, 40];
            assert_eq!(
                create_bmp_mem(
                    fac_ptr,
                    2,
                    2,
                    &GUID_WIC_PIXEL_FORMAT_8BPP_GRAY,
                    2,
                    4,
                    px.as_ptr(),
                    &mut bmp
                ),
                S_OK
            );
            let mut sc: *mut c_void = ptr::null_mut();
            assert_eq!(create_scaler(fac_ptr, &mut sc), S_OK);
            let init_sc: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, u32) -> i32 =
                vslot(sc, 8);
            assert_eq!(init_sc(sc, bmp, 0, 2, 0), E_INVALIDARG);
            assert_eq!(init_sc(sc, bmp, 2, 0, 1), E_INVALIDARG);
            assert_eq!(init_sc(sc, bmp, 2, 2, 5), E_INVALIDARG);
            assert_eq!(
                init_sc(sc, bmp, WIC_MAX_IMAGE_DIM + 1, 2, 0),
                WINCODEC_ERR_BADIMAGE
            );
            assert_eq!(release(sc), 0);
            assert_eq!(release(bmp), 0);
            assert_eq!(release(fac_ptr), 0);
        }
        assert_eq!(wic.active_object_count(), 0);
    }

    #[test]
    fn entry670_bmp_png_edge_cases_and_1000_case_fuzz() {
        // 1. 24-bit BMP row padding across widths 1, 2, 3, 4, 5, 7 (both bottom-up and top-down).
        for w in [1u32, 2, 3, 4, 5, 7] {
            let row0: Vec<u8> = (0..(w as usize * 3)).map(|i| (i * 11 + 3) as u8).collect();
            let row1: Vec<u8> = (0..(w as usize * 3)).map(|i| (i * 7 + 91) as u8).collect();
            // Bottom-up (biHeight = +2): file row 0 is bottom (row1), file row 1 is top (row0).
            let bu = build_bmp(w, 2, 24, &[row1.clone(), row0.clone()]);
            let dec_bu = decode_bmp(&bu).expect("bottom-up padded 24bpp bmp");
            assert_eq!(dec_bu.format, WicPixelFormat::Bgr24);
            assert_eq!(&dec_bu.pixels[..row0.len()], row0.as_slice());
            assert_eq!(&dec_bu.pixels[row0.len()..], row1.as_slice());
            // Top-down (biHeight = -2): file row 0 is top (row0), file row 1 is bottom (row1).
            let td = build_bmp(w, -2, 24, &[row0.clone(), row1.clone()]);
            let dec_td = decode_bmp(&td).expect("top-down padded 24bpp bmp");
            assert_eq!(dec_td.pixels, dec_bu.pixels);
        }

        // 2. BI_BITFIELDS 32-bit BMP masks: valid BGR, valid RGB, overlapping bfOffBits < 66, truncated masks.
        let bf_bgr = build_bmp_bitfields(
            1,
            1,
            [0x00FF_0000, 0x0000_FF00, 0x0000_00FF],
            66,
            &[vec![1, 2, 3, 4]],
        );
        let dec_bgr = decode_bmp(&bf_bgr).expect("BI_BITFIELDS BGRA");
        assert_eq!(dec_bgr.format, WicPixelFormat::Bgra32);
        assert_eq!(dec_bgr.pixels, vec![1, 2, 3, 4]);

        let bf_rgb = build_bmp_bitfields(
            1,
            -1,
            [0x0000_00FF, 0x0000_FF00, 0x00FF_0000],
            66,
            &[vec![9, 8, 7, 6]],
        );
        let dec_rgb = decode_bmp(&bf_rgb).expect("BI_BITFIELDS RGBA");
        assert_eq!(dec_rgb.format, WicPixelFormat::Rgba32);
        assert_eq!(dec_rgb.pixels, vec![9, 8, 7, 6]);

        let mut bf_overlap = build_bmp_bitfields(
            1,
            1,
            [0x00FF_0000, 0x0000_FF00, 0x0000_00FF],
            66,
            &[vec![1, 2, 3, 4]],
        );
        bf_overlap[10..14].copy_from_slice(&54u32.to_le_bytes());
        assert_eq!(decode_bmp(&bf_overlap), Err(WINCODEC_ERR_BADIMAGE));

        let bf_bad_mask =
            build_bmp_bitfields(1, 1, [0x0F00, 0x00F0, 0x000F], 66, &[vec![1, 2, 3, 4]]);
        assert_eq!(
            decode_bmp(&bf_bad_mask),
            Err(WINCODEC_ERR_UNSUPPORTEDPIXELFORMAT)
        );

        // biHeight == i32::MIN rejected without overflow panic.
        let min_h_bmp = build_bmp(1, 1, 24, &[vec![0, 0, 0]]);
        let mut min_h = min_h_bmp.clone();
        min_h[22..26].copy_from_slice(&i32::MIN.to_le_bytes());
        assert_eq!(decode_bmp(&min_h), Err(WINCODEC_ERR_BADHEADER));

        // 3. BMP & PNG encoder round-trip with odd-width 24-bit padding, Pbgra32, and Gray8.
        let odd_rgb = DecodedImage {
            width: 3,
            height: 2,
            format: WicPixelFormat::Rgb24,
            container: Guid::new(0, 0, 0, [0; 8]),
            pixels: (0..18).map(|i| (i * 13) as u8).collect(),
        };
        let bmp_enc = crate::wic_encode::encode_bmp(&odd_rgb).expect("encode odd BMP");
        let bmp_dec = decode_image_bytes(&bmp_enc).expect("decode odd BMP");
        assert_eq!(
            bmp_dec.convert(WicPixelFormat::Rgb24).unwrap().pixels,
            odd_rgb.pixels
        );

        let png_enc = crate::wic_encode::encode_png(&odd_rgb).expect("encode odd PNG");
        let png_dec = decode_image_bytes(&png_enc).expect("decode odd PNG");
        assert_eq!(png_dec.pixels, odd_rgb.pixels);

        // 4. PNG duplicate PLTE and PLTE after IDAT rejected.
        let pal_payload = [255u8, 0, 0];
        let mut dup_plte = b"\x89PNG\r\n\x1a\n".to_vec();
        dup_plte.extend_from_slice(&png_chunk(
            b"IHDR",
            &[0, 0, 0, 1, 0, 0, 0, 1, 8, 3, 0, 0, 0],
        ));
        dup_plte.extend_from_slice(&png_chunk(b"PLTE", &pal_payload));
        dup_plte.extend_from_slice(&png_chunk(b"PLTE", &pal_payload));
        dup_plte.extend_from_slice(&png_chunk(b"IDAT", &zlib_stored(&[0, 0])));
        dup_plte.extend_from_slice(&png_chunk(b"IEND", &[]));
        assert_eq!(decode_png(&dup_plte), Err(WINCODEC_ERR_BADHEADER));

        let mut late_plte = b"\x89PNG\r\n\x1a\n".to_vec();
        late_plte.extend_from_slice(&png_chunk(
            b"IHDR",
            &[0, 0, 0, 1, 0, 0, 0, 1, 8, 3, 0, 0, 0],
        ));
        late_plte.extend_from_slice(&png_chunk(b"IDAT", &zlib_stored(&[0, 0])));
        late_plte.extend_from_slice(&png_chunk(b"PLTE", &pal_payload));
        late_plte.extend_from_slice(&png_chunk(b"IEND", &[]));
        assert_eq!(decode_png(&late_plte), Err(WINCODEC_ERR_BADHEADER));

        // 5. Truncated valid PNG/BMP headers return clean negative HRESULTs.
        for cut in 0..png_enc.len() {
            let err = decode_image_frames_with_dpi_ext(&png_enc[..cut]).unwrap_err();
            assert!(
                err < 0,
                "truncated PNG cut={cut} returned non-negative hr={err}"
            );
        }
        for cut in 0..bmp_enc.len() {
            let err = decode_image_frames_with_dpi_ext(&bmp_enc[..cut]).unwrap_err();
            assert!(
                err < 0,
                "truncated BMP cut={cut} returned non-negative hr={err}"
            );
        }

        // 6. 1,000-case deterministic malformed-image fuzz test (zero panics, clean negative HRESULTs).
        let mut seed = 0xE670_C0DE_1337_5EEDu64;
        let mut next_u8 = || -> u8 {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as u8
        };
        let prefixes: &[&[u8]] = &[
            b"\x89PNG\r\n\x1a\n",
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF",
            b"BM",
            b"BM\xFF\xFF\xFF\xFF\x00\x00\x00\x00\x36\x00\x00\x00\x28\x00\x00\x00",
            &[0xFF, 0xD8, 0xFF, 0xE0],
            &[0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08],
            b"GIF89a",
            &[0, 0, 1, 0, 2, 0],
            b"II*\x00\x08\x00\x00\x00",
            b"RIFF\x20\x00\x00\x00WEBPVP8L",
        ];
        let mut total_cases = 0usize;
        for case in 0..1000usize {
            let mut buf = if case < 900 {
                let prefix = prefixes[case % prefixes.len()];
                let mut b = prefix.to_vec();
                let extra = (case * 17 + 3) % 128;
                for _ in 0..extra {
                    b.push(next_u8());
                }
                b
            } else {
                // Single-byte and multi-byte mutations of valid PNG & BMP buffers.
                let mut b = if case % 2 == 0 {
                    png_enc.clone()
                } else {
                    bmp_enc.clone()
                };
                let flips = 1 + (case % 4);
                for _ in 0..flips {
                    let idx = (next_u8() as usize) % b.len();
                    b[idx] ^= next_u8().max(1);
                }
                b
            };
            if case == 999 {
                // Bomb PNG claiming 4096x4096 RGBA with truncated 4-byte IDAT (must not allocate 64 MiB).
                buf = b"\x89PNG\r\n\x1a\n".to_vec();
                buf.extend_from_slice(&png_chunk(
                    b"IHDR",
                    &[0, 0, 0x10, 0, 0, 0, 0x10, 0, 8, 6, 0, 0, 0],
                ));
                buf.extend_from_slice(&png_chunk(b"IDAT", &[0x78, 0x01, 0x01, 0x00]));
                buf.extend_from_slice(&png_chunk(b"IEND", &[]));
            }
            if let Err(hr) = decode_image_frames_with_dpi_ext(&buf) {
                assert!(hr < 0, "case {case} returned non-negative error hr={hr}");
            }
            total_cases += 1;
        }
        assert_eq!(total_cases, 1000);
    }
}
